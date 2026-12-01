"""冻结预训练模型，验证整组诊断补全、原生平衡及因果预测。"""

import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import BETAS, EPS, LR, MODALITIES, SCALARS, SEED, Config
from .dataset import MastReader, evaluation_order, load_prepared, make_batcher
from .loss import prepare_batch
from .model import FusionMAE
from .train import atomic_json


TARGETS = ("magnetics/ip", "equilibrium/magnetic_axis_r", "equilibrium/magnetic_axis_z",
           "equilibrium/minor_radius", "equilibrium/elongation")
HORIZONS = (10, 20, 50)
DIAGNOSTICS = ("magnetics", "thomson_scattering", "charge_exchange", "soft_x_rays", "abm",
               "spectrometer_visible", "interferometer")


def _tensor(array, device):
    return torch.as_tensor(array, device=device)


def _field_names(batcher, modality):
    slots = batcher.slots[modality]
    return [slot[0] for slot in slots] if modality == "scalar" else list(slots)


def _spatial_mask(batch_size):
    return {"scalar": np.zeros((batch_size, SCALARS), bool), "profile": np.zeros((batch_size, 18, 13), bool),
            "section": np.zeros((batch_size, 2, 13, 13), bool)}


def _batches(reader, batcher, order, length, size):
    for first in range(0, len(order), size):
        indices = order[first:first + size]
        samples = [reader.window(int(index), length) for index in indices]
        yield indices, [sample[1] for sample in samples], batcher.collate(
            [sample[0] for sample in samples], window_length=length)


def _diagnostic_mask(batch, anchors, names):
    mask = _spatial_mask(len(anchors))
    for i, anchor in enumerate(anchors):
        present = []
        for system in DIAGNOSTICS:
            selected = {mode: [j for j, field in enumerate(fields) if field.startswith(system + "/")]
                        for mode, fields in names.items()}
            if any(columns and batch[mode]["valid"][i, -10:][:, columns].any() for mode, columns in selected.items()):
                present.append(selected)
        if present:
            key = int.from_bytes(sha256(repr(anchor).encode()).digest()[:8], "little")
            for mode, columns in present[key % len(present)].items():
                mask[mode][i, columns] = True
    return mask


def _equilibrium_mask(batch_size, names):
    mask = _spatial_mask(batch_size)
    for mode, fields in names.items():
        eq = [j for j, field in enumerate(fields) if field.startswith(("equilibrium/", "amm/"))]
        mask[mode][:, eq] = True
    return mask


def _macro(sums, *, ratio=False):
    scores = {shot: float(np.sqrt(error / count)) for shot, (error, count) in sums.items() if count > 0}
    return {"mean": float(np.mean(list(scores.values()))) if scores else None,
            "shots": len(scores), "per_shot": scores, "metric": "relative_l2" if ratio else "nrmse"}


@torch.no_grad()
def validate_reconstruction(model, reader, batcher, order, scales, device, length, size):
    names = {mode: _field_names(batcher, mode) for mode in MODALITIES}
    diagnostics, balance = defaultdict(lambda: np.zeros(2)), defaultdict(lambda: np.zeros(2))
    axis_sums = defaultdict(lambda: np.zeros(2))
    lcfs_sums = defaultdict(lambda: np.zeros(2))
    psi_slot = names["section"].index("equilibrium/psi")
    axes = [names["scalar"].index(field) for field in TARGETS[1:3]]
    lcfs = [i for i, field in enumerate(names["scalar"]) if field == "equilibrium/lcfs"]
    for indices, anchors, batch in _batches(reader, batcher, order, length, size):
        values = {mode: _tensor(batch[mode]["values"], device) for mode in MODALITIES}
        valid = {mode: _tensor(batch[mode]["valid"], device) for mode in MODALITIES}
        for task, mask in (("diagnostics", _diagnostic_mask(batch, anchors, names)),
                           ("balance", _equilibrium_mask(len(anchors), names))):
            hidden = {k: _tensor(x, device) for k, x in mask.items()}
            inputs, visible, targets, units, valid_points, points = prepare_batch(values, valid, hidden, scales)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output, _ = model(inputs, visible)
            if task == "diagnostics":
                error = torch.zeros(len(anchors), device=device)
                n = torch.zeros_like(error)
                for mode in MODALITIES:
                    shape = (1, 1, -1, *(1,) * (values[mode].ndim - 3))
                    diff = ((output[mode].float() - targets[mode]) * (units[mode][1] / scales[mode][1].view(shape)))[:, -10:]
                    use = (points[mode] & valid_points[mode])[:, -10:]
                    error += torch.where(use, diff.square(), 0).flatten(1).sum(1)
                    n += use.flatten(1).sum(1)
                for anchor, pair in zip(anchors, torch.stack((error, n), -1).cpu().numpy(), strict=True):
                    diagnostics[anchor[0]] += pair
            else:
                native = {name: _tensor(((batch[name]["flags"] >> 1) & 7) == 1, device) & valid_points[name]
                          for name in MODALITIES}
                estimate = output["section"].float() * units["section"][1] + units["section"][0]
                use = native["section"][:, -10:, psi_slot]
                actual = values["section"][:, -10:, psi_slot]
                error = torch.where(use, (estimate[:, -10:, psi_slot] - actual).square(), 0).flatten(1).sum(1)
                ref = torch.where(use, actual.square(), 0).flatten(1).sum(1)
                est_scalar = output["scalar"].float() * units["scalar"][1] + units["scalar"][0]
                axis_valid = native["scalar"][:, -10:, axes]
                axis_delta = est_scalar[:, -10:, axes] - values["scalar"][:, -10:, axes]
                axis_error = torch.where(axis_valid, axis_delta.square(), 0).flatten(1).sum(1)
                axis_n = axis_valid.flatten(1).sum(1)
                for i, anchor in enumerate(anchors):
                    native_ref = reader.native_psi_window(int(indices[i]))
                    if native_ref is None:
                        balance[anchor[0]] += [float(error[i]), float(ref[i])]
                    elif len(native_ref[0]):
                        # 原生帧通常不与毫秒网格重合，在物理时间上投影预测后评分。
                        at, frames = native_ref
                        lower = np.floor(at).astype(np.int64)
                        upper = np.minimum(lower + 1, 9)
                        weight = _tensor(at - lower, device).float().view(-1, 1, 1)
                        prediction = estimate[i, -10:, psi_slot]
                        prediction = torch.lerp(prediction[lower], prediction[upper], weight)
                        truth = _tensor(frames, device).float()
                        available = torch.isfinite(truth)
                        native_error = torch.where(available, (prediction - truth).square(), 0).sum()
                        reference = torch.where(available, truth.square(), 0).sum()
                        balance[anchor[0]] += [float(native_error), float(reference)]
                    axis_sums[anchor[0]] += [float(axis_error[i]), int(axis_n[i])]
                    lcfs_valid = native["scalar"][i, -10:, lcfs].reshape(10, 32, 2).all(dim=(-1, -2))
                    if bool(lcfs_valid.any()):
                        truth = values["scalar"][i, -10:, lcfs][lcfs_valid].reshape(-1, 32, 2)
                        prediction = est_scalar[i, -10:, lcfs][lcfs_valid].reshape(-1, 32, 2)
                        distance = torch.cdist(truth, prediction)
                        symmetric = (distance.amin(dim=-1).mean(-1) + distance.amin(dim=-2).mean(-1)) / 2
                        lcfs_sums[anchor[0]] += [float(symmetric.sum()), len(symmetric)]
    lcfs = {k: float(distance / n) for k, (distance, n) in lcfs_sums.items() if n}
    return {"diagnostics": _macro(diagnostics), "balance": _macro(balance, ratio=True),
            "axis_m": _macro(axis_sums), "lcfs_m": {"mean": float(np.mean(list(lcfs.values()))) if lcfs else None,
                                                    "shots": len(lcfs), "per_shot": lcfs}}


def _future(reader, batcher, indices):
    windows = []
    for index in indices:
        row = reader.rows[index]
        path, _, _, _ = reader.shard(int(row["shard"]))
        segment = reader.array(path / "segments.npy")[row["segment"]]
        stop = min(int(row["end"]) + 51, int(segment["start_row"]) + int(segment["n_rows"]))
        start = int(row["end"]) + 1
        layout_id, scalar = reader.read(int(row["shard"]), int(row["shot"]), slice(start, stop), only={"wave", "eq.scalar"})
        # 预测目标用标量，物理时间超出连续段的条目保留为无效。
        scalar = {key: tuple(np.pad(x, ((0, 50 - len(x)), (0, 0))) for x in pair) for key, pair in scalar.items()}
        windows.append((layout_id, scalar))
    return batcher.collate(windows, window_length=50)["scalar"]


@torch.no_grad()
def _forecast_features(model, reader, batcher, order, scales, device, length, size, columns):
    vectors, labels, masks, anchors_all = [], [], [], []
    for indices, anchors, batch in _batches(reader, batcher, order, length, size):
        values = {mode: _tensor(batch[mode]["values"], device) for mode in MODALITIES}
        valid = {}
        for mode in MODALITIES:
            flags = batch[mode]["flags"]
            native = ((flags & 1) != 0) & (((flags >> 1) & 7) == 1)
            # 使用严格早于锚点的原生观测，排除中心滤波、插值和当前 tick 的配准容差。
            native[:, -1] = False
            valid[mode] = _tensor(native, device)
        hidden = {mode: _tensor(mask, device) for mode, mask in _spatial_mask(len(anchors)).items()}
        inputs, visible, *_ = prepare_batch(values, valid, hidden, scales)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, vector = model(inputs, visible)
        future = _future(reader, batcher, indices)
        truth = _tensor(future["values"][:, :, columns], device)
        active = _tensor(future["valid"][:, :, columns], device) & torch.isfinite(truth)
        active &= torch.stack([x.flatten(1).any(1) for x in visible.values()]).any(0)[:, None, None]
        mean, std = [x[columns].view(1, 1, -1) for x in scales["scalar"]]
        labels.append(torch.where(active, (truth - mean) / std, 0).cpu())
        vectors.append(vector.float().cpu())
        masks.append(active.cpu())
        anchors_all.extend(anchors)
    return torch.cat(vectors), torch.cat(labels), torch.cat(masks), anchors_all


def forecast(model, train, heldout, batcher, scales, device, length, size, order_train, order_eval, updates):
    fields = _field_names(batcher, "scalar")
    columns = [fields.index(key) for key in TARGETS]
    x, labels, valid, _ = _forecast_features(model, train, batcher, order_train, scales, device, length, size, columns)
    active = valid.flatten(1).any(1)
    x, labels, valid = (tensor[active].to(device) for tensor in (x, labels, valid))
    if len(x) == 0:
        raise ValueError("No causal training pairs for the forecast probe")
    torch.manual_seed(SEED)
    head = nn.Sequential(nn.Linear(x.shape[1], 256), nn.GELU(), nn.Linear(256, 50 * len(columns))).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, betas=BETAS, eps=EPS)
    rng = np.random.default_rng(SEED)
    for _ in range(updates):
        pick = rng.choice(len(x), min(128, len(x)), replace=False)
        prediction = head(x[pick]).reshape(-1, 50, len(columns))
        mask = valid[pick]
        sq = torch.where(mask, (prediction - labels[pick]).square(), 0)
        opt.zero_grad(set_to_none=True)
        (sq.sum() / mask.sum().clamp_min(1)).backward()
        opt.step()
    xv, yv, mv, anchors = _forecast_features(model, heldout, batcher, order_eval, scales, device, length, size, columns)
    with torch.no_grad():
        pred = head(xv.to(device)).reshape(-1, 50, len(columns)).cpu()
        sums = torch.where(mv, (pred - yv).square(), 0).numpy()
    results = {}
    for horizon in HORIZONS:
        values = defaultdict(lambda: np.zeros((2, len(columns))))
        for i, anchor in enumerate(anchors):
            values[anchor[0]] += np.stack((sums[i, horizon - 1], mv[i, horizon - 1].numpy()))
        per_shot = {}
        for shot, (error, count) in values.items():
            active = count > 0
            if np.any(active):
                per_shot[shot] = float(np.sqrt(error[active] / count[active]).mean())
        results[str(horizon)] = {"mean": float(np.mean(list(per_shot.values()))) if per_shot else None,
                                 "shots": len(per_shot), "per_shot": per_shot}
    return results


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batcher = make_batcher(args.view_root)
    splits, _, identity = load_prepared(args.prepared, args.view_root, batcher)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if identity != checkpoint["identity"]:
        raise ValueError("Evaluation checkpoint identity mismatch")
    cfg = Config(**checkpoint["config"])
    scales = {key: tuple(x.to(device) for x in stats) for key, stats in checkpoint["scales"].items()}
    with torch.device("meta"):
        model = FusionMAE(cfg, checkpoint["seed"])
    model.load_state_dict(checkpoint["model"], assign=True)
    model.to(device).eval()
    heldout = MastReader(args.view_root, *splits[args.split])
    train = MastReader(args.view_root, *splits["train"])
    order = evaluation_order(heldout.rows, args.windows, SEED)
    train_order = evaluation_order(train.rows, args.probe_windows, SEED)
    result = validate_reconstruction(model, heldout, batcher, order, scales, device, cfg.length, args.microbatch)
    print(f"evaluated reconstruction on {len(order)} {args.split} anchors", flush=True)
    result["forecast"] = forecast(model, train, heldout, batcher, scales, device, cfg.length, args.microbatch,
                                  train_order, order, args.probe_updates)
    result.update(checkpoint=str(args.checkpoint), config=asdict(cfg), split=args.split, identity=identity,
                  windows=len(order), probe_windows=len(train_order), step=checkpoint["step"], gpu_hours=checkpoint["gpu_hours"])
    atomic_json(args.output, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("view-root", "prepared", "checkpoint", "output"):
        p.add_argument(f"--{field}", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--windows", type=int, default=2048)
    p.add_argument("--probe-windows", type=int, default=8192)
    p.add_argument("--probe-updates", type=int, default=1000)
    p.add_argument("--microbatch", type=int, default=8)
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
