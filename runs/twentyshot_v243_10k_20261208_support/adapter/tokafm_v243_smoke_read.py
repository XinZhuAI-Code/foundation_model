"""Read offline 10 ms windows from the v2.4.3 four-file smoke sample.

    ds = ShotWindows("/path/to/shot", stats="/path/to/smoke_stats.pt")
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=2)))

Each batch contains x_{0d,1d,2d} with time last. Use input_valid to select
offline observations and target_valid/obs_weight for candidate loss targets.
The training task must still select which valid tokens to hide and score.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset


MODES = ("scalar", "diagnostic", "profile", "field2d")
FAMILIES = ("0d", "1d", "2d")
BOUNDARY_NAMES = [f"{axis}{index}" for index in range(32) for axis in ("R", "Z")]
WINDOW = 10


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def normalize(values, valid, stats, names):
    if stats is None:
        return torch.where(valid, values, 0.0)
    require(list(stats["names"]) == list(names), "normalization channel order differs")
    shape = (len(names),) + (1,) * (values.ndim - 1)

    def vector(key):
        return torch.as_tensor(stats[key]).reshape(shape)

    pre, scale = vector("pre_scale"), vector("scale")
    require((pre > 0).all() and (scale > 0).all(), "nonpositive frozen scale")
    x = values.double() / pre
    x = torch.where(vector("asinh").bool(), torch.asinh(x), x)
    x = (x - vector("median")) / scale
    if "polarity" in stats:
        x = x * vector("polarity")
    x = torch.where(valid, x, 0.0).float()
    require(torch.isfinite(x).all(), "nonfinite normalized value")
    return x


def prepare(values, flags, soft, stats, names, verified_projection=None):
    valid = (flags & 1).bool()
    require(torch.isfinite(values[valid]).all(), "nonfinite source value with valid flag")
    x = normalize(values, valid, stats, names)
    origin = (flags >> 1) & 7
    # Legacy v1 origins: native=1, offline filtered=2, bilateral=3, held=4,
    # nearest projected=5. Only certify unambiguous origins for this offline
    # test. A mixed radial support may include an ineligible time origin.
    eligible_origin = (origin >= 1) & (origin <= 3)
    if verified_projection is not None:
        eligible_origin |= (origin == 5) & verified_projection
    target = valid & eligible_origin & ((flags & 32) == 0)
    weight = torch.where(origin == 3, 0.4, 1.0) * target * torch.where(soft, 0.2, 1.0)
    return x, valid, target, weight


class ShotWindows(Dataset):
    """One shot per dataset. Batch within a device using its registered slots."""

    def __init__(self, shot_dir, stats=None):
        self.root = Path(shot_dir)
        self.data = {name: load(self.root / f"{name}.pt") for name in MODES}
        scalar = self.data["scalar"]
        self.device = scalar["device"]
        self.shot = scalar["shot"]
        self.registry_sha256 = scalar["registry_sha256"]
        self.ticks = scalar["tick_ms"]
        n = len(self.ticks)
        require(self.ticks.shape == (n,) and self.ticks.dtype == torch.int64, "tick_ms must be int64[T]")
        require((self.ticks[1:] > self.ticks[:-1]).all(), "tick_ms must increase within each shot")
        self.stats = load(stats) if stats else {}
        if "registry_sha256" in self.stats:
            require(self.stats["registry_sha256"] == self.registry_sha256, "stats registry digest mismatch")
        for name, data in self.data.items():
            for key in ("device", "shot", "registry_sha256"):
                require(data[key] == scalar[key], f"{name} {key} mismatch")
            require(torch.equal(data["tick_ms"], self.ticks), f"{name} tick mismatch")
            c = len(data["names"])
            if name == "profile":
                shape = (c, 65, n)
            elif name == "field2d":
                idx = data["t_idx"]
                require(idx.ndim == 1 and idx.dtype in (torch.int32, torch.int64), "invalid frame tick indices")
                require(((idx >= 0) & (idx < n)).all() and len(idx.unique()) == len(idx), "invalid/duplicate 2D frames")
                shape = (len(idx), c, 65, 65)
                require(data["valid"].shape == shape, "2D valid shape")
                require(data["source_time_ms"].shape == (len(idx), c), "2D source clock shape")
            else:
                shape = (c, n)
            require(data["values"].shape == shape, f"{name} values shape {tuple(data['values'].shape)} != {shape}")
            require(data["source_flags"].shape == shape and data["source_flags"].dtype == torch.uint8, f"{name} flags")
            if stats:
                require(name in self.stats, f"missing frozen stats for {name}")
        require(scalar["boundary"].shape == scalar["boundary_flags"].shape == (n, 32, 2), "boundary shape")
        registry_path = self.root.parent.parent / "tokafm_registry_v2.4.json"
        blob = registry_path.read_bytes()
        require(hashlib.sha256(blob).hexdigest() == self.registry_sha256, "published registry digest mismatch")
        modes = json.loads(blob)["devices"][self.device]
        coordinates = modes["boundary"][0]
        ids = {}
        for name in MODES:
            slots = modes[name]
            require([s["name"] for s in slots] == list(self.data[name]["names"]), f"registry order differs: {name}")
            ids[name] = {key: [s[key] for s in slots] for key in ("channel_id", "quantity_id", "role_id")}
        ids["boundary"] = {"channel_id": coordinates["component_channel_ids"],
                           "quantity_id": [coordinates["quantity_id"]] * 64, "role_id": [coordinates["role_id"]] * 64}
        self.slot_ids = {}
        for key in ids["boundary"]:
            self.slot_ids[f"{key}_0d"] = torch.tensor(ids["scalar"][key] + ids["diagnostic"][key] + ids["boundary"][key],
                                                      dtype=torch.int64)
            for family, name in (("1d", "profile"), ("2d", "field2d")):
                self.slot_ids[f"{key}_{family}"] = torch.tensor(ids[name][key], dtype=torch.int64)
        self.geometry = None
        geo_path = self.root / "geometry.pt"
        if geo_path.is_file():
            geo = load(geo_path)
            for key in ("device", "registry_sha256"):
                require(geo[key] == scalar[key], f"geometry {key} mismatch")
            require(str(geo["shot"]) == str(self.shot), "geometry shot mismatch")
            self.geometry = {}
            for dim, tail in (("0d", ()), ("1d", (65,)), ("2d", (65, 65))):
                group = geo[dim]
                slots = self.slot_ids[f"channel_id_{dim}"]
                spatial = (len(slots), *tail)
                require(torch.equal(group["channel_id"], slots), f"{dim} geometry channels differ")
                require(group["geometry_valid"].shape == spatial and group["component_valid"].shape == (*spatial, 5)
                        and group["p_cont"].shape == (*spatial, 5), f"{dim} geometry shape mismatch")
                require(torch.isfinite(group["p_cont"]).all(), f"{dim} nonfinite geometry")
                self.geometry[dim] = group
        if stats:
            require("boundary" in self.stats, "missing frozen boundary statistics")
        self.starts = torch.nonzero(self.ticks[WINDOW - 1:] - self.ticks[:max(0, n-WINDOW+1)] == WINDOW - 1).flatten()

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = int(self.starts[index])
        sl = slice(start, start + WINDOW)
        parts = {}
        for name in ("scalar", "diagnostic", "profile"):
            d = self.data[name]
            values, flags = d["values"][..., sl], d["source_flags"][..., sl]
            soft = d["soft_qc"][..., sl] if "soft_qc" in d else torch.zeros_like(flags, dtype=torch.bool)
            x, valid, target, weight = prepare(values, flags, soft, self.stats.get(name), d["names"])
            if name == "profile":
                permitted = ~d["calibration_score_excluded"].bool()[:, None, None]
                target = target & permitted
                weight = weight * permitted
            parts[name] = x, valid, target, weight
        s = self.data["scalar"]
        boundary = s["boundary"][sl].reshape(WINDOW, 64).T
        flags = s["boundary_flags"][sl].reshape(WINDOW, 64).T
        soft = (s["boundary_soft_qc"][sl].reshape(WINDOW, 64).T if "boundary_soft_qc" in s
                else torch.zeros_like(flags, dtype=torch.bool))
        parts["boundary"] = prepare(boundary, flags, soft, self.stats.get("boundary"), BOUNDARY_NAMES)

        d = self.data["field2d"]
        ticks = d["t_idx"].long()
        within = (ticks >= start) & (ticks < start + WINDOW)
        slots = ticks[within] - start
        shape = (*d["values"].shape[1:], WINDOW)
        field = d["values"].new_zeros(shape)
        flags = torch.zeros(shape, dtype=torch.uint8)
        soft = torch.zeros(shape, dtype=torch.bool)
        verified_projection = torch.zeros((shape[0], 1, 1, WINDOW), dtype=torch.bool)
        field[..., slots] = d["values"][within].movedim(0, -1)
        offset = d["source_time_ms"][within] - self.ticks[ticks[within], None]
        verified_projection[:, 0, 0, slots] = (offset.abs() <= 0.5 + 1e-9).T
        raw_flags = torch.where(d["valid"][within], d["source_flags"][within], 0)
        flags[..., slots] = raw_flags.movedim(0, -1)
        if "soft_qc" in d:
            soft[..., slots] = d["soft_qc"][within].movedim(0, -1)
        parts["field2d"] = prepare(field, flags, soft, self.stats.get("field2d"), d["names"], verified_projection)
        zero = [torch.cat([parts[name][k] for name in ("scalar", "diagnostic", "boundary")]) for k in range(4)]
        result = {"tick_ms": self.ticks[sl], "shot": self.shot, "device": self.device,
                  "device_id": {"MAST": 0, "EAST": 1, "SUNIST2": 2}[self.device.replace("-", "")], **self.slot_ids}
        if self.geometry is not None:
            result["geometry"] = self.geometry
        for dim, tensors in zip(FAMILIES, (zero, parts["profile"], parts["field2d"])):
            for key, tensor in zip(("x", "input_valid", "target_valid", "obs_weight"), tensors):
                result[f"{key}_{dim}"] = tensor
        return result


def projection_step(batch, repo, device):
    """Exercise the existing trainable FusionMAE token embedding on the batch."""
    sys.path.insert(0, str(Path(repo).resolve()))
    from training.model import InputProjection

    torch.manual_seed(317)
    layer = InputProjection(WINDOW, independent=False).to(device)
    layer.initialize(seed=317)
    x = [batch[f"x_{dim}"].to(device) for dim in FAMILIES]
    outputs = layer(*x)
    require(all(torch.isfinite(out).all() for out in outputs), "nonfinite model input projection")
    terms = [out.float().abs().mean() for out in outputs if out.numel()]
    sum(terms).backward()
    require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters()), "input projection gradient")
    return {"class": "training.model.InputProjection", "device": device, "token_shapes": [list(y.shape) for y in outputs],
            "backward_finite": True}


def checked_counts(sample):
    counts = {}
    for dim in FAMILIES:
        x = sample[f"x_{dim}"]
        valid, target, w = (sample[f"{k}_{dim}"] for k in ("input_valid", "target_valid", "obs_weight"))
        require(x.shape == valid.shape == target.shape == w.shape, "window mask shape mismatch")
        require(torch.isfinite(x).all() and torch.isfinite(w).all() and (x[~valid] == 0).all(), "value/mask mismatch")
        require(not (target & ~valid).any() and (w[~target] == 0).all() and (w[target] > 0).all(), "target/weight mismatch")
        counts[dim] = {"shape": list(x.shape), "observed": int(valid.sum()), "eligible_target": int(target.sum())}
    return counts


def masked_mae_step(batch):
    """Hide whole ten-tick traces; predict one per-family mean trace from visible observations."""
    torch.manual_seed(613)
    head = torch.nn.Linear(WINDOW, WINDOW)
    optimizer = torch.optim.SGD(head.parameters(), lr=1e-3)
    weighted_errors, weights, selected = [], [], {}
    for dim in FAMILIES:
        x = batch[f"x_{dim}"].reshape(-1, WINDOW)
        observed = batch[f"input_valid_{dim}"].reshape_as(x)
        w = batch[f"obs_weight_{dim}"].reshape_as(x)
        eligible = torch.nonzero(w.any(1)).flatten()
        if not len(eligible):
            continue
        # Keep samples independent while constructing the mean of the visible context.
        per_sample = batch[f"x_{dim}"][0].numel() // WINDOW
        idx = eligible[len(eligible) // 2]
        begin = int(idx) // per_sample * per_sample
        ctx_mask = observed[begin:begin+per_sample].clone()
        ctx_mask[int(idx)-begin] = False
        ctx = torch.where(ctx_mask, x[begin:begin+per_sample], 0).double().sum(0) / ctx_mask.sum(0).clamp_min(1)
        pred = head(ctx.float().unsqueeze(0))[0]
        target_weights = w[idx]
        weighted_errors.append(((pred - x[idx]).abs().double() * target_weights).sum())
        weights.append(target_weights.double().sum())
        selected[dim] = int((target_weights > 0).sum())
    require(weights, "no positive-weight real target for masked loss in this batch")
    denominator = torch.stack(weights).sum()
    loss = torch.stack(weighted_errors).sum() / denominator
    require(torch.isfinite(loss) and denominator > 0, "invalid weighted MAE")
    optimizer.zero_grad()
    loss.backward()
    require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()), "nonfinite MAE gradient")
    optimizer.step()
    require(all(torch.isfinite(p).all() for p in head.parameters()), "nonfinite MAE step")
    return {"kind": "offline_linear_head_weighted_mae", "weight_sum": denominator.item(), "loss": loss.item(),
            "scored_points": selected, "backward_finite": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="One shot directory or a root containing shot directories")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--stats", action="store_true", help="Use each device's smoke_stats.pt in an ancestor directory")
    p.add_argument("--training-repo", type=Path, help="Exercise the existing InputProjection layer")
    p.add_argument("--compute-device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--scan-all", action="store_true", help="Verify every 10-ms window in each processed shot")
    p.add_argument("--masked-step", action="store_true", help="Hide real weighted targets and take one tiny CPU SGD step")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    require(args.batch_size > 0, "batch size must be positive")
    require(not args.masked_step or args.stats, "--masked-step requires frozen smoke normalization (--stats)")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    roots = sorted(q.parent for q in args.root.rglob("scalar.pt"))
    require(roots, f"no scalar.pt under {args.root}")
    report = []
    for root in roots:
        stats = None
        if args.stats:
            stats = next((d / "smoke_stats.pt" for d in (root, *root.parents) if (d / "smoke_stats.pt").is_file()), None)
            require(stats is not None, f"missing smoke_stats.pt for {root}")
        ds = ShotWindows(root, stats)
        require(len(ds) > 0, f"no contiguous 10 ms window in {root}")
        # Cover an actual equilibrium frame where possible; batch remaining
        # windows from throughout the shot to check contiguous-time selection.
        indices = torch.linspace(0, len(ds) - 1, steps=min(len(ds), args.batch_size)).long().tolist()
        fd = ds.data["field2d"]
        live = fd["valid"].flatten(1).any(1)
        for fr in fd["t_idx"][live]:
            candidates = torch.nonzero((ds.starts <= fr) & (fr < ds.starts + WINDOW)).flatten()
            if len(candidates):
                indices[0] = int(candidates[len(candidates) // 2])
                break
        batch = next(iter(DataLoader(Subset(ds, list(dict.fromkeys(indices))), batch_size=args.batch_size)))
        row = {"shot": ds.shot, "device": ds.device, "n_windows": len(ds), "start_ms": batch["tick_ms"][:, 0].tolist(),
               "normalized": args.stats, "registry_sha256": ds.registry_sha256, "batch": {}}
        row["batch"] = checked_counts(batch)
        require(sum(v["observed"] for v in row["batch"].values()) > 0, f"entirely empty smoke batch: {root}")
        if ds.geometry is not None:
            row["geometry_valid"] = {dim: int(ds.geometry[dim]["geometry_valid"].sum()) for dim in FAMILIES}
        if args.scan_all:
            nonempty = {dim: 0 for dim in FAMILIES}
            for idx in range(len(ds)):
                for dim, counts in checked_counts(ds[idx]).items():
                    nonempty[dim] += int(counts["eligible_target"] > 0)
            row["scan"] = {"windows_verified": len(ds), "windows_with_targets": nonempty}
        if args.masked_step:
            row["masked_step"] = masked_mae_step(batch)
        if args.training_repo:
            row["input_projection"] = projection_step(batch, args.training_repo, args.compute_device)
        report.append(row)
    result = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report:
        args.report.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
