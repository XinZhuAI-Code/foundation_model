"""在不同训练炮的少量固定窗口上测量 M0-S 的记忆能力。"""
import argparse
from dataclasses import asdict, replace
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from training.config import CLIP_NORM, LR, MODALITIES, PRESETS
from training.dataset import Collate, MastReader, load_prepared, make_batcher
from training.loss import prepare_batch, reconstruction_loss
from training.model import FusionMAE
from training.train import atomic_json, lr_at, optimizer_for
from a100_training_monitor import record_scalars


def select_windows(view, partition, needed, seed, collate, scales, exclude=()):
    reader = MastReader(view, *partition)
    rows = partition[1]
    rng = np.random.default_rng(seed)
    shots = set(exclude)
    samples, records = [], []
    for _ in range(5000):
        i = int(rng.integers(len(rows)))
        if not int(rows[i]["flags"]) & 1:
            continue
        sample = reader.window(i, 10)
        shot, segment, tick = sample[1]
        if shot in shots:
            continue
        v, valid, masks, _ = collate([sample])
        *_, supervision, hidden = prepare_batch(v, valid, masks, scales)
        if any((supervision[m] & hidden[m]).sum().item() < 10 for m in MODALITIES):
            continue
        shots.add(shot)
        records.append(dict(row=i, shot=int(shot), segment=int(segment), tick=int(tick)))
        samples.append(sample)
        if len(samples) == needed:
            return samples, records
    raise RuntimeError("没有足够的、三模态均有遮蔽监督的独立炮窗口")


def cache(samples, collate, scales, micro):
    batches = []
    for start in range(0, len(samples), micro):
        v, valid, masks, _ = collate(samples[start:start + micro])
        parts = [{k: x.cuda() for k, x in p.items()} for p in (v, valid, masks)]
        batches.append(prepare_batch(*parts, scales))
    return batches


@torch.no_grad()
def measure(model, batches, scales):
    model.eval()
    sums = torch.zeros(len(MODALITIES), 3, device="cuda", dtype=torch.float64)
    loss_sum, n = 0., 0
    for inputs, visible, target, physical, valid, hidden in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, _ = model(inputs, visible)
        losses, active, _ = reconstruction_loss(out, target, valid, hidden)
        loss_sum += losses.sum().item()
        n += int(active.sum())
        for i, m in enumerate(MODALITIES):
            mask = valid[m] & hidden[m]
            err = out[m].float() - target[m]
            shape = (1, 1, -1, *(1,) * (err.ndim - 3))
            global_err = err * (physical[m][1] / scales[m][1].view(shape))
            sums[i, 0] += err[mask].double().square().sum()
            sums[i, 1] += global_err[mask].double().square().sum()
            sums[i, 2] += mask.sum()
    result = {"loss": loss_sum / n}
    for m, (sq, global_sq, count) in zip(MODALITIES, sums.tolist(), strict=True):
        if not count:
            raise ValueError(f"{m} 没有有效遮蔽点")
        result.update({f"{m}/masked_mse": sq / count, f"{m}/masked_nrmse": math.sqrt(global_sq / count),
                       f"{m}/masked_points": int(count)})
    return result


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg = replace(PRESETS["M0-S"], dropout=0.)
    batcher = make_batcher(args.view_root)
    splits, raw, identity = load_prepared(args.prepared, args.view_root, batcher)
    cpu = {k: tuple(torch.as_tensor(x) for x in pair) for k, pair in raw.items()}
    scales = {k: tuple(x.cuda() for x in pair) for k, pair in cpu.items()}
    fixed = Collate(batcher, 10, args.seed, 0)
    alternate = Collate(batcher, 10, args.seed, 1)
    train, train_ids = select_windows(args.view_root, splits["train"], args.windows, args.seed, fixed, cpu)
    val, val_ids = select_windows(args.view_root, splits["val"], 8, args.seed + 1, fixed, cpu,
                                  {record["shot"] for record in train_ids})
    sets = {"train_fixed": cache(train, fixed, scales, 4), "train_remasked": cache(train, alternate, scales, 4),
            "val_fixed": cache(val, fixed, scales, 4)}
    model = FusionMAE(cfg, args.seed).cuda()
    optimizer = optimizer_for(model, LR)
    for group in optimizer.param_groups:
        group["weight_decay"] = 0.
    init_hash = hashlib.sha256(model.position.detach().cpu().numpy().tobytes()).hexdigest()
    config = dict(model=asdict(cfg), parameters=sum(x.numel() for x in model.parameters()), identity=identity,
                  seed=args.seed, steps=args.steps, lr=LR, weight_decay=0., microbatch=min(4, args.windows),
                  train_windows=train_ids, val_windows=val_ids, initial_position_sha256=init_hash,
                  view=str(args.view_root), prepared=str(args.prepared),
                  training_mask="vary_per_update" if args.vary_mask else "fixed")
    atomic_json(args.output / "config.json", config)
    started = time.monotonic()
    with record_scalars(args.output, tensorboard=True) as log:
        for step in range(args.steps + 1):
            if step:
                model.train()
                lr = lr_at(step, args.steps, LR)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                # 第 0 和第 1 套遮蔽保留作统一评估。
                fit_batches = cache(train, Collate(batcher, 10, args.seed, step + 1), scales, 4
                                    ) if args.vary_mask else sets["train_fixed"]
                for inputs, visible, targets, _, valid, hidden in fit_batches:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        predictions, _ = model(inputs, visible)
                    losses, _, _ = reconstruction_loss(predictions, targets, valid, hidden)
                    (losses.sum() / args.windows).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
                optimizer.step()
            if step in (0, 1, 5, 10, args.steps) or step % 25 == 0:
                scores = {f"{label}/{k}": v for label, batches in sets.items()
                          for k, v in measure(model, batches, scales).items()}
                if not all(math.isfinite(x) for x in scores.values()):
                    raise FloatingPointError(f"nonfinite metric at {step}")
                log(step, scores)
                atomic_json(args.output / "progress.json", {"step": step, "metrics": scores})
    ckpt = args.output / "final.pt"
    torch.save(dict(model=model.state_dict(), config=asdict(cfg), seed=args.seed, identity=identity,
                    scales=cpu, step=args.steps, metrics=scores), ckpt.with_suffix(".tmp"))
    os.replace(ckpt.with_suffix(".tmp"), ckpt)
    atomic_json(args.output / "completed.json", dict(step=args.steps, elapsed_s=time.monotonic() - started,
                                                     metrics=scores, weight_bytes=ckpt.stat().st_size))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view-root", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", type=int, choices=(1, 4, 16), required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--vary-mask", action="store_true", help="每次更新重新遮蔽同一批窗口")
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps 须为正数")
    args.output.mkdir(parents=True, exist_ok=False)
    monitor = Path(sys.modules["a100_training_monitor"].__file__)
    with (args.output / "gpu-monitor.log").open("w") as gpu_log:
        sampler = subprocess.Popen([sys.executable, str(monitor), "gpu", "--run-dir", str(args.output),
                                    "--devices", os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "--interval", "5",
                                    "--tensorboard"], stdout=gpu_log, stderr=subprocess.STDOUT)
        try:
            run(args)
        finally:
            sampler.terminate()
            sampler.wait()
