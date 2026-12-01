"""MAST FusionMAE 单机 DDP 训练和验证。"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .config import (BETAS, CLIP_NORM, EPOCH_MARKS, EPS, FINAL_LR_RATIO, GLOBAL_BATCH, LR, MODALITIES, PRESETS,
                     SEED, WARMUP, WEIGHT_DECAY)
from .dataset import Collate, MastReader, Windows, epoch_order, evaluation_order, load_prepared, make_batcher
from .loss import prepare_batch, reconstruction_loss
from .model import FusionMAE
from a100_training_monitor import record_scalars


def atomic_json(path, data):
    staging = path.with_suffix(path.suffix + ".tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(staging, path)


def _save(path, payload):
    staging = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, staging)
    os.replace(staging, path)


def _groups(order, size, paired_count=None):
    sections = (order,) if paired_count is None else (order[:paired_count], order[paired_count:])
    groups = []
    for section in sections:
        if len(section):
            steps = math.ceil(len(section) / size)
            group = np.full(steps * size, -1, dtype=np.int64)
            group[:len(section)] = section
            groups.append(group.reshape(steps, size))
    return np.concatenate(groups) if groups else np.empty((0, size), dtype=np.int64)


class RankSampler:
    def __init__(self, groups, rank, world, microbatch):
        self.groups, self.rank, self.microbatch = groups, rank, microbatch
        self.accumulation = math.ceil(groups.shape[1] / (world * microbatch))

    def __iter__(self):
        rank_rows = self.accumulation * self.microbatch
        start = self.rank * rank_rows
        for group in self.groups:
            for offset in range(start, start + rank_rows, self.microbatch):
                block = group[offset:offset + self.microbatch].tolist()
                yield block + [-1] * (self.microbatch - len(block))

    def __len__(self):
        return len(self.groups) * self.accumulation


def make_loader(view, partition, groups, batcher, length, rank, world, microbatch, workers, seed, *, policy="random"):
    reader = MastReader(view, *partition)
    return DataLoader(Windows(reader, length), batch_sampler=RankSampler(groups, rank, world, microbatch),
                      collate_fn=Collate(batcher, length, seed, 0, mask_policy=policy), num_workers=workers,
                      pin_memory=torch.cuda.is_available(), prefetch_factor=1 if workers else None,
                      generator=torch.Generator().manual_seed(seed + rank))


def _to_device(batch, device):
    return tuple({key: value.to(device, non_blocking=True) for key, value in part.items()} for part in batch[:3])


def lr_at(step, total, peak=LR):
    warm = max(1, math.ceil(WARMUP * total))
    if step <= warm:
        return peak * step / warm
    progress = (step - warm) / max(1, total - warm)
    return peak * (FINAL_LR_RATIO + (1 - FINAL_LR_RATIO) * (1 + math.cos(math.pi * progress)) / 2)


def optimizer_for(model, peak=LR):
    excluded = {id(param) for module in model.modules() if isinstance(module, nn.LayerNorm)
                for param in module.parameters(recurse=False)}
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        group = no_decay if "bias" in name.rsplit(".", 1)[-1] or id(param) in excluded else decay
        group.append(param)
    return torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                              {"params": no_decay, "weight_decay": 0.0}], lr=peak, betas=BETAS, eps=EPS,
                             fused=next(model.parameters()).is_cuda)


def _reduce(tensor, world):
    if world > 1:
        dist.all_reduce(tensor)
    return tensor


def _evaluate(model, loader, scales, device, world):
    model.eval()
    sums = torch.zeros((len(MODALITIES), 2, 2), dtype=torch.float64, device=device)
    with torch.inference_mode():
        for loaded in loader:
            values, valid, hidden = _to_device(loaded, device)
            inputs, visible, targets, physical, valid, points = prepare_batch(values, valid, hidden, scales)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                predicted, _ = model(inputs, visible)
            for i, name in enumerate(MODALITIES):
                shape = (1, 1, -1, *(1,) * (values[name].ndim - 3))
                # 换算到共同训练尺度，使 10/32 点的末窗指标可配对。
                delta = (predicted[name].float() - targets[name]) * (physical[name][1] / scales[name][1].view(shape))
                mask = points[name] & valid[name]
                sq = torch.where(mask, delta.square(), 0)
                sums[i, 0] += torch.stack((sq.sum(dtype=torch.float64), mask.sum()))
                sums[i, 1] += torch.stack((sq[:, -10:].sum(dtype=torch.float64), mask[:, -10:].sum()))
    result = {}
    for name, rows in zip(MODALITIES, _reduce(sums, world).cpu().tolist(), strict=True):
        for label, (error, count) in zip(("full", "last10"), rows, strict=True):
            result[f"val/{name}/{label}/masked_nrmse"] = math.sqrt(error / count) if count else None
            result[f"val/{name}/{label}/masked_points"] = int(count)
    model.train()
    return result


def _rng_state(device):
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "numpy": np.random.get_state(), "python": random.getstate()}


def _restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def _save_progress(model, optimizer, args, cfg, identity, scales, step, exposure, gpu_hours, total, rank, world,
                   device, best, metrics=None, mark=None, paired_mark=None, cost_mark=None, *, switch_world=False):
    resumable = switch_world or mark is not None or step % args.checkpoint_every == 0 or step == args.stop_step
    if resumable:
        state = _rng_state(device)
        if world > 1:
            states = [None] * world if rank == 0 else None
            dist.gather_object(state, states, dst=0)
        else:
            states = [state]
    if rank != 0:
        return
    weights = {"model": model.state_dict(), "config": asdict(cfg), "seed": args.seed, "identity": identity,
               "scales": {name: tuple(x.detach().cpu() for x in pair) for name, pair in scales.items()},
               "step": step, "exposure": exposure, "gpu_hours": gpu_hours, "metrics": metrics}
    if mark is not None:
        _save(args.run_dir / f"epoch-{mark:.2f}.pt", weights)
        atomic_json(args.run_dir / f"epoch-{mark:.2f}.json", {"step": step, "exposure": exposure,
                                                               "gpu_hours": gpu_hours, "metrics": metrics})
    if metrics is not None and best[1] == step:
        _save(args.run_dir / "best.pt", weights)
    if paired_mark is not None:
        _save(args.run_dir / f"paired-{paired_mark:.2f}.pt", weights)
    if cost_mark is not None:
        _save(args.run_dir / f"cost-{cost_mark:.4f}.pt", weights)
    if resumable:
        _save(args.run_dir / "latest.pt", {**weights, "optimizer": optimizer.state_dict(), "rng": states,
                                          "schedule_steps": total, "peak_lr": args.peak_lr, "best": best,
                                          "global_batch": args.global_batch})


def train(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=30))
    try:
        _train(args, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


def _train(args, device, rank, world):
    cfg = PRESETS[args.preset]
    microbatch = args.microbatch or cfg.microbatch
    accumulation = math.ceil(args.global_batch / (world * microbatch))
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.set_num_threads(1)
    shared = [make_batcher(args.view_root) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(shared, src=0, device=device)
    batcher = shared[0]
    splits, raw_scales, identity = load_prepared(args.prepared, args.view_root, batcher)
    scales = {name: tuple(torch.as_tensor(x, device=device) for x in pair) for name, pair in raw_scales.items()}
    rows = splits["train"][1]
    order = epoch_order(rows, cfg.length, args.seed, 0)
    paired_count = int(np.count_nonzero((rows["flags"] & 3) == 3)) if cfg.length == 10 else None
    groups = _groups(order, args.global_batch, paired_count)
    exposures = np.cumsum(np.count_nonzero(groups >= 0, axis=1))
    total = len(groups)
    marks = {int(np.searchsorted(exposures, math.ceil(f * len(order)))) + 1: f for f in EPOCH_MARKS}
    pair_marks = {int(np.searchsorted(exposures, math.ceil(f * paired_count))) + 1: f for f in EPOCH_MARKS
                  } if cfg.name == "M0-S" and paired_count else {}
    stop = min(total, math.ceil(args.stop_fraction * total))
    if not args.short_test:
        stop = next((s for s, mark in marks.items() if mark == args.stop_fraction), stop)
    else:
        stop = min(total, args.warmup_steps + args.measure_steps)
    args.stop_step = stop
    del rows, order
    args.run_dir.mkdir(parents=True, exist_ok=True)
    model = FusionMAE(cfg, args.seed).to(device)
    model.gradient_checkpointing = args.checkpoint_encoder
    optimizer = optimizer_for(model, args.peak_lr)
    first, seen, prior_gpu_hours, best = 0, 0, 0.0, (float("inf"), -1)
    resume = torch.load(args.resume, map_location="cpu", weights_only=False, mmap=True) if args.resume else None
    previous_world = len(resume["rng"]) if resume else None
    if resume:
        if (resume["identity"] != identity or resume["config"] != asdict(cfg) or resume["seed"] != args.seed
                or resume["schedule_steps"] != total or resume["peak_lr"] != args.peak_lr
                or resume.get("global_batch", args.global_batch) != args.global_batch
                or (previous_world != world and not (args.grow_from_seven and (previous_world, world) == (7, 8)))):
            raise ValueError("Checkpoint identity differs from current training configuration")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        first, seen, prior_gpu_hours, best = resume["step"], resume["exposure"], resume["gpu_hours"], resume["best"]
    wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                      gradient_as_bucket_view=True) if world > 1 else model
    if resume:
        if rank < previous_world:
            _restore_rng(resume["rng"][rank], device)
        del resume
    if rank == 0:
        atomic_json(args.run_dir / "config.json", {"model": asdict(cfg), "seed": args.seed, "identity": identity,
                    "total_steps": total, "stop_step": stop, "parameters": sum(p.numel() for p in model.parameters()),
                    "world": world, "previous_world": previous_world, "global_batch": args.global_batch,
                    "microbatch": microbatch, "accumulation": accumulation,
                    "data_view": str(args.view_root), "peak_lr": args.peak_lr, "first_step": first})
        print(f"{cfg.name}: {total} updates, ranges {first + 1}–{stop}, microbatch {microbatch} × {accumulation}", flush=True)
    loader = make_loader(args.view_root, splits["train"], groups[first:stop], batcher, cfg.length, rank, world,
                         microbatch, args.workers, args.seed)
    val_order = evaluation_order(splits["val"][1], args.val_windows, SEED)
    val_groups = _groups(val_order, world * microbatch)
    iterator = iter(loader)
    step_times, waits, exposures_per_step = [], [], []
    bad_steps = 0
    gpu_hours = prior_gpu_hours
    # GPU 时间由 rank 0 结算，成本快照只写模型权重，不触发 DDP 集合通信。
    cost_grid = iter(0.25 * 2**(i / 2) for i in range(32)) if rank == 0 and cfg.name in {"M0-S", "M0-M", "M0-L"} else iter(())
    next_cost = next((x for x in cost_grid if x > prior_gpu_hours), float("inf"))
    keys = [f"{name}/{bucket}" for name in MODALITIES for bucket in ("masked", "visible")]
    metric_slots = 2 + 2 * len(keys)
    step, switch_world = first, False
    with record_scalars(args.run_dir, tensorboard=True) as log:
        for step in range(first + 1, stop + 1):
            started = perf_counter()
            wait = 0.0
            optimizer.zero_grad(set_to_none=True)
            sums = torch.zeros(metric_slots + int(args.scale_up_request is not None), device=device)
            for micro in range(accumulation):
                fetch = perf_counter()
                loaded = next(iterator)
                wait += perf_counter() - fetch
                values, valid, hidden = _to_device(loaded, device)
                context = wrapped.no_sync() if world > 1 and micro + 1 != accumulation else nullcontext()
                with context:
                    inputs, visible, targets, _, valid, points = prepare_batch(values, valid, hidden, scales)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        predicted, _ = wrapped(inputs, visible)
                    losses, active, errors = reconstruction_loss(predicted, targets, valid, points)
                    (losses.sum() * (world / args.global_batch)).backward()
                sums[0] += losses.detach().sum()
                sums[1] += active.sum()
                sums[2:metric_slots] += torch.stack([item for key in keys for item in errors[key]]).float()
            if args.scale_up_request is not None and rank == 0 and step < stop and args.scale_up_request.exists():
                sums[-1] = 1
            _reduce(sums, world)
            reduced = sums.cpu().tolist()
            switch_world = args.scale_up_request is not None and bool(reduced[-1])
            active = int(reduced[1])
            lr = lr_at(step, total, args.peak_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            gradients = [param for param in model.parameters() if param.grad is not None]
            if active and active != args.global_batch:
                torch._foreach_mul_([p.grad for p in gradients], args.global_batch / active)
            norm = float(nn.utils.clip_grad_norm_(gradients, CLIP_NORM))
            if active and math.isfinite(norm) and math.isfinite(reduced[0]):
                optimizer.step()
            else:
                bad_steps += 1
            if bad_steps:
                log(step, {"health/nonfinite_updates": bad_steps, "train/grad_norm": norm, "data/windows": active})
                raise RuntimeError(f"Non-finite or unsupervised update {step}, active={active}, grad_norm={norm}")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - started
            seen += active
            gpu_hours += elapsed * world / 3600
            if not args.short_test or step > args.warmup_steps:
                step_times.append(elapsed)
                waits.append(wait)
                exposures_per_step.append(active)
            if step <= 20 or step % 10 == 0 or step == stop or switch_world:
                metrics = {"train/loss": reduced[0] / active, "train/learning_rate": lr, "train/grad_norm": norm,
                           "health/nonfinite_updates": bad_steps, "data/windows_seen": seen,
                           "perf/step_s": elapsed, "perf/data_wait_s": wait, "perf/gpu_hours": gpu_hours,
                           "perf/windows_per_s": active / elapsed, "perf/ddp_world_size": world}
                if device.type == "cuda":
                    peak = torch.tensor([torch.cuda.max_memory_allocated(device) / (1024**3)], device=device)
                    if world > 1:
                        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                    metrics["perf/peak_memory_gib"] = float(peak.item())
                for i, key in enumerate(keys):
                    error, count = reduced[2 + 2*i:4 + 2*i]
                    metrics[f"train/{key}/mse"] = error / count if count else None
                    metrics[f"data/{key}/points"] = count
                log(step, metrics)
                if rank == 0:
                    print(f"step={step} windows={seen} loss={metrics['train/loss']:.6g} seconds={elapsed:.3f}", flush=True)
            if args.short_test:
                continue
            mark = marks.get(step)
            val_metrics = None
            if mark is not None:
                val_loader = make_loader(args.view_root, splits["val"], val_groups, batcher, cfg.length, rank, world,
                                         microbatch, args.workers, args.seed)
                val_metrics = _evaluate(model, val_loader, scales, device, world)
                log(step, val_metrics)
                selection = [x for k, x in val_metrics.items() if k.endswith("last10/masked_nrmse") and x is not None]
                if selection and np.mean(selection) < best[0]:
                    best = (float(np.mean(selection)), step)
            cost_mark = next_cost if gpu_hours >= next_cost else None
            if cost_mark is not None:
                next_cost = next((x for x in cost_grid if x > gpu_hours), float("inf"))
            paired_mark = pair_marks.get(step)
            if (switch_world or mark is not None or step == stop or step % args.checkpoint_every == 0
                    or paired_mark is not None or cost_mark is not None):
                _save_progress(model, optimizer, args, cfg, identity, scales, step, seen, gpu_hours, total, rank, world,
                               device, best, val_metrics, mark, paired_mark, cost_mark, switch_world=switch_world)
            if switch_world:
                break
    if rank == 0:
        summary = {"preset": cfg.name, "steps": step, "world": world, "measurement_steps": len(step_times),
                   "epoch_updates": total, "windows_seen": seen,
                   "step_p50_s": float(np.median(step_times)) if step_times else None,
                   "step_p90_s": float(np.percentile(step_times, 90)) if step_times else None,
                   "data_wait_p95_s": float(np.percentile(waits, 95)) if waits else None,
                   "windows_per_s": sum(exposures_per_step) / sum(step_times) if step_times else None}
        outcome = "scale-up-ready.json" if switch_world else "short-test.json" if args.short_test else "completed.json"
        atomic_json(args.run_dir / outcome, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True, choices=PRESETS)
    for option in ("view-root", "prepared", "run-dir"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--stop-fraction", type=float, choices=EPOCH_MARKS, default=1.0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--grow-from-seven", action="store_true")
    parser.add_argument("--scale-up-request", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--global-batch", type=int, default=GLOBAL_BATCH)
    parser.add_argument("--peak-lr", type=float, default=LR)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--val-windows", type=int, default=4096)
    parser.add_argument("--checkpoint-encoder", action="store_true")
    parser.add_argument("--short-test", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--measure-steps", type=int, default=200)
    args = parser.parse_args()
    if (args.workers < 0 or args.global_batch < 1 or (args.microbatch is not None and args.microbatch < 1)
            or args.checkpoint_every < 1 or args.val_windows < 1 or args.peak_lr <= 0
            or args.warmup_steps < 0 or args.measure_steps < 1):
        parser.error("Invalid training limits")
    if args.scale_up_request is not None and (args.short_test or int(os.environ.get("WORLD_SIZE", "1")) != 7):
        parser.error("A scale-up request is only supported in a seven-rank formal run")
    train(args)


if __name__ == "__main__":
    main()
