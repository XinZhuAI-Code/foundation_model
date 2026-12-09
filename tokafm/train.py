"""Pretrain TokaFM on canonical window files using one process or torchrun."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

from .dataset import Collate, WindowDataset
from .loss import NAMES, loss_coefficients, reconstruction_loss, step_denominators
from .model import ModelConfig, PRESETS, RMSNorm, TokaFM


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="directory with train/ and val/ window files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preset", choices=[*PRESETS, "smoke"], default="V2-S")
    parser.add_argument("--decoder", choices=["cross", "concat"], default="cross")
    parser.add_argument("--steps", type=int, default=20000, help="planned committed optimizer updates")
    parser.add_argument("--stop-after", type=int, help="stop at this committed update without changing the LR plan")
    parser.add_argument("--batch-size", type=int, default=2, help="windows per rank per microbatch")
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true", help="restore latest.pt in --output")
    parser.add_argument("--swanlab", action="store_true", help="also log to SwanLab")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto")
    args = parser.parse_args()
    if min(args.batch_size, args.steps, args.accum, args.eval_every, args.save_every, args.log_every) < 1:
        parser.error("steps, batch size, accumulation and intervals must be positive")
    if args.workers < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("invalid workers or learning rate")
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        parser.error("--stop-after must be in [1, steps]")
    return args


def move(tree, device):
    if isinstance(tree, dict):
        return {k: move(v, device) for k, v in tree.items()}
    if isinstance(tree, list):
        return [move(v, device) for v in tree]
    return tree.to(device, non_blocking=True)


def atomic_save(obj, path):
    # Keep the previous checkpoint usable even if the process dies during torch.save.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        torch.save(obj, staging)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def splits(root):
    paths = [sorted((root / name).rglob("*.pt")) for name in ("train", "val")]
    if not all(paths):
        raise ValueError(f"{root} must contain nonempty train/ and val/ splits of .pt windows")
    signature = sha256()
    for split in paths:
        for path in split:
            signature.update(f"{path.relative_to(root).as_posix()}:{path.stat().st_size}\n".encode())
    return WindowDataset(paths[0]), WindowDataset(paths[1]), signature.hexdigest()


def train_batches(dataset, args, rank, world, cursor):
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=args.seed)
    batches = BatchSampler(sampler, args.batch_size, drop_last=False)
    epoch, offset = divmod(cursor, len(batches))
    while True:
        sampler.set_epoch(epoch)
        loader = DataLoader(dataset, batch_sampler=islice(batches, offset, None),
                            num_workers=args.workers, collate_fn=Collate(args.seed, epoch=epoch),
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        yield from loader
        epoch += 1
        offset = 0


def summarize(nums, dens):
    means = nums / torch.where(dens > 0, dens, 1.)
    value = (means * loss_coefficients(dens)).sum().item()
    return {"loss": value, "terms": {name: float(v) if d > 0 else None
            for name, v, d in zip(NAMES, means.tolist(), dens.tolist())},
            "effective_weights": dens.tolist()}


@torch.inference_mode()
def validate(model, dataset, args, device, bf16, rank, world):
    # Disjoint shards, without duplicating samples to make all shards equally long.
    loader = DataLoader(dataset, sampler=range(rank, len(dataset), world),
                        batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=Collate(args.seed + 1, policy="random"))
    sums = torch.zeros(2, 6, dtype=torch.float64, device=device)
    for cpu_batch in loader:
        batch = move(cpu_batch, device)
        dens = step_denominators([batch], synchronize=False)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            predictions = model(batch)
        _, report = reconstruction_loss(predictions, batch, dens)
        sums[0] += report["numerators"]
        sums[1] += dens
    if world > 1:
        dist.all_reduce(sums)
    if not torch.isfinite(sums).all() or not sums[1].any():
        raise ValueError("validation has nonfinite results or no supervised targets")
    return summarize(*sums)


def optimizer_for(model, lr, device):
    decay, exempt = [], []
    for mod in model.modules():
        for name, param in mod.named_parameters(recurse=False):
            group = exempt if name == "bias" or isinstance(mod, (nn.Embedding, RMSNorm)) else decay
            group.append(param)
    return torch.optim.AdamW([{"params": decay, "weight_decay": .05},
                              {"params": exempt, "weight_decay": 0.}],
                             lr=lr, betas=(.9, .95), eps=1e-8, fused=device.type == "cuda")


def lr_factor(step, steps):
    warmup = max(1, round(.05 * steps))
    if step <= warmup:
        return step / warmup
    return .05 + .95 * .5 * (1 + math.cos(math.pi * (step-warmup) / (steps-warmup)))


def run(args, device, rank, world):
    torch.manual_seed(args.seed)
    config = ModelConfig(64, 1, 128, 64, 1, 128) if args.preset == "smoke" else PRESETS[args.preset]
    bf16 = args.precision == "bf16" or (args.precision == "auto" and device.type == "cuda"
                                        and torch.cuda.is_bf16_supported())
    if bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA device does not support bfloat16")
    train, val, signature = splits(args.data)
    identity = dict(preset=args.preset, config=asdict(config), decoder=args.decoder, steps=args.steps,
                    batch_size=args.batch_size, accum=args.accum, seed=args.seed, lr=args.lr,
                    world_size=world, precision="bf16" if bf16 else "fp32", data_index=signature)
    if rank == 0:
        if not args.resume and args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError(f"{args.output} is nonempty; use a new output or --resume")
        args.output.mkdir(exist_ok=True, parents=True)
    if world > 1:
        dist.barrier()
    model = TokaFM(config, decoder=args.decoder).to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    opt = optimizer_for(model, args.lr, device)
    tracker = None
    step = attempted = cursor = streak = 0
    history = []
    best = math.inf
    if args.resume:
        ck = torch.load(args.output / "latest.pt", map_location="cpu", weights_only=True)
        if ck["identity"] != identity:
            raise ValueError("resume requires the same data index, model and training schedule")
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        step, attempted, cursor = ck["step"], ck["attempted"], ck["cursor"]
        history, best, streak = ck["history"], ck["best"], ck["streak"]
        del ck
    wrapped = (DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
               if world > 1 else model)
    stream = train_batches(train, args, rank, world, cursor)
    limit = args.stop_after or args.steps
    if rank == 0 and args.swanlab:
        import swanlab
        tracker = swanlab.init(project="FusionMAE", experiment_name=args.output.name, config=identity)

    def log(event, **values):
        if rank:
            return
        record = dict(event=event, step=step, attempted=attempted, **values)
        message = json.dumps(record, allow_nan=False)
        print(message, flush=True)
        with (args.output / "metrics.jsonl").open("a", encoding="utf8") as f:
            f.write(message + "\n")
        if tracker is not None:
            tracker.log({event + "/" + k: v for k,v in values.items()
                         if isinstance(v, (int,float))}, step=attempted)

    def checkpoint():
        if rank == 0:
            atomic_save(dict(identity=identity, model=model.state_dict(), ema=ema.state_dict(),
                             optimizer=opt.state_dict(), step=step, attempted=attempted,
                             cursor=cursor, history=history, best=best, streak=streak),
                        args.output / "latest.pt")

    log("start", windows=len(train), validation_windows=len(val),
        nominal_global_batch=args.batch_size * args.accum * world, precision=identity["precision"])
    while step < limit:
        # Per-attempt seed makes dropout reproducible after resuming, independently of worker prefetch.
        attempted += 1
        torch.manual_seed(args.seed + attempted * world + rank)
        micro = [next(stream) for _ in range(args.accum)]
        cursor += len(micro)
        dens = step_denominators(micro, device=device)
        opt.zero_grad(set_to_none=True)
        reason = None
        if not dens.any():
            reason = "no supervision"
        else:
            nums = torch.zeros_like(dens)
            for i, cpu_batch in enumerate(micro):
                batch = move(cpu_batch, device)
                sync = wrapped.no_sync() if world > 1 and i+1 < len(micro) else nullcontext()
                with sync:
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                        out = wrapped(batch)
                    loss, report = reconstruction_loss(out, batch, dens)
                    loss.backward()
                nums += report["numerators"]
            if world > 1:
                dist.all_reduce(nums)
            metrics = summarize(nums, dens)
            norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.))
            if not math.isfinite(norm) or not math.isfinite(metrics["loss"]):
                reason = "nonfinite"
            elif step >= max(1, round(.05 * args.steps)) and len(history) >= 20:
                if (norm > 10 * statistics.median(v[0] for v in history)
                        or metrics["loss"] > 5 * statistics.mean(v[1] for v in history)):
                    reason = "spike"
            if world > 1:
                skip = torch.tensor(int(reason is not None), device=device)
                dist.all_reduce(skip, op=dist.ReduceOp.MAX)
                if skip.item() and reason is None:
                    reason = "remote rank"
        if reason:
            streak += 1
            log("skip", reason=reason, consecutive=streak)
            if streak >= 50:
                checkpoint()
                raise RuntimeError("50 consecutive skipped updates; inspect metrics.jsonl and data")
            continue
        streak = 0
        step += 1
        lr = args.lr * lr_factor(step, args.steps)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .001)
        history = (history + [(norm, metrics["loss"])])[-100:]
        if step == 1 or step % args.log_every == 0 or step == limit:
            log("train", lr=lr, grad_norm=norm, **metrics)
        if step % args.eval_every == 0 or step == limit:
            scores = validate(ema, val, args, device, bf16, rank, world)
            log("val", **scores)
            if scores["loss"] < best:
                best = scores["loss"]
                if rank == 0:
                    atomic_save(dict(config=asdict(config), decoder=args.decoder, model=ema.state_dict(),
                                     step=step, validation_loss=best), args.output / "selected_ema.pt")
        if step % args.save_every == 0 or step % args.eval_every == 0 or step == limit:
            checkpoint()
    if tracker is not None:
        tracker.finish()


def main():
    args = arguments()
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    cuda = torch.cuda.is_available() if args.device == "auto" else args.device == "cuda"
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0))) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if cuda and dist.is_nccl_available() else "gloo")
    try:
        run(args, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
