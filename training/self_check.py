"""打印模型形状和参数量，核对遮蔽并执行一次前向、反向和优化。"""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .config import EXPECTED_PARAMS, MODALITIES, PRESETS, SEED
from .dataset import EXPECTED_SHAPES
from .loss import make_masks, prepare_batch, reconstruction_loss
from .model import FusionMAE
from .train import optimizer_for


def verify_parameters():
    counts = {}
    with torch.device("meta"):
        for name, cfg in PRESETS.items():
            model = FusionMAE(cfg, SEED)
            counts[name] = sum(param.numel() for param in model.parameters())
            if name in EXPECTED_PARAMS:
                assert counts[name] == EXPECTED_PARAMS[name], (name, counts[name])
    print(json.dumps({"parameters": counts}), flush=True)


def exercise(cfg, device):
    torch.manual_seed(SEED)
    raw, valid = {}, {}
    for name, tail in EXPECTED_SHAPES.items():
        raw[name] = torch.randn((1, cfg.length, *tail), device=device)
        valid[name] = torch.ones_like(raw[name], dtype=torch.bool)
    valid["profile"][:, :, -1] = False
    raw["profile"][:, :, -1] = float("nan")
    masks = make_masks({name: {"values": raw[name].cpu().numpy(), "valid": valid[name].cpu().numpy()}
                        for name in MODALITIES}, [(14513, 0, 123)], seed=SEED, epoch=0)
    hidden = {name: torch.as_tensor(mask, device=device) for name, mask in masks.items()}
    scales = {name: (torch.zeros(tail[0], device=device), torch.ones(tail[0], device=device))
              for name, tail in EXPECTED_SHAPES.items()}
    inputs, visible, targets, _, active, points = prepare_batch(raw, valid, hidden, scales)
    perturbed = {name: torch.where(points[name], raw[name] + 123, raw[name]) for name in MODALITIES}
    second = prepare_batch(perturbed, valid, hidden, scales)
    for name in MODALITIES:
        torch.testing.assert_close(inputs[name], second[0][name], rtol=0, atol=0)
    model = FusionMAE(cfg, SEED).to(device)
    optimizer = optimizer_for(model)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        predictions, state, trace = model(inputs, visible, trace=True)
    losses, selected, _ = reconstruction_loss(predictions, targets, active, points)
    for name, tail in EXPECTED_SHAPES.items():
        assert trace[name] == (1, cfg.length, *tail)
    assert tuple(state.shape) == (1, cfg.state) and bool(selected.all()) and bool(torch.isfinite(losses).all())
    losses.mean().backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    missing = {name: torch.zeros_like(mask) for name, mask in valid.items()}
    masked_inputs, masked_visible, empty_targets, _, empty_valid, empty_points = prepare_batch(raw, missing, hidden, scales)
    model.eval()
    with torch.inference_mode():
        estimates, _ = model(masked_inputs, masked_visible)
        empty_loss, selected, _ = reconstruction_loss(estimates, empty_targets, empty_valid, empty_points)
    assert not bool(selected.any()) and float(empty_loss.sum()) == 0.0
    print(json.dumps({"preset": cfg.name, "trace": trace, "loss": float(losses.detach().mean()),
                      "grad_norm": float(norm.detach()), "device": str(device)}), flush=True)


def distributed_check():
    dist.init_process_group("gloo")
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        assert world == 2
        torch.manual_seed(SEED)
        tiny = torch.nn.Linear(2, 1)
        initialized = {name: param.detach().clone() for name, param in tiny.state_dict().items()}
        model = DistributedDataParallel(tiny)
        x = torch.tensor([[1., 2.], [3., 4.], [5., 6.], [0., 0.]])
        labels = torch.tensor([[.5], [-.5], [1.], [float("nan")]])
        active = torch.zeros(())
        for micro in range(2):
            index = 2 * rank + micro
            with (model.no_sync() if micro == 0 else nullcontext()):
                prediction = model(x[index:index+1])
                valid = torch.isfinite(labels[index:index+1])
                target = torch.where(valid, labels[index:index+1], 0)
                loss = torch.where(valid, prediction - target, 0).square().sum()
                (loss * world / 4).backward()
                active += valid.sum()
        dist.all_reduce(active)
        ref = torch.nn.Linear(2, 1)
        ref.load_state_dict(initialized)
        (ref(x[:3]) - labels[:3]).square().mean().backward()
        torch._foreach_mul_([param.grad for param in tiny.parameters()], 4 / float(active))
        for param, expected in zip(tiny.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(param.grad, expected.grad)
        optimizer = optimizer_for(tiny)
        optimizer.step()
        with TemporaryDirectory() as staging:
            checkpoint = Path(staging) / "resume.pt"
            rng = torch.get_rng_state()
            torch.save({"model": tiny.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng, "cursor": 1}, checkpoint)
            expected_random = torch.rand(4)
            loaded = torch.load(checkpoint, weights_only=True)
            ref.load_state_dict(loaded["model"])
            resumed = optimizer_for(ref)
            resumed.load_state_dict(loaded["optimizer"])
            torch.set_rng_state(loaded["rng"])
            torch.testing.assert_close(torch.rand(4), expected_random)
            assert loaded["cursor"] == 1
            for current, expected in zip(resumed.state.values(), optimizer.state.values(), strict=True):
                torch.testing.assert_close(current["exp_avg"], expected["exp_avg"])
        if rank == 0:
            print("2-rank gradient accumulation, padded tail, optimizer state, RNG and cursor verified", flush=True)
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=PRESETS, default="M0-S")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--parameter-only", action="store_true")
    p.add_argument("--ddp-check", action="store_true")
    p.add_argument("--quick", action="store_true", help="保留完整槽形状，仅使用两层编码器和解码器")
    args = p.parse_args()
    if args.ddp_check:
        distributed_check()
        return
    verify_parameters()
    if not args.parameter_only:
        cfg = PRESETS[args.preset]
        exercise(replace(cfg, encoder_layers=2, decoder_layers=2) if args.quick else cfg, torch.device(args.device))


if __name__ == "__main__":
    main()
