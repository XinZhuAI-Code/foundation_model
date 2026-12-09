"""Score a split with the validation-selected EMA weights and a fixed mask seed."""
import argparse
import json
from pathlib import Path

import torch

from .dataset import WindowDataset
from .predict import load_ema
from .train import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path, help="folder of canonical .pt windows")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42, help="same base seed as training")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto")
    args = parser.parse_args()
    paths = sorted(args.split.rglob("*.pt"))
    if not paths or args.batch_size < 1 or args.workers < 0:
        parser.error("supply a nonempty split, positive batch size and nonnegative workers")
    device = torch.device(args.device)
    bf16 = args.precision == "bf16" or (
        args.precision == "auto" and device.type == "cuda" and torch.cuda.is_bf16_supported())
    model = load_ema(args.checkpoint, device)
    scores = validate(model, WindowDataset(paths), args, device, bf16, rank=0, world=1)
    print(json.dumps(dict(windows=len(paths), **scores), allow_nan=False))


if __name__ == "__main__":
    main()
