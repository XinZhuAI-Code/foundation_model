"""Create a small, reproducible three-modality window dataset for smoke tests."""
import argparse
from pathlib import Path

import torch

from .dataset import DEVICE_GEOMETRY, profile_geometry, section_geometry


def make_window(index, seed):
    generator = torch.Generator().manual_seed(seed + index)
    device = index % 2
    r0, a, box = DEVICE_GEOMETRY[device]
    r = torch.linspace(r0 - a, r0 + a, 65)
    z = torch.linspace(-box / 2, box / 2, 65)
    t = torch.linspace(0, 1, 10) + index * .05
    fields = []

    def append(kind, mod, values, **kwargs):
        signal = values + .02 * torch.randn(values.shape, generator=generator)
        i = len(fields)
        fields.append(dict(kind=kind, mod=mod, chan=1 + device * 32 + i,
                           qty=1 + i, role=0, group=kind, values=signal, **kwargs))

    for i in range(4 + device):
        append("scalar", 0, (1 + i * .1) * t.sin())
    append("lcfs", 0, t.cos())
    append("profile", 1, torch.linspace(0, 1, 65)[:, None] * t.cos(),
           geom=profile_geometry(device, "major_radius", r))
    field = ((r - r0).square()[None, :] + z.square()[:, None]) * t[4].cos()
    geom = section_geometry(device, r, z)
    append("psi", 2, field, geom=geom, t_idx=4)
    if device == 0:
        append("j", 2, field.sin(), geom=geom, t_idx=4)
    return {"device": device, "key": f"demo-{seed}-{index}", "fields": fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train", type=int, default=16)
    parser.add_argument("--val", type=int, default=4)
    args = parser.parse_args()
    if min(args.train, args.val) < 1:
        parser.error("both splits must contain windows")
    args.output.mkdir(parents=True, exist_ok=False)
    for split, size, seed in (("train", args.train, 42), ("val", args.val, 1000042)):
        path = args.output / split
        path.mkdir()
        for index in range(size):
            torch.save(make_window(index, seed), path / f"{index:05}.pt")
    print(f"Created {args.train} training and {args.val} validation windows in {args.output}")


if __name__ == "__main__":
    main()
