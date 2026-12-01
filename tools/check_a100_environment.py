"""检查 A100 训练环境、数据挂载和可选的单机 NCCL 通信。"""

import argparse
from datetime import timedelta
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
import torch.distributed as dist
import zarr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()

    with (args.data_root / "RAW_DATA_READY.json").open(encoding="utf-8") as manifest:
        json.load(manifest)

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable")

    matrix = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
    if (matrix @ matrix)[0, 0].item() != 16:
        raise RuntimeError("Unexpected BF16 matrix product")

    if world_size > 1:
        dist.init_process_group("nccl", timeout=timedelta(seconds=30))
        try:
            value = torch.tensor([dist.get_rank() + 1], device="cuda")
            dist.all_reduce(value)
            if value.item() != world_size * (world_size + 1) // 2:
                raise RuntimeError("Unexpected NCCL all-reduce result")
        finally:
            dist.destroy_process_group()

    if rank == 0:
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with TemporaryDirectory(prefix="teem-smoke-") as workdir:
            root = Path(workdir)
            with h5py.File(root / "sample.h5", "w") as file:
                file["data"] = data
            with h5py.File(root / "sample.h5", "r") as file:
                np.testing.assert_array_equal(file["data"][:], data)
            zarr.save(root / "sample.zarr", data)
            np.testing.assert_array_equal(zarr.load(root / "sample.zarr"), data)

        packages = ("torch", "numpy", "scipy", "h5py", "zarr", "PyYAML")
        print(json.dumps({
            "python": sys.version.split()[0],
            "packages": {package: version(package) for package in packages},
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(rank),
            "bf16": "passed",
            "hdf5_and_zarr": "passed",
            "nccl_ranks": world_size if world_size > 1 else 0,
            "data_root": str(args.data_root),
        }))


if __name__ == "__main__":
    main()
