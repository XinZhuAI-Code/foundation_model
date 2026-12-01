"""按同炮号导出本地 FAIR-MAST Level 1 的 q(ψₙ)，供径向训练视图补源。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from os import scandir
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from zarr.errors import BaseZarrError

from a100_mast_level1_profiles import read_mast_level1_q
from prepare_a100_data import _hash_file, _shot_argument, write_json


def _stores(root):
    with scandir(root) as entries:
        return {entry.name[:-5] for entry in entries
                if entry.name.endswith(".zarr") and entry.name[:-5].isdecimal() and entry.is_dir()}


def _export(shot_id, candidates, staging):
    if not candidates:
        return shot_id, None, ["同炮号 Level 1 原档缺失"]
    errors = []
    for root in candidates:
        try:
            signal = read_mast_level1_q(root, shot_id)
            if not np.isfinite(signal.time).all() or not np.all(np.diff(signal.time) > 0):
                raise ValueError("原生时钟含非有限值、重复或倒序")
        except (OSError, BaseZarrError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{root}: {exc}")
            continue
        output = staging / f"{shot_id}.npz"
        np.savez_compressed(output, time=signal.time, psi_norm=signal.coords["psi_norm"], q=signal.values)
        return shot_id, {
            **signal.metadata,
            "source_uri": f"s3://mast/level1/shots/{shot_id}.zarr/efm/qpsi_c",
            "shape": list(signal.values.shape),
            "finite_frames": int(np.isfinite(signal.values).any(axis=1).sum()),
            "extract_sha256": _hash_file(output),
        }, errors
    return shot_id, None, errors


def run(level1, level2, output, workers, *, shot_list=None):
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("workers must be positive")
    if shot_list is None:
        requested = sorted(_stores(level2), key=int)
    else:
        keys = dict.fromkeys(_shot_argument(line.strip())
                             for line in shot_list.read_text(encoding="utf-8-sig").splitlines() if line.strip())
        requested = [shot for device, shot in keys if device == "MAST"]
    if not requested:
        raise ValueError("No MAST shot IDs to extract")
    print(f"Checking Level 1 sources for {len(requested)} MAST shots.", flush=True)
    sources = [(root, _stores(root)) for root in level1]
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))

    def convert(shot):
        candidates = [root for root, ids in sources if shot in ids]
        return _export(shot, candidates, staging), bool(candidates)

    paired = 0
    provenance, rejected = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for number, ((shot, info, errors), match) in enumerate(pool.map(convert, requested), 1):
            paired += int(match)
            if info is not None:
                provenance[shot] = info
            else:
                rejected[shot] = errors
            if number % 1000 == 0:
                print(f"{number}/{len(requested)} scanned; {len(provenance)} exported.", flush=True)
    if not provenance:
        raise ValueError(f"No usable q profiles exported; staging is at {staging}")
    write_json(staging / "provenance.json", provenance)
    write_json(staging / "rejected.json", rejected)
    summary = {
        "level1_roots": [str(path) for path in level1], "level2_root": str(level2) if level2 else None,
        "shot_list_sha256": _hash_file(shot_list) if shot_list else None,
        "requested": len(requested), "level1_directory_matches": paired,
        "exported": len(provenance), "rejected": len(rejected),
        "finite_native_frames": sum(record["finite_frames"] for record in provenance.values()),
    }
    write_json(staging / "export_summary.json", summary)
    staging.rename(output)
    print(f"Exported {len(provenance)} q(psi_norm) profiles to {output}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level1-root", type=Path, action="append", required=True)
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--level2-root", type=Path)
    targets.add_argument("--shot-list", type=Path, help="Frozen DEVICE:shot list")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run([p.absolute() for p in args.level1_root], args.level2_root, args.output.resolve(), args.workers,
        shot_list=args.shot_list)


if __name__ == "__main__":
    main()
