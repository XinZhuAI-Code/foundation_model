"""按冻结清单分批转换实验炮，可从已校验的批次继续。"""

import argparse
from collections import Counter
import json
from pathlib import Path

from prepare_a100_data import DEVICES, _hash_file, _shot_argument, run as prepare, write_json


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _completed(batch, expected):
    ready = _read_json(batch / "PILOT_READY.json")
    path = batch / "manifest.json"
    manifest = _read_json(path)
    shots = [(r["device"], r["shot_id"]) for r in manifest["shots"]]
    counts = Counter(r["status"] for r in manifest["shots"])
    if (_hash_file(path) != ready["manifest_sha256"] or manifest["dataset_id"] != batch.name
            or ready["dataset_id"] != batch.name or shots != expected or ready["converted"] != counts["converted"]):
        raise ValueError(f"Existing batch does not match its frozen shot list: {batch}")
    return counts


def run(raw, shot_list, grid, output, device, size, workers, psi_storage, max_batches=None):
    ready = _read_json(grid.parent / "PILOT_READY.json")
    grid_digest = _hash_file(grid)
    if ready["manifest_sha256"] != grid_digest:
        raise ValueError("Reference grid manifest checksum mismatch")
    parsed = dict.fromkeys(_shot_argument(line.strip()) for line in shot_list.read_text(encoding="utf-8-sig").splitlines()
                           if line.strip())
    shots = [key for key in parsed if key[0] == device]
    if not shots:
        raise ValueError(f"No {device} shots in {shot_list}")
    if size < 1 or workers < 1 or (max_batches is not None and max_batches < 1):
        raise ValueError("Batch size, workers and optional batch limit must be positive")
    paths = Path(__file__).parent
    dependencies = sorted(paths.glob("a100_*reader.py")) + [
        paths / "a100_resampling.py", paths / "a100_psi_codec.py", paths / "a100_data_types.py",
        paths / "prepare_a100_data.py", Path(__file__),
    ]
    plan = {"device": device, "shots": len(shots), "batch_size": size, "psi_storage": psi_storage,
            "raw_root": str(raw), "raw_ready_sha256": _hash_file(raw / "RAW_DATA_READY.json"),
            "shot_list_sha256": _hash_file(shot_list), "grid_manifest_sha256": grid_digest,
            "code_sha256": {p.name: _hash_file(p) for p in dependencies}}
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "conversion-plan.json"
    if plan_path.exists():
        if _read_json(plan_path) != plan:
            raise ValueError(f"Frozen conversion plan differs at {plan_path}")
    else:
        pending = output / ".conversion-plan.partial.json"
        write_json(pending, plan)
        pending.rename(plan_path)
    batches = [shots[i:i + size] for i in range(0, len(shots), size)]
    converted_now, completed = 0, 0
    total = Counter()
    for number, selected in enumerate(batches):
        batch = output / f"batch-{number:05d}"
        if not batch.exists():
            if max_batches is not None and converted_now >= max_batches:
                break
            prepare(raw, batch, selected, grid, workers, psi_storage, allow_empty=True)
            converted_now += 1
        counts = _completed(batch, selected)
        total.update(counts)
        completed += 1
        print(json.dumps({"batch": batch.name, "status": counts}), flush=True)
    print(json.dumps({"device": device, "complete_batches": completed, "planned_batches": len(batches),
                      "status": total}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--shot-list", type=Path, required=True)
    parser.add_argument("--grid-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=sorted(DEVICES), required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--psi-storage", choices=("dense", "compact"), default="compact")
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()
    run(args.raw_root.resolve(), args.shot_list.resolve(), args.grid_manifest.resolve(), args.output.resolve(),
        args.device, args.batch_size, args.workers, args.psi_storage, args.max_batches)


if __name__ == "__main__":
    main()
