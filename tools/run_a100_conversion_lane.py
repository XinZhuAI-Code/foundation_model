"""在共享 GPFS 上从高编号向低编号转换独立批次，与原正向作业并行。"""

import argparse
import json
from pathlib import Path

from convert_a100_corpus_batches import _completed
from prepare_a100_data import _hash_file, _shot_argument, run as prepare


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_plan(canonical, shot_list, grid):
    plan = _read(canonical / "conversion-plan.json")
    raw = Path(plan["raw_root"])
    checks = {
        raw / "RAW_DATA_READY.json": plan["raw_ready_sha256"],
        shot_list: plan["shot_list_sha256"],
        grid: plan["grid_manifest_sha256"],
    }
    checks.update({Path(__file__).parent / name: digest for name, digest in plan["code_sha256"].items()})
    for path, digest in checks.items():
        if _hash_file(path) != digest:
            raise ValueError(f"Frozen conversion input changed: {path}")
    if _read(grid.parent / "PILOT_READY.json")["manifest_sha256"] != plan["grid_manifest_sha256"]:
        raise ValueError("Reference grid is not sealed by PILOT_READY")
    keys = dict.fromkeys(_shot_argument(line.strip())
                         for line in shot_list.read_text(encoding="utf-8-sig").splitlines() if line.strip())
    shots = [key for key in keys if key[0] == plan["device"]]
    if len(shots) != plan["shots"]:
        raise ValueError("Shot list does not match the frozen plan")
    size = plan["batch_size"]
    return raw, plan, [shots[start:start + size] for start in range(0, len(shots), size)]


def _frontier(canonical, batch_count):
    existing = {path.name for path in canonical.glob("batch-*") if (path / "PILOT_READY.json").is_file()}
    return next((index for index in range(batch_count) if f"batch-{index:05d}" not in existing), batch_count)


def run(canonical, lane, shot_list, grid, first, last, workers, limit):
    raw, plan, batches = _load_plan(canonical, shot_list, grid)
    if not 0 <= first <= last < len(batches) or workers < 1 or (limit is not None and limit < 1):
        raise ValueError("Invalid lane range, worker count or new-batch limit")
    lane.mkdir(parents=True, exist_ok=True)
    if lane == canonical or lane.stat().st_dev != canonical.stat().st_dev:
        raise ValueError("Lane staging requires a distinct directory on the same mount")
    new = 0
    for number in range(last, first - 1, -1):
        name = f"batch-{number:05d}"
        destination, part = canonical / name, lane / name
        shots = batches[number]
        if destination.exists():
            _completed(destination, shots)
            continue
        if number - _frontier(canonical, len(batches)) < 4:
            print(json.dumps({"batch": name, "status": "near_primary_frontier"}), flush=True)
            break
        if not part.exists():
            if limit is not None and new >= limit:
                break
            prepare(raw, part, shots, grid, workers, plan["psi_storage"], allow_empty=True)
            new += 1
        counts = _completed(part, shots)
        # 正向作业无需停机。仅合并离它足够远的成品，避免同时发布同一批。
        if number - _frontier(canonical, len(batches)) < 4:
            print(json.dumps({"batch": name, "status": "complete_in_lane", "shots": counts}), flush=True)
            break
        try:
            part.rename(destination)
        except OSError:
            if not destination.exists():
                raise
            _completed(destination, shots)
            print(json.dumps({"batch": name, "status": "primary_already_published", "shots": counts}), flush=True)
        else:
            print(json.dumps({"batch": name, "status": "published", "shots": counts}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--lane", type=Path, required=True)
    parser.add_argument("--shot-list", type=Path, required=True)
    parser.add_argument("--grid-manifest", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-new-batches", type=int)
    args = parser.parse_args()
    run(args.canonical.resolve(), args.lane.resolve(), args.shot_list.resolve(), args.grid_manifest.resolve(),
        args.first, args.last, args.workers, args.max_new_batches)


if __name__ == "__main__":
    main()
