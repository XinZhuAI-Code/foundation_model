"""从挂载的 EAST 补充归档转换指定批次范围，在同一 GPFS 上原子发布。"""

import argparse
from collections import Counter
from contextlib import ExitStack
from errno import EACCES, EAGAIN
from itertools import combinations
import json
from pathlib import Path
from time import sleep

import prepare_a100_east_supplements as supplement
from prepare_a100_data import _hash_file, _shot_argument
from radialize_a100_corpus_batches import _atomic_json, _campaign_lock, _clear_work, _digest_json
from verify_a100_radial_view import _manifest


# Keep the plan compatible with the frozen, single-run supplement converter.
PLAN_CODE = (
    "a100_east_reader.py", "a100_data_types.py", "a100_psi_codec.py", "a100_resampling.py",
    "prepare_a100_data.py", "index_a100_east_supplements.py", "index_a100_sources.py",
    "prepare_a100_east_supplements.py",
)


def _plan_inputs(root, shot_list, grid, index, primary_plan, size, existing):
    keys = dict.fromkeys(_shot_argument(line.strip())
                         for line in shot_list.read_text(encoding="utf-8-sig").splitlines() if line.strip())
    shots = [shot for device, shot in keys if device == "EAST"]
    if not shots or any(not shot.isascii() for shot in shots):
        raise ValueError(f"Expected numeric EAST shot IDs in {shot_list}")
    reference, grid_digest = _manifest(grid.parent)
    if grid.name != "manifest.json" or "EAST" not in reference["devices"] or reference["dt_s"] != .001:
        raise ValueError("Use a verified 1 kHz manifest with the frozen EAST grid")
    membership = {"device": "EAST", "shots": len(shots), "shot_list_sha256": _hash_file(shot_list),
                  "grid_manifest_sha256": grid_digest}
    if primary_plan is not None:
        primary = supplement._json(primary_plan)
        if any(primary.get(key) != value for key, value in membership.items()):
            raise ValueError("Overlap requires the same ordered shot list and grid as the primary EAST plan")
        if size is not None and size != primary["batch_size"]:
            raise ValueError("Overlap batch size must match the primary EAST plan")
        size = primary["batch_size"]
    if size is None:
        size = existing["batch_size"] if existing is not None else 64
    if size < 1:
        raise ValueError("Batch size must be positive")
    index_digest = _hash_file(index)
    archive_shots, by_shot, issues = supplement._archive_inventory(root, index, set(shots))
    for issue in issues:
        print(json.dumps({"supplement_inventory_issue": issue}), flush=True)
    code = Path(supplement.__file__).parent
    plan = {**membership, "schema": 1, "source_scope": supplement.SOURCE_SCOPE, "raw_root": str(root),
            "batch_size": size, "supplement_index_sha256": index_digest,
            "archive_inventory_sha256": _digest_json(archive_shots),
            "archive_shot_counts": {name: len(ids) for name, ids in archive_shots.items()},
            "code_sha256": {name: _hash_file(code / name) for name in PLAN_CODE}}
    plan_digest = _digest_json(plan)
    batches = []
    for number, start in enumerate(range(0, len(shots), size)):
        selected = shots[start:start + size]
        tasks = [(shot, by_shot.get(shot, [])) for shot in selected]
        scope = {"plan_sha256": plan_digest, "source_membership_sha256": _digest_json(tasks)}
        batches.append((f"batch-{number:05d}", selected, tasks, scope))
    return plan, reference, batches


def _try_lock(stack, directory):
    try:
        stack.enter_context(_campaign_lock(directory))
    except OSError as exc:
        if exc.errno not in (EACCES, EAGAIN):
            raise
        return False
    return True


def _freeze_plan(canonical, path, plan):
    if not path.exists():
        for _ in range(25):
            with ExitStack() as lock:
                if _try_lock(lock, canonical):
                    if not path.exists():
                        _atomic_json(path, plan)
                    break
            if path.exists():
                break
            sleep(.2)
    if not path.exists():
        raise RuntimeError(f"Supplement conversion plan is locked: {path}")
    if supplement._json(path) != plan:
        raise ValueError(f"Frozen supplement plan differs in {canonical}; use a new versioned directory")


def _publish(canonical, work_root, batch, root, reference, grid, workers, full_hash, allow_build):
    name, selected, tasks, scope = batch
    destination, work = canonical / name, work_root / name
    staged = work / name
    if destination.is_symlink() or work.is_symlink() or staged.is_symlink():
        raise ValueError(f"Unsafe supplement batch path: {name}")
    built = False
    if destination.exists():
        counts, digest = supplement._verify(destination, selected, scope, full_hash)
    else:
        if work.exists():
            try:
                _manifest(staged)
            except (OSError, KeyError, ValueError):
                _clear_work(work, work_root)
        if not staged.exists():
            if not allow_build:
                return None, False
            supplement._build_batch(root, staged, reference, grid, tasks, scope, workers)
            built = True
        counts, digest = supplement._verify(staged, selected, scope, full_hash or not built)
        try:
            staged.rename(destination)
        except OSError:
            if not destination.is_dir() or destination.is_symlink():
                raise
            counts, digest = supplement._verify(destination, selected, scope, full_hash)
    if work.exists():
        _clear_work(work, work_root)
    print(json.dumps({"batch": name, "status": counts, "manifest_sha256": digest}), flush=True)
    return digest, built


def _seal(canonical, plan, batches, verified, full_hash):
    expected = {name for name, *_ in batches}
    if any(not (canonical / name / "PILOT_READY.json").is_file() for name in expected):
        return False
    path = canonical / "SUPPLEMENTS_READY.json"
    result = {"device": "EAST", "source_scope": supplement.SOURCE_SCOPE, "complete_batches": len(batches),
              "planned_batches": len(batches), "plan_sha256": _digest_json(plan)}
    with ExitStack() as lock:
        if not path.exists() and _try_lock(lock, canonical) and not path.exists():
            counts, digests = Counter(), {}
            for name, selected, _, scope in batches:
                statuses, digest = supplement._verify(canonical / name, selected, scope, full_hash)
                counts.update(statuses)
                digests[name] = digest
            _atomic_json(path, {**result, "status": counts, "batches": digests})
        if not path.exists():
            return False
        marker = supplement._json(path)
        if (any(marker.get(key) != value for key, value in result.items()) or marker["batches"].keys() != expected
                or sum(marker["status"].values()) != plan["shots"]
                or any(marker["batches"][name] != digest for name, digest in verified.items())):
            raise ValueError(f"Supplement ready marker differs from the verified plan: {path}")
    return True


def run(root, shot_list, grid, index, canonical, lane, first, last, *, primary_plan=None, size=None,
        workers=4, limit=None, full_hash=False, reverse=False):
    if not root.is_dir() or any(left.is_relative_to(right) or right.is_relative_to(left)
                               for left, right in combinations((root, canonical, lane), 2)):
        raise ValueError("EAST source, canonical output and private lane must be separate directories")
    plan_path = canonical / "conversion-plan.json"
    existing = supplement._json(plan_path) if plan_path.exists() else None
    plan, reference, batches = _plan_inputs(root, shot_list, grid, index, primary_plan, size, existing)
    if not 0 <= first <= last < len(batches) or workers < 1 or (limit is not None and limit < 1):
        raise ValueError("Invalid lane range, worker count or new-batch limit")
    canonical.mkdir(parents=True, exist_ok=True)
    lane.mkdir(parents=True, exist_ok=True)
    if lane.stat().st_dev != canonical.stat().st_dev:
        raise ValueError("Lane staging requires a distinct directory on the same mount")
    _freeze_plan(canonical, plan_path, plan)
    work_root = lane / ".working"
    verified, new = {}, 0
    with _campaign_lock(lane):
        work_root.mkdir(exist_ok=True)
        if work_root.is_symlink() or work_root.resolve().parent != lane:
            raise ValueError(f"Unsafe supplement transaction root: {work_root}")
        selected = batches[first:last + 1]
        for batch in reversed(selected) if reverse else selected:
            digest, built = _publish(canonical, work_root, batch, root, reference, grid, workers, full_hash,
                                     allow_build=limit is None or new < limit)
            if digest is not None:
                verified[batch[0]] = digest
            new += built
    sealed = _seal(canonical, plan, batches, verified, full_hash)
    result = {"first": first, "last": last, "new_batches": new, "lane_verified_batches": len(verified),
              "planned_batches": len(batches), "campaign_sealed": sealed, "plan_sha256": _digest_json(plan)}
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--east-root", type=Path, required=True)
    parser.add_argument("--shot-list", type=Path, required=True, help="Frozen ordered shot list, one DEVICE:shot per line")
    parser.add_argument("--grid-manifest", type=Path, required=True)
    parser.add_argument("--supplement-index", type=Path, required=True)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--lane", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True, help="First batch number, inclusive")
    parser.add_argument("--last", type=int, required=True, help="Last batch number, inclusive")
    parser.add_argument("--primary-plan", type=Path, help="Required for the paired primary EAST shot scope")
    parser.add_argument("--batch-size", type=int, help="Defaults to the primary or frozen plan size, then 64")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-new-batches", type=int)
    parser.add_argument("--reverse", action="store_true", help="Process the end of the range first")
    parser.add_argument("--full-hash", action="store_true", help="Recheck all payload SHA-256 hashes when validating")
    args = parser.parse_args()
    run(args.east_root.resolve(), args.shot_list.resolve(), args.grid_manifest.resolve(),
        args.supplement_index.resolve(), args.canonical.resolve(), args.lane.resolve(), args.first, args.last,
        primary_plan=args.primary_plan, size=args.batch_size, workers=args.workers,
        limit=args.max_new_batches, full_hash=args.full_hash, reverse=args.reverse)


if __name__ == "__main__":
    main()
