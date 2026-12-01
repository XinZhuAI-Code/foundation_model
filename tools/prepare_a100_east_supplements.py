"""按炮把 EAST 补充归档映射到 1 kHz，并保存可核验的独立对齐批次。"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path

import h5py
import numpy as np

from a100_data_types import Shot
from a100_east_reader import _read_archive
from a100_resampling import time_grid
from convert_a100_corpus_batches import _completed
from index_a100_east_supplements import EXTRA_ARCHIVES
from index_a100_sources import HDF5_ERRORS, _directory_shots
from prepare_a100_data import _hash_file, _json_value, _parallel_shots, _shot_argument, _write_shot, write_json
from radialize_a100_corpus_batches import _atomic_json, _campaign_lock, _clear_work, _digest_json
from verify_a100_radial_view import _manifest


SOURCE_SCOPE = "east_supplementary_archives"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _archive_inventory(root, index, selected):
    if index is not None:
        catalog = _json(index)
        if Path(catalog["east_root"]).resolve() != root:
            raise ValueError(f"EAST root differs from supplement index: {index}")
        unknown = catalog["archives"].keys() - set(EXTRA_ARCHIVES)
        if unknown:
            raise ValueError(f"Unregistered EAST supplement archives: {sorted(unknown)}")
        observed = {name: set(entry["shots"]) for name, entry in catalog["archives"].items()}
        issues = catalog.get("issues", [])
    else:
        issues = []
        observed = {name: _directory_shots(root / name, ".h5", directories=False, issues=issues)
                    for name in EXTRA_ARCHIVES}
    archive_shots = {name: sorted(observed.get(name, set()) & selected) for name in EXTRA_ARCHIVES}
    by_shot = defaultdict(list)
    for name, shots in archive_shots.items():
        for shot in shots:
            by_shot[shot].append(name)
    return archive_shots, by_shot, issues


def _same_array(left, right):
    equal_nan = left.dtype.kind in "fc" and right.dtype.kind in "fc"
    return np.array_equal(left, right, equal_nan=equal_nan)


def _same_signal(left, right):
    return (
        (left.unit, left.role, left.kind, left.ids_path, left.axes)
        == (right.unit, right.role, right.kind, right.ids_path, right.axes)
        and left.coords.keys() == right.coords.keys()
        and all(_same_array(left.coords[key], right.coords[key]) for key in left.coords)
        and _same_array(left.time, right.time)
        and _same_array(left.values, right.values)
    )


def _read_supplements(root, shot_id, archives, *, accept_native_clock=None):
    metadata = {
        "source_kind": "experiment", "source_scope": SOURCE_SCOPE, "source_files": [],
        "duplicate_relationships": [], "supplement_archive_status": {},
    }
    shot = Shot("EAST", shot_id, [], [], metadata)
    if not archives:
        shot.skipped.append("No registered supplementary archive file in the frozen inventory")
    variants = defaultdict(list)
    for archive in archives:
        source = root / archive / f"{shot_id}.h5"
        if not source.is_file():
            shot.skipped.append(f"{source}: missing from mounted archive after inventory")
            metadata["supplement_archive_status"][archive] = "missing"
            continue
        start = len(shot.signals)
        try:
            with h5py.File(source, "r") as file:
                _read_archive(file, archive, shot, {})
        except HDF5_ERRORS as error:
            shot.skipped.append(f"{source}: {error}")
            status = "partially_read" if len(shot.signals) > start else "read_error"
        else:
            status = "read"
        metadata["supplement_archive_status"][archive] = status
        if status != "read_error":
            metadata["source_files"].append(str(source))

        fields = shot.signals[start:]
        del shot.signals[start:]
        family = archive.rsplit("/", 1)[-1]
        for signal in fields:
            relative = signal.path.removeprefix(f"{archive}/")
            key = (family, relative)
            duplicate = next((other for other in variants[key] if _same_signal(other, signal)), None)
            if duplicate is not None:
                shot.skipped.append(f"{signal.path}: exact duplicate of {duplicate.path}")
                metadata["duplicate_relationships"].append({
                    "source": signal.path, "native": duplicate.path,
                    "source_file": signal.metadata["source_file"], "native_file": duplicate.metadata["source_file"],
                    "source_time_path": signal.time_path, "native_time_path": duplicate.time_path,
                    "proof": "equal_values_native_seconds_unit_role_kind_coordinates",
                })
                continue
            native_valid = len(signal.time) and np.isfinite(signal.time).all() and np.all(np.diff(signal.time) > 0)
            if not native_valid and (accept_native_clock is None or not accept_native_clock(signal)):
                shot.skipped.append(f"{signal.path}: native clock is empty, nonfinite or not strictly increasing")
                continue
            variants[key].append(signal)
            shot.signals.append(signal)
    return shot


def _convert_one(root, staging, task):
    shot_id, archives = task
    shot = _read_supplements(root, shot_id, archives)
    try:
        time_grid(shot.signals)
    except ValueError as error:
        return {"device": "EAST", "shot_id": shot_id, "status": "source_error", "error": str(error),
                "archive_status": shot.metadata["supplement_archive_status"], "skipped": shot.skipped}

    temporary = staging / f"EAST-{shot_id}"
    record = _write_shot(temporary, shot, "EAST", {})
    record["source_scope"] = SOURCE_SCOPE
    record["archive_status"] = shot.metadata["supplement_archive_status"]
    target = staging / "EAST" / "experiment" / record["split"] / record["layout_id"] / shot_id
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(target)
    record["directory"] = target.relative_to(staging).as_posix()
    return record


def _verify(batch, expected, scope, full_hash):
    counts = _completed(batch, [("EAST", shot) for shot in expected])
    manifest, digest = _manifest(batch)
    if manifest.get("source_scope") != SOURCE_SCOPE or manifest.get("supplement_batch_input") != scope:
        raise ValueError(f"Supplement batch scope differs: {batch}")
    entries = {entry["path"]: entry for entry in manifest["files"]}
    files = {path.relative_to(batch).as_posix(): path for path in batch.rglob("*") if path.is_file()}
    if len(entries) != len(manifest["files"]) or files.keys() != entries.keys() | {"manifest.json", "PILOT_READY.json"}:
        raise ValueError(f"Supplement batch file inventory differs: {batch}")
    for name, entry in entries.items():
        path = files[name]
        if path.stat().st_size != entry["bytes"] or (full_hash and _hash_file(path) != entry["sha256"]):
            raise ValueError(f"Supplement batch payload differs: {path}")
    return counts, digest


def _build_batch(root, staged, reference, grid, tasks, scope, workers):
    staged.mkdir(parents=True)
    convert = partial(_convert_one, root, staged)
    records = {}
    results = map(convert, tasks) if workers == 1 else _parallel_shots(convert, tasks, workers)
    for record in results:
        records[record["shot_id"]] = record
        print(json.dumps(_json_value(record), ensure_ascii=True), flush=True)
    shots = [records[shot_id] for shot_id, _ in tasks]
    keys = ("dt_s", "psi_grid_shape", "window_lengths", "window_stride_ms", "window_kinds",
            "source_flags", "target_semantics")
    files = [{"path": path.relative_to(staged).as_posix(), "bytes": path.stat().st_size, "sha256": _hash_file(path)}
             for path in sorted(staged.rglob("*")) if path.is_file()]
    manifest = {
        **{name: reference[name] for name in keys},
        "dataset_id": staged.name, "status": "pilot", "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(root), "source_kind": "experiment", "source_scope": SOURCE_SCOPE,
        "devices": {"EAST": reference["devices"]["EAST"]}, "grid_reference": str(grid), "radial_grids": {},
        "psi_storage_preference": "dense", "supplement_batch_input": scope, "shots": shots, "files": files,
    }
    write_json(staged / "manifest.json", manifest)
    write_json(staged / "PILOT_READY.json", {
        "dataset_id": staged.name, "manifest_sha256": _hash_file(staged / "manifest.json"),
        "converted": sum(shot["status"] == "converted" for shot in shots),
    })


def run(root, shot_list, grid, output, *, index=None, size=64, workers=4, max_batches=None, full_hash=False):
    if not root.is_dir() or root.is_relative_to(output) or output.is_relative_to(root):
        raise ValueError("The mounted EAST archive and conversion output must be separate directories")
    if size < 1 or workers < 1 or (max_batches is not None and max_batches < 1):
        raise ValueError("Batch size, workers and optional batch limit must be positive")
    keys = dict.fromkeys(_shot_argument(line.strip())
                         for line in shot_list.read_text(encoding="utf-8-sig").splitlines() if line.strip())
    shots = [shot for device, shot in keys if device == "EAST"]
    if not shots:
        raise ValueError(f"No EAST shots in {shot_list}")
    reference, grid_digest = _manifest(grid.parent)
    if grid.name != "manifest.json" or "EAST" not in reference["devices"] or reference["dt_s"] != .001:
        raise ValueError("Use a verified 1 kHz manifest with the frozen EAST grid")
    archive_shots, by_shot, issues = _archive_inventory(root, index, set(shots))
    for issue in issues:
        print(json.dumps({"supplement_inventory_issue": issue}), flush=True)
    dependencies = ("a100_east_reader.py", "a100_data_types.py", "a100_psi_codec.py", "a100_resampling.py",
                    "prepare_a100_data.py", "index_a100_east_supplements.py", "index_a100_sources.py")
    plan = {
        "schema": 1, "device": "EAST", "source_scope": SOURCE_SCOPE, "raw_root": str(root),
        "shots": len(shots), "batch_size": size, "grid_manifest_sha256": grid_digest,
        "shot_list_sha256": _hash_file(shot_list), "supplement_index_sha256": _hash_file(index) if index else None,
        "archive_inventory_sha256": _digest_json(archive_shots),
        "archive_shot_counts": {name: len(ids) for name, ids in archive_shots.items()},
        "code_sha256": {name: _hash_file(Path(__file__).with_name(name)) for name in dependencies}
        | {Path(__file__).name: _hash_file(Path(__file__))},
    }
    output.mkdir(parents=True, exist_ok=True)
    with _campaign_lock(output):
        plan_path = output / "conversion-plan.json"
        if plan_path.exists():
            if _json(plan_path) != plan:
                raise ValueError(f"Frozen supplement plan differs in {output}; use a new versioned directory")
        else:
            _atomic_json(plan_path, plan)
        work_root = output / ".working"
        work_root.mkdir(exist_ok=True)
        if work_root.is_symlink() or work_root.resolve().parent != output:
            raise ValueError(f"Unsafe supplement transaction root: {work_root}")
        processed, total, new = {}, Counter(), 0
        planned = (len(shots) + size - 1) // size
        for number, start in enumerate(range(0, len(shots), size)):
            name = f"batch-{number:05d}"
            selected = shots[start:start + size]
            tasks = [(shot_id, by_shot.get(shot_id, [])) for shot_id in selected]
            scope = {"plan_sha256": _digest_json(plan), "source_membership_sha256": _digest_json(tasks)}
            batch = output / name
            work = work_root / name
            staged = work / name
            if batch.exists():
                counts, digest = _verify(batch, selected, scope, full_hash)
            else:
                if max_batches is not None and new >= max_batches:
                    continue
                if work.exists():
                    try:
                        _manifest(staged)
                    except (OSError, KeyError, ValueError):
                        _clear_work(work, work_root)
                if not staged.exists():
                    _build_batch(root, staged, reference, grid, tasks, scope, workers)
                counts, digest = _verify(staged, selected, scope, full_hash)
                staged.rename(batch)
                new += 1
            if work.exists():
                _clear_work(work, work_root)
            processed[name] = digest
            total.update(counts)
            print(json.dumps({"batch": name, "status": counts, "manifest_sha256": digest}), flush=True)
        result = {"device": "EAST", "source_scope": SOURCE_SCOPE, "complete_batches": len(processed),
                  "planned_batches": planned, "status": total, "plan_sha256": _digest_json(plan)}
        if len(processed) == planned:
            _atomic_json(output / "SUPPLEMENTS_READY.json", {**result, "batches": processed})
        print(json.dumps(result), flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--east-root", type=Path, required=True)
    parser.add_argument("--shot-list", type=Path, required=True, help="One DEVICE:shot per line")
    parser.add_argument("--grid-manifest", type=Path, required=True, help="Verified pilot manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--supplement-index", type=Path, help="Frozen report from index_a100_east_supplements.py")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--full-hash", action="store_true", help="Check all output SHA-256 payloads when resuming")
    args = parser.parse_args()
    index = args.supplement_index.resolve() if args.supplement_index else None
    run(args.east_root.resolve(), args.shot_list.resolve(), args.grid_manifest.resolve(), args.output.resolve(),
        index=index, size=args.batch_size, workers=args.workers, max_batches=args.max_batches, full_hash=args.full_hash)


if __name__ == "__main__":
    main()
