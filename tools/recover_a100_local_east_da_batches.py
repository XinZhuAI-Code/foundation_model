"""按明确炮号修复本地 EAST Da 对齐批次，并在新版本中发布整批替换。"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from a100_data_types import Shot
from a100_east_clock_precision import recover_east_10khz_clock
from a100_east_reader import _read_archive
from prepare_a100_data import _hash_file, _shot_argument, write_json
from prepare_a100_east_da_long_pulse import FIELDS, _write_aligned
from prepare_a100_east_supplements import SOURCE_SCOPE, _verify
from radialize_a100_corpus_batches import _atomic_json, _campaign_lock, _digest_json
from replace_a100_aligned_shots import _fields, _read_batch, run as replace
from transfer_a100_aligned_batch import CONTROL, _disk_contract, _inventory
from verify_a100_radial_view import _manifest


def _read_shot(source, shot_id):
    source_digest = _hash_file(source)
    metadata = {"source_kind": "experiment", "source_scope": SOURCE_SCOPE, "source_files": [str(source)],
                "duplicate_relationships": [], "supplement_archive_status": {"Da": "read"}}
    shot = Shot("EAST", shot_id, [], [], metadata)
    with h5py.File(source, "r") as archive:
        if archive["shot"][()] != int(shot_id):
            raise ValueError(f"HDF5 shot ID differs from its Da archive path: {source}")
        raw = archive["time"][()]
        control = {name: float(archive[name][()]) for name in ("valid_control_start", "valid_control_end")
                   if name in archive and np.isfinite(archive[name][()])}
        recovered, receipt = recover_east_10khz_clock(raw)
        if receipt["applied"]:
            _read_archive(archive, "Da", shot, {})
    receipt.update(source_file_sha256=source_digest, source_dataset="/time", control_interval_s=control,
                   source_time_file_encoding="original_float32_sequence_stored_losslessly_as_float64_seconds")
    if not receipt["applied"]:
        return None, None, receipt
    if tuple(signal.path for signal in shot.signals) != FIELDS or shot.skipped:
        raise ValueError(f"Expected all six Da channels in {source}: {shot.skipped}")
    time = shot.signals[0].time
    if not np.array_equal(time, raw) or any(signal.time is not time or signal.time_path != "Da/time"
                                           or signal.values.shape != raw.shape for signal in shot.signals):
        raise ValueError(f"Da channels do not share the verified seconds clock: {source}")
    metadata["native_clock_recovery"] = receipt
    return shot, recovered, receipt


def _build_patch(staged, baseline, selected, scope, da_root):
    original, records, _ = _read_batch(baseline)
    outcomes, corrected = [], []
    for shot_id in selected:
        key = "EAST", shot_id
        source = da_root / f"{shot_id}.h5"
        shot, recovered, receipt = _read_shot(source, shot_id)
        result = {"shot_id": shot_id, "source": str(source), "clock": receipt}
        if shot is None:
            outcomes.append({**result, "status": "no_exact_clock"})
            continue
        prior = {field["path"]: field["valid_points"] for field in _fields(original, records[key])}
        with TemporaryDirectory(prefix=f".da-{shot_id}-", dir=staged.parent) as work:
            pending = Path(work) / shot_id
            record = _write_aligned(pending, shot, recovered)
            fields = json.loads((pending / "shot.json").read_bytes())["fields"]
            after = {field["path"]: field["valid_points"] for field in fields}
            result.update(previous_valid_points=prior, repaired_valid_points=after,
                          previous_windows=records[key].get("windows", 0), repaired_windows=record["windows"])
            if any(after.get(name, 0) < count for name, count in prior.items()):
                raise ValueError(f"Repair would reduce existing Da coverage for EAST:{shot_id}")
            if prior == after and result["previous_windows"] == result["repaired_windows"]:
                outcomes.append({**result, "status": "no_coverage_gain"})
                continue
            target = staged / "EAST" / "experiment" / record["split"] / record["layout_id"] / shot_id
            target.parent.mkdir(parents=True, exist_ok=True)
            pending.rename(target)
            record.update(directory=target.relative_to(staged).as_posix(), source_scope=SOURCE_SCOPE,
                          archive_status=shot.metadata["supplement_archive_status"])
        corrected.append(record)
        outcomes.append({**result, "status": "corrected"})

    files = [{"path": path.relative_to(staged).as_posix(), "bytes": path.stat().st_size, "sha256": _hash_file(path)}
             for path in sorted(staged.rglob("*")) if path.is_file()]
    manifest = {**original.manifest, "shots": corrected, "files": files,
                "created_utc": datetime.now(timezone.utc).isoformat(), "da_recovery_input": scope,
                "da_recovery_outcomes": outcomes}
    write_json(staged / "manifest.json", manifest)
    write_json(staged / "PILOT_READY.json", {"dataset_id": staged.name, "converted": len(corrected),
                                            "manifest_sha256": _hash_file(staged / "manifest.json")})


def _patch(path, baseline, selected, scope, da_root):
    if not path.exists():
        with TemporaryDirectory(prefix=f".{path.name}.da-patch-", dir=path.parent) as work:
            staged = Path(work) / path.name
            staged.mkdir()
            _build_patch(staged, baseline, selected, scope, da_root)
            _inventory(staged, _disk_contract(staged), CONTROL)
            staged.rename(path)
    manifest, digest = _manifest(path)
    outcomes = manifest["da_recovery_outcomes"]
    repaired = [item["shot_id"] for item in outcomes if item["status"] == "corrected"]
    if (manifest["da_recovery_input"] != scope or [item["shot_id"] for item in outcomes] != selected
            or [record["shot_id"] for record in manifest["shots"]] != repaired):
        raise ValueError(f"Existing Da correction subset has different provenance: {path}")
    return repaired, outcomes, digest


def _batch(baseline, destination, patch, expected, selected, plan, scope, da_root):
    if baseline.is_symlink() or destination.is_symlink() or patch.is_symlink():
        raise ValueError(f"Unsafe Da recovery batch path: {baseline.name}")
    manifest, baseline_digest = _manifest(baseline)
    input_scope = manifest["supplement_batch_input"]
    if (manifest["source_scope"] != SOURCE_SCOPE or input_scope["plan_sha256"] != _digest_json(plan)
            or [(record["device"], record["shot_id"]) for record in manifest["shots"]]
            != [("EAST", shot) for shot in expected]):
        raise ValueError(f"Baseline differs from frozen Da shot membership: {baseline}")
    repaired, outcomes, patch_digest = _patch(patch, baseline, selected, {**scope, "baseline_sha256": baseline_digest},
                                              da_root)
    result = {"batch": baseline.name, "repaired": repaired, "outcomes": outcomes, "patch_sha256": patch_digest}
    if not repaired:
        if destination.exists():
            raise ValueError(f"Unexpected published batch without any corrected Da shots: {destination}")
        return result
    if not destination.exists():
        replace(baseline, [patch], destination, [("EAST", shot) for shot in repaired])
    _, digest = _verify(destination, expected, input_scope, True)
    manifest, _ = _manifest(destination)
    lineage = manifest["shot_replacements"][-1]
    if (lineage["baseline"]["manifest_sha256"] != baseline_digest
            or [item["shot_id"] for item in lineage["shots"]] != repaired
            or any(item["replacement"]["manifest_sha256"] != patch_digest for item in lineage["shots"])):
        raise ValueError(f"Published Da replacement lineage differs: {destination}")
    return {**result, "manifest_sha256": digest}


def _load_plan(baseline, shot_list, selected):
    plan_path = baseline / "conversion-plan.json"
    content = plan_path.read_bytes()
    plan = json.loads(content)
    counts = plan["archive_shot_counts"]
    if (plan["schema"] != 1 or plan["source_scope"] != SOURCE_SCOPE or plan["device"] != "EAST"
            or not counts.get("Da") or any(count for name, count in counts.items() if name != "Da")
            or plan["shot_list_sha256"] != _hash_file(shot_list)):
        raise ValueError("Use the original Da-only conversion campaign and its exact frozen shot list")
    keys = dict.fromkeys(_shot_argument(line.strip()) for line in shot_list.read_text(encoding="utf-8-sig").splitlines()
                         if line.strip())
    shots = [shot for device, shot in keys if device == "EAST"]
    if len(shots) != plan["shots"] or not selected or len(selected) != len(set(selected)) or any(
            device != "EAST" or (device, shot) not in keys for device, shot in selected):
        raise ValueError("Select distinct EAST shots from the frozen baseline census")
    size = plan["batch_size"]
    requested = set(selected)
    partitions = defaultdict(list)
    for index, shot in enumerate(shots):
        if ("EAST", shot) in requested:
            partitions[index // size].append(shot)
    return plan, content, shots, partitions


def run(baseline, shot_list, output, selected, *, only_batches=()):
    if baseline.is_relative_to(output) or output.is_relative_to(baseline):
        raise ValueError("Recovery output must be a separate version from the Da baseline campaign")
    plan, plan_content, shots, partitions = _load_plan(baseline, shot_list, selected)
    da_root = (Path(plan["raw_root"]) / "Da").resolve()
    if not da_root.is_dir() or output.is_relative_to(da_root) or da_root.is_relative_to(output):
        raise ValueError("Mounted Da archive and recovery output must be separate directories")
    scripts = (Path(__file__), *(Path(__file__).with_name(name) for name in (
        "a100_east_clock_precision.py", "prepare_a100_east_da_long_pulse.py", "a100_east_reader.py",
        "a100_resampling.py", "prepare_a100_data.py", "replace_a100_aligned_shots.py")))
    scope = {"schema": 1, "baseline_campaign": str(baseline), "baseline_plan_sha256": _digest_json(plan),
             "selected": {f"batch-{number:05d}": members for number, members in partitions.items()},
             "code_sha256": {path.name: _hash_file(path) for path in scripts}}
    if len(only_batches) != len(set(only_batches)) or set(only_batches) - scope["selected"].keys():
        raise ValueError("Select distinct batch-NNNNN names with shots in the frozen repair scope")
    output.mkdir(parents=True, exist_ok=True)
    with _campaign_lock(output):
        scope_path = output / "da-recovery-plan.json"
        if scope_path.exists() and json.loads(scope_path.read_bytes()) != scope:
            raise ValueError(f"Frozen Da recovery selection differs: {scope_path}")
        if not scope_path.exists():
            _atomic_json(scope_path, scope)
        compatible_plan = output / "conversion-plan.json"
        if compatible_plan.exists():
            if compatible_plan.read_bytes() != plan_content:
                raise ValueError(f"Existing output has a different conversion plan: {compatible_plan}")
        else:
            pending = output / ".conversion-plan.partial"
            pending.write_bytes(plan_content)
            pending.replace(compatible_plan)
        patch_root = output / ".corrections"
        if patch_root.is_symlink():
            raise ValueError(f"Unsafe correction root: {patch_root}")
        patch_root.mkdir(exist_ok=True)
        records, waiting, deferred = [], [], []
        size = plan["batch_size"]
        for number, members in partitions.items():
            name = f"batch-{number:05d}"
            if only_batches and name not in only_batches:
                deferred.append(name)
                continue
            if not (baseline / name / "PILOT_READY.json").is_file():
                waiting.append(name)
                continue
            result = _batch(baseline / name, output / name, patch_root / name, shots[number * size:(number + 1) * size],
                            members, plan, {"plan_sha256": _digest_json(scope)}, da_root)
            records.append(result)
            print(json.dumps({key: value for key, value in result.items() if key != "outcomes"}), flush=True)
        report = {"plan_sha256": _digest_json(scope), "batches": records, "awaiting_baseline_batches": waiting,
                  "deferred_batches": deferred,
                  "corrected_shots": sum(len(record["repaired"]) for record in records),
                  "published_batches": sum(bool(record["repaired"]) for record in records)}
        _atomic_json(output / "da-recovery-report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "batches"}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-campaign", type=Path, required=True)
    parser.add_argument("--shot-list", type=Path, required=True, help="Original global conversion shot list")
    parser.add_argument("--shot", action="append", default=[], type=_shot_argument)
    parser.add_argument("--repair-shots", type=Path, help="One EAST:shot to check per line")
    parser.add_argument("--batch", action="append", default=[], help="Process only this batch-NNNNN from the frozen scope")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = args.shot
    if args.repair_shots:
        selection += [_shot_argument(line.strip()) for line in args.repair_shots.read_text(encoding="utf-8-sig").splitlines()
                      if line.strip()]
    run(args.baseline_campaign.resolve(), args.shot_list.resolve(), args.output.resolve(), selection, only_batches=args.batch)


if __name__ == "__main__":
    main()
