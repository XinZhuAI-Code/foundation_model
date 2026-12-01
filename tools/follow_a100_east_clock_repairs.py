"""逐批扫描并修复 EAST 时钟，发布供训练打包读取的逐批收据。"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from time import sleep

from assemble_a100_train_view import _atomic_json
from index_a100_east_clock_precision import _shot
from mirror_a100_train_view import _file, _locked
from prepare_a100_data import _hash_file
import prepare_a100_east_clock_repairs as repair
from radialize_a100_corpus_batches import POINTS, _digest_json
import replace_a100_aligned_shots as replacement
from transfer_a100_aligned_batch import CONTROL, READY, _disk_contract, _inventory
import unify_a100_profiles as unifier
from verify_a100_radial_view import _files, _manifest, verify as verify_radial


PLAN = "east-clock-repair-plan.json"
REPLACEMENT_FIELDS = {"created_utc", "shots", "files", "radial_counts", "mast_q_psi_norm_shots", "shot_replacements"}


def _json(path):
    return json.loads(path.read_bytes())


def _published(path):
    _file(path, READY)
    _file(path, "manifest.json")
    return _manifest(path)


def _shot_keys(manifest):
    keys = [(record["device"], str(record["shot_id"])) for record in manifest["shots"]]
    if len(keys) != len(set(keys)) or any(device != "EAST" or not re.fullmatch(r"[0-9]+", shot)
                                         for device, shot in keys):
        raise ValueError("Expected distinct EAST experiment shot IDs")
    return keys


def _plans(baseline, radialized, grid):
    raw_bytes = _file(baseline, "conversion-plan.json").read_bytes()
    raw_plan, raw_digest = json.loads(raw_bytes), sha256(raw_bytes).hexdigest()
    shots, size = raw_plan["shots"], raw_plan["batch_size"]
    if raw_plan["device"] != "EAST" or type(shots) is not int or type(size) is not int or min(shots, size) < 1:
        raise ValueError(f"Invalid frozen EAST conversion plan: {baseline}")
    total = (shots + size - 1) // size
    if total > 100_000:
        raise ValueError(f"Too many batches in the frozen EAST plan: {baseline}")
    plan = {"schema": 1, "device": "EAST", "raw_conversion_plan_sha256": raw_digest,
            "planned_batches": total, "radialization_plan_sha256": None, "grid_manifest_sha256": None}
    radial_plan = None
    if radialized is not None:
        radial_path = _file(radialized, "radialization-plan.json")
        radial_bytes = radial_path.read_bytes()
        radial_plan = json.loads(radial_bytes)
        _, grid_digest = _published(grid.parent)
        if (grid.name != "manifest.json" or radial_plan["device"] != "EAST" or radial_plan["points"] != POINTS
                or radial_plan["conversion_plan_sha256"] != raw_digest
                or radial_plan["grid_manifest_sha256"] != grid_digest
                or raw_plan["grid_manifest_sha256"] != grid_digest):
            raise ValueError("Raw, radialized and grid reference plans describe different EAST campaigns")
        plan.update(radialization_plan_sha256=sha256(radial_bytes).hexdigest(), grid_manifest_sha256=grid_digest)
    code = Path(__file__).parent
    names = (Path(__file__).name, "index_a100_east_clock_precision.py", "prepare_a100_east_clock_repairs.py",
             "replace_a100_aligned_shots.py", "unify_a100_profiles.py", "verify_a100_radial_view.py",
             "a100_east_clock_precision.py", "a100_east_irregular_gas_resampling.py", "a100_east_reader.py",
             "prepare_a100_east_supplements.py", "prepare_a100_data.py", "a100_resampling.py", "a100_psi_codec.py")
    plan["code_sha256"] = {name: _hash_file(code / name) for name in names}
    return plan, raw_plan, radial_plan


def _freeze(path, expected):
    if not path.exists():
        try:
            _atomic_json(path, expected, create=True)
        except FileExistsError:
            pass
    if path.is_symlink() or _json(path) != expected:
        raise ValueError(f"Frozen clock repair scope differs: {path}; use a new output root")


def _bound_batches(raw, effective, index, raw_plan, radial_plan):
    original, raw_digest = _published(raw)
    keys = _shot_keys(original)
    size = raw_plan["batch_size"]
    if len(keys) != min(size, raw_plan["shots"] - index * size) or original["dt_s"] != .001:
        raise ValueError(f"Baseline batch does not match the frozen partition: {raw}")
    membership = original.get("supplement_batch_input")
    if membership is not None and membership["plan_sha256"] != _digest_json(raw_plan):
        raise ValueError(f"Supplement batch does not match the frozen conversion plan: {raw}")
    if radial_plan is None:
        return original, raw_digest, original, raw_digest, keys
    manifest, digest = _published(effective)
    scope = manifest["radial_batch_input"]
    logical_raw = str(Path(radial_plan["source"]) / raw.name)
    if (_shot_keys(manifest) != keys or scope["raw_manifest_sha256"] != raw_digest
            or scope["plan_sha256"] != _digest_json(radial_plan)
            or manifest["source_manifests"] != {logical_raw: raw_digest}
            or manifest["radial_grid_reference"] != radial_plan["grid_reference"]
            or manifest["radial_code_sha256"] != radial_plan["code_sha256"]["unify_a100_profiles.py"]):
        raise ValueError(f"Radial baseline does not bind the original aligned batch: {effective}")
    return original, raw_digest, manifest, digest, keys


def _scan(raw, manifest, diagnostics):
    wanted, required = [], {}
    files = _files(manifest)
    for record in manifest["shots"]:
        evidence, clocks = _shot(raw, record, files, 0)
        diagnostics["scanned_shots"] += 1
        diagnostics["referenced_clock_files"] += clocks
        if evidence is None:
            continue
        shot = evidence["shot_id"]
        affected = [field["path"] for clock in evidence["clocks"] for field in clock["fields"]
                    if field["fir_affected"]]
        optional = [item for kind in ("invalid_clock_rejects", "segmented_fir_drops") for item in evidence[kind]]
        diagnostics["matching_clock_files"] += len(evidence["clocks"])
        if affected or optional:
            diagnostics["evidence"][shot] = {"required_fields": affected, "archived_issues": optional}
        if affected:
            required[shot] = affected
        if affected or any(item["archive"] and item["field_path"] for item in optional):
            wanted.append(("EAST", shot))
    return wanted, required


def _aligned_subset(raw, raw_digest, subset, wanted, required, workers, diagnostics, code):
    if not subset.exists():
        repair.run(raw, subset, wanted, workers, allow_unresolved=True)
    manifest, digest = _published(subset)
    scope = manifest["clock_repair"]
    reports = scope["shots"]
    selected = [shot for _, shot in wanted]
    corrected = [shot for shot in selected if reports[shot]["corrected_fields"] > 0]
    diagnostics["conversion"] = reports
    repair_code = scope["code_sha256"]
    if (scope["baseline_manifest_sha256"] != raw_digest or list(reports) != selected
            or not repair_code or any(code.get(name) != digest for name, digest in repair_code.items())
            or repair_code.get("prepare_a100_east_clock_repairs.py") != code["prepare_a100_east_clock_repairs.py"]
            or _shot_keys(manifest) != [("EAST", shot) for shot in corrected]
            or any(record["status"] != "converted" for record in manifest["shots"])
            or any(reports[shot]["corrected_fields"] < len(fields) for shot, fields in required.items())):
        raise ValueError(f"Incomplete or mismatched clock repair for {raw}")
    return [("EAST", shot) for shot in corrected], digest


def _radial_subset(aligned, radial, grid, keys, diagnostics):
    if not radial.exists():
        unifier.run([aligned], radial, POINTS, grid_reference=grid)
    manifest, digest = _published(radial)
    if (_shot_keys(manifest) != keys or manifest["radial_grid_reference"] != str(grid)
            or manifest["radial_code_sha256"] != _hash_file(Path(unifier.__file__))):
        raise ValueError(f"Radial correction scope or code differs: {radial}")
    diagnostics["radial_parity"] = verify_radial(radial, [aligned], POINTS)
    return digest


def _replacement_identity(target, manifest, digest, keys, *, expected_subset=None, corrected=None):
    updated, updated_digest = _published(target)
    history = updated.get("shot_replacements", [])
    if (not history or history[:-1] != manifest.get("shot_replacements", []) or updated_digest == digest
            or any(manifest.get(key) != updated.get(key) for key in
                   (manifest.keys() | updated.keys()) - REPLACEMENT_FIELDS)
            or _shot_keys(updated) != keys):
        raise ValueError(f"Replacement changed the frozen scope: {target}")
    last = history[-1]
    changed = _shot_keys({"shots": last["shots"]})
    baseline = last["baseline"]
    if (baseline["dataset_id"] != target.name or baseline["manifest_sha256"] != digest
            or not changed or not set(changed) <= set(keys)
            or (corrected is not None and changed != corrected)
            or (expected_subset is not None and any(record["replacement"]["manifest_sha256"] != expected_subset
                                                    for record in last["shots"]))):
        raise ValueError(f"Replacement lineage does not bind the effective batch and subset: {target}")
    changed = set(changed)
    if any(key not in changed and old != new for key, old, new in zip(keys, manifest["shots"], updated["shots"], strict=True)):
        raise ValueError(f"Replacement changed an undeclared shot: {target}")
    return updated_digest


def _batch(raw, effective, output, index, raw_plan, radial_plan, grid, plan, workers):
    name = raw.name
    target = _file(output, name)
    path = _file(output, f"receipts/{name}.json")
    error_path = _file(output, f"unresolved/{name}.json")
    work = _file(output, f".work/{name}")
    diagnostics = {"scanned_shots": 0, "referenced_clock_files": 0, "matching_clock_files": 0, "evidence": {}}
    expected = {"schema": 1, "batch": name, "plan_sha256": _digest_json(plan), "code_sha256": plan["code_sha256"]}
    with _locked(work):
        try:
            original, raw_digest, manifest, digest, keys = _bound_batches(raw, effective, index, raw_plan, radial_plan)
            expected.update(raw_baseline_manifest_sha256=raw_digest, baseline_manifest_sha256=digest)
            if path.exists():
                receipt = _json(path)
                if any(receipt.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Existing receipt has a different input identity: {path}")
                if receipt["status"] == "replaced":
                    if receipt["replacement_manifest_sha256"] != _replacement_identity(target, manifest, digest, keys):
                        raise ValueError(f"Replacement digest changed after verification: {target}")
                elif receipt["status"] != "unchanged" or "replacement_manifest_sha256" in receipt or target.exists():
                    raise ValueError(f"Invalid unchanged receipt or unexpected replacement: {path}")
                return receipt["status"], True

            wanted, required = _scan(raw, original, diagnostics)
            corrected = []
            if wanted:
                aligned = _file(work, "aligned")
                corrected, subset_digest = _aligned_subset(raw, raw_digest, aligned, wanted, required,
                                                            workers, diagnostics, plan["code_sha256"])
                if corrected and radial_plan is not None:
                    subset = _file(work, "radial")
                    subset_digest = _radial_subset(aligned, subset, grid, corrected, diagnostics)
                else:
                    subset = aligned
            if corrected:
                recovering = target.exists()
                if not recovering:
                    replacement.run(effective, [subset], target, corrected)
                final_digest = _replacement_identity(target, manifest, digest, keys,
                                                     expected_subset=subset_digest, corrected=corrected)
                if recovering:
                    _inventory(target, _disk_contract(target, final_digest), CONTROL)
                receipt = {**expected, "status": "replaced", "replacement_manifest_sha256": final_digest}
            else:
                if target.exists():
                    raise ValueError(f"Unexpected replacement for unchanged baseline: {target}")
                receipt = {**expected, "status": "unchanged"}
            receipt["diagnostics"] = diagnostics
            _atomic_json(path, receipt, create=True)
            error_path.unlink(missing_ok=True)
            return receipt["status"], False
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            _atomic_json(error_path, {**expected, "status": "unresolved", "error": str(exc), "diagnostics": diagnostics})
            print(json.dumps({"batch": name, "status": "unresolved", "error": str(exc)}, ensure_ascii=False), flush=True)
            return "unresolved", False


def run(baseline, output, first, last, *, radialized=None, grid_reference=None,
        follow=False, poll_seconds=15, workers=1):
    baseline, output = baseline.resolve(), output.resolve()
    radialized = radialized.resolve() if radialized is not None else None
    grid = grid_reference.resolve() if grid_reference is not None else None
    if (radialized is None) != (grid is None):
        raise ValueError("Use --radialized and --grid-reference together")
    roots = [baseline, output, *([radialized] if radialized is not None else [])]
    if any(left.is_relative_to(right) or right.is_relative_to(left)
           for i, left in enumerate(roots) for right in roots[i + 1:]):
        raise ValueError("Baseline, radialized and output campaigns need separate roots")
    if workers < 1 or not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("Workers and polling interval must be positive")
    plan, raw_plan, radial_plan = _plans(baseline, radialized, grid)
    if not 0 <= first <= last < plan["planned_batches"]:
        raise ValueError(f"Batch range must be within 0..{plan['planned_batches'] - 1}")
    output.mkdir(parents=True, exist_ok=True)
    _freeze(_file(output, PLAN), plan)
    for directory in ("receipts", "unresolved", ".work"):
        _file(output, directory).mkdir(exist_ok=True)

    pending = set(range(first, last + 1))
    completed, unresolved = {}, []
    while pending:
        for index in sorted(pending):
            name = f"batch-{index:05d}"
            raw = _file(baseline, name)
            effective = _file(radialized, name) if radialized is not None else raw
            if not all((path / READY).is_file() for path in (raw, effective)):
                continue
            status, resumed = _batch(raw, effective, output, index, raw_plan, radial_plan, grid, plan, workers)
            pending.remove(index)
            if status == "unresolved":
                unresolved.append(name)
            else:
                completed[name] = status
                print(json.dumps({"batch": name, "status": status, "resumed": resumed}), flush=True)
        if not follow or not pending:
            break
        sleep(poll_seconds)
    result = {"first": first, "last": last, "completed": completed, "unresolved": unresolved,
              "awaiting_baseline": [f"batch-{index:05d}" for index in sorted(pending)]}
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Original aligned EAST campaign")
    parser.add_argument("--radialized", type=Path, help="Existing primary EAST radial campaign")
    parser.add_argument("--grid-reference", type=Path, help="Verified manifest.json for radial conversion")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True, help="First batch index, inclusive")
    parser.add_argument("--last", type=int, required=True, help="Last batch index, inclusive")
    parser.add_argument("--follow", action="store_true", help="Wait for pending baseline batches; failed batches remain unresolved")
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--workers", type=int, default=1, help="Maximum shot workers within the current batch")
    args = parser.parse_args()
    result = run(args.baseline, args.output, args.first, args.last, radialized=args.radialized,
                 grid_reference=args.grid_reference, follow=args.follow, poll_seconds=args.poll_seconds, workers=args.workers)
    raise SystemExit(int(bool(result["unresolved"])))


if __name__ == "__main__":
    main()
