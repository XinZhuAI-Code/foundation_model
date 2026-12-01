"""从已验收的 FAIR-MAST q 档恢复原径向批次中没有有效字段的炮。"""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from a100_resampling import time_grid
from assemble_a100_train_view import _atomic_json
from follow_a100_east_merged_batches import _apply_repair, _receipt_path
from mirror_a100_train_view import _file, _inventory, _locked, _require
from pack_a100_train_view import _open_source, _read_json
from prepare_a100_data import _hash_file, write_json
from radialize_a100_corpus_batches import BATCH, _digest_json, _q_inputs
from replace_a100_aligned_shots import run as replace
from transfer_a100_aligned_batch import CONTROL, _disk_contract
import unify_a100_profiles as radial
from verify_a100_radial_view import _manifest, _shot_key


Q_GRID = f"{radial.Q_IMAS_PATH}@psi_norm"
SEGMENTS = np.dtype([("segment_id", "<u4"), ("start_row", "<u8"), ("n_rows", "<u8"), ("first_tick", "<i8")])


def _scope(baseline, q_dir, grid, raw_plan_path):
    radial_plan = _read_json(_file(baseline, "radialization-plan.json"))
    if raw_plan_path is None:
        raw_plan_path = Path(radial_plan["source"]) / "conversion-plan.json"
    raw_data = raw_plan_path.read_bytes()
    raw_digest = sha256(raw_data).hexdigest()
    raw = json.loads(raw_data)
    _require(raw_digest == radial_plan["conversion_plan_sha256"] and raw["device"] == radial_plan["device"] == "MAST"
             and radial_plan["points"] == 65 and raw["shots"] > 0 and raw["batch_size"] > 0,
             "The original MAST conversion plan does not match the radial campaign")
    reference, grid_digest = _manifest(grid.parent)
    _require(grid.name == "manifest.json" and grid_digest == radial_plan["grid_manifest_sha256"]
             == raw["grid_manifest_sha256"], "The 65-point grid reference differs from the frozen campaign")
    fixed = reference["radial_grids"][Q_GRID]
    _require(fixed["axis"] == "psi_norm" and fixed["points"] == 65
             and fixed["values"] == np.linspace(0, 1, 65).tolist(), "Invalid frozen MAST q grid")
    q_state, provenance, rejected = _q_inputs(q_dir, raw)
    _require(q_state["status"] == "corpus_surveyed"
             and q_state["manifest_sha256"] == radial_plan["mast_q_supplement"]["manifest_sha256"],
             "Use the completed q bundle already bound to the original radial campaign")
    ready_path = _file(baseline, "RADIALIZATION_READY.json")
    ready = _read_json(ready_path)
    names = {f"batch-{index:05d}": min(raw["batch_size"], raw["shots"] - first)
             for index, first in enumerate(range(0, raw["shots"], raw["batch_size"]))}
    _require(ready["device"] == "MAST" and ready["plan_sha256"] == _digest_json(radial_plan)
             and ready["planned_batches"] == ready["complete_batches"] == len(names)
             and ready["batches"].keys() == names.keys()
             and {item.name for item in baseline.iterdir() if BATCH.fullmatch(item.name)} == names.keys(),
             "Expected a complete, immutable MAST radial campaign")
    selection, seen = {}, set()
    for name, expected in names.items():
        path = _file(baseline, name)
        manifest, digest = _manifest(path)
        keys = [_shot_key(record) for record in manifest["shots"]]
        _require(digest == ready["batches"][name] and len(keys) == len(set(keys)) == expected
                 and all(device == "MAST" and shot.isascii() and shot.isdecimal() for device, shot in keys)
                 and not seen.intersection(keys)
                 and manifest["radial_batch_input"]["plan_sha256"] == ready["plan_sha256"],
                 f"MAST baseline batch differs from the frozen campaign: {path}")
        seen.update(keys)
        selection[name] = {"manifest_sha256": digest, "shots": expected, "candidates": [
            str(record["shot_id"]) for record in manifest["shots"]
            if record["status"] != "converted" and str(record["shot_id"]) in provenance
        ]}
    _require({shot for _, shot in seen} == provenance.keys() | rejected.keys(),
             "Q bundle and radial campaign do not contain the same MAST census")
    plan = {"schema": 1, "baseline": str(baseline), "baseline_ready_sha256": _hash_file(ready_path),
            "radial_plan_sha256": ready["plan_sha256"], "raw_plan_sha256": raw_digest,
            "grid_manifest_sha256": grid_digest, "q_bundle_sha256": q_state["manifest_sha256"],
            "code_sha256": _hash_file(Path(__file__)), "batches": selection}
    return plan, provenance, fixed


def _q_shot(staging, original, record, extract, provenance, grid):
    shot_id = str(record["shot_id"])
    digest = _hash_file(extract)
    _require(provenance["extract_sha256"] == digest, f"Incorrect Level 1 q extract hash: {extract}")
    with np.load(extract, allow_pickle=False) as arrays:
        time = arrays["time"]
    _require(time.ndim == 1 and time.size and np.isfinite(time).all() and np.all(np.diff(time) > 0),
             f"Invalid native q clock: {extract}")
    first, ticks = time_grid([SimpleNamespace(time=time)])
    source, skipped = {}, []
    if "directory" in record:
        path = _file(original.root, f"{record['directory']}/shot.json")
        original.verified(path)
        prior = _read_json(path)
        _require(not prior["fields"] and prior["status"] == record["status"],
                 f"Rejected original contains fields: {path}")
        source, skipped = deepcopy(prior["source"]), list(prior["skipped"])
    elif "error" in record:
        skipped.append(str(record["error"]))
    _require(source.get("source_kind", "experiment") == "experiment", f"Unexpected original source kind: {shot_id}")
    source["q_only_recovery"] = {
        "baseline_manifest_sha256": original.digest, "baseline_status": record["status"],
        "baseline_directory": record.get("directory"), "baseline_rows": record.get("rows"),
        "baseline_first_tick": record.get("first_tick"), "extract_sha256": digest,
    }
    shot = {"device": "MAST", "shot_id": shot_id, "split": "pilot", "status": "converted",
            "rows": len(ticks), "first_tick": first, "field_count": 0, "has_psi": False,
            "source": source, "fields": [], "skipped": skipped}
    # 从 q 自身的原生时钟生成 1 kHz 记录，沿用已有径向插值和有效掩码。
    with TemporaryDirectory(prefix=f".{shot_id}-", dir=staging.parent) as work:
        temporary = Path(work) / shot_id
        temporary.mkdir()
        if not radial._add_mast_q_flux(temporary, shot, (extract, provenance), {Q_GRID: grid}, Counter()):
            return None
        layout = [(field["path"], field["shape"][1:], field["axes"], grid["sha256"]) for field in shot["fields"]]
        layout_id = sha256(json.dumps(layout).encode()).hexdigest()[:12]
        shot.update(radial._refresh_windows(temporary, shot))
        shot.update(layout_id=layout_id, skipped_count=len(shot["skipped"]))
        _require(shot["windows"] == 0, f"Q-only record unexpectedly contains a standard MAE window: {shot_id}")
        np.save(temporary / "segments.npy", np.array([(0, 0, len(ticks), first)], dtype=SEGMENTS), allow_pickle=False)
        write_json(temporary / "shot.json", shot)
        directory = staging / "MAST" / "experiment" / "pilot" / layout_id / shot_id
        directory.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(directory)
    return {key: value for key, value in shot.items() if key not in {"source", "fields", "skipped"}} | {
        "directory": directory.relative_to(staging).as_posix(), "radial_fields": 1,
        "mast_q_psi_norm_added": True, "windows_refreshed": True,
    }


def _subset(path, original, candidates, q_dir, provenance, grid, plan_digest):
    scope = {"plan_sha256": plan_digest, "baseline_manifest_sha256": original.digest, "candidates": candidates}
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{path.name}.q-only-", dir=path.parent) as temporary:
            staging = Path(temporary) / path.name
            staging.mkdir()
            records, unsupported = [], []
            for record in original.manifest["shots"]:
                shot = str(record["shot_id"])
                if shot in candidates:
                    recovered = _q_shot(staging, original, record, _file(q_dir, f"{shot}.npz"), provenance[shot], grid)
                    if recovered is None:
                        unsupported.append(shot)
                    else:
                        records.append(recovered)
            ids = [record["shot_id"] for record in records]
            files = [{"path": file.relative_to(staging).as_posix(), "bytes": file.stat().st_size,
                      "sha256": _hash_file(file)} for file in sorted(staging.rglob("*")) if file.is_file()]
            manifest = {**original.manifest, "shots": records, "files": files,
                        "radial_grids": {Q_GRID: grid}, "radial_counts": {Q_GRID: len(records)} if records else {},
                        "mast_q_psi_norm_shots": ids, "q_only_recovery": scope, "unsupported_q_shots": unsupported}
            write_json(staging / "manifest.json", manifest)
            write_json(staging / "PILOT_READY.json", {"dataset_id": path.name, "converted": len(records),
                                                      "manifest_sha256": _hash_file(staging / "manifest.json")})
            _inventory(staging, _disk_contract(staging), CONTROL)
            staging.rename(path)
    contract = _disk_contract(path)
    _inventory(path, contract, CONTROL)
    manifest = json.loads(contract.manifest)
    _require(manifest["q_only_recovery"] == scope and manifest["radial_grids"] == {Q_GRID: grid},
             f"Q-only subset differs from its frozen scope: {path}")
    ids = [str(record["shot_id"]) for record in manifest["shots"]]
    unsupported = manifest["unsupported_q_shots"]
    _require(ids == [shot for shot in candidates if shot not in unsupported]
             and unsupported == [shot for shot in candidates if shot not in ids],
             f"Unexpected q-only subset membership: {path}")
    for record in manifest["shots"]:
        shot = str(record["shot_id"])
        metadata = _read_json(_file(path, f"{record['directory']}/shot.json"))
        _require(record["device"] == "MAST" and record["status"] == "converted" and record["windows"] == 0
                 and len(metadata["fields"]) == 1 and metadata["fields"][0]["path"] == radial.Q_FLUX_PATH
                 and metadata["fields"][0]["radial_grid_id"] == Q_GRID and metadata["fields"][0]["valid_points"] > 0
                 and metadata["fields"][0]["source_metadata"]["bundle_sha256"] == provenance[shot]["extract_sha256"]
                 and metadata["source"]["q_only_recovery"]["baseline_manifest_sha256"] == original.digest,
                 f"Invalid q-only output lineage for {shot}: {path}")
    return contract, manifest


def _check_target(target, original, patch, patch_manifest, *, full_hash=False):
    contract = _disk_contract(target)
    output = json.loads(contract.manifest)
    lineage = output["shot_replacements"][-1]
    changed = {str(record["shot_id"]): record for record in patch_manifest["shots"]}
    expected = [changed.get(str(record["shot_id"]), record) for record in original.manifest["shots"]]
    replaced_paths = {record["directory"] for record in original.manifest["shots"]
                      if str(record["shot_id"]) in changed and "directory" in record}
    expected_files = {name: entry for name, entry in _disk_contract(original.root).entries.items()
                      if PurePosixPath(name).parent.as_posix() not in replaced_paths}
    expected_files.update(patch.entries)
    _require(output["shots"] == expected and contract.entries == expected_files
             and lineage["baseline"]["manifest_sha256"] == original.digest
             and [entry["shot_id"] for entry in lineage["shots"]] == list(changed)
             and all(entry["replacement"]["manifest_sha256"] == patch.digest for entry in lineage["shots"]),
             f"Effective batch does not match the exact q-only replacement: {target}")
    if full_hash:
        _inventory(target, contract, CONTROL)
    return contract.digest


def _batch(baseline, name, spec, output, q_dir, provenance, fixed, plan_digest):
    path = _file(baseline, name)
    candidates = spec["candidates"]
    receipt = _receipt_path(output, name)
    target = _file(output, name)
    proof = {"schema": 1, "batch": name, "baseline_manifest_sha256": spec["manifest_sha256"], "status": "unchanged"}
    effective, digest = path, spec["manifest_sha256"]
    promoted = []
    if candidates:
        original = _open_source(path)
        _require(original.digest == spec["manifest_sha256"], f"Baseline manifest changed: {path}")
        grid = original.manifest["radial_grids"].get(Q_GRID)
        _require(grid is not None and all(grid.get(key) == fixed.get(key) for key in
                                         (grid.keys() | fixed.keys()) - {"fields"}),
                 f"Affected baseline batch lacks the registered q grid: {path}")
        subset = _file(output, f"subsets/{name}")
        patch, patch_manifest = _subset(subset, original, candidates, q_dir, provenance, grid, plan_digest)
        promoted = [record["shot_id"] for record in patch_manifest["shots"]]
    if promoted:
        if receipt.exists():
            effective, digest, evidence = _apply_repair(path, original.manifest, original.digest,
                                                        [_shot_key(record) for record in original.manifest["shots"]],
                                                        {baseline: (output, {name})})
            _require(evidence["status"] == "replaced", f"Existing receipt differs from the verified q-only scope: {receipt}")
            _require(_check_target(target, original, patch, patch_manifest) == digest,
                     f"Existing receipt differs from the exact q-only replacement: {receipt}")
        else:
            existing = target.exists()
            if not existing:
                replace(path, [subset], target, [("MAST", shot) for shot in promoted])
            digest = _check_target(target, original, patch, patch_manifest, full_hash=existing)
            effective = target
            proof.update(status="replaced", replacement_manifest_sha256=digest)
            _atomic_json(receipt, proof, create=True)
    else:
        _require(not target.exists(), f"Unexpected derivative without a verified q-only replacement: {target}")
        if receipt.exists():
            _require(_read_json(receipt) == proof, f"Existing receipt differs from the verified q-only scope: {receipt}")
        else:
            _atomic_json(receipt, proof, create=True)
    return {"path": str(effective), "manifest_sha256": digest, "baseline": str(path),
            "baseline_manifest_sha256": spec["manifest_sha256"], "q_only_candidates": candidates,
            "promoted_shots": promoted, "unsupported_q_shots": [shot for shot in candidates if shot not in promoted],
            "receipt_sha256": _hash_file(receipt), "experiment_shots": spec["shots"]}


def run(baseline, q_dir, grid, output, *, raw_plan=None):
    baseline, q_dir, grid, output = (path.resolve() for path in (baseline, q_dir, grid, output))
    _require(not any(path.is_relative_to(output) or output.is_relative_to(path) for path in (baseline, q_dir, grid.parent)),
             "Use a separate q-only recovery output")
    plan, provenance, fixed = _scope(baseline, q_dir, grid, raw_plan)
    output.mkdir(parents=True, exist_ok=True)
    digest = _digest_json(plan)
    with _locked(output / ".q-only-recovery"):
        plan_file = _file(output, "q-only-plan.json")
        if not plan_file.exists():
            _atomic_json(plan_file, plan, create=True)
        _require(_read_json(plan_file) == plan, f"Q-only recovery plan changed: {plan_file}")
        records = [_batch(baseline, name, spec, output, q_dir, provenance, fixed, digest)
                   for name, spec in sorted(plan["batches"].items())]
        index = {"schema": 1, "plan_sha256": digest, "sources": [record["path"] for record in records],
                 "source_records": records, "experiment_shots": sum(record["experiment_shots"] for record in records)}
        path = _file(output, "index.json")
        if not path.exists():
            _atomic_json(path, index, create=True)
        _require(_read_json(path) == index, f"Q-only source index changed: {path}")
    return {"index": str(path), "batches": len(records),
            "q_only_candidates": sum(len(record["q_only_candidates"]) for record in records),
            "promoted_shots": sum(len(record["promoted_shots"]) for record in records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Completed MAST radial campaign")
    parser.add_argument("--q-dir", type=Path, required=True, help="Exact completed FAIR-MAST q bundle from its radial plan")
    parser.add_argument("--grid-reference", type=Path, required=True)
    parser.add_argument("--raw-plan", type=Path, help="Local alias of the original frozen conversion-plan.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.baseline, args.q_dir, args.grid_reference, args.output, raw_plan=args.raw_plan)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
