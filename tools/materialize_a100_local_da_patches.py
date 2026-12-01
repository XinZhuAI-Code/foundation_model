"""核验上传的 EAST Da 炮级补丁，在 GPFS 原批次上原子组装修复版本。"""

import argparse
from contextlib import ExitStack
import errno
import json
import math
from pathlib import Path, PurePosixPath
from time import sleep

from assemble_a100_train_view import _atomic_json
from follow_a100_east_merged_batches import REPLACEMENT_FIELDS, _batch_list, _receipt_path, _take_lock
from mirror_a100_train_view import HASH, _file, _locked, _require
from prepare_a100_east_supplements import SOURCE_SCOPE
from radialize_a100_corpus_batches import _digest_json, _json
from replace_a100_aligned_shots import run as replace
from transfer_a100_aligned_batch import CONTROL, READY, _disk_contract, _inventory
from verify_a100_radial_view import _shot_key


def _inputs(baseline, repair_plan, batch_list):
    original = _json(_file(baseline, "conversion-plan.json"))
    plan = _json(repair_plan)
    original_digest = _digest_json(original)
    archives = original["archive_shot_counts"]
    size, shots = original["batch_size"], original["shots"]
    _require(original["device"] == "EAST" and original["source_scope"] == SOURCE_SCOPE
             and archives.get("Da", 0) > 0 and all(not count for name, count in archives.items() if name != "Da")
             and type(size) is int and size > 0 and type(shots) is int and shots > 0,
             "Expected the original frozen Da-only conversion campaign")
    selected = plan["selected"]
    names, _ = _batch_list(batch_list, selected)
    _require(plan["schema"] == 1 and plan["baseline_plan_sha256"] == original_digest
             and names and names == selected.keys(),
             "The batch list and original conversion plan must match the frozen Da repair plan")
    counts = {f"batch-{index:05d}": min(size, shots - first)
              for index, first in enumerate(range(0, shots, size))}
    _require(names <= counts.keys()
             and all(ids and len(set(ids)) == len(ids) and all(shot.isascii() and shot.isdecimal() for shot in ids)
                     for ids in selected.values()),
             "The repair plan contains invalid batches or duplicate shot IDs")
    return original_digest, _digest_json(plan), selected, counts


def _baseline(path, plan_digest, expected, selected):
    contract = _disk_contract(path)
    manifest = json.loads(contract.manifest)
    keys = [_shot_key(record) for record in manifest["shots"]]
    _require(contract.status == "pilot" and manifest["source_scope"] == SOURCE_SCOPE
             and manifest["supplement_batch_input"]["plan_sha256"] == plan_digest
             and len(keys) == len(set(keys)) == expected and all(device == "EAST" for device, _ in keys)
             and [shot for _, shot in keys if shot in set(selected)] == selected,
             f"Original Da batch differs from its frozen census: {path}")
    return contract, manifest


def _patch(path, baseline, manifest, plan_digest, selected):
    contract = _disk_contract(path)
    patch = json.loads(contract.manifest)
    outcomes = patch["da_recovery_outcomes"]
    repaired = [entry["shot_id"] for entry in outcomes if entry["status"] == "corrected"]
    _require(contract.status == "pilot" and patch["source_scope"] == SOURCE_SCOPE
             and patch["supplement_batch_input"] == manifest["supplement_batch_input"]
             and patch["da_recovery_input"] == {"plan_sha256": plan_digest, "baseline_sha256": baseline.digest}
             and [entry["shot_id"] for entry in outcomes] == selected
             and all(entry["status"] in {"corrected", "no_exact_clock", "no_coverage_gain"} for entry in outcomes)
             and all(entry["clock"]["applied"] is True and entry["clock"]["status"] == "verified"
                     for entry in outcomes if entry["status"] == "corrected")
             and repaired and [_shot_key(record) for record in patch["shots"]] == [("EAST", shot) for shot in repaired]
             and all(record["status"] == "converted" for record in patch["shots"]),
             f"Uploaded patch does not match the frozen baseline and selected shots: {path}")
    _inventory(path, contract, CONTROL)
    return contract, patch, repaired


def _target(path, baseline, original, selected, *, patch_data=None, expected_digest=None):
    contract = _disk_contract(path, expected_digest)
    manifest = json.loads(contract.manifest)
    history = manifest.get("shot_replacements", [])
    _require(history and history[:-1] == original.get("shot_replacements", [])
             and all(manifest.get(key) == original.get(key) for key in
                     (manifest.keys() | original.keys()) - REPLACEMENT_FIELDS),
             f"Target does not preserve the original Da manifest and replacement history: {path}")
    lineage = history[-1]
    repaired = [entry["shot_id"] for entry in lineage["shots"]]
    patched = set(repaired)
    patch_digests = {entry["replacement"]["manifest_sha256"] for entry in lineage["shots"]}
    _require(lineage["baseline"]["dataset_id"] == baseline.dataset_id
             and lineage["baseline"]["manifest_sha256"] == baseline.digest
             and repaired and repaired == [shot for shot in selected if shot in patched]
             and all(entry["device"] == "EAST" and entry["replacement"]["dataset_id"] == path.name
                     for entry in lineage["shots"])
             and len(patch_digests) == 1 and all(HASH.fullmatch(digest) for digest in patch_digests)
             and [_shot_key(record) for record in manifest["shots"]] == [_shot_key(record) for record in original["shots"]]
             and all(before == after for before, after in zip(original["shots"], manifest["shots"], strict=True)
                     if before["shot_id"] not in patched),
             f"Target shot lineage differs from the original Da batch: {path}")
    if patch_data is not None:
        patch, patch_manifest, expected = patch_data
        _require(patch_digests == {patch.digest} and repaired == expected,
                 f"Existing target was built from a different Da patch: {path}")
        patch_records = {record["shot_id"]: record for record in patch_manifest["shots"]}
        expected_records = [patch_records.get(record["shot_id"], record) for record in original["shots"]]
        dropped = {record["directory"] for record in original["shots"]
                   if record["shot_id"] in patched and "directory" in record}
        expected_files = {name: entry for name, entry in baseline.entries.items()
                          if PurePosixPath(name).parent.as_posix() not in dropped}
        expected_files.update(patch.entries)
        _require(manifest["shots"] == expected_records and contract.entries == expected_files,
                 f"Target inventory differs from the exact original-plus-patch files: {path}")
    return contract, repaired


def _existing_receipt(path, target, baseline, manifest, selected):
    receipt = _json(path)
    _require(receipt.get("schema") == 1 and receipt.get("batch") == target.name
             and receipt.get("status") == "replaced" and receipt.get("baseline_manifest_sha256") == baseline.digest
             and isinstance(receipt.get("replacement_manifest_sha256"), str)
             and HASH.fullmatch(receipt["replacement_manifest_sha256"]),
             f"Existing Da repair receipt differs from the frozen original: {path}")
    contract, repaired = _target(target, baseline, manifest, selected,
                                 expected_digest=receipt["replacement_manifest_sha256"])
    return {"batch": target.name, "action": "reused", "replacement_manifest_sha256": contract.digest,
            "repaired_shots": repaired}


def _materialize(baseline_path, patch_path, target, receipt, baseline_plan, patch_plan, selected, expected):
    name = target.name
    if not (baseline_path / READY).is_file():
        return {"batch": name, "action": "awaiting_baseline"}
    if not receipt.exists() and not (patch_path / READY).is_file():
        return {"batch": name, "action": "awaiting_patch"}
    with ExitStack() as lock:
        if not _take_lock(lock, _locked(target.parent / ".patch-claims" / name)):
            return {"batch": name, "action": "busy"}
        baseline, manifest = _baseline(baseline_path, baseline_plan, expected, selected)
        if receipt.exists():
            return _existing_receipt(receipt, target, baseline, manifest, selected)
        patch_data = _patch(patch_path, baseline, manifest, patch_plan, selected)
        action = "recovered_receipt"
        try:
            if not target.exists():
                replace(baseline_path, [patch_path], target, [("EAST", shot) for shot in patch_data[2]])
                action = "materialized"
        except FileExistsError:
            if not target.exists():
                raise
        except OSError as error:
            if error.filename is not None or error.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            return {"batch": name, "action": "busy"}
        try:
            contract, repaired = _target(target, baseline, manifest, selected, patch_data=patch_data)
            if action == "recovered_receipt":
                _inventory(target, contract, CONTROL)
        except (OSError, ValueError, KeyError) as error:
            if action == "materialized":
                raise
            return {"batch": name, "action": "target_conflict", "reason": str(error)}
        payload = {"schema": 1, "batch": name, "baseline_manifest_sha256": baseline.digest, "status": "replaced",
                   "replacement_manifest_sha256": contract.digest}
        try:
            _atomic_json(receipt, payload, create=True)
        except FileExistsError:
            return _existing_receipt(receipt, target, baseline, manifest, selected)
        return {"batch": name, "action": action, "replacement_manifest_sha256": contract.digest,
                "patch_manifest_sha256": patch_data[0].digest, "repaired_shots": repaired}


def run(baseline, patches, repair_root, batch_list, *, repair_plan=None, follow=False, poll_seconds=15):
    _require(math.isfinite(poll_seconds) and poll_seconds > 0, "Polling interval must be positive")
    baseline, patches, repair_root = (path.resolve() for path in (baseline, patches, repair_root))
    _require(not any(path.is_relative_to(baseline) or baseline.is_relative_to(path) for path in (patches, repair_root))
             and not repair_root.is_relative_to(patches),
             "Use separate baseline, uploaded patch and effective output paths")
    repair_plan = repair_root / "da-recovery-plan.json" if repair_plan is None else repair_plan.resolve()
    original, patch_plan, selected, counts = _inputs(baseline, repair_plan, batch_list)
    repair_root.mkdir(parents=True, exist_ok=True)
    state, done, conflicts = {}, {}, {}
    while True:
        remaining = selected.keys() - done.keys() - conflicts.keys()
        for name in sorted(remaining):
            result = _materialize(_file(baseline, name), _file(patches, name), _file(repair_root, name),
                                  _receipt_path(repair_root, name), original, patch_plan, selected[name], counts[name])
            if result != state.get(name):
                print(json.dumps(result, ensure_ascii=False), flush=True)
            state[name] = result
            action = result["action"]
            if action in {"reused", "materialized", "recovered_receipt"}:
                done[name] = result
            elif action == "target_conflict":
                conflicts[name] = result["reason"]
        pending = selected.keys() - done.keys() - conflicts.keys()
        if not pending or not follow:
            break
        sleep(poll_seconds)
    summary = {"repair_plan_sha256": patch_plan, "planned_batches": len(selected), "complete_batches": len(done),
               "materialized": sum(item["action"] == "materialized" for item in done.values()),
               "recovered_receipts": sum(item["action"] == "recovered_receipt" for item in done.values()),
               "reused": sum(item["action"] == "reused" for item in done.values()),
               "pending_batches": sorted(pending), "conflicts": conflicts}
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-campaign", type=Path, required=True)
    parser.add_argument("--patch-root", type=Path, required=True)
    parser.add_argument("--repair-root", type=Path, required=True)
    parser.add_argument("--batch-list", type=Path, required=True)
    parser.add_argument("--repair-plan", type=Path, help="Defaults to da-recovery-plan.json in the repair root")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=15)
    args = parser.parse_args()
    try:
        result = run(args.baseline_campaign, args.patch_root, args.repair_root, args.batch_list,
                     repair_plan=args.repair_plan, follow=args.follow, poll_seconds=args.poll_seconds)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if result["conflicts"]:
        parser.exit(1, "One or more existing targets need manual inspection.\n")


if __name__ == "__main__":
    main()
