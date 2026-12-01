"""从已核验的本地 Da 修复结果原子发布合并路由回执。"""

import argparse
import json
from pathlib import Path

from prepare_a100_east_supplements import SOURCE_SCOPE, _verify
from radialize_a100_corpus_batches import _atomic_json, _campaign_lock, _digest_json
from transfer_a100_aligned_batch import BATCH_NAME, CONTROL, _disk_contract, _inventory
from verify_a100_radial_view import _manifest


BATCH_LIST = "potential-repair-batches.txt"
OUTCOMES = {"corrected", "no_coverage_gain", "no_exact_clock"}


def _read(path):
    if path.is_symlink():
        raise ValueError(f"Symbolic repair metadata path: {path}")
    return json.loads(path.read_bytes())


def _candidate_list(root, names):
    path = root / BATCH_LIST
    expected = ("\n".join(names) + "\n").encode("ascii")
    if path.is_symlink():
        raise ValueError(f"Symbolic candidate batch list: {path}")
    if path.exists():
        if path.read_bytes() != expected:
            raise ValueError(f"Existing candidate batch list differs from the frozen Da scope: {path}")
    else:
        pending = path.with_name(f".{path.name}.partial")
        if pending.is_symlink():
            raise ValueError(f"Symbolic candidate list staging path: {pending}")
        pending.write_bytes(expected)
        pending.replace(path)
    return path


def _candidate_receipt(root, baseline_root, name, selected, scope, source_plan):
    patch = root / ".corrections" / name
    baseline = baseline_root / name
    replacement = root / name
    if any(path.is_symlink() for path in (patch, baseline, replacement)):
        raise ValueError(f"Symbolic batch path in Da repair scope: {name}")
    if not (patch / "PILOT_READY.json").is_file():
        return None, "awaiting_repair_audit"

    original, original_digest = _manifest(baseline)
    expected = [record["shot_id"] for record in original["shots"]]
    membership = original["supplement_batch_input"]
    if (original["source_scope"] != SOURCE_SCOPE or membership["plan_sha256"] != source_plan
            or any(record["device"] != "EAST" for record in original["shots"])
            or len(expected) != len(set(expected)) or [shot for shot in expected if shot in selected] != selected):
        raise ValueError(f"Baseline batch differs from the frozen Da repair scope: {baseline}")

    corrected, patch_digest = _manifest(patch)
    audits = corrected["da_recovery_outcomes"]
    repaired = [item["shot_id"] for item in audits if item["status"] == "corrected"]
    if (corrected["da_recovery_input"] != {"plan_sha256": scope, "baseline_sha256": original_digest}
            or corrected["supplement_batch_input"] != membership
            or [item["shot_id"] for item in audits] != selected
            or any(item["status"] not in OUTCOMES for item in audits)
            or [record["shot_id"] for record in corrected["shots"]] != repaired):
        raise ValueError(f"Correction audit differs from the frozen Da repair scope: {patch}")
    _inventory(patch, _disk_contract(patch, patch_digest), CONTROL)
    if any(item["status"] == "no_exact_clock" for item in audits):
        return None, "unmatched_native_clock"

    receipt = {"schema": 1, "batch": name, "baseline_manifest_sha256": original_digest}
    if not repaired:
        if replacement.exists():
            raise ValueError(f"Replacement exists for a batch without corrected shots: {replacement}")
        _verify(baseline, expected, membership, True)
        return {**receipt, "status": "unchanged"}, None
    if not (replacement / "PILOT_READY.json").is_file():
        return None, "awaiting_verified_replacement"
    _, digest = _verify(replacement, expected, membership, True)
    result, _ = _manifest(replacement)
    lineage = result["shot_replacements"][-1]
    if (lineage["baseline"]["manifest_sha256"] != original_digest
            or [item["shot_id"] for item in lineage["shots"]] != repaired
            or any(item["replacement"]["manifest_sha256"] != patch_digest for item in lineage["shots"])):
        raise ValueError(f"Replacement lineage differs from the audited Da patch: {replacement}")
    return {**receipt, "status": "replaced", "replacement_manifest_sha256": digest}, None


def run(root):
    scope = _read(root / "da-recovery-plan.json")
    selected = scope["selected"]
    baseline = Path(scope["baseline_campaign"])
    plan = _read(root / "conversion-plan.json")
    source_plan = _digest_json(plan)
    if (scope["schema"] != 1 or source_plan != scope["baseline_plan_sha256"]
            or plan != _read(baseline / "conversion-plan.json") or not selected
            or any(not BATCH_NAME.fullmatch(name) or not shots or len(shots) != len(set(shots))
                   for name, shots in selected.items())):
        raise ValueError("Da recovery plan or its candidate scope does not match the baseline")
    names = sorted(selected)
    receipts = root / "receipts"
    if receipts.is_symlink() or (root / ".corrections").is_symlink():
        raise ValueError("Receipt and correction directories must be regular directories")
    receipts.mkdir(exist_ok=True)
    published, pending = {}, {}
    with _campaign_lock(receipts):
        batch_list = _candidate_list(root, names)
        scope_digest = _digest_json(scope)
        for name in names:
            path = receipts / f"{name}.json"
            if path.is_symlink() or path.with_name(f".{path.name}.partial").is_symlink():
                raise ValueError(f"Symbolic receipt path: {path}")
            receipt, reason = _candidate_receipt(root, baseline, name, selected[name], scope_digest, source_plan)
            if path.exists():
                if receipt != _read(path):
                    raise ValueError(f"Existing receipt differs from the verified Da audit: {path}")
            elif receipt is not None:
                _atomic_json(path, receipt)
            if receipt is None:
                pending[name] = reason
            else:
                published[name] = receipt["status"]
    result = {"candidate_batches": len(names), "candidate_batch_list": str(batch_list), "receipts": published,
              "pending": pending}
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.repair_root.resolve())


if __name__ == "__main__":
    main()
