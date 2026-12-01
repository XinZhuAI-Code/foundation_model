"""将已验收重试批次及其原始收据发布到当前 EAST 修复路由。"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

from assemble_a100_train_view import _atomic_json
from follow_a100_east_clock_repairs import PLAN, _bound_batches, _plans, _published, _replacement_identity, _shot_keys
from mirror_a100_train_view import HASH, _digest, _file, _locked, _size
from radialize_a100_corpus_batches import _digest_json
from replace_a100_aligned_shots import COPY_FALLBACK
from transfer_a100_aligned_batch import BATCH_NAME, CONTROL, _disk_contract, _inventory


def _batch_name(value):
    if value.isascii() and value.isdecimal() and len(value) <= 5:
        value = f"batch-{int(value):05d}"
    if not BATCH_NAME.fullmatch(value):
        raise argparse.ArgumentTypeError("Use a batch index or batch-NNNNN")
    return value


def _read_plan(root, expected_scope, pinned_sha):
    path = _file(root, PLAN)
    data = path.read_bytes()
    plan, digest = json.loads(data), sha256(data).hexdigest()
    code = plan.get("code_sha256")
    if (pinned_sha is not None and digest != pinned_sha
            or {k: v for k, v in plan.items() if k != "code_sha256"} != expected_scope
            or not isinstance(code, dict) or not code.get("follow_a100_east_clock_repairs.py")
            or any(not isinstance(value, str) or not HASH.fullmatch(value) for value in code.values())):
        raise ValueError(f"Repair plan does not bind the requested EAST campaign or SHA: {path}")
    return plan, digest


def _receipt_identity(name, raw_digest, effective_digest, plan):
    return {"schema": 1, "batch": name, "raw_baseline_manifest_sha256": raw_digest,
            "baseline_manifest_sha256": effective_digest, "plan_sha256": _digest_json(plan),
            "code_sha256": plan["code_sha256"]}


def _old_unresolved(path, expected):
    if _size(path) is None:
        return None
    data = path.read_bytes()
    record = json.loads(data)
    manifest_keys = {"raw_baseline_manifest_sha256", "baseline_manifest_sha256"}
    if record.get("status") != "unresolved" or any(record.get(key) != value for key, value in expected.items()
                                                     if key in record or key not in manifest_keys):
        raise ValueError(f"Old unresolved evidence belongs to another repair scope: {path}")
    return data


def _retain(source, destination, name, digest, size):
    original, target = _file(source, name), _file(destination, name)
    if _size(original) != size:
        raise ValueError(f"Retry payload size changed: {original}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(original, target)
    except OSError as exc:
        if exc.errno not in COPY_FALLBACK:
            raise
        copyfile(original, target)
        if _digest(target) != digest:
            raise ValueError(f"Copied retry payload differs: {target}") from exc
        return False
    return True


def _publish_tree(source, target, contract):
    with TemporaryDirectory(prefix=f".{target.name}.promote-", dir=target.parent) as work:
        staged = Path(work) / target.name
        staged.mkdir()
        entries = [(name, entry.digest, entry.size) for name, entry in contract.entries.items()]
        entries.extend((name, sha256(content).hexdigest(), len(content))
                       for name, content in (("manifest.json", contract.manifest), ("PILOT_READY.json", contract.ready)))
        linked = sum(_retain(source, staged, name, digest, size) for name, digest, size in entries)
        pending = _disk_contract(staged, contract.digest)
        if pending.manifest != contract.manifest or pending.ready != contract.ready:
            raise ValueError(f"Copied retry controls differ: {staged}")
        _inventory(staged, pending, CONTROL)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        staged.rename(target)
    return {"linked": linked, "copied": len(entries) - linked}


def _publish_receipt(path, content):
    with TemporaryDirectory(prefix=f".{path.name}.promote-", dir=path.parent) as work:
        staged = Path(work) / path.name
        with staged.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        if os.name == "nt":
            staged.rename(path)
        else:
            os.link(staged, path)


def _verify_retry_tree(source, name, receipt, manifest, digest, keys, source_plan, radialized):
    tree = _file(source, name)
    reports = receipt["diagnostics"]["conversion"]
    corrected = [("EAST", shot) for shot, report in reports.items() if report["corrected_fields"] > 0]
    updated, updated_digest = _published(tree)
    lineage = updated["shot_replacements"][-1]
    subset_digests = {record["replacement"]["manifest_sha256"] for record in lineage["shots"]}
    if (len(subset_digests) != 1 or not all(HASH.fullmatch(value) for value in subset_digests)
            or lineage["code_sha256"] != source_plan["code_sha256"]["replace_a100_aligned_shots.py"]):
        raise ValueError(f"Retry replacement has invalid subset or implementation lineage: {tree}")
    subset_digest = next(iter(subset_digests))
    subset = _file(source, f".work/{name}/{'radial' if radialized is not None else 'aligned'}")
    if subset.exists():
        subset_manifest, actual = _published(subset)
        if actual != subset_digest or _shot_keys(subset_manifest) != corrected:
            raise ValueError(f"Retry subset differs from replacement lineage: {subset}")
    verified = _replacement_identity(tree, manifest, digest, keys,
                                     expected_subset=subset_digest, corrected=corrected)
    if verified != updated_digest or receipt.get("replacement_manifest_sha256") != verified:
        raise ValueError(f"Retry receipt differs from the replacement manifest: {tree}")
    contract = _disk_contract(tree, verified)
    _inventory(tree, contract, CONTROL)
    return contract


def _promote(name, source, destination, baseline, radialized, raw_plan, radial_plan,
             source_plan, source_plan_sha, destination_plan, destination_plan_sha):
    index = int(name.removeprefix("batch-"))
    raw = _file(baseline, name)
    effective = _file(radialized, name) if radialized is not None else raw
    _, raw_digest, manifest, digest, keys = _bound_batches(raw, effective, index, raw_plan, radial_plan)
    original_receipt = _file(source, f"receipts/{name}.json")
    if _size(original_receipt) is None:
        raise FileNotFoundError(original_receipt)
    content = original_receipt.read_bytes()
    receipt = json.loads(content)
    expected = _receipt_identity(name, raw_digest, digest, source_plan)
    if any(receipt.get(key) != value for key, value in expected.items()) or receipt.get("status") not in {"unchanged", "replaced"}:
        raise ValueError(f"Retry receipt does not bind its exact plan and raw/effective batch: {original_receipt}")

    source_tree, target = _file(source, name), _file(destination, name)
    target_receipt = _file(destination, f"receipts/{name}.json")
    unresolved = _file(destination, f"unresolved/{name}.json")
    journal = _file(destination, f"promotions/{name}.json")
    preserved = _file(destination, f"promotions/{name}.unresolved.json")
    work = _file(destination, f".work/{name}")
    transfer = {"linked": 0, "copied": 0}
    with _locked(work), _locked(target):
        resolved = _size(target_receipt) is not None
        if resolved and target_receipt.read_bytes() != content:
            raise FileExistsError(f"A different repair receipt is already committed: {target_receipt}")
        documented = json.loads(journal.read_bytes()) if _size(journal) is not None else None
        archive_exists = _size(preserved) is not None
        if documented is not None and documented["old_unresolved_sha256"] is None and not archive_exists:
            old_record = None
        else:
            old_record = _old_unresolved(preserved if archive_exists else unresolved,
                                         _receipt_identity(name, raw_digest, digest, destination_plan))
        old_digest = sha256(old_record).hexdigest() if old_record is not None else None
        version = {"schema": 1, "batch": name, "status": receipt["status"],
                   "source_plan_sha256": source_plan_sha, "destination_plan_sha256": destination_plan_sha,
                   "raw_baseline_manifest_sha256": raw_digest, "baseline_manifest_sha256": digest,
                   "receipt_sha256": sha256(content).hexdigest(), "old_unresolved_sha256": old_digest}
        contract = None
        if receipt["status"] == "replaced":
            contract = _verify_retry_tree(source, name, receipt, manifest, digest, keys, source_plan, radialized)
            version["replacement_manifest_sha256"] = contract.digest
            if target.exists():
                existing = _disk_contract(target, contract.digest)
                if existing.manifest != contract.manifest or existing.ready != contract.ready:
                    raise FileExistsError(f"A different replacement already exists: {target}")
                _inventory(target, existing, CONTROL)
            elif resolved:
                raise ValueError(f"Committed replacement receipt has no published tree: {target}")
        elif "replacement_manifest_sha256" in receipt or source_tree.exists() or target.exists():
            raise ValueError(f"Unchanged receipt conflicts with a replacement tree: {name}")

        if documented is not None and (documented != version or not resolved):
            raise ValueError(f"Existing promotion record differs: {journal}")
        if old_record is not None and not archive_exists:
            _publish_receipt(preserved, old_record)
        if contract is not None and not target.exists():
            transfer = _publish_tree(source_tree, target, contract)
        if not resolved:
            _publish_receipt(target_receipt, content)
        if documented is None:
            _atomic_json(journal, version, create=True)
    return {**version, **transfer, "action": "verified" if resolved else "promoted"}


def run(source, destination, baseline, *, batches=(), discover=False, radialized=None, grid_reference=None,
        source_plan_sha256=None, destination_plan_sha256=None):
    source, destination, baseline = (path.resolve(strict=True) for path in (source, destination, baseline))
    radialized = radialized.resolve(strict=True) if radialized is not None else None
    grid = grid_reference.resolve(strict=True) if grid_reference is not None else None
    if (radialized is None) != (grid is None):
        raise ValueError("Use --radialized and --grid-reference together")
    roots = [source, destination, baseline, *([radialized] if radialized is not None else [])]
    if any(left.is_relative_to(right) or right.is_relative_to(left)
           for i, left in enumerate(roots) for right in roots[i + 1:]):
        raise ValueError("Retry, routed repair, baseline and radialized campaigns need separate roots")
    if discover == bool(batches):
        raise ValueError("Select explicit batches or discover ready retry receipts")
    if any(value is not None and not HASH.fullmatch(value) for value in (source_plan_sha256, destination_plan_sha256)):
        raise ValueError("Expected lowercase hexadecimal plan SHA-256 values")

    plan, raw_plan, radial_plan = _plans(baseline, radialized, grid)
    scope = {key: value for key, value in plan.items() if key != "code_sha256"}
    source_plan, source_sha = _read_plan(source, scope, source_plan_sha256)
    destination_plan, destination_sha = _read_plan(destination, scope, destination_plan_sha256)
    names = (sorted(path.stem for path in _file(source, "receipts").glob("batch-*.json")
                    if BATCH_NAME.fullmatch(path.stem)) if discover else [_batch_name(name) for name in batches])
    if len(names) != len(set(names)) or any(int(name.removeprefix("batch-")) >= plan["planned_batches"] for name in names):
        raise ValueError("Requested duplicate or out-of-scope repair batch")
    for directory in ("receipts", "promotions", ".work"):
        _file(destination, directory).mkdir(exist_ok=True)
    reports = []
    for name in names:
        item = _promote(name, source, destination, baseline, radialized, raw_plan, radial_plan,
                        source_plan, source_sha, destination_plan, destination_sha)
        reports.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Versioned retry repair root")
    parser.add_argument("--destination", type=Path, required=True, help="Existing routed repair root")
    parser.add_argument("--baseline", type=Path, required=True, help="Original aligned EAST campaign")
    parser.add_argument("--radialized", type=Path, help="Effective primary EAST radial campaign")
    parser.add_argument("--grid-reference", type=Path, help="Frozen manifest.json for the radial campaign")
    parser.add_argument("--source-plan-sha256")
    parser.add_argument("--destination-plan-sha256")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--batch", action="append", type=_batch_name, default=[])
    selection.add_argument("--discover", action="store_true")
    args = parser.parse_args()
    try:
        results = run(args.source, args.destination, args.baseline, batches=args.batch, discover=args.discover,
                      radialized=args.radialized, grid_reference=args.grid_reference,
                      source_plan_sha256=args.source_plan_sha256, destination_plan_sha256=args.destination_plan_sha256)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps({"promoted": sum(item["action"] == "promoted" for item in results),
                      "verified": sum(item["action"] == "verified" for item in results)}), flush=True)


if __name__ == "__main__":
    main()
