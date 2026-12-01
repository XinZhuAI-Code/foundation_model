"""在新批次中整炮替换指定实验炮，保留基准炮表、网格和来源记录。"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

from mirror_a100_train_view import HASH, _file, _inventory, _locked, _safe_name, _size
from pack_a100_train_view import _group_key, _open_source
from prepare_a100_data import DEVICES, _hash_file, _shot_argument, write_json
from transfer_a100_aligned_batch import BATCH_NAME, CONTROL, MANIFEST, READY, _disk_contract, _summary


SETTINGS = ("dt_s", "psi_grid_shape", "window_lengths", "window_stride_ms", "window_kinds",
            "source_flags", "target_semantics", "radial_flags", "radial_interpolation")
COPY_FALLBACK = {errno.EXDEV, errno.EACCES, errno.EPERM, errno.ENOTSUP, errno.EMLINK, errno.ENOSYS}
SUMMARY_KEYS = ("device", "shot_id", "status", "layout_id", "rows", "first_tick", "field_count", "windows")


def _read_batch(root):
    if root.is_symlink():
        raise ValueError(f"Symbolic input view: {root}")
    source = _open_source(root)
    if source.manifest["dataset_id"] != root.name or source.manifest["status"] != "pilot":
        raise ValueError(f"Expected a published pilot view: {root}")
    records, directories = {}, set()
    for record in source.manifest["shots"]:
        key = _group_key(record)
        if key[0] not in DEVICES or not re.fullmatch(r"[0-9]+", key[1]) or key in records:
            raise ValueError(f"Duplicate or invalid experiment ID in {root}: {key}")
        records[key] = record
        directory = record.get("directory")
        if directory is None:
            if record["status"] == "converted":
                raise ValueError(f"Converted shot has no directory in {root}: {key}")
            continue
        parts = _safe_name(directory).parts
        if (len(parts) != 5 or parts[:2] != (key[0], "experiment") or parts[-1] != key[1]
                or parts[2:4] != (record["split"], record["layout_id"]) or directory in directories):
            raise ValueError(f"Invalid experiment directory in {root}: {directory}")
        directories.add(directory)
    if not records:
        raise ValueError(f"Empty experiment census: {root}")

    files = defaultdict(list)
    for name, entry in source.files.items():
        directory = _safe_name(name).parent.as_posix()
        if (directory not in directories or type(entry["bytes"]) is not int or entry["bytes"] < 0
                or not isinstance(entry["sha256"], str) or not HASH.fullmatch(entry["sha256"])):
            raise ValueError(f"Invalid or unassigned shot payload in {root}: {name}")
        files[directory].append(entry)
    return source, records, files


def _fields(source, record):
    if "directory" not in record:
        return []
    name = f"{record['directory']}/shot.json"
    path = _file(source.root, name)
    source.verified(path)
    shot = json.loads(path.read_bytes())
    fields = shot["fields"]
    if (any(shot[key] != record[key] for key in SUMMARY_KEYS)
            or shot["source"].get("source_kind", "experiment") != "experiment"
            or len(fields) != record["field_count"] or len(fields) != len({field["path"] for field in fields})
            or bool(fields) != (record["status"] == "converted")):
        raise ValueError(f"Shot metadata disagrees with the manifest: {path}")
    return fields


def _check_settings(baseline, replacement):
    for key in SETTINGS:
        if replacement.manifest.get(key) != baseline.manifest.get(key):
            raise ValueError(f"Incompatible {key} in {replacement.root}")
    for name, spec in replacement.manifest.get("devices", {}).items():
        if spec != baseline.manifest.get("devices", {}).get(name):
            raise ValueError(f"Incompatible {name} R/Z grid in {replacement.root}")
    for name, spec in replacement.manifest.get("radial_grids", {}).items():
        original = baseline.manifest.get("radial_grids", {}).get(name, {})
        if any(original.get(key) != spec.get(key) for key in (original.keys() | spec.keys()) - {"fields"}):
            raise ValueError(f"Incompatible radial grid {name} in {replacement.root}")


def _check_replacement(baseline, old, old_fields, source, new, new_fields, allow_unusable, allow_field_loss):
    key = _group_key(old)
    shot = ":".join(key)
    if any(field["kind"] == "psi" for field in new_fields):
        if source.manifest.get("devices", {}).get(key[0]) != baseline.manifest.get("devices", {}).get(key[0]):
            raise ValueError(f"Replacement omits or changes the R/Z grid for {shot}")
    if any(field.get("radial_grid_id") not in baseline.manifest.get("radial_grids", {})
           for field in new_fields if field.get("radial_grid_id")):
        raise ValueError(f"Replacement references an unregistered radial grid for {shot}")
    unusable = new["status"] != "converted" or (old.get("windows", 0) > 0 and new.get("windows", 0) == 0)
    removed = sorted({field["path"] for field in old_fields} - {field["path"] for field in new_fields})
    if unusable and key not in allow_unusable:
        raise ValueError(f"Unusable replacement for {shot}; approve with --allow-unusable {shot}")
    if removed and not unusable and key not in allow_field_loss:
        raise ValueError(f"Replacement drops {shot} fields {removed}; approve with --allow-field-loss {shot}")
    return {"device": key[0], "shot_id": key[1], "replacement": _identity(source),
            "previous_status": old["status"], "replacement_status": new["status"],
            "previous_directory": old.get("directory"), "replacement_directory": new.get("directory"),
            "previous_windows": old.get("windows", 0), "replacement_windows": new.get("windows", 0),
            "removed_fields": removed, "explicit_unusable": unusable,
            "explicit_field_loss": bool(removed and not unusable)}


def _identity(source):
    return {"path": str(source.root), "dataset_id": source.manifest["dataset_id"], "manifest_sha256": source.digest}


def _retain(source, entry, output):
    name = entry["path"]
    source_path, target = _file(source.root, name), _file(output, name)
    if _size(source_path) != entry["bytes"]:
        raise ValueError(f"Missing source or changed payload size: {source_path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source_path, target)
    except OSError as error:
        if error.errno not in COPY_FALLBACK:
            raise
        copyfile(source_path, target)
        if _hash_file(target) != entry["sha256"]:
            raise ValueError(f"Copied payload checksum mismatch: {target}") from error
        return "copied"
    return "linked"


def run(baseline_path, replacement_paths, output, shots, *, allow_unusable=(), allow_field_loss=()):
    """原子发布新批次。显式许可无有效数据的替换时，原炮保留在清单中并采用替换状态。"""
    baseline_path, *replacement_paths, output = [path.parent.resolve() / path.name
                                                  for path in (baseline_path, *replacement_paths, output)]
    input_paths = [baseline_path, *replacement_paths]
    if (len(input_paths) != len(set(input_paths)) or not replacement_paths
            or any(output.is_relative_to(path) or path.is_relative_to(output) for path in input_paths)):
        raise ValueError("Provide distinct, separate input and output views")
    if not BATCH_NAME.fullmatch(output.name):
        raise ValueError("Output name must be batch-NNNNN for the aligned batch transfer contract")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    requested, allow_unusable, allow_field_loss = set(shots), set(allow_unusable), set(allow_field_loss)
    if not requested or len(requested) != len(shots) or (allow_unusable | allow_field_loss) - requested:
        raise ValueError("Select distinct shots and restrict exceptions to explicitly selected IDs")

    baseline, records, baseline_files = _read_batch(baseline_path)
    if requested - records.keys():
        raise ValueError(f"Selected IDs outside the baseline census: {sorted(requested - records.keys())}")
    replacements = {}
    for path in replacement_paths:
        source, replacement, files = _read_batch(path)
        _check_settings(baseline, source)
        for key, record in replacement.items():
            if key in replacements:
                raise ValueError(f"Multiple replacements for {key}")
            replacements[key] = source, record, files
    if requested != replacements.keys():
        raise ValueError(f"Replacement records differ from explicit IDs: missing {sorted(requested - replacements.keys())}, "
                         f"unexpected {sorted(replacements.keys() - requested)}")

    lineage, payload, results, radial = [], [], [], Counter()
    for key, old in records.items():
        source, record, files = replacements.get(key, (baseline, old, baseline_files))
        fields = _fields(source, record)
        if key in replacements:
            lineage.append(_check_replacement(baseline, old, _fields(baseline, old), source, record, fields,
                                              allow_unusable, allow_field_loss))
        radial.update(field["radial_grid_id"] for field in fields if field.get("radial_grid_id"))
        if "directory" in record:
            entries = files[record["directory"]]
            if not entries:
                raise ValueError(f"Missing inventory for {record['directory']}")
            payload.extend((source, entry) for entry in entries)
        results.append(record)

    manifest = {**baseline.manifest, "dataset_id": output.name, "shots": results,
                "created_utc": datetime.now(timezone.utc).isoformat(), "files": [entry for _, entry in payload]}
    if "radial_counts" in manifest:
        manifest["radial_counts"] = radial
    if "mast_q_psi_norm_shots" in manifest:
        manifest["mast_q_psi_norm_shots"] = sorted(
            (str(r["shot_id"]) for r in results if r.get("mast_q_psi_norm_added")), key=int)
    manifest["shot_replacements"] = [*manifest.get("shot_replacements", []), {
        "baseline": _identity(baseline), "shots": lineage, "code_sha256": _hash_file(Path(__file__)),
    }]
    with _locked(output), TemporaryDirectory(prefix=f".{output.name}.replacement-", dir=output.parent) as staging:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        pending = Path(staging) / output.name
        pending.mkdir()
        counts = Counter(_retain(source, entry, pending) for source, entry in payload)
        write_json(pending / MANIFEST, manifest)
        digest = _hash_file(pending / MANIFEST)
        write_json(pending / READY, {"dataset_id": output.name, "manifest_sha256": digest,
                                     "converted": sum(r["status"] == "converted" for r in results)})
        contract = _disk_contract(pending, digest)
        _inventory(pending, contract, CONTROL)
        pending.rename(output)
    return {**_summary(contract, "published"), "shots": len(results), "replaced": len(lineage),
            "linked": counts["linked"], "copied": counts["copied"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--replacement", type=Path, action="append", required=True,
                        help="Published subset view containing only the explicitly selected experiment IDs")
    parser.add_argument("--shot", action="append", type=_shot_argument, required=True)
    parser.add_argument("--allow-unusable", action="append", type=_shot_argument, default=[],
                        help="Accept a nonconverted status or loss of the last window for this shot; preserve its census entry")
    parser.add_argument("--allow-field-loss", action="append", type=_shot_argument, default=[],
                        help="Accept missing baseline fields in this otherwise usable replacement")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.baseline, args.replacement, args.output, args.shot,
                     allow_unusable=args.allow_unusable, allow_field_loss=args.allow_field_loss)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
