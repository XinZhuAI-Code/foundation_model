"""用训练归一化和读取验收证据封存完整候选训练视图。"""

import argparse
from collections import Counter
from errno import EACCES, ENOTSUP, EPERM, EXDEV
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from benchmark_a100_train_io import KINDS
from fit_a100_normalization import UNIT_FLOORS, _field_key
from mirror_a100_train_view import BATCH, CONTROL, HASH, _file, _locked, _safe_name, _size
from pack_a100_train_view import READY
from prepare_a100_data import DEVICES, WINDOW_LENGTHS, _hash_file, write_json
import verify_a100_packed_view as verifier


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _absolute(path):
    _require(".." not in Path(path).parts, f"Parent traversal: {path}")
    absolute = Path(os.path.abspath(path))
    _require(absolute == absolute.resolve(), f"Symbolic link or path redirection: {absolute}")
    return absolute


def _read_document(path):
    path = _absolute(path)
    _require(_size(path) is not None, f"Missing JSON evidence: {path}")
    data = path.read_bytes()
    return data, json.loads(data)


def _candidate(source):
    _, ready = _read_document(source / READY)
    data, manifest = _read_document(source / "manifest.json")
    digest = sha256(data).hexdigest()
    _require(manifest["format"] == "packed_train_view_v1" and manifest["status"] == ready["status"] == "candidate"
             and manifest["dataset_id"] == ready["dataset_id"] and ready["manifest_sha256"] == digest
             and manifest.get("experiment_coverage", {}).get("mode") == "complete"
             and manifest.get("normalization") is None,
             "Expected a complete frozen candidate with its matching READY")
    return manifest, {"dataset_id": manifest["dataset_id"], "manifest_sha256": digest}


def _inventory(source, manifest):
    reserved = CONTROL | {BATCH, "normalization.json", "acceptance"}
    names, normalized = set(), set()
    for entry in manifest["files"]:
        name, size, checksum = entry["path"], entry["bytes"], entry["sha256"]
        path = _safe_name(name)
        key = os.path.normcase(name)
        _require(path.parts[0] not in reserved and key not in normalized and type(size) is int and size >= 0
                 and isinstance(checksum, str) and HASH.fullmatch(checksum),
                 f"Invalid or reserved candidate file: {name}")
        normalized.add(key)
        names.add(name)
    _require({"shots.jsonl", "rejected_shots.jsonl", "split_assignments.json"} <= names,
             "Candidate inventory does not include its shot tables and frozen split")

    def onerror(exc):
        raise exc

    allowed = names | CONTROL
    count = 0
    for directory, dirs, files in os.walk(source, followlinks=False, onerror=onerror):
        root = Path(directory)
        for name in dirs:
            _file(root, name)
        for name in files:
            path = root / name
            _require(path.relative_to(source).as_posix() in allowed and _size(path) is not None,
                     f"Unexpected candidate payload: {path}")
            count += 1
    _require(count == len(names) + len(CONTROL), "Candidate inventory is incomplete")
    return names


def _training_counts(source, names, shared):
    fitted, shared_mast, fallback = Counter(), Counter(), Counter()
    with (source / "shots.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            shot = json.loads(line)
            if shot["split"] != "train":
                continue
            shard = _safe_name(shot["directory"])
            metadata = _safe_name(shot["source_metadata"])
            name = (shard / metadata).as_posix()
            _require(name in names, f"Missing shot metadata from candidate inventory: {name}")
            with _file(source, name).open(encoding="utf-8") as payload:
                fields = json.load(payload)["fields"]
            for field in fields:
                count = field["valid_points"]
                _require(type(count) is int and count >= 0, f"Invalid training valid-point count: {name}")
                if count == 0:
                    continue
                key = _field_key(shot["device"], field, shared)
                if key[0] == "source":
                    fitted[key] += count
                elif shot["device"] == "MAST":
                    shared_mast[key] += count
                else:
                    fallback[key, _field_key(shot["device"], field, ())] += count
    fitted.update(shared_mast)
    for (shared_key, source_key), count in fallback.items():
        if shared_key not in shared_mast:
            fitted[source_key] += count
    return fitted


def _finite(value):
    return type(value) in {int, float} and math.isfinite(value)


def _match_identity(report, identity):
    return all(report.get(key) == value for key, value in identity.items())


def _normalization(source, path, names, identity):
    data, report = _read_document(path)
    limit = report["sample_limit"]
    shared = report["shared_ids_allowlist"]
    _require(_match_identity(report, identity) and report["split"] == "train"
             and report["sampling"] == "uniform_without_replacement_over_valid_points"
             and report["sampling_order"] == "shot_id_then_source_path"
             and report["shared_fit_device"] == "MAST" and type(limit) is int and limit > 0
             and isinstance(shared, list) and all(isinstance(item, str) and item for item in shared)
             and len(set(shared)) == len(shared),
             "Normalization is not a train-only fit of the candidate")
    expected = _training_counts(source, names, frozenset(shared))
    seen = set()
    for item in report["entries"]:
        key = tuple(item["key"])
        count = item["valid_points"]
        _require(key in expected and key not in seen and type(count) is int and count == expected[key]
                 and type(item["sampled_points"]) is int and item["sampled_points"] == min(count, limit),
                 f"Invalid normalization key or fitted count: {key}")
        low, center, high, scale, floor = (item[k] for k in ("q25", "center", "q75", "scale", "scale_floor"))
        _require(all(map(_finite, (low, center, high, scale, floor))) and low <= center <= high,
                 f"Invalid normalization quantiles: {key}")
        unit = key[-2].replace(" ", "")
        expected_floor = UNIT_FLOORS.get(unit, max(1e-9, abs(center) * 1e-6))
        basis = "unit_engineering_floor" if unit in UNIT_FLOORS else "relative_numeric_floor_pending_engineering_review"
        _require(floor == expected_floor and item["floor_basis"] == basis
                 and scale == max(floor, (high - low) / 1.349),
                 f"Normalization scale is inconsistent with its IQR and floor: {key}")
        seen.add(key)
    _require(expected and seen == expected.keys(), "Normalization does not cover all eligible training keys")
    return data, len(seen)


def _io_report(path, identity):
    data, report = _read_document(path)
    devices = report["devices"]
    _require(_match_identity(report, identity) and report["kind"] in KINDS
             and type(report["window_length"]) is int and report["window_length"] in WINDOW_LENGTHS
             and report["split"] in {"train", "val", "test"} and report["source_kind"] in {"experiment", "simulation"}
             and isinstance(devices, list) and devices and all(isinstance(device, str) for device in devices)
             and len(set(devices)) == len(devices) and set(devices) <= DEVICES
             and isinstance(report["window_sequence_sha256"], str)
             and HASH.fullmatch(report["window_sequence_sha256"])
             and all(type(report[k]) is int and report[k] > 0
                     for k in ("batch_size", "workers", "samples_requested", "available_windows", "sampled_shards")),
             f"Invalid benchmark or benchmark refers to a different candidate: {path}")
    for name in ("first", "replay"):
        measurement = report[name]
        _require(all(type(measurement[k]) is int and measurement[k] > 0
                     for k in ("samples", "batches", "materialized_bytes"))
                 and measurement["samples"] == min(report["samples_requested"], report["available_windows"])
                 and measurement["batches"] == (measurement["samples"] - 1) // report["batch_size"] + 1
                 and all(_finite(measurement[k]) and measurement[k] > 0
                         for k in ("wall_s", "samples_per_s"))
                 and _finite(measurement["p95_batch_wait_ms"]) and measurement["p95_batch_wait_ms"] >= 0,
                 f"Invalid {name} I/O measurements: {path}")
    _require(report["first"]["materialized_bytes"] == report["replay"]["materialized_bytes"],
             f"Benchmark replay read a different amount of data: {path}")
    return data, {key: report[key] for key in
                  ("source_kind", "split", "devices", "kind", "window_length", "workers", "window_sequence_sha256")}


def _attach(staging, name, data):
    path = _file(staging, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    return {"path": name, "bytes": len(data), "sha256": sha256(data).hexdigest()}


def _attach_artifact(staging, root, identity):
    root = _absolute(root)
    manifest_path = _file(root, "manifest.json")
    data = manifest_path.read_bytes()
    report = json.loads(data)
    _require(_match_identity(report, identity), f"Artifact belongs to another training view: {root}")
    label = report["format"]
    _require(isinstance(label, str) and _safe_name(label).name == label, f"Invalid data artifact format: {root}")
    prefix = f"evidence/{label}"
    entries = {entry["path"]: entry for entry in report["files"]}
    _require(entries and len(entries) == len(report["files"]) and "manifest.json" not in entries,
             f"Invalid artifact inventory: {root}")
    actual = set()
    for path in root.rglob("*"):
        _require(not path.is_symlink(), f"Symbolic artifact path: {path}")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    _require(actual == entries.keys() | {"manifest.json"}, f"Artifact inventory differs: {root}")
    attached = []
    for name, entry in entries.items():
        source = _file(root, name)
        _require(type(entry["bytes"]) is int and entry["bytes"] >= 0 and HASH.fullmatch(entry["sha256"])
                 and _size(source) == entry["bytes"] and _hash_file(source) == entry["sha256"],
                 f"Artifact payload checksum mismatch: {source}")
        relative = f"{prefix}/{name}"
        target = _file(staging, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError as error:
            if error.errno not in {EACCES, ENOTSUP, EPERM, EXDEV}:
                raise
            copyfile(source, target)
            _require(_hash_file(target) == entry["sha256"], f"Artifact copy checksum mismatch: {target}")
        attached.append({"path": relative, "bytes": entry["bytes"], "sha256": entry["sha256"]})
    header = _attach(staging, f"{prefix}/manifest.json", data)
    return {"format": label, **header, "files": len(attached)}, [header, *attached]


def seal(candidate, normalization, io_reports, output, *, artifacts=(), hash_workers=1, shard_workers=1):
    _require(all(type(count) is int and count > 0 for count in (hash_workers, shard_workers)),
             "Expected positive hash and shard worker counts")
    candidate = _absolute(candidate)
    output = _absolute(output)
    _require(not output.is_relative_to(candidate) and not candidate.is_relative_to(output),
             "Candidate and sealed version must use separate directories")
    if output.exists():
        raise FileExistsError(output)
    _require(_safe_name(output.name).name == output.name, f"Invalid output dataset ID: {output.name}")
    manifest, identity = _candidate(candidate)
    names = _inventory(candidate, manifest)
    fit, key_count = _normalization(candidate, normalization, names, identity)
    measurements = [_io_report(path, identity) for path in io_reports]
    _require(measurements and len({sha256(data).digest() for data, _ in measurements}) == len(measurements),
             "Provide at least one distinct candidate-bound I/O report")
    output.parent.mkdir(parents=True, exist_ok=True)
    _require(candidate.stat().st_dev == output.parent.stat().st_dev,
             "Sealing requires a same-filesystem hardlink; use the mirror tool for a second mount")
    del names
    with _locked(output), TemporaryDirectory(prefix=f".{output.name}.seal-", dir=output.parent) as temporary:
        if output.exists():
            raise FileExistsError(output)
        staging = Path(temporary) / "payload"
        # 私有临时目录保护未发布内容，正式根目录沿用 GPFS 的默认权限和 ACL。
        staging.mkdir()
        directories = set()
        for entry in manifest["files"]:
            name = entry["path"]
            source, target = _file(candidate, name), _file(staging, name)
            _require(_size(source) == entry["bytes"], f"Candidate payload size changed: {source}")
            if target.parent not in directories:
                target.parent.mkdir(parents=True, exist_ok=True)
                directories.add(target.parent)
            os.link(source, target)
        norm_entry = _attach(staging, "normalization.json", fit)
        manifest["files"].append(norm_entry)
        io_entries = []
        for number, (data, summary) in enumerate(measurements, 1):
            entry = _attach(staging, f"acceptance/io-{number:03d}.json", data)
            manifest["files"].append(entry)
            io_entries.append({**entry, **summary})
        data_artifacts = []
        for artifact in artifacts:
            report, files = _attach_artifact(staging, artifact, identity)
            data_artifacts.append(report)
            manifest["files"].extend(files)
        manifest.update(
            dataset_id=output.name, status="ready", sealed_from=identity,
            normalization={**norm_entry, "fitted_keys": key_count, "fit_split": "train"},
            io_acceptance=io_entries, logical_bytes=sum(entry["bytes"] for entry in manifest["files"]),
            seal_code_sha256=_hash_file(Path(__file__)),
        )
        if data_artifacts:
            manifest["data_artifacts"] = data_artifacts
        path = staging / "manifest.json"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        digest = _hash_file(path)
        write_json(staging / READY, {"dataset_id": output.name, "status": "ready", "manifest_sha256": digest})
        del manifest
        verified = verifier.run(staging, full_hash=True, hash_workers=hash_workers, shard_workers=shard_workers)
        _require(verified["manifest_sha256"] == digest, "Verified manifest differs from sealed version")
        staging.rename(output)
    return {**verified, "output": str(output), "normalization_keys": key_count, "io_reports": len(io_entries)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--io-report", type=Path, required=True, action="append")
    parser.add_argument("--evidence-artifact", type=Path, action="append", default=[])
    parser.add_argument("--hash-workers", type=int, default=1, help="Concurrent sealed payload SHA-256 checks")
    parser.add_argument("--shard-workers", type=int, default=1, help="Concurrent sealed shard structure checks")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = seal(args.candidate, args.normalization, args.io_report, args.output, artifacts=args.evidence_artifact,
                  hash_workers=args.hash_workers, shard_workers=args.shard_workers)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
