"""冻结整炮划分，逐批打包，再合成同一候选训练视图。"""

import argparse
from collections import Counter
import errno
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

import pack_a100_train_view as packing
import verify_a100_packed_view as verifier
from pack_a100_train_view import (
    FROZEN_SPLIT_FORMAT, READY, SPLIT_ALGORITHM, SPLIT_SEED, _group_key, _json_bytes,
    _read_json, _read_split, _splits, _under,
)
from prepare_a100_data import _hash_file, _shot_argument, write_json


SCALAR_SETTINGS = ("dt_s", "psi_grid_shape", "window_lengths", "window_stride_ms", "window_kinds",
                   "source_flags", "radial_flags", "target_semantics")


def _shot_keys(data, path):
    shots = [_shot_argument(line.strip()) for line in data.decode("utf-8-sig").splitlines() if line.strip()]
    if not shots or len(set(shots)) != len(shots):
        raise ValueError(f"Empty or duplicated experiment census: {path}")
    return shots


def _atomic_json(path, data, *, create=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix=f".{path.name}.partial-", dir=path.parent))
    pending = work / path.name
    write_json(pending, data)
    try:
        if create and os.name != "nt":
            os.link(pending, path)
        elif create:
            pending.rename(path)
        else:
            os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
        work.rmdir()


def freeze_split(shot_list, output, seed):
    if output.exists():
        raise FileExistsError(output)
    data = shot_list.read_bytes()
    shots = _shot_keys(data, shot_list)
    assignments = _splits([{"device": device, "shot_id": shot} for device, shot in shots], seed)
    plan = {"format": FROZEN_SPLIT_FORMAT, "algorithm": SPLIT_ALGORITHM, "seed": seed,
            "shot_list_sha256": sha256(data).hexdigest(),
            "assignments": [{"device": device, "shot_id": shot, "split": split}
                            for (device, shot), split in sorted(assignments.items())]}
    _atomic_json(output, plan, create=True)
    print(json.dumps({"split_manifest": str(output), "sha256": _hash_file(output),
                      "shots": len(shots)}), flush=True)


def _sources(paths, roots):
    discovered = list(paths)
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)
        discovered.extend(p for p in sorted(root.glob("batch-*")) if (p / "PILOT_READY.json").is_file())
    sources = sorted(p.resolve() for p in discovered)
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Provide distinct ready experiment batches or simulation views")
    return sources


def _part_paths(staging, digest, split_hash):
    key = f"{split_hash[:24]}-{digest[:24]}"
    return staging / "parts" / key, staging / "verification" / f"{key}.json"


def _source_header(path):
    ready = _read_json(path / "PILOT_READY.json")
    digest = _hash_file(path / "manifest.json")
    if digest != ready["manifest_sha256"]:
        raise ValueError(f"Unverified source manifest: {path}")
    return {"dataset_id": ready["dataset_id"], "manifest_sha256": digest}


def _read_part(part, source, split_hash, target_bytes):
    ready = _read_json(part / READY)
    path = part / "manifest.json"
    digest = _hash_file(path)
    packed = _read_json(path)
    if (ready["manifest_sha256"] != digest or ready["dataset_id"] != part.name
            or packed["dataset_id"] != part.name or ready["status"] != "candidate"
            or packed["status"] != "candidate" or packed["format"] != "packed_train_view_v1"
            or packed["source"] != source or packed["split_manifest_sha256"] != split_hash
            or packed["target_shard_bytes"] != target_bytes
            or packed["code_sha256"] != _hash_file(Path(packing.__file__))):
        raise ValueError(f"Staged part differs from current source or packing rules: {part}")
    return packed, digest


def _receipt(source, packed_digest, split_hash):
    return {"source": source, "manifest_sha256": packed_digest, "split_manifest_sha256": split_hash,
            "verifier_sha256": _hash_file(Path(verifier.__file__))}


def stage(sources, split_manifest, staging, target_mib):
    _, _, split_hash = _read_split(split_manifest)
    target_bytes = int(target_mib * 1024 * 1024)
    for path in sources:
        source = _source_header(path)
        part, receipt_path = _part_paths(staging, source["manifest_sha256"], split_hash)
        if not part.exists():
            packing.run(path, part, target_mib=target_mib, split_manifest=split_manifest)
        _, packed_hash = _read_part(part, source, split_hash, target_bytes)
        receipt = _receipt(source, packed_hash, split_hash)
        if not receipt_path.exists() or _read_json(receipt_path) != receipt:
            verifier.run(part, source=path, split_manifest=split_manifest)
            _atomic_json(receipt_path, receipt)
        print(json.dumps({"part": str(part), "source": source, "verified": True}), flush=True)


def _merge_settings(target, manifest, path):
    for key in SCALAR_SETTINGS:
        if key in manifest and target.setdefault(key, manifest[key]) != manifest[key]:
            raise ValueError(f"Conflicting {key} in {path}")
    for name, spec in manifest.get("devices", {}).items():
        if target.setdefault("devices", {}).setdefault(name, spec) != spec:
            raise ValueError(f"Conflicting R/Z grid for {name} in {path}")
    for name, spec in manifest.get("radial_grids", {}).items():
        existing = target.setdefault("radial_grids", {}).setdefault(name, dict(spec))
        if any(existing.get(key) != spec.get(key) for key in (existing.keys() | spec.keys()) - {"fields"}):
            raise ValueError(f"Conflicting radial grid for {name} in {path}")
        existing["fields"] = sorted(set(existing["fields"]) | set(spec["fields"]))


def _lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream)


def _link_files(part, destination, files, shard_paths, stream):
    parents = set()
    logical = 0
    allowed_copy = {errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP}
    for entry in files:
        name = entry["path"]
        if name in {"shots.jsonl", "rejected_shots.jsonl"}:
            continue
        relative = Path(name)
        if len(relative.parts) < 6 or Path(*relative.parts[:5]).as_posix() not in shard_paths:
            raise ValueError(f"Part has a file outside its declared shards: {part}: {name}")
        source = _under(part, relative)
        if not source.is_file() or source.stat().st_size != entry["bytes"]:
            raise ValueError(f"Part file is missing or changed: {source}")
        target = _under(destination, relative)
        if target.parent not in parents:
            target.parent.mkdir(parents=True, exist_ok=True)
            parents.add(target.parent)
        try:
            os.link(source, target)
        except OSError as exc:
            if exc.errno not in allowed_copy:
                raise
            copyfile(source, target)
            if _hash_file(target) != entry["sha256"]:
                raise ValueError(f"Copied payload does not match the packed hash: {source}") from exc
        logical += entry["bytes"]
        stream.write(_json_bytes(entry) + b"\n")
    return logical


def _file_entry(root, name):
    path = root / name
    return {"path": name, "bytes": path.stat().st_size, "sha256": _hash_file(path)}


def _finish_manifest(root, manifest, spool):
    with (root / "manifest.json").open("wb") as out, spool.open("rb") as stream:
        out.write(_json_bytes(manifest)[:-1] + b',\n"files":[\n')
        separator = b""
        for line in stream:
            out.write(separator + line.rstrip(b"\n"))
            separator = b",\n"
        out.write(b"\n]}\n")
    spool.unlink()


def assemble(sources, split_manifest, staging, output, target_mib, coverage_shots=None):
    plan, assignments, split_hash = _read_split(split_manifest)
    if output.exists():
        raise FileExistsError(output)
    scope = set(assignments)
    coverage = {"mode": "complete"}
    if coverage_shots is not None:
        scope = set(_shot_keys(coverage_shots.read_bytes(), coverage_shots))
        if not scope <= assignments.keys():
            raise ValueError("Explicit experiment subset includes shots outside the frozen census")
        coverage = {"mode": "explicit_subset"}
    coverage["shots"] = len(scope)
    output.parent.mkdir(parents=True, exist_ok=True)
    destination = Path(mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    spool = destination / ".inventory.jsonl"
    target_bytes = int(target_mib * 1024 * 1024)
    shots, experiments, shard_names = set(), set(), set()
    counts, reject_reasons = Counter(), Counter()
    shards, lineage, settings = [], [], {}
    converted = rejected = logical_bytes = 0
    with (
        (destination / "shots.jsonl").open("wb") as shot_stream,
        (destination / "rejected_shots.jsonl").open("wb") as reject_stream,
        spool.open("wb") as file_stream,
    ):
        for source_path in sources:
            source = _source_header(source_path)
            part, receipt_path = _part_paths(staging, source["manifest_sha256"], split_hash)
            packed, digest = _read_part(part, source, split_hash, target_bytes)
            if _read_json(receipt_path) != _receipt(source, digest, split_hash):
                raise ValueError(f"Verification receipt differs for {part}; rerun stage")
            _merge_settings(settings, packed, part)
            shard_paths = {shard["path"] for shard in packed["shards"]}
            if len(shard_paths) != len(packed["shards"]) or shard_paths & shard_names:
                raise ValueError(f"Duplicated shard in {part}")
            shard_names.update(shard_paths)
            shards.extend(packed["shards"])
            for record in _lines(part / "shots.jsonl"):
                key = _group_key(record)
                is_experiment = record["source_kind"] == "experiment"
                parent = key if is_experiment else (record["parent_device"], record["parent_shot_id"])
                if key in shots or parent not in assignments or assignments[parent] != record["split"]:
                    raise ValueError(f"Duplicate or invalid packed shot assignment in {part}: {key}")
                if is_experiment:
                    experiments.add(key)
                shots.add(key)
                counts[f"{key[0]}:{record['split']}"] += 1
                shot_stream.write(_json_bytes(record) + b"\n")
                converted += 1
            for record in _lines(part / "rejected_shots.jsonl"):
                key = _group_key(record)
                if key in shots or key not in assignments:
                    raise ValueError(f"Duplicate or unregistered rejected shot in {part}: {key}")
                shots.add(key)
                experiments.add(key)
                reject_reasons[record["status"]] += 1
                reject_stream.write(_json_bytes(record) + b"\n")
                rejected += 1
            logical_bytes += _link_files(part, destination, packed["files"], shard_paths, file_stream)
            lineage.append({**source, "packed_manifest_sha256": digest})
    if experiments != scope or not converted:
        missing, unexpected = sorted(scope - experiments), sorted(experiments - scope)
        raise ValueError(f"Experiment scope is incomplete: {len(missing)} missing {missing[:5]}, "
                         f"{len(unexpected)} unexpected {unexpected[:5]}, {converted} converted. Staging: {destination}")
    files = ["shots.jsonl", "rejected_shots.jsonl", "split_assignments.json"]
    copyfile(split_manifest, destination / "split_assignments.json")
    if _hash_file(destination / "split_assignments.json") != split_hash:
        raise ValueError("Frozen split changed while assembling")
    if coverage_shots is not None:
        scope_file = destination / "experiment_scope.txt"
        scope_file.write_bytes("".join(f"{device}:{shot}\n" for device, shot in sorted(scope)).encode())
        coverage["scope_sha256"] = _hash_file(scope_file)
        files.append(scope_file.name)
    with spool.open("ab") as stream:
        for name in files:
            entry = _file_entry(destination, name)
            logical_bytes += entry["bytes"]
            stream.write(_json_bytes(entry) + b"\n")
    compact_shots = sum(shard.get("compact_psi_shots", 0) for shard in shards)
    manifest = {**settings, "dataset_id": output.name, "format": "packed_train_view_v1", "status": "candidate",
                "sources": lineage, "split_seed": plan["seed"], "split_algorithm": SPLIT_ALGORITHM,
                "split_manifest_sha256": split_hash, "split_counts": counts, "experiment_coverage": coverage,
                "converted": converted, "rejected": rejected, "rejected_status_counts": reject_reasons,
                "target_shard_bytes": target_bytes, "shards": shards, "logical_bytes": logical_bytes,
                "code_sha256": _hash_file(Path(__file__)), "normalization": None,
                "compact_psi_shots": compact_shots,
                "eq_provenance": "native_linear_v1_and_source_clocks" if compact_shots
                else "per_shot_source_metadata_and_clocks"}
    _finish_manifest(destination, manifest, spool)
    digest = _hash_file(destination / "manifest.json")
    write_json(destination / READY, {"dataset_id": output.name, "status": "candidate", "manifest_sha256": digest})
    if output.exists():
        raise FileExistsError(output)
    destination.rename(output)
    print(json.dumps({"dataset_id": output.name, "converted": converted, "rejected": rejected,
                      "shards": len(shards), "bytes": logical_bytes, "manifest_sha256": digest}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("freeze-split")
    split.add_argument("--shot-list", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--seed", default=SPLIT_SEED)
    for command in ("stage", "assemble"):
        action = commands.add_parser(command)
        action.add_argument("--source", type=Path, action="append", default=[])
        action.add_argument("--batch-root", type=Path, action="append", default=[])
        action.add_argument("--split-manifest", type=Path, required=True)
        action.add_argument("--staging", type=Path, required=True)
        action.add_argument("--target-mib", type=float, default=256)
        if command == "assemble":
            action.add_argument("--output", type=Path, required=True)
            action.add_argument("--coverage-shot-list", type=Path)
    args = parser.parse_args()
    if args.command == "freeze-split":
        return freeze_split(args.shot_list, args.output, args.seed)
    if not math.isfinite(args.target_mib) or args.target_mib < 1 / (1024 * 1024):
        parser.error("Target shard size must be at least one byte")
    sources = _sources(args.source, args.batch_root)
    if args.command == "stage":
        return stage(sources, args.split_manifest, args.staging.resolve(), args.target_mib)
    assemble(sources, args.split_manifest, args.staging.resolve(), args.output.resolve(), args.target_mib,
             args.coverage_shot_list)


if __name__ == "__main__":
    main()
