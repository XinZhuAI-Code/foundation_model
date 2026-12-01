"""将一个已发布的逐炮试点视图整理为可核验的训练分片候选版本。"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from shutil import copyfile
from tempfile import mkdtemp

import numpy as np

from a100_psi_codec import LINEAR_PSI_CODEC, PSI_PROVENANCE_DTYPE
from prepare_a100_data import DEVICES, WINDOW_DTYPE, WINDOW_LENGTHS, _hash_file, write_json


SEGMENT_DTYPE = np.dtype([("segment_id", "<u4"), ("start_row", "<u8"),
                          ("n_rows", "<u8"), ("first_tick", "<i8"), ("shot_index", "<u4")])
COPY_BLOCK_BYTES = 16 * 1024 * 1024
SPLIT_SEED = "a100-train-view-v1"
READY = "TRAIN_VIEWS_READY.json"
FROZEN_SPLIT_FORMAT = "a100_experiment_split_v1"
SPLIT_ALGORITHM = "per_device_sha256_rank_largest_remainder"


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return sha256(_json_bytes(value)).hexdigest()


def _write_jsonl(path, records):
    with path.open("wb") as stream:
        for record in records:
            stream.write(_json_bytes(record) + b"\n")


def _under(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid relative source path: {relative}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Source path escapes {root}: {relative}")
    return path


@dataclass(frozen=True)
class Source:
    root: Path
    manifest: dict
    digest: str
    files: dict

    def entry(self, path):
        key = path.relative_to(self.root).as_posix()
        entry = self.files[key]
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Source file size mismatch: {path}")
        return entry

    def verified(self, path):
        entry = self.entry(path)
        if _hash_file(path) != entry["sha256"]:
            raise ValueError(f"Source file checksum mismatch: {path}")
        return entry


@dataclass(frozen=True)
class Shot:
    record: dict
    directory: Path
    split: str
    source_kind: str
    group: tuple[str, str]
    identity: str
    layout_id: str
    size_bytes: int


def _open_source(root):
    manifest_path = root / "manifest.json"
    manifest_digest = _hash_file(manifest_path)
    ready = _read_json(root / "PILOT_READY.json")
    manifest = _read_json(manifest_path)
    if manifest_digest != ready["manifest_sha256"] or manifest["dataset_id"] != ready["dataset_id"]:
        raise ValueError(f"Unverified source manifest: {manifest_path}")
    if manifest["dt_s"] != 0.001 or manifest["window_lengths"] != list(WINDOW_LENGTHS):
        raise ValueError("Expected a 1 kHz source with 10 and 32 point windows")
    if ready["converted"] != sum(record["status"] == "converted" for record in manifest["shots"]):
        raise ValueError("Source ready marker disagrees with the converted shot count")
    files = {entry["path"]: entry for entry in manifest["files"]}
    if len(files) != len(manifest["files"]):
        raise ValueError("Duplicate file in source manifest")
    return Source(root, manifest, manifest_digest, files)


def _group_key(record):
    return record["device"], str(record["shot_id"])


def _splits(records, seed):
    """在每台装置内按固定哈希顺序划分整炮，保留分组谱系。"""
    by_device = defaultdict(list)
    for record in records:
        device, shot_id = _group_key(record)
        by_device[device].append(shot_id)
    assignments = {}
    for device, shots in by_device.items():
        if len(shots) != len(set(shots)):
            raise ValueError(f"Duplicate shot ID in {device}")
        ranked = sorted(shots, key=lambda shot: _digest([seed, device, shot]))
        n = len(ranked)
        # 按 80/10/10 的最大余数法分配，极小样本仍保留训练炮。
        counts = [n * share // 10 for share in (8, 1, 1)]
        by_remainder = sorted(range(3), key=lambda i: (-(n * (8, 1, 1)[i] % 10), i))
        for i in by_remainder[:n - sum(counts)]:
            counts[i] += 1
        offset = 0
        for split, count in zip(("train", "val", "test"), counts):
            assignments.update({(device, shot): split for shot in ranked[offset:offset + count]})
            offset += count
    return assignments


def _read_split(path):
    data = path.read_bytes()
    plan = json.loads(data)
    if plan["format"] != FROZEN_SPLIT_FORMAT or plan["algorithm"] != SPLIT_ALGORITHM:
        raise ValueError(f"Unsupported split plan: {path}")
    entries = plan["assignments"]
    assignments = {_group_key(record): record["split"] for record in entries}
    if (len(assignments) != len(entries) or not assignments
            or any(device not in DEVICES or not re.fullmatch(r"[0-9]+", shot) for device, shot in assignments)
            or assignments != _splits(entries, plan["seed"])):
        raise ValueError(f"Invalid frozen experiment assignments: {path}")
    return plan, assignments, sha256(data).hexdigest()


def _compact_psi(source, directory, field):
    storage = field["storage"]
    expected = {"native_values_file": f"{storage}.native.npy",
                "provenance_file": f"{storage}.provenance.npy"}
    if (field["encoding"] != LINEAR_PSI_CODEC or field["kind"] != "psi" or storage != "eq.psi"
            or "columns" in field or field["shape"][1:] != [65, 65] or field["axes"] != ["Z", "R"]
            or any(field.get(key) != name for key, name in expected.items())
            or any((directory / f"{storage}.{suffix}.npy").exists() for suffix in ("values", "flags"))):
        raise ValueError(f"Invalid compact PSI declaration in {directory}")
    native_path, provenance_path = (directory / expected[key] for key in ("native_values_file", "provenance_file"))
    for path in (native_path, provenance_path):
        source.entry(path)
    native = np.load(native_path, mmap_mode="r", allow_pickle=False)
    provenance = np.load(provenance_path, mmap_mode="r", allow_pickle=False)
    if (field["source_frames"] < 2 or native.shape != (field["source_frames"], 65, 65)
            or native.dtype.kind not in "fiu" or provenance.shape != (field["shape"][0],)
            or provenance.dtype != PSI_PROVENANCE_DTYPE):
        raise ValueError(f"Invalid compact PSI array metadata in {directory}")
    return {"encoding": field["encoding"], **expected}


def _layout(source, directory, record):
    metadata_path = directory / "shot.json"
    source.verified(metadata_path)
    shot = _read_json(metadata_path)
    if _group_key(shot) != _group_key(record) or shot["rows"] != record["rows"]:
        raise ValueError(f"Shot identity mismatch: {metadata_path}")
    fields, arrays, encoded_storages = [], {}, set()
    for field in shot["fields"]:
        rows, *tail = field["shape"]
        if rows != shot["rows"] or any(size <= 0 for size in tail):
            raise ValueError(f"Invalid field shape in {metadata_path}: {field['path']}")
        storage = field["storage"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", storage):
            raise ValueError(f"Invalid field storage name: {storage}")
        if storage in encoded_storages:
            raise ValueError(f"Duplicate encoded field storage in {metadata_path}: {storage}")
        codec = {}
        if field.get("encoding") is not None:
            if storage in arrays:
                raise ValueError(f"Conflicting encodings in {metadata_path}: {storage}")
            codec = _compact_psi(source, directory, field)
            encoded_storages.add(storage)
        elif "columns" in field:
            first, end = field["columns"]
            expected = arrays.get(storage, (0,))
            if len(expected) != 1 or first != expected[0] or end - first != math.prod(tail):
                raise ValueError(f"Noncontiguous columns for {field['path']} in {metadata_path}")
            arrays[storage] = (end,)
        else:
            if storage in arrays:
                raise ValueError(f"Duplicate field storage in {metadata_path}: {storage}")
            arrays[storage] = tuple(tail)
        coordinates = {}
        for name, coordinate in field["coordinates"].items():
            if name.startswith("source_"):
                continue
            if "file" in coordinate:
                path = _under(directory, coordinate["file"])
                coordinates[name] = {"sha256": source.entry(path)["sha256"], "shape": coordinate["shape"]}
            else:
                coordinates[name] = coordinate
        metadata = field.get("source_metadata", {})
        fields.append({
            "path": field["path"], "kind": field["kind"], "role": field["role"],
            "ids_path": field["ids_path"], "unit": field["unit"], "source_unit": field["source_unit"],
            "conversion": field["conversion"], "axes": field["axes"], "shape_tail": tail,
            "storage": storage, "columns": field.get("columns"), "coordinates": coordinates,
            "radial_grid_id": field.get("radial_grid_id"),
            "coordinate_conventions": {key: metadata[key] for key in
                                       ("source_cocos", "target_cocos", "canonical_conversion") if key in metadata},
            **codec,
        })
    source_geometry = {key: shot["source"][key] for key in
                       ("geometry_id", "geometry_version", "limiter") if key in shot["source"]}
    layout = {"device": record["device"], "arrays": arrays, "fields": fields,
              "source_geometry": source_geometry}
    return _digest(layout), layout, shot["source"]


def _identity(record, metadata):
    experiment = _group_key(record)
    kind = metadata.get("source_kind", "experiment")
    if kind == "experiment":
        return kind, experiment, experiment[1]
    if kind != "simulation" or metadata.get("training_eligible") is not True:
        raise ValueError(f"Source is not eligible for training: {experiment} ({kind})")
    parent = metadata["parent_device"], str(metadata["parent_shot_id"])
    trajectory = metadata["trajectory_id"]
    if (parent[0] not in DEVICES or not re.fullmatch(r"[0-9]+", parent[1])
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", trajectory)
            or trajectory.isdecimal()):
        raise ValueError(f"Invalid simulation parent or trajectory identity: {experiment}")
    return kind, parent, trajectory


def _catalog(source, target_bytes, seed, frozen=None):
    records = source.manifest["shots"]
    converted = [record for record in records if record["status"] == "converted"]
    if not converted and frozen is None:
        raise ValueError("Source view has no converted shots")
    split = _splits(converted, seed) if frozen is None else frozen[1]
    namespace = "" if frozen is None else f"{source.digest[:24]}-"
    file_totals = Counter()
    for entry in source.files.values():
        file_totals[Path(entry["path"]).parent.as_posix()] += entry["bytes"]
    buckets = defaultdict(list)
    seen = set()
    for record in converted:
        device, shot_id = _group_key(record)
        if device not in DEVICES or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", shot_id):
            raise ValueError(f"Invalid source shot identity: {device}:{shot_id}")
        directory = _under(source.root, record["directory"])
        layout_id, _, metadata = _layout(source, directory, record)
        kind, group, identity = _identity(record, metadata)
        if ((device, identity) in seen or group not in split
                or (kind == "experiment" and not identity.isdecimal())
                or (kind == "simulation" and frozen is None)):
            raise ValueError(f"Duplicate identity or missing frozen experiment parent: {device}:{identity} ({group})")
        seen.add((device, identity))
        assigned = split[group]
        buckets[device, kind, assigned, layout_id].append(
            Shot(record, directory, assigned, kind, group, identity, layout_id, file_totals[record["directory"]])
        )
    for (device, kind, assigned, layout_id), shots in sorted(buckets.items()):
        pending, size = [], 0
        sequence = 0
        for shot in sorted(shots, key=lambda item: item.identity):
            if pending and size + shot.size_bytes > target_bytes:
                yield Path(device, kind, assigned, layout_id, f"shard-{namespace}{sequence:05d}"), pending
                pending, size = [], 0
                sequence += 1
            pending.append(shot)
            size += shot.size_bytes
        yield Path(device, kind, assigned, layout_id, f"shard-{namespace}{sequence:05d}"), pending


def _input_array(source, shot, name, dtype, tail):
    path = shot.directory / name
    entry = source.entry(path)
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    expected = (shot.record["rows"], *tail)
    if (array.dtype != dtype or array.shape != expected or not array.flags.c_contiguous
            or array.offset + array.nbytes != entry["bytes"]):
        raise ValueError(f"Invalid dtype, shape or storage order for {path}")
    return path, entry, array


def _write_array(source, target, shots, name, dtype, tail):
    if len(shots) == 1:
        path, entry, array = _input_array(source, shots[0], name, dtype, tail)
        del array
        source.verified(path)
        try:
            os.link(path, target)
            return entry["bytes"]
        except OSError:
            copyfile(path, target)
            return 0
    rows = sum(shot.record["rows"] for shot in shots)
    output = np.lib.format.open_memmap(target, mode="w+", dtype=dtype, shape=(rows, *tail))
    step = max(1, COPY_BLOCK_BYTES // (math.prod(tail) * np.dtype(dtype).itemsize))
    offset = 0
    for shot in shots:
        path, entry, array = _input_array(source, shot, name, dtype, tail)
        digest = sha256()
        with path.open("rb") as stream:
            digest.update(stream.read(array.offset))
        for first in range(0, len(array), step):
            block = array[first:first + step]
            digest.update(memoryview(block).cast("B"))
            output[offset + first:offset + first + len(block)] = block
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Source file checksum mismatch: {path}")
        offset += len(array)
        del block, array
    output.flush()
    return 0


def _indices(source, shard, shots):
    segments, windows, shot_rows = [], [], []
    offset, segment_offset = 0, 0
    for shot_index, shot in enumerate(shots):
        seg_path, win_path = (shot.directory / name for name in ("segments.npy", "windows.npy"))
        source.verified(seg_path)
        source.verified(win_path)
        seg = np.load(seg_path, allow_pickle=False)
        win = np.load(win_path, allow_pickle=False)
        count = shot.record["rows"]
        if not len(seg) or len(set(seg["segment_id"])) != len(seg) or not np.all(seg["n_rows"] > 0):
            raise ValueError(f"Invalid segment IDs or lengths in {seg_path}")
        starts = np.r_[0, np.cumsum(seg["n_rows"][:-1], dtype=np.uint64)]
        if not np.array_equal(seg["start_row"], starts) or int(seg["n_rows"].sum()) != count:
            raise ValueError(f"Segments do not cover the shot in {seg_path}")
        if win.dtype != WINDOW_DTYPE or len(win) != shot.record["windows"]:
            raise ValueError(f"Invalid window index in {win_path}")
        order = np.argsort(seg["segment_id"])
        segment_ids = seg["segment_id"][order]
        positions = np.searchsorted(segment_ids, win["segment_id"])
        if np.any(positions >= len(seg)) or np.any(segment_ids[positions] != win["segment_id"]):
            raise ValueError(f"Unknown window segment in {win_path}")
        local_segments = order[positions]
        ends = win["end_row"]
        flags = win["window_length_flags"]
        bounds = seg[local_segments]
        window_lengths = np.where(flags & 2, WINDOW_LENGTHS[1], WINDOW_LENGTHS[0]).astype(np.uint64)
        if (np.any((flags < 1) | (flags > 3)) or np.any(win["kind"] > 1)
                or np.any(ends >= bounds["start_row"] + bounds["n_rows"])
                or np.any(ends + 1 < bounds["start_row"] + window_lengths)
                or np.any(((ends.astype(np.int64) - bounds["start_row"].astype(np.int64)
                            + bounds["first_tick"]) % source.manifest["window_stride_ms"]) != 0)):
            raise ValueError(f"Out-of-segment, off-grid or invalid windows in {win_path}")
        shifted = np.empty(len(seg), dtype=SEGMENT_DTYPE)
        shifted["segment_id"] = segment_offset + np.arange(len(seg))
        shifted["start_row"] = seg["start_row"] + offset
        shifted["n_rows"] = seg["n_rows"]
        shifted["first_tick"] = seg["first_tick"]
        shifted["shot_index"] = shot_index
        win["segment_id"] = segment_offset + local_segments
        win["end_row"] += offset
        segments.append(shifted)
        windows.append(win)
        lineage = {}
        if shot.source_kind == "simulation":
            lineage = {"source_shot_id": str(shot.record["shot_id"]), "trajectory_id": shot.identity,
                       "parent_device": shot.group[0], "parent_shot_id": shot.group[1]}
        shot_rows.append({
            **shot.record, **lineage, "shot_id": shot.identity,
            "directory": shard.as_posix(), "source_kind": shot.source_kind,
            "source_metadata": f"source/{shot.identity}/shot.json", "group_id": ":".join(shot.group),
            "source_view_id": source.manifest["dataset_id"], "source_view_manifest_sha256": source.digest,
            "split": shot.split, "layout_id": shot.layout_id, "shot_index": shot_index,
            "start_row": offset, "segment_ids": shifted["segment_id"].tolist(),
            "t_ref_s": int(seg["first_tick"][0]) * source.manifest["dt_s"],
        })
        offset += count
        segment_offset += len(seg)
    return np.concatenate(segments), np.concatenate(windows), shot_rows


def _pack_shard(source, staging, shard, shots):
    path = staging / shard
    path.mkdir(parents=True)
    layout_id, layout, _ = _layout(source, shots[0].directory, shots[0].record)
    if layout_id != shots[0].layout_id:
        raise ValueError(f"Source layout changed for {shots[0].directory}")
    write_json(path / "layout.json", {"layout_id": layout_id, **layout})
    segments, windows, shot_rows = _indices(source, shard, shots)
    np.save(path / "segments.npy", segments, allow_pickle=False)
    np.save(path / "windows.npy", windows, allow_pickle=False)
    _write_jsonl(path / "shots.jsonl", shot_rows)
    linked = 0
    packed_files = {"segments.npy", "windows.npy"}
    for prefix, tail in layout["arrays"].items():
        for suffix, dtype in (("values", np.float32), ("flags", np.uint8)):
            name = f"{prefix}.{suffix}.npy"
            linked += _write_array(source, path / name, shots, name, dtype, tail)
            packed_files.add(name)
    for shot in shots:
        aux = path / "source" / shot.identity
        aux.mkdir(parents=True)
        for item in sorted(shot.directory.iterdir()):
            if item.name not in packed_files:
                if not item.is_file() or item.is_symlink():
                    raise ValueError(f"Unexpected shot payload: {item}")
                entry = source.verified(item)
                try:
                    os.link(item, aux / item.name)
                    linked += entry["bytes"]
                except OSError:
                    copyfile(item, aux / item.name)
    return {"path": shard.as_posix(), "layout_id": layout_id, "device": shots[0].record["device"],
            "source_kind": shots[0].source_kind,
            "split": shots[0].split, "shots": len(shots), "rows": sum(shot.record["rows"] for shot in shots),
            "segments": len(segments), "windows": len(windows), "hardlinked_bytes": linked,
            "compact_psi_shots": len(shots) if any(f.get("encoding") == LINEAR_PSI_CODEC for f in layout["fields"]) else 0
            }, shot_rows


def _rejected(source):
    for record in source.manifest["shots"]:
        if record["status"] == "converted":
            continue
        identity = {"source_view_id": source.manifest["dataset_id"], "source_view_manifest_sha256": source.digest}
        if "directory" not in record:
            yield {**record, **identity}
            continue
        metadata = _under(source.root, record["directory"]) / "shot.json"
        source.verified(metadata)
        shot = _read_json(metadata)
        if shot["source"].get("source_kind", "experiment") != "experiment":
            raise ValueError(f"Unconverted trajectory requires its own disposition before packing: {metadata}")
        yield {**record, **identity, "source": shot["source"], "skipped": shot["skipped"]}


def run(source_path, output, *, target_mib=256, seed=SPLIT_SEED, split_manifest=None):
    source = _open_source(Path(source_path).resolve())
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if not math.isfinite(target_mib) or target_mib <= 0:
        raise ValueError("Target shard size must be positive")
    frozen = _read_split(split_manifest) if split_manifest is not None else None
    if frozen is not None:
        seed = frozen[0]["seed"]
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    print(f"Packing {source.manifest['dataset_id']} into {staging}", flush=True)
    shards, records = [], []
    target_bytes = int(target_mib * 1024 * 1024)
    for path, shots in _catalog(source, target_bytes, seed, frozen):
        item, shot_rows = _pack_shard(source, staging, path, shots)
        shards.append(item)
        records.extend(shot_rows)
        print(f"{path}: {item['shots']} shots, {item['rows']} rows, {item['windows']} windows", flush=True)
    rejects = list(_rejected(source))
    if frozen is not None and any(_group_key(record) not in frozen[1] for record in rejects):
        raise ValueError("Rejected experiment shot is absent from frozen split")
    _write_jsonl(staging / "shots.jsonl", records)
    _write_jsonl(staging / "rejected_shots.jsonl", rejects)
    files = []
    for path in sorted(staging.rglob("*")):
        if path.is_file():
            files.append({"path": path.relative_to(staging).as_posix(), "bytes": path.stat().st_size,
                          "sha256": _hash_file(path)})
    counts = Counter(f"{r['device']}:{r['split']}" for r in records)
    compact_shots = sum(shard["compact_psi_shots"] for shard in shards)
    manifest = {
        "dataset_id": output.name, "status": "candidate", "format": "packed_train_view_v1",
        "source": {"dataset_id": source.manifest["dataset_id"], "manifest_sha256": source.digest},
        "split_seed": seed, "split_algorithm": SPLIT_ALGORITHM,
        "split_counts": counts, "converted": len(records), "rejected": len(rejects),
        "target_shard_bytes": target_bytes, "shards": shards, "files": files,
        "code_sha256": _hash_file(Path(__file__)),
        "normalization": None, "compact_psi_shots": compact_shots,
        "eq_provenance": "native_linear_v1_and_source_clocks" if compact_shots else "per_shot_source_metadata_and_clocks",
    }
    if frozen is not None:
        manifest["split_manifest_sha256"] = frozen[2]
    for key in ("dt_s", "psi_grid_shape", "devices", "radial_grids", "window_lengths", "window_stride_ms",
                "window_kinds", "source_flags", "radial_flags", "target_semantics"):
        if key in source.manifest:
            manifest[key] = source.manifest[key]
    write_json(staging / "manifest.json", manifest)
    write_json(staging / READY, {"dataset_id": output.name, "status": "candidate",
                                 "manifest_sha256": _hash_file(staging / "manifest.json")})
    if output.exists():
        raise FileExistsError(output)
    staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-mib", type=float, default=256)
    parser.add_argument("--split-seed", default=SPLIT_SEED)
    parser.add_argument("--split-manifest", type=Path, help="Use a frozen corpus-wide experiment split")
    args = parser.parse_args()
    run(args.source, args.output, target_mib=args.target_mib, seed=args.split_seed, split_manifest=args.split_manifest)


if __name__ == "__main__":
    main()
