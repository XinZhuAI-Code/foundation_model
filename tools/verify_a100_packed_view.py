"""核验 A100 训练分片候选的清单、整炮划分、数据和窗口索引。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import file_digest, sha256
from itertools import islice
import json
from pathlib import Path

import numpy as np

from a100_psi_codec import LINEAR_PSI_CODEC, PSI_PROVENANCE_DTYPE, decode_psi
from a100_resampling import TIME_TOLERANCE
from pack_a100_train_view import _read_split


SEGMENTS = np.dtype([("segment_id", "<u4"), ("start_row", "<u8"), ("n_rows", "<u8"),
                      ("first_tick", "<i8"), ("shot_index", "<u4")])
WINDOWS = np.dtype([("segment_id", "<u4"), ("end_row", "<u8"),
                     ("kind", "u1"), ("window_length_flags", "u1")])
CODEC_KEYS = ("encoding", "native_values_file", "provenance_file")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _relative(root, name):
    relative = Path(name)
    _require(not relative.is_absolute() and ".." not in relative.parts,
             f"Invalid relative path: {name}")
    path = root / relative
    _require(path.resolve().is_relative_to(root), f"Path escapes {root}: {name}")
    return path


def _manifest(root, ready_name):
    file = root / "manifest.json"
    ready = _json(root / ready_name)
    digest = _hash(file)
    manifest = _json(file)
    _require(ready["manifest_sha256"] == digest and ready["dataset_id"] == manifest["dataset_id"],
             f"Manifest or dataset identity mismatch: {root}")
    return manifest, digest, ready


def _index_shots(records, label):
    indexed = {(r["device"], str(r["shot_id"])): r for r in records}
    _require(len(indexed) == len(records), f"Duplicate shots in {label}")
    return indexed


def _input_key(record):
    return record["device"], str(record.get("source_shot_id", record["shot_id"]))


def _inventory(root, entries, full_hash, hash_workers=1):
    files = {entry["path"]: entry for entry in entries}
    _require(len(files) == len(entries), "Duplicate files in packed manifest")

    def check(item):
        name, entry = item
        path = _relative(root, name)
        _require(path.is_file() and not path.is_symlink() and path.stat().st_size == entry["bytes"],
                 f"Missing file or size mismatch: {path}")
        if full_hash:
            _require(_hash(path) == entry["sha256"], f"Checksum mismatch: {path}")

    if full_hash and hash_workers > 1:
        remaining = iter(files.items())
        with ThreadPoolExecutor(max_workers=hash_workers) as pool:
            # 限制在途文件数量，避免为全量清单逐文件保留 Future。
            while batch := list(islice(remaining, 64 * hash_workers)):
                for _ in pool.map(check, batch):
                    pass
    else:
        for item in files.items():
            check(item)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    _require(actual == set(files) | {"manifest.json", "TRAIN_VIEWS_READY.json"},
             "Packed manifest and on-disk file inventory differ")
    return files


def _shard_arrays(path, shard):
    layout = _json(path / "layout.json")
    layout_id = layout.pop("layout_id")
    serialized = json.dumps(layout, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"), allow_nan=False).encode()
    _require(layout_id == shard["layout_id"] == sha256(serialized).hexdigest(),
             f"Layout hash mismatch: {path}")
    arrays = {}
    for prefix, tail in layout["arrays"].items():
        for suffix, dtype in (("values", np.float32), ("flags", np.uint8)):
            name = f"{prefix}.{suffix}.npy"
            file = _relative(path, name)
            array = np.load(file, mmap_mode="r", allow_pickle=False)
            _require(array.shape == (shard["rows"], *tail) and array.dtype == dtype and array.flags.c_contiguous
                     and array.offset + array.nbytes == file.stat().st_size,
                     f"Array shape, dtype or storage order mismatch: {file}")
            arrays[name] = array
    fields = {}
    for field in layout["fields"]:
        key = field["path"]
        _require(key not in fields, f"Duplicate field {key}: {path}")
        fields[key] = field
        if field.get("encoding") is not None:
            _require(field["encoding"] == LINEAR_PSI_CODEC and field["kind"] == "psi"
                     and field["storage"] == "eq.psi" and field["columns"] is None
                     and field["shape_tail"] == [65, 65] and field["axes"] == ["Z", "R"]
                     and field["native_values_file"] == "eq.psi.native.npy"
                     and field["provenance_file"] == "eq.psi.provenance.npy"
                     and "eq.psi" not in layout["arrays"],
                     f"Invalid compact PSI field in layout: {path}")
            continue
        tail = layout["arrays"][field["storage"]]
        columns = field["columns"]
        if columns is None:
            _require(tail == field["shape_tail"], f"Field shape mismatch for {key}: {path}")
        else:
            start, end = columns
            width = int(np.prod(field["shape_tail"], dtype=np.int64))
            _require(len(tail) == 1 and 0 <= start < end <= tail[0] and end - start == width,
                     f"Field column mismatch for {key}: {path}")
    return arrays, fields


def _check_metadata(folder, record, layout, files, root):
    path = _relative(folder, record["source_metadata"])
    metadata = _json(path)
    _require((metadata["device"], str(metadata["shot_id"])) == _input_key(record)
             and metadata["rows"] == record["rows"], f"Shot metadata identity mismatch: {path}")
    source = metadata["source"]
    if record["source_kind"] == "simulation":
        _require(source.get("source_kind") == "simulation" and source.get("training_eligible") is True
                 and source["trajectory_id"] == record["trajectory_id"] == record["shot_id"]
                 and source["parent_device"] == record["parent_device"]
                 and str(source["parent_shot_id"]) == record["parent_shot_id"],
                 f"Invalid simulated trajectory lineage: {path}")
    else:
        _require(source.get("source_kind", "experiment") == "experiment",
                 f"Experiment has nonexperimental source metadata: {path}")
    _require([f["path"] for f in metadata["fields"]] == list(layout), f"Field order mismatch: {path}")
    clocks = {}
    profile_sources = {}
    for field in metadata["fields"]:
        expected = layout[field["path"]]
        same = all(field.get(key) == expected.get(key) for key in
                   ("kind", "role", "axes", "ids_path", "unit", "storage", "columns", "radial_grid_id", *CODEC_KEYS))
        _require(same and field["shape"] == [record["rows"], *expected["shape_tail"]],
                 f"Field identity mismatch for {field['path']}: {path}")
        for name, coordinate in field["coordinates"].items():
            if "file" in coordinate:
                file = _relative(path.parent, coordinate["file"])
                entry = files[file.relative_to(root).as_posix()]
                value = {"sha256": entry["sha256"], "shape": coordinate["shape"]}
            else:
                value = coordinate
            if not name.startswith("source_"):
                _require(expected["coordinates"][name] == value,
                         f"Channel or coordinate identity mismatch for {field['path']}: {path}")
        clock_name = field["source_time_file"]
        if clock_name not in clocks:
            clock = _relative(path.parent, clock_name)
            array = np.load(clock, mmap_mode="r", allow_pickle=False)
            _require(array.ndim == 1 and array.dtype == np.float64, f"Invalid source clock: {clock}")
            clocks[clock_name] = (len(array), clock)
        frames, clock = clocks[clock_name]
        _require(frames == field["source_frames"], f"Clock frame count mismatch: {clock}")
        native_profile = field.get("source_metadata", {}).get("native_profile_source")
        if native_profile is not None:
            archive = _relative(path.parent, native_profile["file"])
            entry = files[archive.relative_to(root).as_posix()]
            _require(field["kind"] == "profile" and entry["sha256"] == native_profile["sha256"],
                     f"Native profile archive does not match field provenance: {archive}")
            if archive not in profile_sources:
                with np.load(archive, allow_pickle=False) as native:
                    profile_sources[archive] = set(native.files)
            keys = {native_profile[key] for key in ("values_key", "time_key", "radius_key", "valid_pairs_key")}
            _require(len(keys) == 4 and keys <= profile_sources[archive],
                     f"Missing native profile arrays for {field['path']}: {archive}")
    return path, metadata


def _psi_field(metadata):
    fields = [field for field in metadata["fields"] if field["storage"] == "eq.psi"]
    _require(len(fields) <= 1, "More than one PSI field in shot metadata")
    return fields[0] if fields else None


def _codec_arrays(folder, field):
    native_path = _relative(folder, field["native_values_file"])
    index_path = _relative(folder, field["provenance_file"])
    native = np.load(native_path, mmap_mode="r", allow_pickle=False)
    index = np.load(index_path, mmap_mode="r", allow_pickle=False)
    _require(field["encoding"] == LINEAR_PSI_CODEC and field["shape"][1:] == [65, 65]
             and field["source_frames"] >= 2 and native.shape == (field["source_frames"], 65, 65)
             and native.dtype.kind in "fiu" and index.shape == (field["shape"][0],)
             and index.dtype == PSI_PROVENANCE_DTYPE
             and all(array.offset + array.nbytes == path.stat().st_size
                     for array, path in ((native, native_path), (index, index_path))),
             f"Invalid compact PSI arrays: {folder}")
    return native, index


def _check_codec_index(index, clock, segments, dt, folder):
    _require(clock.ndim == 1 and np.all(np.isfinite(clock)) and np.all(np.diff(clock) > 0),
             f"Invalid native PSI clock: {folder}")
    first_row = int(segments["start_row"][0])
    for segment in segments:
        offset = int(segment["start_row"]) - first_row
        first_tick = int(segment["first_tick"])
        length = int(segment["n_rows"])
        for start in range(0, length, 16384):
            stop = min(length, start + 16384)
            rows = index[offset + start:offset + stop]
            ticks = (first_tick + np.arange(start, stop)) * dt
            left, right = rows["left_frame"], rows["right_frame"]
            alpha, available = rows["alpha"], rows["available_time_s"]
            supported = left >= 0
            outside = ((ticks < clock[0]) & (clock[0] - ticks > TIME_TOLERANCE)
                       | (ticks > clock[-1]) & (ticks - clock[-1] > TIME_TOLERANCE))
            missing = ~supported
            _require(np.array_equal(missing, outside) and np.all(left[missing] == -1)
                     and np.all(right[missing] == -1) and np.all(alpha[missing] == 0)
                     and np.all(np.isnan(available[missing])) and np.all(right[supported] < len(clock))
                     and np.all(right[supported] >= left[supported])
                     and np.all(right[supported] - left[supported] <= 1),
                     f"Invalid PSI frame references in rows {offset + start}:{offset + stop}: {folder}")
            exact = supported & (left == right)
            interp = supported & (left != right)
            lo, hi = clock[left[interp]], clock[right[interp]]
            _require(np.array_equal(available[supported], clock[right[supported]])
                     and np.all(alpha[exact] == 0)
                     and np.all(abs(ticks[exact] - clock[left[exact]]) <= TIME_TOLERANCE)
                     and np.all(ticks[interp] - lo > TIME_TOLERANCE)
                     and np.all(hi - ticks[interp] > TIME_TOLERANCE)
                     and np.allclose(alpha[interp], (ticks[interp] - lo) / (hi - lo), rtol=0, atol=1e-14),
                     f"Invalid PSI interpolation or availability in rows {offset + start}:{offset + stop}: {folder}")


def _compact_samples(folder, field, sample, segments=None, dt=None):
    native, index = _codec_arrays(folder, field)
    if segments is not None:
        clock = np.load(_relative(folder, field["source_time_file"]), mmap_mode="r", allow_pickle=False)
        _require(clock.shape == (len(native),), f"PSI clock and native frame count differ: {folder}")
        _check_codec_index(index, clock, segments, dt, folder)
        native_rows = index["left_frame"] == index["right_frame"]
        supported = index["left_frame"] >= 0
        for mask in (supported & native_rows, supported & ~native_rows):
            candidates = np.flatnonzero(mask)
            if len(candidates):
                sample = np.union1d(sample, candidates[[0, len(candidates) // 2, -1]])
    return sample, decode_psi(native, index, sample)


def _check_indices(path, shard, stride, lengths):
    segments = np.load(path / "segments.npy", allow_pickle=False)
    windows = np.load(path / "windows.npy", allow_pickle=False)
    _require(segments.dtype == SEGMENTS and segments.ndim == 1 and len(segments) == shard["segments"],
             f"Invalid segments array: {path}")
    _require(windows.dtype == WINDOWS and windows.ndim == 1 and len(windows) == shard["windows"],
             f"Invalid windows array: {path}")
    stops = np.cumsum(segments["n_rows"], dtype=np.uint64)
    _require(len(stops) > 0 and np.all(segments["n_rows"] > 0) and stops[-1] == shard["rows"]
             and np.array_equal(segments["segment_id"], np.arange(len(stops)))
             and np.array_equal(segments["start_row"], np.r_[0, stops[:-1]]),
             f"Segments do not form a continuous, uniquely indexed shard: {path}")
    flags = windows["window_length_flags"]
    _require(np.all(windows["segment_id"] < len(segments)) and np.all(windows["kind"] <= 1)
             and np.all((flags >= 1) & (flags <= 3)), f"Invalid window IDs, kinds or flags: {path}")
    support = segments[windows["segment_id"]]
    end = windows["end_row"]
    longest = np.where(flags & 2, lengths[1], lengths[0]).astype(np.uint64)
    _require(np.all(end + 1 >= support["start_row"] + longest)
             and np.all(end < support["start_row"] + support["n_rows"])
             and np.all(((end.astype(np.int64) - support["start_row"].astype(np.int64)
                          + support["first_tick"]) % stride) == 0),
             f"Window exceeds its shot segment or is off the tick grid: {path}")
    return segments, windows


def _check_values(arrays, record, sample):
    rows = record["start_row"] + sample
    for name, array in arrays.items():
        if name.endswith(".values.npy"):
            values = array[rows]
            flags = arrays[name.replace(".values.npy", ".flags.npy")][rows]
            valid = (flags & 1) != 0
            _require(np.all(np.isfinite(values[valid])) and np.all(values[~valid] == 0),
                     f"Invalid mask/value pairs in {record['device']}:{record['shot_id']} {name}")


def _compare_source(folder, record, original, metadata, arrays, sample, segments, windows,
                    declared, packed_fields, compact_sample):
    source_segments = np.load(folder / "segments.npy", allow_pickle=False)
    source_windows = np.load(folder / "windows.npy", allow_pickle=False)
    _require((original["device"], str(original["shot_id"])) == _input_key(record)
             and original["rows"] == record["rows"],
             f"Shot source identity differs: {folder}")
    source_metadata = _json(folder / "shot.json")
    if declared:
        _require((folder / "shot.json").read_bytes() == metadata.read_bytes(),
                 f"Declared source metadata differs: {folder}")
    else:
        field_keys = ("path", "kind", "role", "shape", "axes", "ids_path", "unit", "storage", "columns",
                      "radial_grid_id", "coordinates", "source_frames")
        old = [[f.get(key) for key in field_keys] for f in source_metadata["fields"]]
        new = [[f.get(key) for key in field_keys] for f in packed_fields["fields"]]
        _require(old == new, f"Alternate source has a different logical field layout: {folder}")
    for column in ("start_row", "n_rows", "first_tick"):
        shifted = segments[column]
        if column == "start_row":
            shifted = shifted - record["start_row"]
        _require(np.array_equal(shifted, source_segments[column]), f"Segment column {column} differs: {folder}")
    old_ids = source_segments["segment_id"]
    _require(np.array_equal(old_ids[windows["segment_id"] - segments["segment_id"][0]], source_windows["segment_id"])
             and np.array_equal(windows["end_row"] - record["start_row"], source_windows["end_row"])
             and np.array_equal(windows["kind"], source_windows["kind"])
             and np.array_equal(windows["window_length_flags"], source_windows["window_length_flags"]),
             f"Reindexed windows differ from the pilot: {folder}")
    for name, array in arrays.items():
        if name in {"eq.psi.values.npy", "eq.psi.flags.npy"}:
            continue
        before = np.load(folder / name, mmap_mode="r", allow_pickle=False)
        after = array[record["start_row"] + sample]
        _require(np.array_equal(before[sample], after), f"Sampled source values differ: {folder / name}")
    source_psi, packed_psi = _psi_field(source_metadata), _psi_field(packed_fields)
    _require((source_psi is None) == (packed_psi is None), f"PSI presence differs: {folder}")
    if packed_psi is not None:
        if compact_sample is not None:
            psi_rows, packed_values = compact_sample
        else:
            psi_rows = sample
            packed_values = tuple(arrays[f"eq.psi.{suffix}.npy"][record["start_row"] + psi_rows]
                                  for suffix in ("values", "flags"))
        if source_psi.get("encoding") is not None:
            _, source_values = _compact_samples(folder, source_psi, psi_rows)
        else:
            source_values = tuple(np.load(folder / f"eq.psi.{suffix}.npy", mmap_mode="r", allow_pickle=False)[psi_rows]
                                  for suffix in ("values", "flags"))
        _require(all(np.array_equal(before, after) for before, after in zip(source_values, packed_values)),
                 f"Sampled PSI values or flags differ: {folder}")


def _check_shard(shard, seen, groups, counts, *, root, manifest, files, expected, frozen,
                 reference, originals, declared_source):
    path = _relative(root, shard["path"])
    parts = Path(shard["path"]).parts
    kind = shard.get("source_kind", "experiment")
    _require(kind in {"experiment", "simulation"} and len(parts) == 5
             and parts[:4] == (shard["device"], kind, shard["split"], shard["layout_id"])
             and shard["split"] in {"train", "val", "test"},
             f"Unexpected shard path or split: {path}")
    arrays, layout = _shard_arrays(path, shard)
    segments, windows = _check_indices(path, shard, manifest["window_stride_ms"], manifest["window_lengths"])
    records = _jsonl(path / "shots.jsonl")
    _require(len(records) == shard["shots"], f"Shard shot count mismatch: {path}")
    compact_in_shard = 0
    next_row, next_segment = 0, 0
    for shot_index, record in enumerate(records):
        key = record["device"], str(record["shot_id"])
        _require(key not in seen and expected[key] == record and record["split"] == shard["split"]
                 and record["device"] == shard["device"] and record["layout_id"] == shard["layout_id"]
                 and record["directory"] == shard["path"] and record["source_kind"] == kind
                 and record["shot_index"] == shot_index and record["start_row"] == next_row and record["rows"] > 0,
                 f"Invalid or duplicated shot index: {path} {key}")
        seen.add(key)
        group = record["group_id"]
        parent = key if kind == "experiment" else (record["parent_device"], record["parent_shot_id"])
        _require(group == ":".join(parent) and (frozen is None or frozen.get(parent) == record["split"]),
                 f"Packed record has wrong parent or frozen split: {key}")
        _require(groups.setdefault(group, record["split"]) == record["split"], f"Split leaks group {group}")
        counts[f"{record['device']}:{record['split']}"] += 1
        ids = record["segment_ids"]
        stop = next_segment + len(ids)
        _require(len(ids) > 0 and ids == list(range(next_segment, stop)) and stop <= len(segments),
                 f"Invalid segment mapping for {key}")
        shot_segments = segments[next_segment:stop]
        _require(np.all(shot_segments["shot_index"] == shot_index) and
                 shot_segments["start_row"][0] == next_row and shot_segments["n_rows"].sum() == record["rows"],
                 f"Segments cross a shot boundary: {path} {key}")
        shot_windows = windows[(windows["segment_id"] >= next_segment) & (windows["segment_id"] < stop)]
        wave = int(np.count_nonzero(shot_windows["kind"] == 0))
        _require(len(shot_windows) == record["windows"] and wave == record["wave_windows"]
                 and len(shot_windows) - wave == record["equilibrium_windows"],
                 f"Shot window counts differ: {path} {key}")
        sample = np.unique(np.linspace(0, record["rows"] - 1, num=min(record["rows"], 7), dtype=np.int64))
        _check_values(arrays, record, sample)
        metadata, packed_fields = _check_metadata(path, record, layout, files, root)
        psi = _psi_field(packed_fields)
        compact_sample = None
        if psi is not None and psi.get("encoding") is not None:
            compact_sample = _compact_samples(metadata.parent, psi, sample, shot_segments, manifest["dt_s"])
            compact_in_shard += 1
        if reference is not None:
            original = originals[_input_key(record)]
            _compare_source(_relative(reference, original["directory"]), record, original, metadata,
                            arrays, sample, shot_segments, shot_windows, declared_source,
                            packed_fields, compact_sample)
        next_row += record["rows"]
        next_segment = stop
    _require(next_row == shard["rows"] and next_segment == len(segments), f"Unassigned shard rows: {path}")
    _require(compact_in_shard == shard.get("compact_psi_shots", 0), f"Incorrect compact PSI count: {path}")
    return len(windows), compact_in_shard


def _check_shards(shards, check, workers):
    seen, groups, counts = set(), {}, Counter()
    total_windows, compact_shots = 0, 0
    if workers == 1 or len(shards) <= 1:
        for shard in shards:
            windows, compact = check(shard, seen, groups, counts)
            total_windows += windows
            compact_shots += compact
        return seen, counts, total_windows, compact_shots

    def independent(shard):
        local_seen, local_groups, local_counts = set(), {}, Counter()
        windows, compact = check(shard, local_seen, local_groups, local_counts)
        return local_seen, local_groups, local_counts, windows, compact

    checked = 0
    try:
        with ThreadPoolExecutor(max_workers=min(workers, len(shards))) as pool:
            remaining = iter(shards)
            while batch := list(islice(remaining, 4 * workers)):
                for local_seen, local_groups, local_counts, windows, compact in pool.map(independent, batch):
                    _require(seen.isdisjoint(local_seen), "Duplicate packed shot across shards")
                    _require(all(groups.get(group, split) == split for group, split in local_groups.items()),
                             "Split leaks a group across shards")
                    seen.update(local_seen)
                    groups.update(local_groups)
                    counts.update(local_counts)
                    total_windows += windows
                    compact_shots += compact
                    checked += 1
    except Exception:
        # 按清单顺序提交已验证的分片。失败时以既有全局状态重跑该分片，
        # 保留串行校验中炮号、分区和本分片检查之间的首个错误。
        if checked < len(shards):
            check(shards[checked], seen, groups, counts)
        raise
    return seen, counts, total_windows, compact_shots


def run(root, source=None, full_hash=False, *, compare_source=None, split_manifest=None, hash_workers=1,
        shard_workers=1):
    _require(type(hash_workers) is int and hash_workers > 0, "Expected a positive hash worker count")
    _require(type(shard_workers) is int and shard_workers > 0, "Expected a positive shard worker count")
    root = Path(root).resolve()
    manifest, digest, ready = _manifest(root, "TRAIN_VIEWS_READY.json")
    _require(manifest["format"] == "packed_train_view_v1" and manifest["status"] == ready["status"],
             "Unsupported packed view format or readiness status")
    _require(manifest["dt_s"] == .001 and manifest["window_lengths"] == [10, 32]
             and manifest["window_stride_ms"] == 8, "Unexpected training window parameters")
    files = _inventory(root, manifest["files"], full_hash, hash_workers)
    expected = _index_shots(_jsonl(root / "shots.jsonl"), root / "shots.jsonl")
    rejects = _index_shots(_jsonl(root / "rejected_shots.jsonl"), root / "rejected_shots.jsonl")
    _require(len(expected) == manifest["converted"] and len(rejects) == manifest["rejected"]
             and expected.keys().isdisjoint(rejects), "Incorrect packed shot counts")
    embedded = root / "split_assignments.json"
    if embedded.is_file():
        if split_manifest is not None:
            _require(_hash(Path(split_manifest)) == _hash(embedded), "Supplied and embedded split assignments differ")
        split_manifest = embedded
    frozen = None
    if split_manifest is not None:
        plan, frozen, split_hash = _read_split(Path(split_manifest))
        _require(manifest.get("split_manifest_sha256") == split_hash and manifest["split_seed"] == plan["seed"],
                 "Packed view references a different frozen split")
    experiments = {key for key, record in expected.items() if record["source_kind"] == "experiment"} | rejects.keys()
    if manifest.get("experiment_coverage") is not None:
        _require(frozen is not None, "Unified view requires its frozen split assignments")
        provenance = {(source["dataset_id"], source["manifest_sha256"]) for source in manifest["sources"]}
        _require(len(provenance) == len(manifest["sources"]) and all(
            (record["source_view_id"], record["source_view_manifest_sha256"]) in provenance
            for records in (expected, rejects) for record in records.values()
        ), "Unified view references a missing or duplicated source manifest")
        coverage = manifest["experiment_coverage"]
        if coverage["mode"] == "complete":
            _require(experiments == frozen.keys(), "Unified view is missing registered experiment shots")
        else:
            scope = root / "experiment_scope.txt"
            _require(coverage["mode"] == "explicit_subset" and manifest["status"] == "candidate"
                     and _hash(scope) == coverage["scope_sha256"], "Invalid explicit experiment subset")
            covered = {tuple(line.split(":")) for line in scope.read_text(encoding="utf-8").splitlines()}
            _require(experiments == covered <= frozen.keys(), "Candidate does not match its registered subset")
        _require(coverage["shots"] == len(experiments), "Incorrect experiment coverage count")
    _require(source is None or compare_source is None, "Choose a declared source or alternate source for verification")
    reference = source if source is not None else compare_source
    originals = None
    if reference is not None:
        reference = Path(reference).resolve()
        input_manifest, input_hash, _ = _manifest(reference, "PILOT_READY.json")
        if source is not None:
            _require(manifest["source"] == {"dataset_id": input_manifest["dataset_id"], "manifest_sha256": input_hash},
                     "Packed view references a different pilot")
        originals = _index_shots(input_manifest["shots"], reference / "manifest.json")
        converted_keys = {_input_key(record) for record in expected.values()}
        _require(len(converted_keys) == len(expected) and set(originals) == converted_keys | rejects.keys()
                 and all(originals[key]["status"] == "converted" for key in converted_keys)
                 and all(originals[key]["status"] == rejects[key]["status"] != "converted" for key in rejects),
                 "Packed shot set differs from the source pilot")
    check = partial(_check_shard, root=root, manifest=manifest, files=files, expected=expected, frozen=frozen,
                    reference=reference, originals=originals, declared_source=source is not None)
    seen, counts, total_windows, compact_shots = _check_shards(manifest["shards"], check, shard_workers)
    _require(seen == expected.keys() and counts == manifest["split_counts"], "Packed shot or split census mismatch")
    _require(compact_shots == manifest.get("compact_psi_shots", 0), "Compact PSI shot census mismatch")
    return {"dataset_id": manifest["dataset_id"], "manifest_sha256": digest, "shots": len(seen),
            "rejected": len(rejects), "shards": len(manifest["shards"]), "windows": total_windows,
            "split_counts": counts, "files": len(files), "full_hash": full_hash,
            "source_parity": reference is not None, "compact_psi_shots": compact_shots}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--source", type=Path, help="Verify the declared pilot and compare data rows and windows")
    sources.add_argument("--compare-source", type=Path, help="Compare with a compatible alternate dense or compact pilot")
    parser.add_argument("--full-hash", action="store_true", help="Rehash every packed data file")
    parser.add_argument("--hash-workers", type=int, default=1, help="Concurrent payload SHA-256 checks")
    parser.add_argument("--shard-workers", type=int, default=1, help="Concurrent structural shard checks")
    parser.add_argument("--split-manifest", type=Path, help="Verify assignments against an external frozen split plan")
    args = parser.parse_args()
    report = run(args.dataset, args.source, args.full_hash, compare_source=args.compare_source,
                 split_manifest=args.split_manifest, hash_workers=args.hash_workers, shard_workers=args.shard_workers)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
