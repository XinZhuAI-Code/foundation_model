"""按同炮号合并已对齐的主档与补充档，保留各自的源时钟。"""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import errno
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import re
from shutil import copyfile, disk_usage
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

import numpy as np

from a100_psi_codec import LINEAR_PSI_CODEC, PSI_PROVENANCE_DTYPE, decode_psi
from pack_a100_train_view import Source, _compact_psi, _open_source, _under
from prepare_a100_data import DEVICES, WINDOW_DTYPE, WINDOW_LENGTHS, _hash_file, _spatial_presence, _windows, write_json


STACKS = ("wave", "eq.scalar")
SETTINGS = ("dt_s", "psi_grid_shape", "window_lengths", "window_stride_ms", "window_kinds",
            "source_flags", "target_semantics")
SEGMENT = np.dtype([("segment_id", "<u4"), ("start_row", "<u8"),
                    ("n_rows", "<u8"), ("first_tick", "<i8")])
COPY_FALLBACK = {errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP}
PAYLOAD_BLOCK = 16 * 1024 * 1024
PSI_PATCH_COUNT = 13 * 13
SCRATCH_MAX_MIB = 2048
NPY_HEADER_RESERVE = 4096


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _npy(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


@dataclass
class ShotInput:
    source: Source
    index: int
    record: dict
    directory: Path | None
    metadata: dict
    assets: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)

    def asset(self, name):
        if name not in self.assets:
            _require(self.directory is not None and isinstance(name, str)
                     and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name), f"Invalid shot payload name: {name}")
            path = self.directory / name
            _require(not path.is_symlink() and path.is_file(), f"Missing or redirected payload: {path}")
            self.assets[name] = (path, self.source.verified(path))
        return self.assets[name]

    def array(self, name):
        if name not in self.arrays:
            self.arrays[name] = _npy(self.asset(name)[0])
        return self.arrays[name]

    @property
    def first(self):
        return self.metadata.get("first_tick", 0)

    @property
    def rows(self):
        return self.metadata.get("rows", 0)

    @property
    def end(self):
        return self.first + self.rows

    def lineage(self):
        keys = ("status", "directory", "error", "first_tick", "rows", "field_count", "windows")
        return {"batch": str(self.source.root), "manifest_sha256": self.source.digest,
                "record": {key: self.record[key] for key in keys if key in self.record},
                "source": self.metadata["source"], "skipped": self.metadata["skipped"]}


def _shot(source, index, record):
    if "directory" not in record:
        _require(record["status"] != "converted", f"Converted shot has no directory: {record}")
        return ShotInput(source, index, record, None, {"fields": [], "source": {}, "skipped": []})
    directory = _under(source.root, record["directory"])
    _require(directory.name == str(record["shot_id"]), f"Wrong shot directory: {directory}")
    source.verified(directory / "shot.json")
    metadata = _json(directory / "shot.json")
    _require(all(metadata[key] == record[key] for key in
                 ("shot_id", "device", "first_tick", "rows", "status", "field_count", "windows")),
             f"Shot metadata disagrees with manifest: {directory}")
    shot = ShotInput(source, index, record, directory, metadata)
    segments = shot.array("segments.npy")
    expected = np.array([(0, 0, shot.rows, shot.first)], dtype=SEGMENT)
    _require(segments.dtype == SEGMENT and np.array_equal(segments, expected),
             f"Expected one regular 1 kHz segment: {directory}")
    fields = metadata["fields"]
    _require(len(fields) == metadata["field_count"] == len({f["path"] for f in fields}),
             f"Missing or duplicated fields: {directory}")
    _require((metadata["status"] == "converted") == bool(fields), f"Incorrect shot status: {directory}")
    for field in fields:
        empty_radial = (field["valid_points"] == 0 and metadata["device"] == "MAST" and field["kind"] == "profile"
                        and field["shape"][1:] == [65] and field.get("radial_grid_id")
                        and "columns" not in field)
        _require(field["shape"][0] == shot.rows and all(n > 0 for n in field["shape"])
                 and (empty_radial or 0 < field["valid_points"] <= prod(field["shape"])),
                 f"Invalid field bounds: {directory}")
        if empty_radial:
            _require(not _dense(shot, field, "flags").any() and not _dense(shot, field, "values").any(),
                     f"Nonempty mask or values for an unsupported radial profile: {directory}/{field['path']}")
    return shot


def _files(root, directory, inherited):
    for path in sorted(directory.iterdir()):
        _require(path.is_file() and not path.is_symlink(), f"Unexpected shot payload: {path}")
        entry = inherited.get(path.name)
        if entry is None:
            entry = {"bytes": path.stat().st_size, "sha256": _hash_file(path)}
        yield {**entry, "path": path.relative_to(root).as_posix()}


def _retain(source_path, entry, output_path, inherited):
    try:
        os.link(source_path, output_path)
    except OSError as error:
        if error.errno not in COPY_FALLBACK:
            raise
        copyfile(source_path, output_path)
        _require(_hash_file(output_path) == entry["sha256"], f"Copied payload hash changed: {output_path}")
    inherited[output_path.name] = entry


def _link_asset(shot, name, output_path, inherited):
    if output_path.name not in inherited:
        _retain(*shot.asset(name), output_path, inherited)


def _passthrough(source, record, staging):
    if "directory" not in record:
        return []
    source_dir = _under(source.root, record["directory"])
    target = staging / record["directory"]
    target.mkdir(parents=True)
    inherited = {}
    for path in source_dir.iterdir():
        _require(path.is_file() and not path.is_symlink(), f"Unexpected shot payload: {path}")
        # 硬链接沿用已发布的载荷清单，复制回退则重新验哈希。
        _retain(path, source.entry(path), target / path.name, inherited)
    return list(_files(staging, target, inherited))


def _dense(shot, field, suffix):
    dtype = np.float32 if suffix == "values" else np.uint8
    storage = field["storage"]
    array = shot.array(f"{storage}.{suffix}.npy")
    _require(array.dtype == dtype and len(array) == shot.rows and array.flags.c_contiguous,
             f"Unexpected array dtype or layout: {shot.directory}/{storage}")
    if "columns" in field:
        lo, hi = field["columns"]
        _require(storage in STACKS and array.ndim == 2 and 0 <= lo < hi <= array.shape[1]
                 and hi - lo == prod(field["shape"][1:]), f"Invalid stack columns: {shot.directory}/{field['path']}")
        array = array[:, lo:hi].reshape(field["shape"])
    else:
        _require(storage not in STACKS and array.shape == tuple(field["shape"]),
                 f"Invalid dense shape: {shot.directory}/{field['path']}")
    return array


def _codec(shot, field):
    if field["native_values_file"] not in shot.arrays:
        _compact_psi(shot.source, shot.directory, field)
    return shot.array(field["native_values_file"]), shot.array(field["provenance_file"])


def _identity(shot, field):
    excluded = {"storage", "columns", "shape", "source_time_file", "coordinates", "encoding",
                "native_values_file", "provenance_file"}
    identity = {key: value for key, value in field.items() if key not in excluded}
    identity["source_metadata"] = {key: value for key, value in field["source_metadata"].items()
                                   if key != "source_file"}
    identity["shape_tail"] = field["shape"][1:]
    identity["clock_sha256"] = shot.asset(field["source_time_file"])[1]["sha256"]
    identity["coordinates"] = {
        axis: ({**coord, "file": shot.asset(coord["file"])[1]["sha256"]} if "file" in coord else coord)
        for axis, coord in field["coordinates"].items()
    }
    return identity


def _history(shot, field, first, end):
    start, stop = max(first, shot.first), min(end, shot.end)
    dims = (end - first, *field["shape"][1:])
    if start >= stop:
        return np.zeros(dims, np.float32), np.zeros(dims, np.uint8)
    rows = slice(start - shot.first, stop - shot.first)
    if field.get("encoding") is not None:
        native, provenance = _codec(shot, field)
        pair = decode_psi(native, provenance, rows)
    else:
        pair = tuple(_dense(shot, field, key)[rows] for key in ("values", "flags"))
    if start == first and stop == end:
        return pair
    result = tuple(np.zeros(dims, item.dtype) for item in pair)
    for output, data in zip(result, pair):
        output[start - first:stop - first] = data
    return result


def _deduplicate(left, right):
    shot, field = left
    other, alternative = right
    label = f"{shot.record['device']}:{shot.record['shot_id']} {field['path']}"
    _require(_identity(shot, field) == _identity(other, alternative), f"Conflicting field identity: {label}")
    first, end = min(shot.first, other.first), max(shot.end, other.end)
    block = max(1, min(4096, PAYLOAD_BLOCK // (32 * prod(field["shape"][1:]))))
    for tick in range(first, end, block):
        stop = min(tick + block, end)
        a, m = _history(shot, field, tick, stop)
        b, n = _history(other, alternative, tick, stop)
        _require(np.array_equal(m, n) and np.array_equal(a.view(np.uint32), b.view(np.uint32)),
                 f"Conflicting aligned field history: {label} (from tick {tick})")


def _auxiliaries(shot, field, output, inherited):
    # 每个输入保留自己的原生时钟和空间坐标，避免同名 sidecar 相互覆盖。
    prefix = f"source{shot.index:02d}."
    clock = field["source_time_file"]
    data = shot.array(clock)
    _require(data.shape == (field["source_frames"],) and data.dtype == np.float64,
             f"Invalid native clock: {shot.directory}/{clock}")
    _link_asset(shot, clock, output / (prefix + clock), inherited)
    field["source_time_file"] = prefix + clock
    for coordinate in field["coordinates"].values():
        if "file" not in coordinate:
            continue
        name = coordinate["file"]
        _require(shot.array(name).shape == tuple(coordinate["shape"]), f"Invalid coordinate array: {shot.directory}/{name}")
        _link_asset(shot, name, output / (prefix + name), inherited)
        coordinate["file"] = prefix + name
    native_profile = field["source_metadata"].get("native_profile_source")
    if native_profile is not None:
        name = native_profile["file"]
        _, entry = shot.asset(name)
        _require(entry["sha256"] == native_profile["sha256"],
                 f"Invalid native profile archive checksum: {shot.directory}/{name}")
        _link_asset(shot, name, output / (prefix + name), inherited)
        native_profile["file"] = prefix + name


def _place(target, source, offset, fill=0):
    end = offset + len(source)
    _require(0 <= offset <= end <= len(target), "Source extends outside merged tick range")
    target[:offset] = fill
    target[end:] = fill
    block = max(1, PAYLOAD_BLOCK // (prod(source.shape[1:]) * source.dtype.itemsize))
    for start in range(0, len(source), block):
        target[offset + start:offset + min(start + block, len(source))] = source[start:start + block]


def _memmap(path, dtype, shape):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _copy_generated(source, target, buffer):
    expected = source.stat().st_size
    total, digest = 0, sha256()
    view = memoryview(buffer)
    with source.open("rb", buffering=0) as stream, target.open("xb") as destination:
        while count := stream.readinto(buffer):
            block = view[:count]
            if destination.write(block) != count:
                raise OSError(f"Short generated array write: {target}")
            digest.update(block)
            total += count
    _require(total == expected and target.stat().st_size == total, f"Generated array size differs: {target}")
    return {"bytes": total, "sha256": digest.hexdigest()}


@dataclass
class _GeneratedArrays:
    output: Path
    scratch: Path | None = None
    limit: int = 0
    files: dict = field(default_factory=dict)
    reserved: int = 0

    def create(self, name, dtype, shape):
        _require(name not in self.files, f"Duplicate generated array: {name}")
        estimated = prod(shape) * np.dtype(dtype).itemsize + NPY_HEADER_RESERVE
        parent = self.output
        if (self.scratch is not None and self.reserved + estimated <= self.limit
                and disk_usage(self.scratch).free >= estimated):
            parent = self.scratch
            self.reserved += estimated
        path = parent / name
        self.files[name] = path
        return _memmap(path, dtype, shape)

    def path(self, name):
        return self.files.get(name, self.output / name)

    def install(self, entries, timings):
        scratch_files = [(name, path) for name, path in self.files.items() if path.parent == self.scratch]
        if timings is not None:
            total = sum(path.stat().st_size for path in self.files.values())
            local = sum(path.stat().st_size for _, path in scratch_files)
            timings["generated_array_bytes"] += total
            timings["generated_array_scratch_bytes"] += local
            timings["generated_array_direct_bytes"] += total - local
            timings["generated_array_scratch_peak_bytes"] = max(timings["generated_array_scratch_peak_bytes"], local)
        if not scratch_files:
            return
        buffer = bytearray(min(PAYLOAD_BLOCK, max(path.stat().st_size for _, path in scratch_files)))
        for name, path in scratch_files:
            target = self.output / name
            started = perf_counter()
            entry = _copy_generated(path, target, buffer)
            if timings is not None:
                timings["scratch_copy_and_hash_s"] += perf_counter() - started
            started = perf_counter()
            _require(_hash_file(target) == entry["sha256"], f"Copied generated array checksum differs: {target}")
            if timings is not None:
                timings["scratch_destination_verify_s"] += perf_counter() - started
            entries[name] = entry


def _spatial(shot, old, new, output, inherited, first, rows, generated=None):
    if generated is None:
        generated = _GeneratedArrays(output)
    if old.get("encoding") is not None:
        _, provenance = _codec(shot, old)
        for key, filename in (("native_values_file", "eq.psi.native.npy"), ("provenance_file", "eq.psi.provenance.npy")):
            if key == "native_values_file" or (shot.first == first and shot.rows == rows):
                _link_asset(shot, old[key], output / filename, inherited)
            else:
                plan = generated.create(filename, PSI_PROVENANCE_DTYPE, (rows,))
                _place(plan, provenance, shot.first - first, (-1, -1, 0.0, np.nan))
                plan.flush()
            new[key] = filename
        return
    for suffix in ("values", "flags"):
        data = _dense(shot, old, suffix)
        name = f"{new['storage']}.{suffix}.npy"
        if shot.first == first and shot.rows == rows:
            _link_asset(shot, f"{old['storage']}.{suffix}.npy", output / name, inherited)
        else:
            target = generated.create(name, data.dtype, tuple(new["shape"]))
            _place(target, data, shot.first - first)
            target.flush()


@dataclass
class _StackRun:
    source: np.ndarray
    row_offset: int
    source_columns: slice
    target_columns: slice


def _stack_runs(fields, suffix, first, rows):
    runs = []
    next_column = 0
    for shot, old, new in fields:
        old_lo, old_hi = old["columns"]
        lo, hi = new["columns"]
        offset = shot.first - first
        _require(0 <= offset <= offset + shot.rows <= rows, "Source extends outside merged tick range")
        _require(lo == next_column and hi - lo == old_hi - old_lo > 0, "Invalid merged stack columns")
        _dense(shot, old, suffix)
        source = shot.array(f"{old['storage']}.{suffix}.npy")
        previous = runs[-1] if runs else None
        if (previous is not None and previous.source is source and previous.row_offset == offset
                and previous.source_columns.stop == old_lo):
            previous.source_columns = slice(previous.source_columns.start, old_hi)
            previous.target_columns = slice(previous.target_columns.start, hi)
        else:
            runs.append(_StackRun(source, offset, slice(old_lo, old_hi), slice(lo, hi)))
        next_column = hi
    return runs


def _write_stack(target, runs):
    rows, width = target.shape
    block_rows = max(1, min(rows, PAYLOAD_BLOCK // (width * target.dtype.itemsize)))
    buffer = np.empty((block_rows, width), dtype=target.dtype)
    # 在内存中完成每个行块的填零与列拼接，再顺序写入整个 C-order 行块。
    for first in range(0, rows, block_rows):
        stop = min(first + block_rows, rows)
        block = buffer[:stop - first]
        block.fill(0)
        for run in runs:
            lo = max(first, run.row_offset)
            hi = min(stop, run.row_offset + len(run.source))
            if lo < hi:
                block[lo - first:hi - first, run.target_columns] = run.source[
                    lo - run.row_offset:hi - run.row_offset, run.source_columns
                ]
        target[first:stop] = block
    target.flush()


def _stacks(selected, output, inherited, first, rows, generated=None):
    if generated is None:
        generated = _GeneratedArrays(output)
    for key in STACKS:
        fields = [item for item in selected if item[2]["storage"] == key]
        if not fields:
            continue
        width = fields[-1][2]["columns"][1]
        origin = fields[0][0]
        for suffix, dtype in (("values", np.float32), ("flags", np.uint8)):
            name = f"{key}.{suffix}.npy"
            if (origin.first == first and origin.rows == rows
                    and all(shot is origin and old["columns"] == new["columns"] for shot, old, new in fields)
                    and origin.array(name).shape == (rows, width)
                    and origin.array(name).dtype == dtype and origin.array(name).flags.c_contiguous):
                _link_asset(origin, name, output / name, inherited)
                continue
            runs = _stack_runs(fields, suffix, first, rows)
            target = generated.create(name, dtype, (rows, width))
            _write_stack(target, runs)


def _psi_frame_masks(native):
    if (native.ndim != 3 or native.shape[1:] != (65, 65) or native.dtype.kind != "f"
            or native.dtype.itemsize not in (4, 8) or len(native) * PSI_PATCH_COUNT * 4 > PAYLOAD_BLOCK):
        return None
    masks = np.empty((len(native), PSI_PATCH_COUNT), dtype=np.uint32)
    size = max(1, PAYLOAD_BLOCK // (65 * 65 * (native.dtype.itemsize + 3)))
    safe_limit = np.finfo(np.float32).max / 4
    for first in range(0, len(native), size):
        block = native[first:first + size]
        finite = np.isfinite(block)
        # 端点在此界内且权重在 [0,1] 时，原精度减法和插值都不会溢出。
        if np.any(finite & (abs(block) > safe_limit)):
            return None
        cells = finite.reshape(-1, 13, 5, 13, 5).transpose(0, 1, 3, 2, 4).reshape(-1, PSI_PATCH_COUNT, 25)
        masks[first:first + len(block)] = np.packbits(cells, axis=-1).view(np.uint32).reshape(-1, PSI_PATCH_COUNT)
    return masks


def _psi_window_presence(native, plan, rows, frame_masks):
    if (native.ndim != 3 or len(native) < 2 or native.shape[1:] != (65, 65) or native.dtype.kind not in "fiu"
            or plan.ndim != 1 or plan.dtype != PSI_PROVENANCE_DTYPE):
        return _spatial_presence(decode_psi(native, plan, rows)[1], "psi")
    records = plan[rows]
    left, right = records["left_frame"], records["right_frame"]
    supported = left >= 0
    if np.any((left < -1) | (right < left) | ((right >= 0) != supported) | (right >= len(native))):
        raise ValueError("PSI provenance references an invalid source frame")
    presence = np.zeros((len(records), PSI_PATCH_COUNT), dtype=bool)
    if not np.any(supported):
        return presence
    alpha = records["alpha"][supported]
    if frame_masks is None or not np.all((alpha >= 0) & (alpha <= 1)):
        selected = rows.start + np.flatnonzero(supported)
        presence[supported] = _spatial_presence(decode_psi(native, plan, selected)[1], "psi")
    else:
        # 每个 5×5 块至少有一个同时在左右帧有效的像素，才计入窗口。
        presence[supported] = (frame_masks[left[supported]] & frame_masks[right[supported]]) != 0
    return presence


def _rebuild_windows(output, fields, first_tick, rows, generated=None):
    if generated is None:
        generated = _GeneratedArrays(output)
    masks = [generated.path(f"{key}.flags.npy") for key in STACKS]
    wave, eq = [_npy(path) if path.exists() else np.empty((rows, 0), np.uint8) for path in masks]
    spatial = []
    for field in fields:
        if "columns" in field:
            continue
        if field.get("encoding") is not None:
            native = _npy(generated.path(field["native_values_file"]))
            spatial.append(("psi", native, _npy(generated.path(field["provenance_file"])), _psi_frame_masks(native)))
        else:
            spatial.append((field["kind"], _npy(generated.path(f"{field['storage']}.flags.npy")), None, None))
    max_width = max((prod(array.shape[1:]) for _, array, _, _ in spatial), default=1)
    index_width = wave.shape[1] + eq.shape[1] + sum(PSI_PATCH_COUNT if kind == "psi" else 1 for kind, _, _, _ in spatial)
    size = max(1, min(4096, PAYLOAD_BLOCK // max(32 * max_width, 8 * index_width, 1)))
    blocks = []
    for start in range(0, rows, size):
        left, right = max(0, start - max(WINDOW_LENGTHS) + 1), min(start + size, rows)
        sl = slice(left, right)
        flags = [_spatial_presence(data[sl], kind) if plan is None else _psi_window_presence(data, plan, sl, masks)
                 for kind, data, plan, masks in spatial]
        windows = _windows(right - left, first_tick + left, wave[sl], eq[sl], flags)
        windows = windows[windows["end_row"] >= start - left]
        windows["end_row"] += left
        blocks.append(windows)
    return np.concatenate(blocks) if blocks else np.empty(0, dtype=WINDOW_DTYPE)


def _aligned_window_index(shot, *, require_wave_saturation):
    windows = shot.array("windows.npy")
    if windows.dtype != WINDOW_DTYPE or windows.ndim != 1 or len(windows) != shot.record["windows"]:
        return None
    first_end = WINDOW_LENGTHS[0] - 1 + (-(shot.first + WINDOW_LENGTHS[0] - 1) % 8)
    expected_wave_count = max(0, 1 + (shot.rows - 1 - first_end) // 8)
    wave_count, previous = 0, -1
    for first in range(0, len(windows), 16_384):
        block = windows[first:first + 16_384]
        ends, kinds, flags = block["end_row"], block["kind"], block["window_length_flags"]
        longest = np.where(flags & 2, WINDOW_LENGTHS[1], WINDOW_LENGTHS[0])
        if (np.any(block["segment_id"] != 0) or np.any(kinds > 1) or np.any((flags < 1) | (flags > 3))
                or np.any(ends >= shot.rows) or np.any(ends + 1 < longest)
                or np.any((ends.astype(np.int64) + shot.first) % 8)):
            return None
        order = ends.astype(np.int64) * 2 + kinds
        if order[0] <= previous or np.any(order[1:] <= order[:-1]):
            return None
        previous = int(order[-1])
        wave = kinds == 0
        next_wave = wave_count + int(wave.sum())
        if require_wave_saturation:
            expected_ends = first_end + 8 * np.arange(wave_count, next_wave, dtype=np.uint64)
            expected_flags = 1 | ((expected_ends + 1 >= WINDOW_LENGTHS[1]).astype(np.uint8) << 1)
            if not np.array_equal(ends[wave], expected_ends) or not np.array_equal(flags[wave], expected_flags):
                return None
        wave_count = next_wave
    if ((require_wave_saturation and wave_count != expected_wave_count)
            or wave_count != shot.record["wave_windows"]
            or len(windows) - wave_count != shot.record["equilibrium_windows"]):
        return None
    return windows


def _reuse_windows(inputs, selected, first, rows):
    equilibrium = {new["path"]: shot for shot, _, new in selected if new["storage"] != "wave"}
    for shot in inputs:
        fields = shot.metadata["fields"]
        if not fields or shot.first != first or shot.rows != rows:
            continue
        unchanged = len(fields) == len(selected) and all(owner is shot for owner, _, _ in selected)
        reference_equilibrium = {field["path"] for field in fields if field["storage"] != "wave"}
        same_equilibrium = (equilibrium.keys() == reference_equilibrium
                            and all(owner is shot for owner in equilibrium.values()))
        if unchanged or same_equilibrium:
            # 波形的两个有效通道已覆盖全部窗长和结束位置时，新增波形不会改变平衡窗资格。
            windows = _aligned_window_index(shot, require_wave_saturation=not unchanged)
            if windows is not None:
                return windows, "unchanged" if unchanged else "wave_saturated"
    return None, None


def _merged_source(inputs, duplicates, replacements):
    source = deepcopy(inputs[0].metadata["source"])
    for shot in inputs[1:]:
        for key in ("geometry_id", "geometry_version", "limiter"):
            if key in shot.metadata["source"]:
                value = shot.metadata["source"][key]
                _require(source.setdefault(key, value) == value, f"Conflicting shot geometry: {shot.directory}")
        for key in ("source_files", "duplicate_relationships"):
            if key in shot.metadata["source"]:
                entries = source.setdefault(key, [])
                for value in shot.metadata["source"][key]:
                    if value not in entries:
                        entries.append(value)
    source["merge_inputs"] = [shot.lineage() for shot in inputs]
    source["merge_deduplicated_fields"] = duplicates
    if replacements:
        source["merge_replaced_fields"] = replacements
    return source


def _default_fields(inputs):
    kept, duplicates = {}, []
    for shot in inputs:
        for field in shot.metadata["fields"]:
            path = field["path"]
            if path in kept:
                _deduplicate(kept[path], (shot, field))
                duplicates.append({"path": path, "source_batch": str(shot.source.root),
                                   "source_metadata": field["source_metadata"]})
            else:
                kept[path] = (shot, field)
    return [kept[path] for path in sorted(kept)], duplicates, []


def _input_layout(inputs):
    return {(id(shot), id(field)): (field["path"], field["storage"], tuple(field["shape"]), tuple(field.get("columns", ())))
            for shot in inputs for field in shot.metadata["fields"]}


def _selected_fields(inputs, field_selector):
    if field_selector is None:
        return _default_fields(inputs)
    layout = _input_layout(inputs)
    retained, duplicates, replacements = field_selector(inputs)
    retained = list(retained)
    _require(_input_layout(inputs) == layout
             and all((id(shot), id(field)) in layout for shot, field in retained),
             "Field selector must use the original input fields and preserve their storage layout")
    _require(len({field["path"] for _, field in retained}) == len(retained), "Field selector retained duplicate paths")
    return retained, list(duplicates), list(replacements)


def _merge_shot(inputs, staging, *, reuse_aligned_windows=False, timings=None, scratch=None, scratch_bytes=0,
                field_selector=None):
    started = perf_counter()
    primary = inputs[0]
    record = primary.record
    device = record["device"]
    retained, duplicates, replacements = _selected_fields(inputs, field_selector)
    primary_paths = {field["path"] for field in primary.metadata["fields"]}
    added = sum(shot is not primary and field["path"] not in primary_paths for shot, field in retained)
    if not retained and not any(shot.directory is not None for shot in inputs):
        return {**record, "supplement_merge": [shot.lineage() for shot in inputs]}, [], added, len(duplicates), len(replacements)
    populated = [shot for shot in inputs if shot.metadata["fields"]]
    first = min((shot.first for shot in populated), default=0)
    end = max((shot.end for shot in populated), default=0)
    rows = end - first
    _require(0 <= rows <= 10_000_001, f"Merged shot span too large: {device}:{record['shot_id']} ({rows} ticks)")
    temporary = staging / f"shot-{record['shot_id']}"
    temporary.mkdir()
    generated = _GeneratedArrays(temporary, scratch, scratch_bytes)
    inherited, selected, widths = {}, [], Counter()
    have_psi = False
    if timings is not None:
        timings["selection_and_duplicates_s"] += perf_counter() - started
    started = perf_counter()
    for number, (shot, field) in enumerate(retained):
        new = deepcopy(field)
        new["shape"][0] = rows
        if "columns" in new:
            storage = new["storage"]
            _require(storage in STACKS and new.get("encoding") is None, f"Invalid stacked field: {new['path']}")
            lo = widths[storage]
            widths[storage] += prod(new["shape"][1:])
            new["columns"] = [lo, widths[storage]]
        else:
            _require(new["kind"] in {"psi", "profile"}, f"Unexpected standalone field: {new['path']}")
            if new["kind"] == "psi":
                _require(not have_psi, f"Two independent PSI fields in {device}:{record['shot_id']}")
                have_psi = True
            new["storage"] = "eq.psi" if new["kind"] == "psi" else f"profile.{number}"
            _spatial(shot, field, new, temporary, inherited, first, rows, generated)
        _auxiliaries(shot, new, temporary, inherited)
        selected.append((shot, field, new))
    fields = [new for _, _, new in selected]
    if timings is not None:
        timings["spatial_and_auxiliaries_s"] += perf_counter() - started
    started = perf_counter()
    _stacks(selected, temporary, inherited, first, rows, generated)
    if timings is not None:
        timings["stacks_s"] += perf_counter() - started
    started = perf_counter()
    windows, reuse = (_reuse_windows(inputs, selected, first, rows)
                      if reuse_aligned_windows and field_selector is None else (None, None))
    if windows is None:
        windows = _rebuild_windows(temporary, fields, first, rows, generated)
    np.save(temporary / "windows.npy", windows, allow_pickle=False)
    if timings is not None:
        timings["windows_s"] += perf_counter() - started
        timings[f"window_index_{reuse or 'rebuilt'}"] += 1
    generated.install(inherited, timings)
    np.save(temporary / "segments.npy", np.array([(0, 0, rows, first)], dtype=SEGMENT), allow_pickle=False)
    layout = [(f["path"], f["shape"][1:], f["axes"], f.get("radial_grid_id")) for f in fields]
    layout_id = sha256(json.dumps(layout).encode()).hexdigest()[:12]
    directory = staging / device / "experiment" / "pilot" / layout_id / str(record["shot_id"])
    skipped = [reason for shot in inputs for reason in shot.metadata["skipped"]]
    skipped.extend(str(shot.record["error"]) for shot in inputs if shot.directory is None and "error" in shot.record)
    summary = {"device": device, "shot_id": record["shot_id"], "split": "pilot", "layout_id": layout_id,
               "status": "converted" if fields else "no_usable_fields",
               "rows": rows, "first_tick": first, "field_count": len(fields), "has_psi": have_psi,
               "windows": len(windows), "wave_windows": int((windows["kind"] == 0).sum()),
               "equilibrium_windows": int((windows["kind"] == 1).sum()), "skipped_count": len(skipped)}
    write_json(temporary / "shot.json", {**summary, "fields": fields, "skipped": skipped,
                                         "source": _merged_source(inputs, duplicates, replacements)})
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(directory)
    result = {**summary, "directory": directory.relative_to(staging).as_posix(),
              "supplement_fields_added": added, "supplement_fields_deduplicated": len(duplicates)}
    if field_selector is not None:
        result["supplement_fields_replaced"] = len(replacements)
    started = perf_counter()
    files = list(_files(staging, directory, inherited))
    if timings is not None:
        timings["output_inventory_and_hash_s"] += perf_counter() - started
    return result, files, added, len(duplicates), len(replacements)


def _check_device(records, device):
    for record in records:
        _require(record["device"] == device and re.fullmatch(r"[0-9]+", str(record["shot_id"])),
                 f"Invalid {device} shot: {record}")


def _sources(primary_path, supplements, allow_unused, device="EAST"):
    _require(device in DEVICES, f"Unsupported device: {device}")
    _require(len(set([primary_path, *supplements])) == len(supplements) + 1, "Input views must be distinct")
    primary = _open_source(primary_path)
    _require(primary.manifest["window_stride_ms"] == 8 and primary.manifest["psi_grid_shape"] == [65, 65],
             "Expected 8 ms window stride and a 65x65 R/Z grid")
    primary_records = {r["shot_id"]: r for r in primary.manifest["shots"]}
    _require(len(primary_records) == len(primary.manifest["shots"]) and primary_records,
             f"Empty or duplicated primary shot list: {primary_path}")
    _check_device(primary_records.values(), device)
    by_shot, manifest, coverage = defaultdict(list), deepcopy(primary.manifest), []
    for index, path in enumerate(supplements, 1):
        source = _open_source(path)
        _require(all(source.manifest[key] == primary.manifest[key] for key in SETTINGS),
                 f"Incompatible 1 kHz/window settings: {path}")
        records = {r["shot_id"]: r for r in source.manifest["shots"]}
        _require(len(records) == len(source.manifest["shots"]), f"Duplicate supplement shots: {path}")
        _check_device(records.values(), device)
        unused = sorted(records.keys() - primary_records.keys(), key=int)
        _require(not unused or allow_unused,
                 f"Supplement IDs outside primary scope in {path}: {unused[:8]} (total {len(unused)})")
        for shot in records.keys() & primary_records.keys():
            by_shot[shot].append((source, index, records[shot]))
        coverage.append({"path": str(path), "manifest_sha256": source.digest,
                         "matched_shots": len(records) - len(unused), "unused_shot_ids": unused})
        for key, value in source.manifest.get("devices", {}).items():
            _require(manifest["devices"].setdefault(key, value) == value, f"Conflicting R/Z grid: {path}")
        for key, spec in source.manifest.get("radial_grids", {}).items():
            current = manifest.setdefault("radial_grids", {}).setdefault(key, deepcopy(spec))
            _require(all(current.get(k) == spec.get(k) for k in (current.keys() | spec.keys()) - {"fields"}),
                     f"Conflicting radial grid {key}: {path}")
            current["fields"] = sorted(set(current["fields"]) | set(spec["fields"]))
        if "radial_flags" in source.manifest:
            _require(manifest.setdefault("radial_flags", source.manifest["radial_flags"]) == source.manifest["radial_flags"],
                     f"Conflicting radial flag definitions: {path}")
    return primary, primary_records, by_shot, manifest, coverage


def run(primary_path, supplements, output, *, allow_unused=False, reuse_aligned_windows=False, timings=False,
        scratch_dir=None, scratch_max_mib=SCRATCH_MAX_MIB, device="EAST", field_selector=None):
    """合并同装置实炮。字段选择器返回有序原字段、去重证据和替换证据。"""
    started = perf_counter()
    supplements = tuple(supplements)
    _require(not any(output.is_relative_to(path) or path.is_relative_to(output)
                     for path in (primary_path, *supplements)), "Input and output views must be separate")
    if output.exists():
        raise FileExistsError(output)
    _require(type(scratch_max_mib) is int and scratch_max_mib > 0, "Scratch limit must be positive")
    if scratch_dir is not None:
        scratch_dir = scratch_dir.resolve(strict=True)
        _require(scratch_dir.is_dir() and not any(scratch_dir.is_relative_to(path) or path.is_relative_to(scratch_dir)
                                                 for path in (primary_path, *supplements, output)),
                 "Use an existing scratch directory separate from input and output views")
    source_scope = _sources(primary_path, supplements, allow_unused, device)
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix = f".{output.name}.partial-"
    transaction = (TemporaryDirectory(prefix=prefix, dir=output.parent, ignore_cleanup_errors=os.name == "nt")
                   if scratch_dir is not None else nullcontext())
    with transaction as work:
        staging = Path(mkdtemp(prefix=prefix, dir=output.parent)) if work is None else Path(work) / output.name
        staging.mkdir(exist_ok=True)
        return _assemble(source_scope, output, staging, started, reuse_aligned_windows=reuse_aligned_windows,
                         timings=timings, scratch_dir=scratch_dir, scratch_bytes=scratch_max_mib * 1024 * 1024,
                         field_selector=field_selector)


def _assemble(source_scope, output, staging, started, *, reuse_aligned_windows, timings, scratch_dir, scratch_bytes,
              field_selector):
    primary, records, by_shot, manifest, coverage = source_scope
    results, files = [], []
    counts, radial = Counter(), Counter()
    if field_selector is not None:
        counts["fields_replaced"] = 0
    phase = Counter() if timings else None
    for shot_id, record in records.items():
        if shot_id in by_shot:
            opened = perf_counter()
            inputs = (_shot(primary, 0, record), *(_shot(*entry) for entry in by_shot[shot_id]))
            if phase is not None:
                phase["open_shot_metadata_s"] += perf_counter() - opened
            local = (TemporaryDirectory(prefix=f"{record['device'].lower()}-{shot_id}-", dir=scratch_dir,
                                        ignore_cleanup_errors=os.name == "nt")
                     if scratch_dir is not None else nullcontext())
            with local as scratch:
                result, payload, added, duplicates, replaced = _merge_shot(
                    inputs, staging, reuse_aligned_windows=reuse_aligned_windows, timings=phase,
                    scratch=Path(scratch) if scratch is not None else None, scratch_bytes=scratch_bytes,
                    field_selector=field_selector)
            counts.update({"fields_added": added, "fields_deduplicated": duplicates,
                           "promoted_shots": int(record["status"] != "converted" and result["status"] == "converted")})
            if field_selector is not None:
                counts["fields_replaced"] += replaced
        else:
            opened = perf_counter()
            result, payload = record, _passthrough(primary, record, staging)
            if phase is not None:
                phase["passthrough_s"] += perf_counter() - opened
        if "directory" in result:
            metadata = _json(staging / result["directory"] / "shot.json")
            radial.update(f["radial_grid_id"] for f in metadata["fields"] if "radial_grid_id" in f)
        results.append(result)
        files.extend(payload)
    _require({r["shot_id"] for r in results} == set(records) and len(results) == len(records),
             "Merged coverage does not match the primary shot list")
    manifest.update({"dataset_id": output.name, "created_utc": datetime.now(timezone.utc).isoformat(),
                     "shots": results, "files": files, "radial_counts": radial,
                     "supplement_merge": {"primary": str(primary.root), "primary_manifest_sha256": primary.digest,
                                          "supplements": coverage, "merged_shots": len(by_shot), **counts,
                                          "code_sha256": _hash_file(Path(__file__))}})
    path = staging / "manifest.json"
    write_json(path, manifest)
    write_json(staging / "PILOT_READY.json", {
        "dataset_id": output.name, "converted": sum(r["status"] == "converted" for r in results),
        "manifest_sha256": _hash_file(path),
    })
    if output.exists():
        raise FileExistsError(output)
    staging.rename(output)
    summary = {"output": str(output), "shots": len(results), "merged_shots": len(by_shot), **counts}
    if phase is not None:
        summary["timing"] = {"wall_s": perf_counter() - started, **phase}
    print(json.dumps(summary), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-unused-supplement", action="store_true",
                        help="Record out-of-scope supplement IDs without adding them to the primary batch")
    parser.add_argument("--reuse-aligned-windows", action="store_true",
                        help="Reuse validated input eligibility when identical bounds and retained fields prove parity")
    parser.add_argument("--timings", action="store_true", help="Report batch phase timings to stdout")
    parser.add_argument("--scratch-dir", type=Path,
                        help="Stage generated arrays per shot in an existing local scratch directory")
    parser.add_argument("--scratch-max-mib", type=int, default=SCRATCH_MAX_MIB,
                        help="Maximum generated-array scratch MiB per shot")
    args = parser.parse_args()
    run(args.primary.resolve(), [p.resolve() for p in args.supplement], args.output.resolve(),
        allow_unused=args.allow_unused_supplement, reuse_aligned_windows=args.reuse_aligned_windows,
        timings=args.timings, scratch_dir=args.scratch_dir, scratch_max_mib=args.scratch_max_mib)


if __name__ == "__main__":
    main()
