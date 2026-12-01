"""用固定窗口序列测量 A100 训练视图的只读 mmap 吞吐。"""

import argparse
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import groupby, islice
import json
from pathlib import Path
import re
import sys
from threading import local
from time import perf_counter

import numpy as np

from a100_psi_codec import LINEAR_PSI_CODEC, PSI_PROVENANCE_DTYPE, decode_psi
from pack_a100_train_view import READY, SEGMENT_DTYPE, _under
from prepare_a100_data import DEVICES, WINDOW_DTYPE, WINDOW_LENGTHS, _hash_file, write_json


KINDS = {"waveform_mae": 0, "equilibrium_mae": 1}
WORKER = local()


def _open_manifest(root):
    path = root / "manifest.json"
    digest = _hash_file(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    ready = json.loads((root / READY).read_text(encoding="utf-8"))
    if ready["dataset_id"] != manifest["dataset_id"] or ready["manifest_sha256"] != digest:
        raise ValueError(f"Unverified packed view: {root}")
    if manifest.get("format") != "packed_train_view_v1" or manifest.get("window_lengths") != list(WINDOW_LENGTHS):
        raise ValueError("Expected packed_train_view_v1 with 10/32 point windows")
    return manifest, digest


def _windows(root, shard):
    path = _under(root, shard["path"]) / "windows.npy"
    windows = np.load(path, mmap_mode="r", allow_pickle=False)
    if windows.dtype != WINDOW_DTYPE or windows.shape != (shard["windows"],):
        raise ValueError(f"Unexpected window index: {path}")
    return windows


def _eligible(windows, kind, length_bit):
    return (windows["kind"] == kind) & ((windows["window_length_flags"] & length_bit) != 0)


def _shard_index(root, shard):
    path = _under(root, shard["path"])
    segments = np.load(path / "segments.npy", allow_pickle=False)
    with (path / "shots.jsonl").open(encoding="utf-8") as stream:
        shots = [json.loads(line) for line in stream if line.strip()]
    if len(shots) != shard["shots"] or segments.dtype != SEGMENT_DTYPE or segments.shape != (shard["segments"],):
        raise ValueError(f"Unexpected shot or segment index: {path}")

    offset = 0
    for index, shot in enumerate(shots):
        if (shot["shot_index"] != index or shot["device"] != shard["device"] or shot["split"] != shard["split"]
                or shot["start_row"] != offset or shot["rows"] <= 0):
            raise ValueError(f"Invalid shot bounds in {path}: {shot['shot_id']}")
        offset += shot["rows"]
    owners = segments["shot_index"]
    if (offset != shard["rows"] or not np.array_equal(segments["segment_id"], np.arange(len(segments)))
            or np.any(owners >= len(shots)) or np.any(segments["n_rows"] == 0)):
        raise ValueError(f"Invalid segment IDs or row counts: {path}")
    start = np.asarray([shot["start_row"] for shot in shots], dtype=np.uint64)[owners]
    stop = np.asarray([shot["start_row"] + shot["rows"] for shot in shots], dtype=np.uint64)[owners]
    segment_start = segments["start_row"]
    if np.any((segment_start < start) | (segment_start >= stop) | (segments["n_rows"] > stop - segment_start)):
        raise ValueError(f"Segment crosses shot boundary: {path}")
    return segments, shots


def _eligible_rows(root, shard, segments, kind, length, length_bit):
    windows = _windows(root, shard)
    selected = windows[_eligible(windows, kind, length_bit)]
    if np.any(selected["segment_id"] >= len(segments)):
        raise ValueError(f"Window references an unknown segment: {shard['path']}")
    bounds = segments[selected["segment_id"]]
    ends, start = selected["end_row"], bounds["start_row"]
    if np.any((ends < start) | (ends - start < length - 1) | (ends >= start + bounds["n_rows"])):
        raise ValueError(f"Window crosses segment boundary: {shard['path']}")
    return bounds["shot_index"], ends


def _storage(root, shard, kind, shots, selected_shots):
    path = _under(root, shard["path"])
    layout = json.loads((path / "layout.json").read_text(encoding="utf-8"))
    if layout["layout_id"] != shard["layout_id"] or layout["device"] != shard["device"]:
        raise ValueError(f"Layout identity mismatch: {path}")
    arrays = layout["arrays"]
    if kind == "waveform_mae":
        arrays = {"wave": arrays["wave"]}
    files = []
    for prefix, tail in sorted(arrays.items()):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", prefix):
            raise ValueError(f"Invalid array prefix: {prefix}")
        if any(size <= 0 for size in tail):
            raise ValueError(f"Invalid array shape for {path / prefix}: {tail}")
        shape = (shard["rows"], *tail)
        files.extend((path / f"{prefix}.{suffix}.npy", dtype, shape)
                     for suffix, dtype in (("values", np.float32), ("flags", np.uint8)))
    compact = {}
    encoded = [field for field in layout.get("fields", ()) if field.get("encoding") is not None]
    if kind == "equilibrium_mae" and encoded:
        field = encoded[0]
        native_file, provenance_file = "eq.psi.native.npy", "eq.psi.provenance.npy"
        if (len(encoded) != 1 or field["encoding"] != LINEAR_PSI_CODEC or field["storage"] != "eq.psi"
                or field["shape_tail"] != [65, 65] or "eq.psi" in arrays
                or field.get("native_values_file") != native_file or field.get("provenance_file") != provenance_file):
            raise ValueError(f"Invalid compact PSI layout: {path}")
        for shot_index in selected_shots:
            shot = shots[shot_index]
            metadata = f"source/{shot['shot_id']}/shot.json"
            if shot["source_metadata"] != metadata:
                raise ValueError(f"Invalid compact PSI source path in {path}: {shot['shot_id']}")
            directory = _under(path, metadata).parent
            compact[shot_index] = (shot["start_row"],
                                   (directory / native_file, None, (None, 65, 65)),
                                   (directory / provenance_file, PSI_PROVENANCE_DTYPE, (shot["rows"],)))
    if not files and not compact:
        raise ValueError(f"Missing payload arrays: {path}")
    return tuple(files), compact


def _sequence(root, manifest, *, kind, length, samples, seed, split, source_kind, devices):
    length_bit = 1 << WINDOW_LENGTHS.index(length)
    kind_id = KINDS[kind]
    population, indexes = [], []
    for shard in sorted(manifest["shards"], key=lambda item: item["path"]):
        path = Path(shard["path"])
        if len(path.parts) != 5 or path.parts[0] != shard["device"] or path.parts[2] != shard["split"]:
            raise ValueError(f"Invalid packed shard identity: {path}")
        if shard["split"] != split or path.parts[1] != source_kind or shard["device"] not in devices:
            continue
        segments, shots = _shard_index(root, shard)
        owners, _ = _eligible_rows(root, shard, segments, kind_id, length, length_bit)
        counts = np.bincount(owners, minlength=len(shots))
        shard_id = len(indexes)
        indexes.append((shard, segments, shots))
        population.extend((shard["device"], str(shot["shot_id"]), shard_id, shot_index, int(count))
                          for shot_index, (shot, count) in enumerate(zip(shots, counts)) if count)
    if not population:
        raise ValueError(f"No eligible {kind} windows for {source_kind}/{split} at length {length}")

    # 抽样序列以逻辑炮和炮内行号排序，不依赖密集和紧凑视图的分片边界。
    population.sort(key=lambda item: item[:2])
    if any(a[:2] == b[:2] for a, b in zip(population, population[1:])):
        raise ValueError("Duplicate shot identity in the eligible population")
    offsets = np.r_[0, np.cumsum([item[4] for item in population], dtype=np.int64)]
    total = int(offsets[-1])
    draws = np.random.default_rng(seed).choice(total, size=min(total, samples), replace=False)
    shot_ids = np.searchsorted(offsets[1:], draws, side="right")
    shard_ids = np.asarray([population[shot_id][2] for shot_id in shot_ids])
    sequence = [None] * len(draws)
    storage = {}
    for shard_id in np.unique(shard_ids):
        shard, segments, shots = indexes[shard_id]
        owners, ends = _eligible_rows(root, shard, segments, kind_id, length, length_bit)
        positions = np.flatnonzero(shard_ids == shard_id)
        selected_shots = []
        for shot_id in np.unique(shot_ids[positions]):
            _, _, _, shot_index, count = population[shot_id]
            shot_positions = positions[shot_ids[positions] == shot_id]
            shot_ends = np.sort(ends[owners == shot_index])
            if len(shot_ends) != count or np.any(shot_ends[1:] == shot_ends[:-1]):
                raise ValueError(f"Window counts changed or duplicated in {shard['path']}")
            selected_shots.append(shot_index)
            for position, end in zip(shot_positions, shot_ends[draws[shot_positions] - offsets[shot_id]]):
                stop = int(end) + 1
                sequence[position] = int(shard_id), stop - length, stop, shot_index
        storage[int(shard_id)] = _storage(root, shard, kind, shots, selected_shots)

    digest = sha256()
    digest.update(f"{kind}\t{length}\n".encode())
    for shard_id, _, stop, shot_index in sequence:
        shot = indexes[shard_id][2][shot_index]
        local_end = stop - shot["start_row"] - 1
        digest.update(f"{shot['device']}\t{shot['shot_id']}\t{local_end}\n".encode("utf-8"))
    return sequence, storage, total, digest.hexdigest()


class _ArrayCache:
    def __init__(self, limit):
        self.limit = limit
        self.arrays = OrderedDict()
        self.opens = 0
        self.hits = 0

    def get(self, path, dtype, shape):
        array = self.arrays.get(path)
        if array is not None:
            self.arrays.move_to_end(path)
            self.hits += 1
            return array
        if len(self.arrays) == self.limit:
            self.arrays.popitem(last=False)
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        actual_shape = (None, *array.shape[1:]) if shape[0] is None else array.shape
        dtype_ok = array.dtype.kind in "fiu" if dtype is None else array.dtype == dtype
        if (not dtype_ok or actual_shape != shape or not array.flags.c_contiguous
                or path.stat().st_size != array.offset + array.nbytes):
            raise ValueError(f"Invalid array payload: {path}")
        self.arrays[path] = array
        self.opens += 1
        return array


def _init_worker(cache_files):
    WORKER.cache = _ArrayCache(cache_files)


def _read_batch(batch, storage):
    cache = WORKER.cache
    start_opens, start_hits = cache.opens, cache.hits
    materialized = compact_samples = decoded_bytes = 0
    for shard_id, group in groupby(batch, key=lambda window: window[0]):
        windows = tuple(group)
        dense, compact = storage[shard_id]
        for path, dtype, shape in dense:
            array = cache.get(path, dtype, shape)
            for _, start, stop, _ in windows:
                # 复制实际切片来触发读取，mmap 视图本身不会触碰数据页。
                block = np.array(array[start:stop], copy=True, order="C")
                materialized += block.nbytes
        if compact:
            for shot_index, shot_windows in groupby(windows, key=lambda window: window[3]):
                shot_start, native_file, provenance_file = compact[shot_index]
                native, provenance = cache.get(*native_file), cache.get(*provenance_file)
                for _, start, stop, _ in shot_windows:
                    local_start, local_stop = start - shot_start, stop - shot_start
                    if not 0 <= local_start < local_stop <= len(provenance):
                        raise ValueError(f"Out-of-bounds compact PSI window: {provenance_file[0]}")
                    values, flags = decode_psi(native, provenance, slice(local_start, local_stop))
                    decoded_bytes += values.nbytes + flags.nbytes
                    compact_samples += 1
    return (materialized + decoded_bytes, cache.opens - start_opens, cache.hits - start_hits,
            compact_samples, decoded_bytes)


def _pass(pool, batches, storage, prefetch):
    remaining = iter(batches)
    started = perf_counter()
    pending = deque(pool.submit(_read_batch, batch, storage) for batch in islice(remaining, prefetch))
    waits = []
    materialized = opens = hits = compact_samples = decoded_bytes = 0
    while pending:
        before = perf_counter()
        size, new_maps, cached_maps, decoded_samples, decoded = pending.popleft().result()
        waits.append((perf_counter() - before) * 1000)
        materialized += size
        opens += new_maps
        hits += cached_maps
        compact_samples += decoded_samples
        decoded_bytes += decoded
        batch = next(remaining, None)
        if batch is not None:
            pending.append(pool.submit(_read_batch, batch, storage))
    elapsed = perf_counter() - started
    samples = sum(len(batch) for batch in batches)
    return {"samples": samples, "batches": len(batches), "wall_s": elapsed, "samples_per_s": samples / elapsed,
            "p95_batch_wait_ms": float(np.percentile(waits, 95)), "materialized_bytes": materialized,
            "compact_psi_samples": compact_samples, "decoded_psi_bytes": decoded_bytes,
            "mmap_opens": opens, "mmap_cache_hits": hits}


def _peak_rss_bytes():
    if sys.platform.startswith("linux"):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return None


def run(root, *, kind, window_length, batch_size, workers, samples, seed, split, source_kind,
        devices, cache_files):
    root = Path(root).resolve()
    setup_start = perf_counter()
    manifest, manifest_digest = _open_manifest(root)
    sequence, storage, available, sequence_digest = _sequence(
        root, manifest, kind=kind, length=window_length, samples=samples, seed=seed, split=split,
        source_kind=source_kind, devices=devices,
    )
    # 同一批内按分片和行排序，使各 worker 设置使用相同的读取计划。
    batches = [sorted(sequence[start:start + batch_size]) for start in range(0, len(sequence), batch_size)]
    setup_s = perf_counter() - setup_start
    prefetch = workers * 2
    with ThreadPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cache_files,)) as pool:
        first = _pass(pool, batches, storage, prefetch)
        replay = _pass(pool, batches, storage, prefetch)
    if first["materialized_bytes"] != replay["materialized_bytes"]:
        raise ValueError("The replay materialized a different payload")
    return {
        "dataset_id": manifest["dataset_id"], "manifest_sha256": manifest_digest,
        "source": str(root), "source_kind": source_kind, "split": split, "devices": sorted(devices),
        "kind": kind, "window_length": window_length, "batch_size": batch_size, "workers": workers,
        "worker_type": "persistent_threads", "cache_files_per_worker": cache_files, "prefetch_batches": prefetch,
        "samples_requested": samples, "available_windows": available, "sampled_shards": len(storage),
        "seed": seed, "window_sequence_sha256": sequence_digest, "index_setup_s": setup_s,
        "sequence_identity": "device, shot_id, shot-local end row; uniform draws without replacement",
        "cache_control": "natural host/GPFS cache state; mmap caches retained for replay",
        "batch_wait_definition": "in-order consumer wait for the next batch with read-ahead and no model compute",
        "byte_definition": "bytes of copied or decoded values and flags, excluding filesystem page and network traffic",
        "peak_rss_bytes": _peak_rss_bytes(), "first": first, "replay": replay,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Packed training view")
    parser.add_argument("--kind", choices=tuple(KINDS), default="waveform_mae")
    parser.add_argument("--window-length", type=int, choices=WINDOW_LENGTHS, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--source-kind", default="experiment")
    parser.add_argument("--device", action="append", choices=sorted(DEVICES))
    parser.add_argument("--cache-files", type=int, default=32)
    parser.add_argument("--output", type=Path, help="Optional JSON result outside the packed view")
    args = parser.parse_args()
    if min(args.batch_size, args.workers, args.samples, args.cache_files) < 1 or args.seed < 0:
        parser.error("Sizes and worker count must be positive and seed nonnegative")
    if args.output and args.output.resolve().is_relative_to(args.source.resolve()):
        parser.error("The benchmark output must be outside the read-only training view")
    report = run(args.source, kind=args.kind, window_length=args.window_length, batch_size=args.batch_size,
                 workers=args.workers, samples=args.samples, seed=args.seed, split=args.split,
                 source_kind=args.source_kind, devices=set(args.device or DEVICES), cache_files=args.cache_files)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
