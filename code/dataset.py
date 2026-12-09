"""正式 MAST 分片的窗口索引、训练统计量和可重放的读取顺序。"""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

from .config import FORMAL_MANIFEST, MODALITIES, PROFILES, SCALARS, SECTIONS, SEED
from .loss import make_masks


TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
from a100_mast_modalities import MastModalityBatcher
from a100_psi_codec import decode_psi


SPLITS = ("train", "val", "test")
INDEX = np.dtype([("shard", "<i4"), ("shot", "<i4"), ("end", "<i8"), ("segment", "<i4"), ("flags", "u1")])
EXPECTED_SHAPES = {"scalar": (SCALARS,), "profile": (PROFILES, 65), "section": (SECTIONS, 65, 65)}
PREPARATION_VERSION = 4
CXRS_LIMITS = {"t_i": ("ev", 1e6), "v_i": ("m/s", 1e7)}
BOLOMETER_VOLTAGE_LIMIT = 1e4


def _quality_fields(layout):
    fields = {}
    for field in layout["fields"]:
        path = field["path"]
        quantity = path.rsplit("/", 1)[-1]
        if path.startswith("charge_exchange/") and quantity in CXRS_LIMITS:
            unit, maximum = CXRS_LIMITS[quantity]
            if "".join(field["unit"].lower().split()) != unit:
                raise ValueError(f"Unexpected CXRS unit for {path}: {field['unit']}")
            fields[field["storage"]] = (None, maximum)
        elif path == "abm/v-bol" and field["unit"] == "V":
            fields[field["storage"]] = (slice(*field["columns"]), BOLOMETER_VOLTAGE_LIMIT)
    return fields


def _limit_signal(values, flags, maximum):
    # 有些 ACT 和 ABM 源数组把不具物理意义的有限极端值标为有效。
    bad = ((flags & 1) != 0) & (~np.isfinite(values) | (np.abs(values) > maximum))
    if bad.any():
        return np.where(bad, np.float32(0), values), np.where(bad, np.uint8(0), flags)
    return values, flags


def ready_manifest(view):
    ready = json.loads((Path(view) / "TRAIN_VIEWS_READY.json").read_text(encoding="utf-8"))
    if ready["status"] != "ready" or ready["dataset_id"] != "v1" or ready["manifest_sha256"] != FORMAL_MANIFEST:
        raise ValueError(f"MAST v1 identity mismatch: {view}")
    return ready["manifest_sha256"]


def window_index(view, split):
    paths, arrays = [], []
    scope = view / "MAST" / "experiment" / split
    for path in sorted(scope.glob("*/shard-*")):
        relative = path.relative_to(view).as_posix()
        windows = np.load(path / "windows.npy", mmap_mode="r", allow_pickle=False)
        segments = np.load(path / "segments.npy", mmap_mode="r", allow_pickle=False)
        if len(windows) == 0:
            continue
        order = np.lexsort((windows["end_row"], windows["segment_id"]))
        windows = windows[order]
        first = np.r_[0, np.flatnonzero((np.diff(windows["segment_id"]) != 0)
                                      | (np.diff(windows["end_row"]) != 0)) + 1]
        selected = windows[first]
        flags = np.bitwise_or.reduceat(windows["window_length_flags"], first)
        bounds = segments[selected["segment_id"]]
        ends = selected["end_row"].astype(np.int64)
        starts = bounds["start_row"].astype(np.int64)
        length = np.where(flags & 2, 32, 10)
        if np.any((flags == 0) | (ends + 1 - length < starts) | (ends >= starts + bounds["n_rows"])):
            raise ValueError(f"Window outside its continuous segment: {relative}")
        index = np.empty(len(selected), dtype=INDEX)
        index["shard"], index["shot"], index["end"] = len(paths), bounds["shot_index"], ends
        index["segment"], index["flags"] = selected["segment_id"], flags
        paths.append(relative)
        arrays.append(index)
    if not arrays:
        raise ValueError(f"Empty MAST partition: {scope}")
    return paths, np.concatenate(arrays)


def _shuffle_chunks(indices, rows, rng, chunk_size=32):
    if not len(indices):
        return indices
    selected = rows[indices]
    cuts = np.r_[0, np.flatnonzero((np.diff(selected["shard"]) != 0) | (np.diff(selected["shot"]) != 0)) + 1, len(indices)]
    chunks = []
    for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
        local = indices[start:stop].copy()
        rng.shuffle(local)
        chunks.extend(local[i:i + chunk_size] for i in range(0, len(local), chunk_size))
    return np.concatenate([chunks[i] for i in rng.permutation(len(chunks))])


def epoch_order(rows, length, seed, epoch, *, common_only=False):
    pair = np.flatnonzero((rows["flags"] & 3) == 3)
    first = _shuffle_chunks(pair, rows, np.random.default_rng([seed, epoch, 0]))
    if length == 32 or common_only:
        return first
    tail = _shuffle_chunks(np.flatnonzero(rows["flags"] == 1), rows, np.random.default_rng([seed, epoch, 1]))
    return np.concatenate((first, tail))


def evaluation_order(rows, limit, seed):
    """在公共锚点中按炮轮询抽样，返回可按分片顺序读取的固定索引。"""
    indices = np.flatnonzero((rows["flags"] & 3) == 3)
    if len(indices) <= limit:
        return indices
    selected = rows[indices]
    cuts = np.r_[0, np.flatnonzero((np.diff(selected["shard"]) != 0) | (np.diff(selected["shot"]) != 0)) + 1, len(indices)]
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(indices[start:stop]) for start, stop in zip(cuts[:-1], cuts[1:], strict=True)]
    groups = [groups[i] for i in rng.permutation(len(groups))]
    order = []
    for round_index in range(max(map(len, groups))):
        order.extend(group[round_index] for group in groups if len(group) > round_index)
        if len(order) >= limit:
            break
    return np.sort(np.asarray(order[:limit], dtype=np.int64))


@lru_cache(maxsize=128)
def _psi_clock_path(metadata):
    shot = json.loads(metadata.read_text(encoding="utf-8"))
    field = next(row for row in shot["fields"] if row["path"] == "equilibrium/psi")
    return metadata.parent / field["source_time_file"]


class MastReader:
    def __init__(self, view, paths, rows, *, cache=256):
        self.root = Path(view)
        self.paths = paths
        self.rows = rows
        self.limit = cache
        self.arrays = OrderedDict()
        self.metadata = OrderedDict()
        self.quality = {}

    def array(self, path):
        if path not in self.arrays:
            self.arrays[path] = np.load(path, mmap_mode="r", allow_pickle=False)
            if len(self.arrays) > self.limit:
                self.arrays.popitem(last=False)
        self.arrays.move_to_end(path)
        return self.arrays[path]

    def shard(self, index):
        if index not in self.metadata:
            path = self.root / self.paths[index]
            layout = json.loads((path / "layout.json").read_text(encoding="utf-8"))
            with (path / "shots.jsonl").open(encoding="utf-8") as source:
                shots = [json.loads(line) for line in source]
            encoded = next((field for field in layout["fields"] if field.get("encoding")), None)
            self.metadata[index] = (path, layout, shots, encoded)
            self.quality[index] = _quality_fields(layout)
            if len(self.metadata) > 128:
                removed, _ = self.metadata.popitem(last=False)
                self.quality.pop(removed)
        self.metadata.move_to_end(index)
        return self.metadata[index]

    def read(self, shard_id, shot_id, rows, *, only=None):
        path, layout, shots, encoded = self.shard(shard_id)
        blocks = {name: tuple(self.array(path / f"{name}.{suffix}.npy")[rows] for suffix in ("values", "flags"))
                  for name in layout["arrays"] if only is None or name in only}
        for name, (columns, bound) in self.quality[shard_id].items():
            if name in blocks:
                values, flags = blocks[name]
                if columns is None:
                    blocks[name] = _limit_signal(values, flags, bound)
                else:
                    portion = values[:, columns]
                    repaired, quality = _limit_signal(portion, flags[:, columns], bound)
                    if repaired is not portion:
                        values, flags = values.copy(), flags.copy()
                        values[:, columns], flags[:, columns] = repaired, quality
                        blocks[name] = values, flags
        if encoded and (only is None or encoded["storage"] in only):
            record = shots[shot_id]
            directory = (path / record["source_metadata"]).parent
            offset = record["start_row"]
            if isinstance(rows, slice):
                local = slice(rows.start - offset, rows.stop - offset)
            else:
                local = rows - offset
            native = self.array(directory / encoded["native_values_file"])
            provenance = self.array(directory / encoded["provenance_file"])
            blocks[encoded["storage"]] = decode_psi(native, provenance, local)
        return layout["layout_id"], blocks

    def window(self, index, length):
        row = self.rows[index]
        shard_id, shot_id, end, segment = (int(row[key]) for key in ("shard", "shot", "end", "segment"))
        path, _, shots, _ = self.shard(shard_id)
        shot = shots[shot_id]
        bounds = self.array(path / "segments.npy")[segment]
        tick = int(bounds["first_tick"]) + end - int(bounds["start_row"])
        anchor = (shot["shot_id"], segment - int(shot["segment_ids"][0]), tick)
        return self.read(shard_id, shot_id, slice(end + 1 - length, end + 1)), anchor

    def native_psi_window(self, index, length=10):
        row = self.rows[index]
        path, _, shots, encoded = self.shard(int(row["shard"]))
        if not encoded:
            return None
        metadata = path / shots[int(row["shot"])]["source_metadata"]
        time = self.array(_psi_clock_path(metadata))
        native = self.array(metadata.parent / encoded["native_values_file"])
        if time.shape != (len(native),):
            raise ValueError(f"Native PSI frame times differ from frame count: {metadata}")
        bounds = self.array(path / "segments.npy")[row["segment"]]
        end_tick = int(bounds["first_tick"]) + int(row["end"]) - int(bounds["start_row"])
        tick = time * 1000 - (end_tick + 1 - length)
        inside = (tick >= 0) & (tick <= length - 1)
        return tick[inside], native[inside]


def _scale_part(view, paths, batcher, ticks_per_shot, first, stop, worker, refit):
    reader = MastReader(view, paths, None, cache=64)
    accum = {name: np.zeros((3, shape[0]), dtype=np.float64) for name, shape in EXPECTED_SHAPES.items()}
    for shard_id in range(first, stop):
        _, _, shots, _ = reader.shard(shard_id)
        affected = reader.quality[shard_id]
        only = set(affected) if refit == "quality" else {key for key in affected if key == "wave"} if refit == "voltage" else None
        if only is not None and not only:
            continue
        for shot_id, shot in enumerate(shots):
            n = min(ticks_per_shot, shot["rows"])
            edges = np.linspace(0, shot["rows"], n + 1, dtype=np.int64)
            rng = np.random.default_rng([SEED, int(shot["shot_id"])])
            ticks = rng.integers(edges[:-1], edges[1:]) + shot["start_row"]
            data = batcher.collate([reader.read(shard_id, shot_id, ticks, only=only)], window_length=n)
            for name, group in data.items():
                if refit != "all" and name == "section":
                    continue
                values, valid = group["values"][0], group["valid"][0]
                valid = valid & np.isfinite(values)
                clean = np.where(valid, values, 0).astype(np.float64)
                axes = (0, *range(2, values.ndim))
                accum[name] += (valid.sum(axis=axes), clean.sum(axis=axes), np.square(clean).sum(axis=axes))
        if (shard_id - first + 1) % 250 == 0:
            print(f"statistics worker {worker}: {shard_id - first + 1}/{stop - first}", flush=True)
    return accum


def fit_scales(view, paths, batcher, ticks_per_shot, workers, *, refit="all"):
    edges = np.linspace(0, len(paths), workers + 1, dtype=np.int64)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [executor.submit(_scale_part, view, paths, batcher, ticks_per_shot, first, stop, i, refit)
                for i, (first, stop) in enumerate(zip(edges[:-1], edges[1:], strict=True))]
        parts = [job.result() for job in jobs]
    scales = {}
    for name in MODALITIES:
        count, total, squares = np.sum([part[name] for part in parts], axis=0)
        mean = total / count.clip(min=1)
        std = np.maximum(squares / count.clip(min=1) - mean**2, 0)**0.5
        std[(count < 2) | (std == 0)] = 1
        scales[name] = (mean.astype(np.float32), std.astype(np.float32), count.astype(np.int64))
    return scales


def _slot_digest(batcher):
    return sha256(json.dumps(batcher.slots, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def make_batcher(view):
    batcher = MastModalityBatcher.from_view(view)
    if batcher.shapes != EXPECTED_SHAPES:
        raise ValueError(f"Unexpected model slots: {batcher.shapes}")
    return batcher


def prepare(view, output, ticks_per_shot, workers, previous=None):
    import hashlib

    expected = ready_manifest(view)
    with (view / "manifest.json").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Manifest digest does not match READY")
    batcher = make_batcher(view)
    if previous is None:
        packed = {}
        for split in SPLITS:
            paths, rows = window_index(view, split)
            packed[f"{split}_paths"], packed[f"{split}_rows"] = np.asarray(paths), rows
            print(f"{split}: {len(paths)} shards, {len(rows)} deduplicated anchors", flush=True)
        scales = fit_scales(view, packed["train_paths"], batcher, ticks_per_shot, workers)
        for name, (mean, std, count) in scales.items():
            packed[f"{name}_mean"], packed[f"{name}_std"], packed[f"{name}_count"] = mean, std, count
    else:
        if previous.resolve() == output.resolve():
            raise ValueError("CXRS scale refresh requires a new artifact path")
        with np.load(previous, allow_pickle=False) as archive:
            old = json.loads(archive["identity"].item())
            if (old["version"] not in (2, 3) or old["manifest"] != expected or old["slots"] != _slot_digest(batcher)
                    or old["statistics_ticks_per_shot"] != ticks_per_shot):
                raise ValueError("Cannot reuse unaffected scale or window artifacts from this file")
            packed = {name: archive[name] for name in archive.files}
        refit = "quality" if old["version"] == 2 else "voltage"
        scales = fit_scales(view, packed["train_paths"], batcher, ticks_per_shot, workers, refit=refit)
        affected = {"scalar": [i for i, slot in enumerate(batcher.slots["scalar"]) if slot[0] == "abm/v-bol"]}
        if refit == "quality":
            affected["profile"] = [i for i, name in enumerate(batcher.slots["profile"]) if name.startswith("charge_exchange/")]
        for mode, indices in affected.items():
            for name, cleaned in zip(("mean", "std", "count"), scales[mode], strict=True):
                packed[f"{mode}_{name}"][indices] = cleaned[indices]
        print(f"Refitted train statistics for {affected.keys()}", flush=True)
    packed["identity"] = np.asarray(json.dumps({"manifest": expected, "slots": _slot_digest(batcher),
                                                "version": PREPARATION_VERSION, "statistics_ticks_per_shot": ticks_per_shot,
                                                "cxrs_limits": {name: limit for name, (_, limit) in CXRS_LIMITS.items()},
                                                "bolometer_voltage_limit": BOLOMETER_VOLTAGE_LIMIT}))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(stream, **packed)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Prepared {output}", flush=True)


def load_prepared(path, view, batcher):
    with np.load(path, allow_pickle=False) as archive:
        identity = json.loads(archive["identity"].item())
        if (identity["manifest"] != ready_manifest(view) or identity["slots"] != _slot_digest(batcher)
                or identity["version"] != PREPARATION_VERSION):
            raise ValueError("Prepared indices/statistics do not match this dataset and model slots")
        splits = {split: (archive[f"{split}_paths"].tolist(), archive[f"{split}_rows"]) for split in SPLITS}
        scales = {name: (archive[f"{name}_mean"], archive[f"{name}_std"]) for name in MODALITIES}
    return splits, scales, identity


class Windows:
    def __init__(self, reader, length):
        self.reader, self.length = reader, length

    def __len__(self):
        return len(self.reader.rows)

    def __getitem__(self, index):
        return self.reader.window(index, self.length) if index >= 0 else None


class Collate:
    def __init__(self, batcher, length, seed, epoch, mask_policy="random"):
        self.batcher, self.length, self.seed, self.epoch = batcher, length, seed, epoch
        self.mask_policy = mask_policy

    def __call__(self, samples):
        import torch

        real = [(i, sample) for i, sample in enumerate(samples) if sample is not None]
        if real:
            fallback = (real[0][1][0][0], {})
        else:
            fallback = (next(iter(self.batcher.unseen_slots)), {})
        windows = [sample[0] if sample is not None else fallback for sample in samples]
        anchors = [sample[1] if sample is not None else None for sample in samples]
        batch = self.batcher.collate(windows, window_length=self.length)
        hidden = make_masks(batch, anchors, seed=self.seed, epoch=self.epoch)
        if self.mask_policy == "none":
            for mask in hidden.values():
                mask.fill(False)
        return ({name: torch.from_numpy(batch[name]["values"]) for name in MODALITIES},
                {name: torch.from_numpy(batch[name]["valid"]) for name in MODALITIES},
                {name: torch.from_numpy(hidden[name]) for name in MODALITIES}, anchors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--statistics-ticks-per-shot", type=int, default=16)
    parser.add_argument("--statistics-workers", type=int, default=8)
    parser.add_argument("--refresh-qc-from", type=Path)
    args = parser.parse_args()
    if args.statistics_ticks_per_shot <= 0 or args.statistics_workers <= 0:
        parser.error("Statistics sample and worker counts must be positive")
    prepare(args.view_root, args.output, args.statistics_ticks_per_shot, args.statistics_workers, args.refresh_qc_from)


if __name__ == "__main__":
    main()