"""只从训练炮的有效值拟合中位数和 IQR，输出可追溯的归一化候选表。"""

import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import islice
import json
from math import prod
from pathlib import Path

import numpy as np

from a100_psi_codec import LINEAR_PSI_CODEC, PSI_PROVENANCE_DTYPE, decode_psi
from a100_resampling import VALID
from prepare_a100_data import _hash_file, write_json


UNIT_FLOORS = {"A": 1.0, "V": 0.01, "T": 1e-6, "Wb": 1e-7, "m": 1e-5, "eV": 0.01,
               "m/s": 1.0, "W": 1.0, "J": 1.0, "1": 1e-4}
ROW_BLOCK = 1024
WAVE_SAMPLE_BATCH = 262_144


@dataclass(frozen=True)
class FieldSlice:
    shard: Path
    source: Path
    start: int
    rows: int
    field: dict

    @property
    def count(self):
        return self.field["valid_points"]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _field_key(device, field, shared):
    ids_path, unit, role = field.get("ids_path"), field["unit"], field["role"]
    metadata = field.get("source_metadata", {})
    conversion = field.get("conversion") or {}
    if (ids_path in shared and unit and not metadata.get("mapping_status")
            and metadata.get("canonical_conversion") != "pending"
            and conversion.get("canonical_cocos_confirmed", True)):
        return ("imas", ids_path, role, unit, field.get("radial_grid_id"))
    return ("source", device, field["path"], role, unit, field.get("radial_grid_id"))


def _catalog(root, shared):
    manifest_path = root / "manifest.json"
    ready = _read_json(root / "TRAIN_VIEWS_READY.json")
    manifest = _read_json(manifest_path)
    digest = _hash_file(manifest_path)
    if (ready["manifest_sha256"] != digest or ready["dataset_id"] != manifest["dataset_id"]
            or manifest["format"] != "packed_train_view_v1"):
        raise ValueError(f"Unverified packed view {root}")
    groups = {}
    found = defaultdict(list)
    with (root / "shots.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            shot = json.loads(line)
            group = shot["group_id"]
            previous = groups.setdefault(group, shot["split"])
            if previous != shot["split"]:
                raise ValueError(f"Split leakage for {group}")
            if shot["split"] != "train":
                continue
            shard = root / shot["directory"]
            metadata_path = shard / shot["source_metadata"]
            fields = _read_json(metadata_path)["fields"]
            for field in fields:
                if not field["valid_points"]:
                    continue
                key = _field_key(shot["device"], field, shared)
                item = FieldSlice(shard, metadata_path.parent, shot["start_row"], shot["rows"], field)
                found[key].append((shot["device"], item))
    fitted, fallback = {}, defaultdict(list)
    for key, entries in found.items():
        if key[0] == "source":
            fitted[key] = [item for _, item in entries]
            continue
        baseline = [item for device, item in entries if device == "MAST"]
        if baseline:
            fitted[key] = baseline
        else:
            for device, item in entries:
                fallback[_field_key(device, item.field, ())].append(item)
    for key, items in fallback.items():
        fitted.setdefault(key, []).extend(items)
    for items in fitted.values():
        items.sort(key=lambda item: (item.source.name, item.field["path"]))
    return manifest, digest, fitted


@lru_cache(maxsize=96)
def _mmap(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _field_block(item, suffix):
    field = item.field
    array = _mmap(item.shard / f"{field['storage']}.{suffix}.npy")
    first = item.start
    rows = array[first:first + item.rows]
    if "columns" in field:
        lo, hi = field["columns"]
        rows = rows[:, lo:hi]
    if rows.size != prod(field["shape"]) or item.rows != field["shape"][0]:
        raise ValueError(f"Shape mismatch in {item.shard}: {field['path']}")
    return rows


def _sample_dense(item, indices):
    values, flags = _field_block(item, "values"), _field_block(item, "flags")
    width = prod(values.shape[1:])
    if item.count == values.size:
        rows, cols = np.divmod(indices, width)
        selection = (rows, *np.unravel_index(cols, values.shape[1:])) if values.ndim > 1 else rows
        if not ((flags[selection] & VALID) != 0).all():
            raise ValueError(f"Unexpected invalid values in {item.shard}: {item.field['path']}")
        return np.asarray(values[selection], dtype=np.float64)
    chunks = ((values[first:first + ROW_BLOCK], flags[first:first + ROW_BLOCK])
              for first in range(0, item.rows, ROW_BLOCK))
    return _sample_masked(item, indices, chunks)


def _sample_masked(item, indices, chunks):
    samples = []
    counted = 0
    for values, flags in chunks:
        valid = np.flatnonzero((flags & VALID).reshape(-1))
        start, end = np.searchsorted(indices, [counted, counted + len(valid)])
        if end > start:
            selected = valid[indices[start:end] - counted]
            samples.append(np.asarray(values).reshape(-1)[selected])
        counted += len(valid)
    if counted != item.count:
        raise ValueError(f"Valid point count mismatch in {item.shard}: {item.field['path']}")
    return np.concatenate(samples).astype(np.float64)


def _sample_psi_rows(item, indices, native, plan):
    if (not 0 < len(indices) <= ROW_BLOCK or indices[0] < 0 or indices[-1] >= item.count
            or native.ndim != 3 or native.shape[1:] != (65, 65) or len(native) < 2
            or native.dtype.kind != "f" or native.dtype.itemsize not in (4, 8)
            or plan.ndim != 1 or plan.dtype != PSI_PROVENANCE_DTYPE):
        return None
    left, right = plan["left_frame"], plan["right_frame"]
    supported = left >= 0
    if np.any((left < -1) | (right < left) | ((right >= 0) != supported) | (right >= len(native))):
        return None
    weight = plan["alpha"][supported]
    if not np.all((weight >= 0) & (weight <= 1)):
        return None
    # 原生帧在此范围内时，帧差和插值结果均在 float32 范围内。
    # 因此每个受支持的时间行恰好有一整张网格的有效点。
    bound = np.finfo(np.float32).max / 4
    if not (native.min() >= -bound and native.max() <= bound):
        return None
    supported_rows = np.flatnonzero(supported)
    width = prod(native.shape[1:])
    if len(supported_rows) * width != item.count:
        raise ValueError(f"Valid point count mismatch in {item.shard}: {item.field['path']}")
    rows, columns = np.divmod(indices, width)
    unique_rows, sample_rows = np.unique(rows, return_inverse=True)
    values, _ = decode_psi(native, plan, supported_rows[unique_rows])
    return values.reshape(len(unique_rows), width)[sample_rows, columns].astype(np.float64)


def _sample_field(item, indices):
    field = item.field
    if field.get("encoding") != LINEAR_PSI_CODEC:
        return _sample_dense(item, indices)
    native = _mmap(item.source / field["native_values_file"])
    plan = _mmap(item.source / field["provenance_file"])
    if len(plan) != item.rows:
        raise ValueError(f"PSI interpolation index length mismatch in {item.source}")
    samples = _sample_psi_rows(item, indices, native, plan)
    if samples is not None:
        return samples
    chunks = (decode_psi(native, plan, slice(first, first + ROW_BLOCK))
              for first in range(0, item.rows, ROW_BLOCK))
    return _sample_masked(item, indices, chunks)


def _sample_ranks(key, fields, limit, seed):
    offsets = np.empty(len(fields) + 1, dtype=np.int64)
    offsets[0] = 0
    counts = np.fromiter((item.count for item in fields), dtype=np.int64, count=len(fields))
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    key_seed = sha256(json.dumps([seed, key], ensure_ascii=False).encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(key_seed, "little"))
    indices = (np.arange(total) if total <= limit
               else np.sort(rng.choice(total, size=limit, replace=False, shuffle=False)))
    # 全局抽样索引已排序。一次查找所属区间，按有命中的连续区间读取。
    owners = np.searchsorted(offsets[1:], indices, side="right")
    boundaries = np.r_[0, np.flatnonzero(owners[1:] != owners[:-1]) + 1, len(indices)]
    return total, offsets, indices, owners, boundaries


def _fit_samples(key, total, values, sample_count):
    if len(values) != sample_count or not np.isfinite(values).all():
        raise ValueError(f"Invalid normalization samples for {key}")
    low, median, high = map(float, np.quantile(values, [.25, .5, .75]))
    unit = key[-2].replace(" ", "")
    floor = UNIT_FLOORS.get(unit)
    basis = "unit_engineering_floor"
    if floor is None:
        floor = max(1e-9, abs(median) * 1e-6)
        basis = "relative_numeric_floor_pending_engineering_review"
    return {"key": key, "valid_points": total, "sampled_points": len(values), "q25": low, "center": median,
            "q75": high, "scale": max(floor, (high - low) / 1.349), "scale_floor": floor, "floor_basis": basis}


def _fit(key, fields, limit, seed):
    total, offsets, indices, owners, boundaries = _sample_ranks(key, fields, limit, seed)
    samples = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        owner = owners[start]
        samples.append(_sample_field(fields[owner], indices[start:end] - offsets[owner]))
    return _fit_samples(key, total, np.concatenate(samples), len(indices))


def _fit_entries(groups, limit, seed, workers):
    if workers == 1:
        return [_fit(key, fields, limit, seed) for key, fields in groups]
    entries = [None] * len(groups)
    remaining = iter(enumerate(groups))
    # 线程共享目录和只读内存映射。至多提交 workers 项，按原键顺序保存结果。
    with ThreadPoolExecutor(max_workers=min(workers, len(groups))) as pool:
        pending = {pool.submit(_fit, key, fields, limit, seed): index
                   for index, (key, fields) in islice(remaining, workers)}
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                entries[pending.pop(future)] = future.result()
                next_group = next(remaining, None)
                if next_group is not None:
                    index, (key, fields) = next_group
                    pending[pool.submit(_fit, key, fields, limit, seed)] = index
    return entries


def _fit_wave_batch(groups, limit, seed, workers):
    plans, stacks = [], defaultdict(list)
    for index, (key, fields) in enumerate(groups):
        total, offsets, indices, owners, boundaries = _sample_ranks(key, fields, limit, seed)
        ranks = indices - offsets[owners]
        plans.append((total, ranks, np.empty(len(indices), dtype=np.float64)))
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            item = fields[owners[start]]
            stacks[item.shard, item.field["storage"]].append((index, item, start, end))

    def sample_stack(jobs):
        for index, item, start, end in jobs:
            _, indices, values = plans[index]
            sampled = _sample_dense(item, indices[start:end])
            if len(sampled) != end - start:
                raise ValueError(f"Invalid normalization samples for {groups[index][0]}")
            values[start:end] = sampled

    if workers == 1:
        for jobs in stacks.values():
            sample_stack(jobs)
    else:
        remaining = iter(stacks.values())
        # 一个任务连续处理同一叠栈，线程只写各键的互不重叠的采样位置。
        with ThreadPoolExecutor(max_workers=min(workers, len(stacks))) as pool:
            pending = {pool.submit(sample_stack, jobs) for jobs in islice(remaining, workers)}
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    future.result()
                    jobs = next(remaining, None)
                    if jobs is not None:
                        pending.add(pool.submit(sample_stack, jobs))
    return [_fit_samples(key, total, values, len(indices))
            for (key, _), (total, indices, values) in zip(groups, plans, strict=True)]


def _fit_grouped_entries(groups, limit, seed, workers):
    if limit > WAVE_SAMPLE_BATCH:
        return _fit_entries(groups, limit, seed, workers)
    wave, other = [], []
    for index, (key, fields) in enumerate(groups):
        pure_wave = all(item.field.get("storage") == "wave" and item.field.get("encoding") != LINEAR_PSI_CODEC
                        for item in fields)
        (wave if pure_wave else other).append((index, key, fields))

    entries = [None] * len(groups)
    if other:
        fitted = _fit_entries([(key, fields) for _, key, fields in other], limit, seed, workers)
        for (index, _, _), entry in zip(other, fitted, strict=True):
            entries[index] = entry
    # 每个命中段至少消耗一个采样位置，按位置限制待分组的任务和采样数组。
    batch_size = WAVE_SAMPLE_BATCH // limit
    for first in range(0, len(wave), batch_size):
        batch = wave[first:first + batch_size]
        fitted = _fit_wave_batch([(key, fields) for _, key, fields in batch], limit, seed, workers)
        for (index, _, _), entry in zip(batch, fitted, strict=True):
            entries[index] = entry
    return entries


def run(root, output, *, sample_limit, seed, shared, workers=1, group_waveforms=False):
    if output.exists():
        raise FileExistsError(output)
    if sample_limit < 1:
        raise ValueError("sample-limit must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")
    manifest, digest, fields = _catalog(root, frozenset(shared))
    if not fields:
        raise ValueError("No training fields with valid values")
    groups = sorted(fields.items(), key=lambda item: json.dumps(item[0]))
    fit = _fit_grouped_entries if group_waveforms else _fit_entries
    entries = fit(groups, sample_limit, seed, workers)
    report = {"dataset_id": manifest["dataset_id"], "manifest_sha256": digest, "split": "train",
              "seed": seed, "sample_limit": sample_limit, "sampling": "uniform_without_replacement_over_valid_points",
              "sampling_order": "shot_id_then_source_path",
              "shared_fit_device": "MAST", "shared_ids_allowlist": sorted(set(shared)), "entries": entries}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    print(f"Fitted {len(entries)} train-only scale entries from {manifest['dataset_id']}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-limit", type=int, default=8192)
    parser.add_argument("--seed", default="a100-normalization-v1")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent normalization keys (default: 1)")
    parser.add_argument("--group-waveforms", action="store_true", help="Batch sampled waveform reads by shard stack")
    parser.add_argument("--shared-ids", action="append", default=[],
                        help="Approved shared IMAS field. Unit, role and radial grid must also match.")
    args = parser.parse_args()
    run(args.view.resolve(), args.output.resolve(), sample_limit=args.sample_limit, seed=args.seed,
        shared=args.shared_ids, workers=args.workers, group_waveforms=args.group_waveforms)


if __name__ == "__main__":
    main()
