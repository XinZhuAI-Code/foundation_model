"""只读定位已发布 EAST 批次中受 float32 时钟间隔量化影响的炮。"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from a100_east_reader import _ARCHIVES
from index_a100_east_supplements import EXTRA_ARCHIVES
from mirror_a100_train_view import _file, _safe_name
from verify_a100_radial_view import _files, _manifest, _sha256


NOMINAL_STEP = .0001
RATE_TOLERANCE = .05
FIR_TOLERANCE = .04
CLOCK_BLOCK = 65_536
REGISTERED_ARCHIVES = tuple(dict.fromkeys((*_ARCHIVES, *EXTRA_ARCHIVES)))
REJECT_MESSAGES = {
    "Time axis must be non-empty and finite",
    "Time axis must increase in source order",
    "native clock is empty, nonfinite or not strictly increasing",
}
SEGMENTED_DROP = "no supported finite values on 1 kHz grid (segmented_fir_then_linear)"


def _blocks(clock):
    for first in range(0, len(clock) - 1, CLOCK_BLOCK):
        yield first, clock[first:first + CLOCK_BLOCK + 1]


def _median(counts, size):
    left, right = (size - 1) // 2, size // 2
    total, lower = 0, None
    for step, count in sorted(counts.items()):
        total += count
        if total > left and lower is None:
            lower = step
        if total > right:
            return (lower + step) / 2
    raise ValueError("Incomplete clock step counts")


def _clock_evidence(path):
    clock = np.load(path, mmap_mode="r", allow_pickle=False)
    if clock.ndim != 1 or clock.dtype.kind != "f" or clock.dtype.itemsize != 8:
        raise ValueError(f"Expected a stored float64 seconds vector: {path}")
    if len(clock) < 2:
        return None
    first_s, last_s = float(clock[0]), float(clock[-1])
    mean_step = (last_s - first_s) / (len(clock) - 1)
    # 端点平均间隔用于识别采样率。全轴中位数只用于复现 FIR 的分段判据。
    if not (1 - RATE_TOLERANCE) * NOMINAL_STEP <= mean_step <= (1 + RATE_TOLERANCE) * NOMINAL_STEP:
        return None
    counts = Counter()
    generator = first_s == 0 and len(clock) <= 2**24
    for first, block in _blocks(clock):
        with np.errstate(over="ignore", invalid="ignore"):
            narrow = block.astype(np.float32)
        if not np.isfinite(block).all() or not np.array_equal(block, narrow):
            return None
        steps = np.diff(block)
        if np.any(steps <= 0):
            return None
        values, sizes = np.unique(steps, return_counts=True)
        counts.update({float(step): int(size) for step, size in zip(values, sizes, strict=True)})
        if generator:
            exact = np.arange(first, first + len(block), dtype=np.float32) * np.float32(NOMINAL_STEP)
            generator = np.array_equal(narrow.view(np.uint32), exact.view(np.uint32))
    median = _median(counts, len(clock) - 1)
    limit = FIR_TOLERANCE * median
    n_breaks = sum(count for step, count in counts.items() if abs(step - median) > limit)
    if not n_breaks:
        return None

    # 相邻时间的误差上界是两个 float32 舍入半间距之和。
    rounding = abs(float(np.float32(NOMINAL_STEP)) - NOMINAL_STEP)
    matches, first_match, first_break = 0, None, None
    for _, block in _blocks(clock):
        steps = np.diff(block)
        breaks = abs(steps - median) > limit
        if not breaks.any():
            continue
        if first_break is None:
            first_break = float(block[np.argmax(breaks) + 1])
        spacing = abs(np.spacing(block.astype(np.float32))).astype(np.float64)
        compatible = breaks & (abs(steps - NOMINAL_STEP) <= (spacing[:-1] + spacing[1:]) / 2 + rounding)
        if compatible.any():
            matches += int(np.count_nonzero(compatible))
            if first_match is None:
                first_match = float(block[np.argmax(compatible) + 1])
    if not matches:
        return None
    abs_time = max(abs(first_s), abs(last_s))
    return {
        "samples": len(clock), "first_s": first_s, "last_s": last_s, "endpoint_mean_step_s": mean_step,
        "median_step_s": median, "min_step_s": min(counts), "max_step_s": max(counts),
        "max_relative_step_error": max(abs(min(counts) - median), abs(max(counts) - median)) / median,
        "float32_ulp_at_max_abs_time_s": float(np.spacing(np.float32(abs_time))),
        "first_fir_break_s": first_break, "fir_breaks": n_breaks,
        "first_float32_compatible_break_s": first_match, "float32_compatible_breaks": matches,
        "exact_float32_100us_generator_from_zero": bool(generator),
    }


def _archive(field_path):
    return next((name for name in REGISTERED_ARCHIVES if field_path.startswith(f"{name}/")), None)


def _issues(record, metadata):
    source = metadata.get("source", {})
    lineage = [*record.get("supplement_merge", []), *source.get("merge_inputs", [])]
    reasons = [record.get("error", ""), *record.get("skipped", []), *metadata.get("skipped", [])]
    for parent in lineage:
        reasons.extend([parent.get("record", {}).get("error", ""), *parent.get("skipped", [])])
    strict, drops = [], []
    for message in sorted(set(reasons)):
        field, _, reason = message.partition(": ")
        if message in REJECT_MESSAGES or message.startswith("Invalid 1 kHz shot span:"):
            strict.append({"field_path": None, "archive": None, "reason": message})
        elif reason in REJECT_MESSAGES:
            strict.append({"field_path": field, "archive": _archive(field), "reason": reason})
        elif reason == SEGMENTED_DROP:
            drops.append({"field_path": field, "archive": _archive(field), "reason": reason})
    return strict, drops


def _verified_payload(batch, name, files, *, check_hash=False):
    path = _file(batch, name)
    entry = files[name]
    if path.stat().st_size != entry["bytes"] or (check_hash and _sha256(path) != entry["sha256"]):
        raise ValueError(f"Payload differs from the published manifest: {path}")
    return path


def _shot(batch, record, files, min_rows):
    directory = _safe_name(record["directory"]) if "directory" in record else None
    metadata = {}
    if directory is not None:
        name = (directory / "shot.json").as_posix()
        path = _file(batch, name)
        data = path.read_bytes()
        entry = files[name]
        if len(data) != entry["bytes"] or sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Shot metadata differs from the published manifest: {path}")
        metadata = json.loads(data)
        if any(metadata[key] != record[key] for key in ("device", "shot_id", "status", "rows", "field_count")):
            raise ValueError(f"Shot metadata differs from the published record: {path}")
    strict, drops = _issues(record, metadata)
    groups = defaultdict(list)
    if record.get("rows", 0) >= min_rows:
        for field in metadata.get("fields", []):
            groups[field["source_time_file"]].append(field)
    clocks = []
    for filename, fields in sorted(groups.items()):
        active = [f for f in fields if not f["source_metadata"].get("native_clock_recovery")]
        if not active:
            continue
        if len(_safe_name(filename).parts) != 1:
            raise ValueError(f"Invalid shot clock filename: {filename}")
        name = (directory / filename).as_posix()
        path = _verified_payload(batch, name, files)
        evidence = _clock_evidence(path)
        if evidence is None:
            continue
        _verified_payload(batch, name, files, check_hash=True)
        if any(f["source_frames"] != evidence["samples"] for f in fields):
            raise ValueError(f"Stored clock length differs from its referencing fields: {path}")
        field_evidence = []
        for field in fields:
            source = field["source_metadata"]
            field_evidence.append({
                "path": field["path"], "archive": _archive(field["path"]),
                "source_file": source.get("source_file"), "time_path": field["time_path"],
                "time_method": field["time_method"], "valid_points": field["valid_points"],
                "fir_affected": field["time_method"] == "segmented_fir_then_linear"
                                and not source.get("native_clock_recovery"),
            })
        affected = [f for f in field_evidence if f["fir_affected"]]
        clocks.append({
            "source_time_file": name, "sha256": files[name]["sha256"], **evidence, "fields": field_evidence,
            "field_count": len(fields), "valid_points": sum(f["valid_points"] for f in field_evidence),
            "affected_field_count": len(affected), "affected_valid_points": sum(f["valid_points"] for f in affected),
        })
    if not (clocks or strict or drops):
        return None, len(groups)
    source_files = sorted(set(metadata.get("source", {}).get("source_files", [])))
    return {
        "shot_id": str(record["shot_id"]), "status": record["status"], "rows": record.get("rows"),
        "source_files": source_files, "archives": sorted({
            f["archive"] for f in [*strict, *drops, *(f for c in clocks for f in c["fields"])] if f["archive"]
        }),
        "archive_status": record.get("archive_status", {}),
        "clocks": clocks, "invalid_clock_rejects": strict, "segmented_fir_drops": drops,
    }, len(groups)


def run(batch_roots, *, min_rows=0):
    if not batch_roots or min_rows < 0:
        raise ValueError("Supply batch roots and a nonnegative minimum row count")
    roots = sorted({path.resolve(strict=True) for path in batch_roots})
    batches, shot_evidence = {}, []
    selected, rejected = set(), set()
    counts = Counter(east_shot_records=0, referenced_clock_files=0, matching_clocks=0, affected_fields=0,
                     affected_valid_points=0, invalid_clock_rejects=0, segmented_fir_drops=0)
    affected_by_field = defaultdict(Counter)
    for root in roots:
        for path in sorted(root.iterdir()):
            if not re.fullmatch(r"batch-[0-9]+", path.name) or not (path / "PILOT_READY.json").is_file():
                continue
            batch = path.resolve()
            if str(batch) in batches:
                continue
            manifest, digest = _manifest(batch)
            if manifest["dt_s"] != .001:
                raise ValueError(f"Expected an aligned 1 kHz batch: {batch}")
            files = _files(manifest)
            batch_selected, batch_rejected = set(), set()
            records = [record for record in manifest["shots"] if record["device"] == "EAST"]
            for record in records:
                counts["east_shot_records"] += 1
                evidence, clock_count = _shot(batch, record, files, min_rows)
                counts["referenced_clock_files"] += clock_count
                if evidence is None:
                    continue
                clocks = evidence["clocks"]
                if clocks:
                    batch_selected.add(evidence["shot_id"])
                if evidence["invalid_clock_rejects"]:
                    batch_rejected.add(evidence["shot_id"])
                counts["matching_clocks"] += len(clocks)
                counts["affected_fields"] += sum(c["affected_field_count"] for c in clocks)
                counts["affected_valid_points"] += sum(c["affected_valid_points"] for c in clocks)
                for clock in clocks:
                    for field in clock["fields"]:
                        if field["fir_affected"]:
                            aggregate = affected_by_field[field["path"]]
                            aggregate["occurrences"] += 1
                            aggregate["valid_points"] += field["valid_points"]
                counts["invalid_clock_rejects"] += len(evidence["invalid_clock_rejects"])
                counts["segmented_fir_drops"] += len(evidence["segmented_fir_drops"])
                shot_evidence.append({"batch": str(batch), **evidence})
            selected.update(batch_selected)
            rejected.update(batch_rejected)
            batches[str(batch)] = {"manifest_sha256": digest, "east_shot_records": len(records),
                                   "selected_shot_ids": sorted(batch_selected, key=int),
                                   "invalid_clock_reject_shot_ids": sorted(batch_rejected, key=int)}
    return {
        "schema": 1, "batch_roots": [str(root) for root in roots], "batches": batches,
        "nominal_step_s": NOMINAL_STEP, "rate_relative_tolerance": RATE_TOLERANCE,
        "rate_step_estimator": "endpoint_span_divided_by_interval_count",
        "fir_relative_step_tolerance": FIR_TOLERANCE, "min_rows_for_clock_scan": min_rows,
        "counts": {**counts, "batches": len(batches), "selected_shots": len(selected),
                   "invalid_clock_reject_shots": len(rejected)},
        "affected_by_field": dict(sorted(affected_by_field.items())),
        "selected_shot_ids": sorted(selected, key=int), "invalid_clock_reject_shot_ids": sorted(rejected, key=int),
        "shots": shot_evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True, action="append")
    parser.add_argument("--min-rows", type=int, default=0,
                        help="Skip stored clocks of shorter aligned shots. Rejections are always scanned.")
    parser.add_argument("--output", type=Path, help="Write a new JSON outside the input roots. Defaults to stdout.")
    args = parser.parse_args()
    output = args.output.resolve() if args.output is not None else None
    if output is not None and any(output.is_relative_to(path.resolve()) for path in args.batch_root):
        parser.error("Output must be outside all batch roots")
    report = run(args.batch_root, min_rows=args.min_rows)
    if output is None:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    else:
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
