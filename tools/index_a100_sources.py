"""清点三装置原始炮，并抽样核对 EAST 时间轴和原生磁通网格。"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from a100_east_reader import _ARCHIVES, _EFIT, _TIME_KEY, _TIME_SCALES, _WAVE, _find_clock, _text_attr
from a100_resampling import DT, TIME_TOLERANCE
from a100_sunist_reader import _ARCHIVE as SUNIST_ARCHIVE


SHOT_ID = re.compile(r"[0-9]+")
MAST_ARCHIVE = Path("MAST/tokamark_v1")
EAST_DIRECTORY = Path("EAST")
READY_NAME = "RAW_DATA_READY.json"
HDF5_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError)
NON_SIGNALS = {"R", "Z", "NBDRY", "LIM", "LIMITR", "shot", "psi_norm", "PSIN", "PSI_N"}


def _ordered(ids):
    return sorted(ids, key=lambda shot: (int(shot), shot))


def _directory_shots(path, suffix, *, directories, issues):
    try:
        with os.scandir(path) as entries:
            return {
                entry.name[:-len(suffix)]
                for entry in entries
                if entry.name.endswith(suffix)
                and SHOT_ID.fullmatch(entry.name[:-len(suffix)])
                and (entry.is_dir() if directories else entry.is_file())
            }
    except OSError as error:
        issues.append({"path": str(path), "error": str(error)})
        return set()


def _sunist_shots(path, issues):
    try:
        with h5py.File(path, "r") as archive:
            return {name for name in archive if SHOT_ID.fullmatch(name)
                    and archive.get(name, getclass=True) is h5py.Group}
    except HDF5_ERRORS as error:
        issues.append({"path": str(path), "error": str(error)})
        return set()


def _read_ready(path, observed):
    try:
        ready = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(ready, dict) or not isinstance(ready.get("datasets"), dict):
            raise ValueError("Expected a datasets mapping in RAW_DATA_READY.json")
    except (OSError, ValueError) as error:
        return {"path": str(path), "error": str(error)}
    counts = {}
    for name, actual in observed.items():
        entry = ready["datasets"].get(name, {})
        key = "shot_count" if name == "mast" else "shots"
        expected = entry.get(key) if isinstance(entry, dict) else None
        if type(expected) is not int:
            expected = None
        counts[name] = {"registered": expected, "observed": actual,
                        "matches": actual == expected if expected is not None else None}
    return {"path": str(path), "state": ready.get("state"), "counts": counts}


def _sample_blocks(dataset, max_values):
    """小轴全读，长轴读首尾和等距的连续小块。"""
    if dataset.ndim != 1 or not len(dataset) or dataset.dtype.kind not in "iuf":
        raise ValueError(f"Expected a nonempty numeric 1-D axis, got {dataset.shape} {dataset.dtype}")
    if len(dataset) <= max_values:
        return [np.asarray(dataset[:], dtype=np.float64)], "full"
    blocks = min(8, max_values // 2)
    width = max_values // blocks
    starts = np.linspace(0, len(dataset) - width, blocks, dtype=np.int64)
    return [np.asarray(dataset[start:start + width], dtype=np.float64) for start in starts], "bounded_blocks"


def _clock_record(clock, max_values):
    source_unit = _text_attr(clock, "units", "unit")
    unit = source_unit.lower().replace("µ", "u").replace("μ", "u")
    if unit not in _TIME_SCALES:
        raise ValueError(f"Unsupported time unit {source_unit!r}")
    blocks, method = _sample_blocks(clock, max_values)
    blocks = [block * _TIME_SCALES[unit] for block in blocks]
    sample = np.concatenate(blocks)
    finite = sample[np.isfinite(sample)]
    steps = np.concatenate([np.diff(block) for block in blocks])
    valid_steps = steps[np.isfinite(steps) & (steps > 0)]
    clean = bool(len(finite) == len(sample) and np.all(np.diff(sample) > 0))
    return {
        "path": clock.name, "source_unit": source_unit or None, "interpreted_unit": unit or "s",
        "native_frames": len(clock), "sampled_values": len(sample), "read_method": method,
        "first_s": float(sample[0]) if np.isfinite(sample[0]) else None,
        "last_s": float(sample[-1]) if np.isfinite(sample[-1]) else None,
        "sampled_min_s": float(finite.min()) if len(finite) else None,
        "sampled_max_s": float(finite.max()) if len(finite) else None,
        "sampled_median_step_s": float(np.median(valid_steps)) if len(valid_steps) else None,
        "sample_finite_increasing": clean,
    }


def _grid_record(dataset, max_values):
    if not isinstance(dataset, h5py.Dataset) or dataset.shape is None:
        return None
    blocks, method = _sample_blocks(dataset, max_values)
    values = np.concatenate(blocks)
    finite = values[np.isfinite(values)]
    return {"path": dataset.name, "points": len(dataset), "read_method": method,
            "unit": _text_attr(dataset, "units", "unit") or None,
            "sampled_min": float(finite.min()) if len(finite) else None,
            "sampled_max": float(finite.max()) if len(finite) else None}


def _archive_record(path, archive, max_values):
    record = {"path": str(path), "status": "unreadable", "clocks": [], "issues": []}
    try:
        record["bytes"] = path.stat().st_size
        with h5py.File(path, "r") as file:
            record["status"] = "opened"
            clocks = {}
            unlinked = 0

            def visit(name, dataset):
                nonlocal unlinked
                if not isinstance(dataset, h5py.Dataset) or not dataset.shape or dataset.dtype.kind not in "biuf":
                    return
                key = name.rsplit("/", 1)[-1]
                if key in NON_SIGNALS or _TIME_KEY.fullmatch(key):
                    return
                if archive == _EFIT and key == "PSIRZ":
                    record["psi"] = {"path": dataset.name, "source_shape": list(dataset.shape),
                                     "dtype": str(dataset.dtype)}
                    for axis in ("R", "Z"):
                        try:
                            record["psi"][axis] = _grid_record(file.get(axis), max_values)
                        except HDF5_ERRORS as error:
                            record["issues"].append({"dataset": axis, "error": str(error)})
                try:
                    match = _find_clock(dataset, archive)
                    if match is None:
                        unlinked += 1
                        return
                    clock, axis = match
                    if archive == _EFIT and key == "PSIRZ":
                        psi = record["psi"]
                        psi.update(time_path=clock.name, time_axis=axis, native_frames=dataset.shape[axis])
                        if psi.get("R") and psi.get("Z"):
                            tail = tuple(size for i, size in enumerate(dataset.shape) if i != axis)
                            r, z = psi["R"]["points"], psi["Z"]["points"]
                            psi["grid_matches_shape"] = tail in {(z, r), (r, z)}
                    if clock.name not in clocks:
                        try:
                            clocks[clock.name] = _clock_record(clock, max_values)
                        except HDF5_ERRORS as error:
                            clocks[clock.name] = {"path": clock.name, "error": str(error)}
                        clocks[clock.name]["linked_fields"] = 0
                    clocks[clock.name]["linked_fields"] += 1
                except HDF5_ERRORS as error:
                    record["issues"].append({"dataset": dataset.name, "error": str(error)})

            file.visititems(visit)
            record["clocks"] = list(clocks.values())
            record["unlinked_numeric_datasets"] = unlinked
    except HDF5_ERRORS as error:
        record["issues"].append({"error": str(error)})
        if record["status"] == "opened":
            record["status"] = "partial"
    return record


def _sample_east(east_root, paired, count, max_values):
    count = min(len(paired), count)
    sampled = [paired[(2 * i + 1) * len(paired) // (2 * count)] for i in range(count)]
    records = []
    for shot in sampled:
        archives = {}
        for archive in _ARCHIVES:
            path = east_root / archive / f"{shot}.h5"
            if archive in {_WAVE, _EFIT} or path.is_file():
                archives[archive] = _archive_record(path, archive, max_values)
        clocks = [clock for file in archives.values() for clock in file["clocks"]
                  if clock.get("sample_finite_increasing")]
        if clocks:
            first = min(clock["sampled_min_s"] for clock in clocks)
            last = max(clock["sampled_max_s"] for clock in clocks)
            bounds = [first, last]
            first_tick = int(np.floor(first / DT + TIME_TOLERANCE / DT))
            last_tick = int(np.ceil(last / DT - TIME_TOLERANCE / DT))
            rows = last_tick - first_tick + 1
        else:
            bounds = rows = None
        records.append({"shot_id": shot, "archives": archives, "sampled_time_bounds_s": bounds,
                        "estimated_1khz_rows": rows})
    rows = [record["estimated_1khz_rows"] for record in records if record["estimated_1khz_rows"] is not None]
    row_summary = {"shots_with_estimate": len(rows)}
    if rows:
        row_summary.update(min=min(rows), median=float(np.median(rows)), p90=float(np.percentile(rows, 90)),
                           mean=float(np.mean(rows)), max=max(rows))
    return {
        "method": "Deterministic equal-size strata by numeric shot order, one midpoint shot per stratum.",
        "clock_values_limit": max_values,
        "row_estimate_basis": (
            "Union of discovered numeric dataset clocks with finite increasing samples. "
            "Long clocks use bounded reads including endpoints. Signal payloads and converter exclusions "
            "are not applied, so these are sampled estimates, not actual prepared rows."
        ),
        "row_estimates": row_summary,
        "shots": records,
    }


def index_sources(raw_root, east_sample=128, max_clock_values=1024):
    issues = []
    mast_path = raw_root / MAST_ARCHIVE
    east_path = raw_root / EAST_DIRECTORY
    sunist_path = raw_root / SUNIST_ARCHIVE
    mast = _ordered(_directory_shots(mast_path, ".zarr", directories=True, issues=issues))
    wave = _directory_shots(east_path / _WAVE, ".h5", directories=False, issues=issues)
    efit = _directory_shots(east_path / _EFIT, ".h5", directories=False, issues=issues)
    paired = _ordered(wave & efit)
    sunist = _ordered(_sunist_shots(sunist_path, issues))
    observed = {"mast": len(mast), "east_wave": len(wave), "east_efit": len(efit), "sunist2": len(sunist)}
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(raw_root),
        "ready": _read_ready(raw_root / READY_NAME, observed),
        "issues": issues,
        "datasets": {
            "MAST": {"path": str(mast_path), "shot_count": len(mast), "shots": mast},
            "EAST": {"wave_path": str(east_path / _WAVE), "efit_path": str(east_path / _EFIT),
                     "wave_count": len(wave), "efit_count": len(efit), "pair_count": len(paired),
                     "paired": paired, "wave_only": _ordered(wave - efit), "efit_only": _ordered(efit - wave)},
            "SUNIST2": {"path": str(sunist_path), "shot_count": len(sunist), "shots": sunist},
        },
        "east_sample": _sample_east(east_path, paired, east_sample, max_clock_values),
    }
    shot_list = (("MAST", mast), ("EAST", paired), ("SUNIST2", sunist))
    return report, shot_list


def _write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(text)
        except OSError:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON census report")
    parser.add_argument("--shot-list", type=Path, help="Write one DEVICE:shot line per production input")
    parser.add_argument("--east-sample", type=int, default=128, help="Number of paired EAST shots to inspect")
    parser.add_argument("--clock-sample-values", type=int, default=1024, help="Maximum values read per clock")
    args = parser.parse_args()
    if args.east_sample < 0 or args.clock_sample_values < 4:
        parser.error("EAST sample count must be nonnegative and clock sample size at least 4")

    raw_root = args.raw_root.resolve()
    output = args.output.resolve()
    shot_list = args.shot_list.resolve() if args.shot_list else None
    if shot_list == output:
        parser.error("JSON report and shot list require separate paths")
    protected = [raw_root / name for name in ("MAST", "EAST", "SUNIST2", READY_NAME)]
    if any(path.is_relative_to(source) for path in (output, shot_list) if path for source in protected):
        parser.error("Output paths must be outside the raw archives and READY marker")

    report, shots = index_sources(raw_root, args.east_sample, args.clock_sample_values)
    _write_text(output, json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    if shot_list:
        _write_text(shot_list, "".join(f"{device}:{shot}\n" for device, ids in shots for shot in ids))
    print(json.dumps({device: len(ids) for device, ids in shots}, ensure_ascii=False))
    print(f"Source census written to {output}")


if __name__ == "__main__":
    main()
