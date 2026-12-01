"""从 GPFS 原档生成可核验的 1 kHz、65×65 实炮试点视图。"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import re
import sys
from tempfile import mkdtemp

import numpy as np

from a100_psi_codec import LINEAR_PSI_CODEC, can_encode_psi, decode_psi, encode_psi_provenance
from a100_resampling import DT, VALID, grid_psi, resample, time_grid


DEVICES = {"MAST", "EAST", "SUNIST2"}
WINDOW_LENGTHS = (10, 32)
WINDOW_DTYPE = np.dtype([("segment_id", "<u4"), ("end_row", "<u8"),
                         ("kind", "u1"), ("window_length_flags", "u1")])


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, data):
    path.write_text(json.dumps(_json_value(data), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def _hash_file(path):
    digest = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_shot(root, device, shot_id):
    if device == "MAST":
        from a100_mast_reader import read_mast
        return read_mast(root, shot_id)
    if device == "EAST":
        from a100_east_reader import read_east
        return read_east(root, shot_id)
    from a100_sunist_reader import read_sunist
    return read_sunist(root, shot_id)


def _axis(coords, name):
    values = np.asarray(coords[name], dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(f"Invalid {name} grid axis")
    if not (np.all(np.diff(values) > 0) or np.all(np.diff(values) < 0)):
        raise ValueError(f"Nonmonotonic {name} grid axis")
    return values


def _device_grid(signal, device, grids):
    r, z = _axis(signal.coords, "R"), _axis(signal.coords, "Z")
    if device not in grids:
        grids[device] = {key: np.sort(v) if len(v) == 65 else np.linspace(v.min(), v.max(), 65)
                         for key, v in (("R", r), ("Z", z))}
    return r, z, grids[device]


def _save_coordinates(output, number, coords):
    items = {}
    for i, (key, value) in enumerate(coords.items()):
        array = np.asarray(value)
        if array.size <= 256 or array.dtype.kind not in "fiu":
            items[key] = {"values": _json_value(array)}
        else:
            filename = f"coord.{number}.{i}.npy"
            np.save(output / filename, array, allow_pickle=False)
            items[key] = {"file": filename, "shape": array.shape}
    return items


def _store_clock(output, clocks, path, time):
    if path not in clocks:
        clocks[path] = []
    for filename, existing in clocks[path]:
        if existing is time or np.array_equal(existing, time, equal_nan=True):
            return filename
    filename = f"clock.{sum(map(len, clocks.values())):03d}.npy"
    np.save(output / filename, time, allow_pickle=False)
    clocks[path].append((filename, time))
    return filename


def _field_values(signal, device, grids):
    values, coords = signal.values, signal.coords
    if signal.kind == "psi":
        r, z, target = _device_grid(signal, device, grids)
        values = grid_psi(values, r, z, target["R"], target["Z"])
        coords = {**coords, "R": target["R"], "Z": target["Z"], "source_R": r, "source_Z": z}
    unit = signal.unit
    conversion = None
    if unit.strip().lower().replace(" ", "") in {"wb/rad", "wb/radian"}:
        values = values * (2 * np.pi)
        unit = "Wb"
        conversion = {"scale": 2 * np.pi, "source_sign_retained": True,
                      "canonical_cocos_confirmed": False}
    return values, coords, unit, conversion


def _window_presence(flags, ends, length):
    counts = np.cumsum(flags != 0, axis=0, dtype=np.int32)
    past = ends - length
    present = counts[ends] - np.where(past[:, None] >= 0, counts[np.maximum(past, 0)], 0)
    return (present > 0).sum(axis=1)


def _windows(rows, first_tick, wave, equilibrium, spatial):
    ends = np.flatnonzero((np.arange(rows) + first_tick) % 8 == 0)
    base = np.concatenate((equilibrium, *spatial), axis=1) if spatial else equilibrium
    wave_lengths = np.zeros(len(ends), dtype=np.uint8)
    equilibrium_lengths = np.zeros(len(ends), dtype=np.uint8)
    for bit, length in enumerate(WINDOW_LENGTHS):
        enough = ends >= length - 1
        candidates = ends[enough]
        if len(candidates):
            nw = _window_presence(wave, candidates, length)
            ne = _window_presence(base, candidates, length)
            wave_lengths[enough] |= ((nw >= 2).astype(np.uint8) << bit)
            equilibrium_lengths[enough] |= (((ne > 0) & (ne + nw >= 2)).astype(np.uint8) << bit)
    data = np.zeros(len(ends) * 2, dtype=WINDOW_DTYPE)
    data["end_row"] = np.repeat(ends, 2)
    data["kind"][1::2] = 1
    data["window_length_flags"][::2] = wave_lengths
    data["window_length_flags"][1::2] = equilibrium_lengths
    return data[data["window_length_flags"] > 0]


def _spatial_presence(flags, kind):
    if kind == "psi":
        return (flags.reshape(len(flags), 13, 5, 13, 5) != 0).any(axis=(2, 4)).reshape(len(flags), 169)
    return (flags.reshape(len(flags), -1) != 0).any(axis=1, keepdims=True)


def _compact_psi(source_time, native, ticks):
    if not can_encode_psi(source_time):
        return None
    plan = encode_psi_provenance(source_time, ticks)
    if native.nbytes + plan.nbytes >= len(ticks) * 65 * 65 * 5:
        return None
    valid = 0
    spatial = np.empty((len(ticks), 169), dtype=bool)
    for first in range(0, len(ticks), 1024):
        rows = slice(first, first + 1024)
        _, flags = decode_psi(native, plan, rows)
        spatial[rows] = _spatial_presence(flags, "psi")
        valid += np.count_nonzero(flags & VALID)
    return plan, valid, spatial


def _write_shot(output, shot, device, grids, *, psi_storage="dense", wave_resampler=None):
    output.mkdir(parents=True)
    first_tick, ticks = time_grid(shot.signals)
    fields, skipped = [], list(shot.skipped)
    clocks = {}
    stacks = {"wave": [], "eq.scalar": []}
    sizes = {"wave": 0, "eq.scalar": 0}
    spatial = []
    have_psi = False
    for signal in sorted(shot.signals, key=lambda value: value.path):
        number = len(fields)
        if signal.kind == "psi" and have_psi:
            skipped.append(f"{signal.path}: additional psi grid is preserved in the source archive")
            continue
        try:
            source_time = np.asarray(signal.time, dtype=np.float64)
            if source_time.ndim != 1:
                source_time = source_time.reshape(-1)
            native, coords, unit, conversion = _field_values(signal, device, grids)
            observed_profile = signal.kind == "profile" and signal.role in {"diagnostic", "measured", "measurement"}
            sparse = bool(signal.metadata.get("sparse", observed_profile))
            kind = "linear_command" if signal.kind == "command" and signal.metadata.get("interpolation") == "linear" else signal.kind
            compact = (_compact_psi(source_time, native, ticks)
                       if signal.kind == "psi" and not sparse and psi_storage == "compact" else None)
            if compact is None:
                corrected = (wave_resampler(signal, source_time, native, ticks)
                             if wave_resampler is not None and signal.kind == "wave" and not sparse else None)
                values, flags, method = (corrected if corrected is not None else
                                         resample(source_time, native, ticks, kind=kind, sparse=sparse))
                shape = values.shape
                valid = np.count_nonzero(flags & VALID)
            else:
                plan, valid, presence = compact
                shape = (len(ticks), *native.shape[1:])
                method = "linear"
        except (ValueError, KeyError, TypeError) as exc:
            skipped.append(f"{signal.path}: {exc}")
            continue
        if valid == 0:
            skipped.append(f"{signal.path}: no supported finite values on 1 kHz grid ({method})")
            continue
        clock = _store_clock(output, clocks, signal.time_path, source_time)
        entry = {
            "path": signal.path, "time_path": signal.time_path, "source_time_file": clock,
            "source_unit": signal.metadata.get("source_unit", signal.unit), "unit": unit,
            "role": signal.role, "kind": signal.kind, "ids_path": signal.ids_path,
            "axes": signal.axes, "shape": shape, "coordinates": _save_coordinates(output, number, coords),
            "source_metadata": signal.metadata, "conversion": conversion, "time_method": method,
            "source_frames": len(source_time), "valid_points": int(valid),
        }
        if signal.kind in {"psi", "profile"}:
            prefix = "eq.psi" if signal.kind == "psi" else f"profile.{number}"
            if compact is None:
                np.save(output / f"{prefix}.values.npy", values, allow_pickle=False)
                np.save(output / f"{prefix}.flags.npy", flags, allow_pickle=False)
                spatial.append(_spatial_presence(flags, signal.kind))
            else:
                native_file, plan_file = f"{prefix}.native.npy", f"{prefix}.provenance.npy"
                np.save(output / native_file, np.ascontiguousarray(native), allow_pickle=False)
                np.save(output / plan_file, plan, allow_pickle=False)
                spatial.append(presence)
                entry.update(encoding=LINEAR_PSI_CODEC, native_values_file=native_file, provenance_file=plan_file)
            entry["storage"] = prefix
            if signal.kind == "psi":
                have_psi = True
        else:
            key = "eq.scalar" if signal.kind == "equilibrium" else "wave"
            flattened = values.reshape(len(ticks), -1)
            n_columns = flattened.shape[1]
            entry["storage"] = key
            entry["columns"] = [sizes[key], sizes[key] + n_columns]
            stacks[key].append((flattened, flags.reshape(len(ticks), -1)))
            sizes[key] += n_columns
        fields.append(entry)

    masks = {}
    for name, arrays in stacks.items():
        if arrays:
            values, flags = (np.concatenate(seq, axis=1) for seq in zip(*arrays))
            np.save(output / f"{name}.values.npy", values, allow_pickle=False)
            np.save(output / f"{name}.flags.npy", flags, allow_pickle=False)
            masks[name] = flags
        else:
            masks[name] = np.empty((len(ticks), 0), dtype=np.uint8)

    windows = _windows(len(ticks), first_tick, masks["wave"], masks["eq.scalar"], spatial)
    np.save(output / "windows.npy", windows, allow_pickle=False)
    segments = np.array([(0, 0, len(ticks), first_tick)], dtype=[
        ("segment_id", "<u4"), ("start_row", "<u8"), ("n_rows", "<u8"), ("first_tick", "<i8"),
    ])
    np.save(output / "segments.npy", segments, allow_pickle=False)
    layout = sha256(json.dumps([(f["path"], f["shape"][1:], f["axes"]) for f in fields]).encode()).hexdigest()[:12]
    summary = {
        "device": device, "shot_id": shot.shot_id, "layout_id": layout, "split": "pilot",
        "rows": len(ticks), "first_tick": first_tick, "field_count": len(fields), "has_psi": have_psi,
        "windows": len(windows), "wave_windows": int(np.sum(windows["kind"] == 0)),
        "equilibrium_windows": int(np.sum(windows["kind"] == 1)), "skipped_count": len(skipped),
        "status": "converted" if fields else "no_usable_fields",
    }
    write_json(output / "shot.json", {**summary, "source": shot.metadata, "fields": fields, "skipped": skipped})
    return summary


def _shot_argument(text):
    device, separator, number = text.partition(":")
    device = device.upper().replace("-", "")
    if not separator or device not in DEVICES or not re.fullmatch(r"\d+", number):
        raise argparse.ArgumentTypeError("Use MAST:<shot>, EAST:<shot> or SUNIST2:<shot>")
    return device, number


def _convert_one(raw_root, staging, grids, psi_storage, shot_key):
    device, shot_id = shot_key
    temporary = staging / f"{device}-{shot_id}"
    try:
        raw = read_shot(raw_root, device, shot_id)
        result = _write_shot(temporary, raw, device, grids, psi_storage=psi_storage)
        target = staging / device / "experiment" / "pilot" / result["layout_id"] / shot_id
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(target)
        result["directory"] = target.relative_to(staging).as_posix()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if temporary.exists():
            raise RuntimeError(f"Failed writing {device}:{shot_id}; staging left at {staging}") from exc
        result = {"device": device, "shot_id": shot_id, "status": "source_error", "error": str(exc)}
    return result


def _parallel_shots(convert, shots, workers):
    remaining = iter(shots)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(convert, shot) for shot in islice(remaining, workers)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for result in finished:
                yield result.result()
                shot = next(remaining, None)
                if shot is not None:
                    pending.add(pool.submit(convert, shot))


def run(raw_root, destination, shots, grid_manifest=None, workers=1, psi_storage="dense", *, allow_empty=False):
    if destination.exists():
        raise FileExistsError(destination)
    if workers < 1:
        raise ValueError("workers must be positive")
    if psi_storage not in {"dense", "compact"}:
        raise ValueError(f"Unknown PSI storage preference: {psi_storage}")
    shots = list(dict.fromkeys(shots))
    grids = {}
    if grid_manifest is not None:
        registered = json.loads(grid_manifest.read_text(encoding="utf-8"))["devices"]
        for device, grid in registered.items():
            r, z = _axis(grid, "R"), _axis(grid, "Z")
            if len(r) != 65 or len(z) != 65:
                raise ValueError(f"Expected 65x65 reference grid for {device}")
            grids[device] = {"R": r, "Z": z}
    if workers > 1 and any(device not in grids for device, _ in shots):
        raise ValueError("Parallel conversion requires a reference R/Z grid for every selected device")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{destination.name}.partial-", dir=destination.parent))
    convert = partial(_convert_one, raw_root, staging, grids, psi_storage)
    results = map(convert, shots) if workers == 1 else _parallel_shots(convert, shots, workers)
    by_shot = {}
    for result in results:
        by_shot[result["device"], result["shot_id"]] = result
        print(json.dumps(_json_value(result), ensure_ascii=True), flush=True)
    records = [by_shot[key] for key in shots]

    manifest = {
        "dataset_id": destination.name, "status": "pilot", "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(raw_root), "dt_s": DT, "psi_grid_shape": [65, 65], "window_lengths": WINDOW_LENGTHS,
        "window_stride_ms": 8, "window_kinds": {"0": "waveform_mae", "1": "equilibrium_mae"},
        "source_flags": {"1": "native", "2": "filtered", "3": "interpolated", "4": "held", "5": "projected"},
        "target_semantics": {"imas_dd_version": "4.1.1", "target_cocos": 17,
                             "pending_fields_keep_source_identity": True},
        "devices": grids, "shots": records,
        "psi_storage_preference": psi_storage,
        "grid_reference": str(grid_manifest) if grid_manifest else None,
        "code_sha256": {p.name: _hash_file(p) for p in sorted(Path(__file__).parent.glob("a100_*.py"))
                        } | {Path(__file__).name: _hash_file(Path(__file__))},
        "files": [{"path": p.relative_to(staging).as_posix(), "bytes": p.stat().st_size, "sha256": _hash_file(p)}
                  for p in sorted(staging.rglob("*")) if p.is_file()],
    }
    write_json(staging / "manifest.json", manifest)
    converted = sum(r["status"] == "converted" for r in records)
    if not converted and not allow_empty:
        raise ValueError(f"No usable shots converted. See {staging / 'manifest.json'}")
    write_json(staging / "PILOT_READY.json", {
        "dataset_id": destination.name, "manifest_sha256": _hash_file(staging / "manifest.json"),
        "converted": converted,
    })
    staging.rename(destination)
    print(f"Pilot published: {destination} ({converted} converted shots)", flush=True)
    return int(any(r["status"] == "source_error" for r in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shot", action="append", type=_shot_argument, default=[])
    parser.add_argument("--shot-list", type=Path, help="One DEVICE:shot per line")
    parser.add_argument("--grid-manifest", type=Path, help="Reuse the physical grids from a verified pilot manifest")
    parser.add_argument("--workers", type=int, default=1, help="Parallel shot processes; requires reference grids")
    parser.add_argument("--psi-storage", choices=("dense", "compact"), default="dense",
                        help="Store slow linear PSI as native frames and an interpolation index where smaller")
    args = parser.parse_args()
    shots = list(args.shot)
    if args.shot_list:
        try:
            shots.extend(_shot_argument(line.strip()) for line in args.shot_list.read_text(encoding="utf-8-sig").splitlines()
                         if line.strip())
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    if not shots:
        parser.error("Specify --shot or --shot-list")
    return run(args.raw_root.resolve(), args.output.resolve(), shots, args.grid_manifest, args.workers, args.psi_storage)


if __name__ == "__main__":
    sys.exit(main())
