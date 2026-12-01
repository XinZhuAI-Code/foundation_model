"""Publish fixed radial grids for one or more verified 1 kHz pilot views."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import prod
import os
from os import link
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory, mkdtemp
from threading import Lock

import numpy as np

from a100_psi_codec import LINEAR_PSI_CODEC, decode_psi
from a100_resampling import DT, VALID, resample
from prepare_a100_data import _axis, _hash_file, _spatial_presence, _windows, write_json


RADIAL_INTERPOLATED = 16
MIXED_TIME_ORIGINS = 32
ROW_CHUNK = 4096
SCRATCH_MAX_MIB = 2048
NPY_HEADER_RESERVE = 4096
COPY_BLOCK = 8 * 1024 * 1024
Q_FLUX_PATH = "equilibrium/q_psi_norm"
Q_IMAS_PATH = "equilibrium/time_slice[]/profiles_1d/q"
COORDINATES = {
    "major_radius": ("m", "geometric_major_radius"),
    "psi_norm": ("1", "normalized_poloidal_flux"),
    "profile_r": ("1", "mast_normalized_midplane_major_radius"),
    "rho_node_norm": ("1", "tokevolve_transport_radius"),
    "rho_cell_center_norm": ("1", "tokevolve_transport_cell_center_radius"),
}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class _ScratchBudget:
    """同一进程的并发批次共用额度，未预留的数组照常写入目标挂载。"""

    def __init__(self, root, limit):
        self.root = root
        self.limit = limit
        self.reserved = 0
        self.peak = 0
        self.copied_bytes = 0
        self.copied_files = 0
        self.lock = Lock()

    def reserve(self, size):
        with self.lock:
            total = self.reserved + size
            if total > self.limit or total > disk_usage(self.root).free:
                return False
            self.reserved = total
            self.peak = max(self.peak, total)
            return True

    def release(self, size):
        with self.lock:
            self.reserved -= size

    def copied(self, entries):
        with self.lock:
            self.copied_files += len(entries)
            self.copied_bytes += sum(entry["bytes"] for entry in entries.values())

    def summary(self):
        return {"scratch_dir": str(self.root), "scratch_limit_bytes": self.limit,
                "scratch_peak_reserved_bytes": self.peak, "scratch_copied_bytes": self.copied_bytes,
                "scratch_copied_files": self.copied_files}


def _scratch_budget(directory, max_mib, inputs):
    if type(max_mib) is not int or max_mib < 1:
        raise ValueError("Scratch budget must be a positive integer MiB")
    if directory is None:
        return None
    root = directory.resolve(strict=True)
    if not root.is_dir() or any(root.is_relative_to(path) or path.is_relative_to(root)
                               for path in (item.resolve() for item in inputs)):
        raise ValueError("Use an existing scratch directory separate from input and output views")
    return _ScratchBudget(root, max_mib * 1024 * 1024)


class _ShotArrays:
    def __init__(self, output, local, budget):
        self.output = output
        self.local = local
        self.budget = budget
        self.paths = {}
        self.reserved = 0

    def create(self, name, dtype, shape):
        size = prod(shape) * np.dtype(dtype).itemsize + NPY_HEADER_RESERVE
        if self.budget.reserve(size):
            self.reserved += size
            self.paths[name] = self.local / name
        return self.path(name)

    def path(self, name):
        return self.paths.get(name, self.output / name)

    def discard(self, name):
        self.path(name).unlink()
        self.paths.pop(name, None)

    def install(self):
        if not self.paths:
            return {}
        buffer = bytearray(min(COPY_BLOCK, max(path.stat().st_size for path in self.paths.values())))
        block = memoryview(buffer)
        entries = {}
        for name, source in self.paths.items():
            target = self.output / name
            total, digest = 0, sha256()
            with source.open("rb", buffering=0) as input_stream, target.open("xb") as output_stream:
                while length := input_stream.readinto(buffer):
                    data = block[:length]
                    if output_stream.write(data) != length:
                        raise OSError(f"Short radial scratch copy: {target}")
                    digest.update(data)
                    total += length
            checksum = digest.hexdigest()
            if total != source.stat().st_size or target.stat().st_size != total or _hash_file(target) != checksum:
                raise ValueError(f"Copied radial array checksum differs: {target}")
            entries[name] = {"bytes": total, "sha256": checksum}
        self.budget.copied(entries)
        return entries


def _profile_axis(device, field):
    if field["kind"] != "profile" or len(field["shape"]) != 2 or len(field["axes"]) != 1:
        return None
    axis, = field["axes"]
    if axis == "profile_r" and (device, field["path"]) != ("MAST", "equilibrium/q"):
        raise ValueError(f"Undocumented profile_r axis on {device}:{field['path']}")
    if axis in COORDINATES:
        return axis
    return None


def _grid_key(device, field, axis):
    if axis == "psi_norm" and field["ids_path"]:
        return f"{field['ids_path']}@{axis}"
    return f"{device}:{field['path']}@{axis}"


def _source_axis(directory, field, axis):
    spec = field["coordinates"][axis]
    values = np.load(directory / spec["file"], allow_pickle=False) if "file" in spec else spec["values"]
    values = _axis({axis: values}, axis)
    if len(values) != field["shape"][1]:
        raise ValueError(f"Radial coordinate length differs from {field['path']} width in {directory}")
    return values


def _load_sources(sources):
    shots, manifests, devices, input_files = {}, {}, {}, {}
    time_grid = None
    for source in sources:
        manifest_path = source / "manifest.json"
        ready = _read_json(source / "PILOT_READY.json")
        digest = _hash_file(manifest_path)
        if digest != ready["manifest_sha256"]:
            raise ValueError(f"Manifest hash mismatch: {manifest_path}")
        manifest = _read_json(manifest_path)
        settings = tuple(manifest[key] for key in
                         ("dt_s", "psi_grid_shape", "window_lengths", "window_stride_ms", "window_kinds", "source_flags"))
        if time_grid is not None and settings != time_grid:
            raise ValueError(f"Incompatible time or spatial grid settings in {source}")
        time_grid = settings
        for device, grid in manifest["devices"].items():
            if device in devices and devices[device] != grid:
                raise ValueError(f"Incompatible R/Z grid for {device} in {source}")
            devices[device] = grid
        manifests[str(source)] = digest
        input_files[source] = {item["path"]: item for item in manifest["files"]}
        for shot in manifest["shots"]:
            key = (shot["device"], shot["shot_id"])
            prior = shots.get(key)
            if prior is None or shot["status"] == "converted" or (
                "directory" in shot and prior[1]["status"] != "converted"
            ):
                shots[key] = (source, shot)
    return shots, manifest, devices, manifests, input_files


def _collect_grids(shots, points, q_flux, reference=None):
    grids = {}
    reference = reference or {}

    def register(device, field, axis, values):
        key = _grid_key(device, field, axis)
        unit, kind = COORDINATES[axis]
        grid = grids.setdefault(key, {"axis": axis, "coord_kind": kind, "unit": unit,
                                      "points": points, "fields": set(), "lower": np.inf, "upper": -np.inf})
        grid["fields"].add(f"{device}:{field['path']}")
        grid["lower"] = min(grid["lower"], float(values.min()))
        grid["upper"] = max(grid["upper"], float(values.max()))

    for (device, _), (source, shot) in shots.items():
        if "directory" not in shot:
            continue
        directory = source / shot["directory"]
        for field in _read_json(directory / "shot.json")["fields"]:
            axis = _profile_axis(device, field)
            if axis is None:
                continue
            register(device, field, axis, _source_axis(directory, field, axis))

    if q_flux:
        register("MAST", {"path": Q_FLUX_PATH, "ids_path": Q_IMAS_PATH}, "psi_norm", np.array([0., 1.]))

    for key, grid in grids.items():
        lower, upper = grid.pop("lower"), grid.pop("upper")
        if grid["axis"] in {"psi_norm", "profile_r", "rho_node_norm", "rho_cell_center_norm"}:
            if lower < -1e-6 or upper > 1 + 1e-6:
                raise ValueError(f"Expected a [0,1] source coordinate for {grid['fields']}")
            lower, upper = 0., 1.
        if key in reference:
            spec = reference[key]
            if any(grid[name] != spec[name] for name in ("axis", "coord_kind", "unit", "points")):
                raise ValueError(f"Incompatible radial reference grid for {key}")
            coord = _axis({grid["axis"]: spec["values"]}, grid["axis"])
            if len(coord) != points or coord[0] >= coord[-1]:
                raise ValueError(f"Invalid radial reference grid for {key}")
            grid["values"] = coord.tolist()
        else:
            grid["values"] = np.linspace(lower, upper, points).tolist()
        grid["sha256"] = sha256(json.dumps({k: v for k, v in grid.items() if k != "fields"},
                                          sort_keys=True).encode()).hexdigest()
        grid["fields"] = sorted(grid["fields"])
    return grids


def _remap_profile(values, flags, target, field, source_axis, grid, *, generated=None):
    """Map each time row, keeping gaps and the temporal provenance of supported values."""
    prefix = field["storage"]
    value_name, flag_name = f"{prefix}.values.npy", f"{prefix}.flags.npy"
    if list(values.shape) != field["shape"] or values.shape != flags.shape or flags.dtype != np.uint8:
        raise ValueError(f"Unexpected source arrays for {target}/{prefix}")
    positions = np.asarray(grid["values"], dtype=np.float64)
    order = np.argsort(source_axis)
    x = source_axis[order]
    right = np.clip(np.searchsorted(x, positions), 1, len(x) - 1)
    left = right - 1
    closest = np.where(np.abs(positions - x[left]) <= np.abs(positions - x[right]), left, right)
    tolerance = np.minimum(np.min(np.diff(x)) / 10, 2e-7 * np.maximum(1., np.abs(positions)))
    exact = np.abs(positions - x[closest]) <= tolerance
    inside = (positions >= x[0]) & (positions <= x[-1])
    fraction = np.clip((positions - x[left]) / (x[right] - x[left]), 0, 1)
    li, ri, ni = order[left], order[right], order[closest]
    shape = (len(values), len(positions))
    value_path = generated.create(value_name, values.dtype, shape) if generated else target / value_name
    flag_path = generated.create(flag_name, flags.dtype, shape) if generated else target / flag_name
    out_values = np.lib.format.open_memmap(value_path, mode="w+", dtype=values.dtype, shape=shape)
    out_flags = np.lib.format.open_memmap(flag_path, mode="w+", dtype=flags.dtype, shape=shape)
    support_changed = False
    valid_points = 0
    for start in range(0, len(values), ROW_CHUNK):
        rows = slice(start, start + ROW_CHUNK)
        old = flags[rows]
        lf, rf, nearest = old[:, li], old[:, ri], old[:, ni]
        valid = np.where(exact, nearest & VALID, (lf & rf & VALID) & inside).astype(bool)
        blended = lf | RADIAL_INTERPOLATED | np.where(lf != rf, MIXED_TIME_ORIGINS, 0).astype(np.uint8)
        out_flags[rows] = np.where(valid, np.where(exact, nearest, blended), 0)
        v = values[rows]
        estimate = (1 - fraction) * v[:, li] + fraction * v[:, ri]
        out_values[rows] = np.where(valid, np.where(exact, v[:, ni], estimate), 0)
        support_changed |= bool(np.any(((old & VALID) != 0).any(axis=1) != valid.any(axis=1)))
        valid_points += int(np.count_nonzero(valid))
    out_values.flush()
    out_flags.flush()
    field["shape"] = list(shape)
    field["valid_points"] = valid_points
    return support_changed, {value_name, flag_name}


def _record_grid(field, axis, coord, key, grid):
    field["radial_grid_id"] = key
    field["source_radial_coordinate"] = {"axis": axis, "values": coord.tolist()}
    field["coordinates"][axis] = {"values": grid["values"]}
    if axis == "profile_r":
        field["source_ids_path"] = field["ids_path"]
        field["ids_path"] = ""


def _add_mast_q_flux(temporary, shot, extract, grids, counts, *, generated=None):
    path, provenance = extract
    digest = _hash_file(path)
    if provenance.get("extract_sha256", digest) != digest:
        raise ValueError(f"Incorrect FAIR-MAST q(psi_norm) extract checksum in {path}")
    with np.load(path, allow_pickle=False) as source:
        time, raw = source["time"], source["q"]
        coord = _axis({"psi_norm": source["psi_norm"]}, "psi_norm")
    if time.ndim != 1 or raw.shape != (len(time), len(coord)) or coord.min() < -1e-6 or coord.max() > 1 + 1e-6:
        raise ValueError(f"Invalid FAIR-MAST q(psi_norm) arrays in {path}")
    if provenance["source_uda_name"] != "EFM_Q(PSI)_(C)" or provenance["shape"] != list(raw.shape):
        raise ValueError(f"Incorrect FAIR-MAST q(psi_norm) provenance in {path}")
    ticks = (shot["first_tick"] + np.arange(shot["rows"])) * DT
    values, flags, method = resample(time, raw, ticks, kind="profile")
    if not np.any(flags & VALID):
        shot["skipped"].append(f"{Q_FLUX_PATH}: no supported native frames on the shot time grid")
        return False
    archive_path = f"s3://mast/level1/shots/{shot['shot_id']}.zarr"
    field = {
        "path": Q_FLUX_PATH, "time_path": f"{archive_path}/{provenance['source_time_path']}",
        "source_time_file": "clock.mast_q_psi_norm.npy",
        "source_unit": "", "unit": "1", "role": "reconstructed", "kind": "profile",
        "ids_path": Q_IMAS_PATH, "axes": ["psi_norm"], "shape": list(values.shape),
        "coordinates": {}, "storage": "profile.mast_q_psi_norm",
        "source_metadata": {**provenance, "archive": archive_path, "time_unit_in_extract": "s",
                            "bundle_sha256": digest},
        "conversion": None, "time_method": method, "source_frames": len(time),
    }
    key = _grid_key("MAST", field, "psi_norm")
    _, outputs = _remap_profile(values, flags, temporary, field, coord, grids[key], generated=generated)
    _record_grid(field, "psi_norm", coord, key, grids[key])
    if field["valid_points"] == 0:
        for name in outputs:
            if generated:
                generated.discard(name)
            else:
                (temporary / name).unlink()
        shot["skipped"].append(f"{Q_FLUX_PATH}: no supported points on the radial grid")
        return False
    name = field["source_time_file"]
    path = generated.create(name, time.dtype, time.shape) if generated else temporary / name
    np.save(path, time, allow_pickle=False)
    shot["fields"].append(field)
    shot["field_count"] += 1
    counts[key] += 1
    return True


def _refresh_windows(directory, shot, *, generated=None):
    rows = shot["rows"]
    masks = {}
    for name in ("wave", "eq.scalar"):
        path = directory / f"{name}.flags.npy"
        masks[name] = np.load(path, mmap_mode="r", allow_pickle=False) if path.exists() else np.empty((rows, 0), np.uint8)
    spatial = []
    for field in shot["fields"]:
        if field["kind"] not in {"psi", "profile"}:
            continue
        if field.get("encoding") == LINEAR_PSI_CODEC:
            native = np.load(directory / field["native_values_file"], mmap_mode="r", allow_pickle=False)
            plan = np.load(directory / field["provenance_file"], mmap_mode="r", allow_pickle=False)
            chunks = [_spatial_presence(decode_psi(native, plan, slice(start, start + 1024))[1], "psi")
                      for start in range(0, rows, 1024)]
        else:
            name = f"{field['storage']}.flags.npy"
            path = generated.path(name) if generated else directory / name
            flags = np.load(path, mmap_mode="r", allow_pickle=False)
            chunks = [_spatial_presence(flags[start:start + ROW_CHUNK], field["kind"])
                      for start in range(0, rows, ROW_CHUNK)]
        spatial.append(np.concatenate(chunks))
    windows = _windows(rows, shot["first_tick"], masks["wave"], masks["eq.scalar"], spatial)
    path = generated.create("windows.npy", windows.dtype, windows.shape) if generated else directory / "windows.npy"
    np.save(path, windows, allow_pickle=False)
    return {"windows": len(windows), "wave_windows": int((windows["kind"] == 0).sum()),
            "equilibrium_windows": int((windows["kind"] == 1).sum())}


def _convert_shot(staging, source, record, grids, source_files, counts, q_flux, scratch=None):
    if "directory" not in record:
        return record, []
    directory = source / record["directory"]
    shot = _read_json(directory / "shot.json")
    device = record["device"]
    profiles = [(field, axis) for field in shot["fields"] if (axis := _profile_axis(device, field)) is not None]
    supplemental_q = q_flux.get(record["shot_id"]) if device == "MAST" else None
    target = staging / record["directory"]
    if profiles or supplemental_q:
        temporary = staging / f"{device}-{record['shot_id']}"
        temporary.mkdir()
    else:
        temporary = target
        temporary.mkdir(parents=True)

    if scratch is None or not (profiles or supplemental_q):
        return _materialize_shot(staging, source, directory, record, shot, grids, source_files, counts,
                                 profiles, supplemental_q, target, temporary, None)
    generated = None
    try:
        with TemporaryDirectory(prefix="a100-radial-", dir=scratch.root, ignore_cleanup_errors=os.name == "nt") as local:
            generated = _ShotArrays(temporary, Path(local), scratch)
            return _materialize_shot(staging, source, directory, record, shot, grids, source_files, counts,
                                     profiles, supplemental_q, target, temporary, generated)
    finally:
        if generated is not None:
            scratch.release(generated.reserved)


def _materialize_shot(staging, source, directory, record, shot, grids, source_files, counts,
                      profiles, supplemental_q, target, temporary, generated):
    device = record["device"]

    modified = set()
    support_changed = False
    q_added = False
    for field, axis in profiles:
        key = _grid_key(device, field, axis)
        grid = grids[key]
        coord = _source_axis(directory, field, axis)
        prefix = field["storage"]
        values = np.load(directory / f"{prefix}.values.npy", mmap_mode="r", allow_pickle=False)
        flags = np.load(directory / f"{prefix}.flags.npy", mmap_mode="r", allow_pickle=False)
        changed, files = _remap_profile(values, flags, temporary, field, coord, grid, generated=generated)
        support_changed |= changed
        modified.update(files)
        _record_grid(field, axis, coord, key, grid)
        counts[key] += 1

    if supplemental_q:
        q_added = _add_mast_q_flux(temporary, shot, supplemental_q, grids, counts, generated=generated)
        support_changed |= q_added
        shot["skipped_count"] = record["skipped_count"] = len(shot["skipped"])
        record["field_count"] = shot["field_count"]
    if profiles or supplemental_q:
        modified.add("shot.json")
        layout = [(f["path"], f["shape"][1:], f["axes"], grids.get(f.get("radial_grid_id"), {}).get("sha256"))
                  for f in shot["fields"]]
        layout_id = sha256(json.dumps(layout).encode()).hexdigest()[:12]
        shot["layout_id"] = record["layout_id"] = layout_id
        target = staging / device / "experiment" / shot["split"] / layout_id / record["shot_id"]
        record["directory"] = target.relative_to(staging).as_posix()
    if support_changed:
        modified.add("windows.npy")

    inherited = {}
    for path in sorted(directory.iterdir()):
        if path.name in modified:
            continue
        metadata = source_files[path.relative_to(source).as_posix()]
        if path.stat().st_size != metadata["bytes"]:
            raise ValueError(f"Source file size mismatch: {path}")
        link(path, temporary / path.name)
        inherited[path.name] = metadata

    if support_changed:
        windows = _refresh_windows(temporary, shot, generated=generated)
        shot.update(windows)
        record.update(windows)
    copied = generated.install() if generated else {}
    if profiles or supplemental_q:
        write_json(temporary / "shot.json", shot)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(target)
        record["source_view"] = str(source)
        record["radial_fields"] = len(profiles) + int(q_added)
        if supplemental_q:
            record["mast_q_psi_norm_added"] = q_added
        record["windows_refreshed"] = support_changed

    files = []
    for path in sorted(target.iterdir()):
        metadata = inherited.get(path.name, copied.get(path.name))
        if metadata is None:
            metadata = {"bytes": path.stat().st_size, "sha256": _hash_file(path)}
        files.append({**metadata, "path": path.relative_to(staging).as_posix()})
    return record, files


def run(sources, output, points, q_flux_dir=None, grid_reference=None, *, scratch_dir=None,
        scratch_max_mib=SCRATCH_MAX_MIB, _scratch=None):
    if output.exists():
        raise FileExistsError(output)
    sources = tuple(sources)
    inputs = [*sources, output, *(path for path in (q_flux_dir, grid_reference) if path is not None)]
    scratch = _scratch if _scratch is not None else _scratch_budget(scratch_dir, scratch_max_mib, inputs)
    shots, manifest, devices, source_manifests, source_files = _load_sources(sources)
    q_flux = {}
    if q_flux_dir is not None:
        if not q_flux_dir.is_dir():
            raise FileNotFoundError(q_flux_dir)
        q_provenance = _read_json(q_flux_dir / "provenance.json")
        for (device, shot_id), (_, shot) in shots.items():
            path = q_flux_dir / f"{shot_id}.npz"
            if device == "MAST" and shot["status"] == "converted" and path.is_file():
                q_flux[shot_id] = (path, q_provenance[shot_id])
    reference = _read_json(grid_reference)["radial_grids"] if grid_reference else None
    grids = _collect_grids(shots, points, q_flux, reference)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    print(f"Writing {len(shots)} shots and {len(grids)} radial grids in {staging}", flush=True)
    records, files, counts = [], [], Counter()
    for source, shot in shots.values():
        record, items = _convert_shot(staging, source, dict(shot), grids, source_files[source], counts, q_flux, scratch)
        records.append(record)
        files.extend(items)
        print(f"{record['device']}:{record['shot_id']} {record['status']} "
              f"radial_fields={record.get('radial_fields', 0)}", flush=True)
    converted = sum(record["status"] == "converted" for record in records)
    manifest.update({
        "dataset_id": output.name, "created_utc": datetime.now(timezone.utc).isoformat(),
        "devices": devices, "source_manifests": source_manifests, "shots": records, "files": files,
        "radial_grids": grids, "radial_counts": counts,
        "radial_flags": {"16": "radial_interpolated", "32": "mixed_temporal_origins"},
        "radial_interpolation": "linear_between_valid_neighbors_no_extrapolation",
        "radial_grid_reference": str(grid_reference) if grid_reference else None,
        "mast_q_psi_norm_shots": sorted((r["shot_id"] for r in records if r.get("mast_q_psi_norm_added")), key=int),
        "radial_code_sha256": _hash_file(Path(__file__)),
    })
    write_json(staging / "manifest.json", manifest)
    write_json(staging / "PILOT_READY.json", {"dataset_id": output.name, "converted": converted,
                                            "manifest_sha256": _hash_file(staging / "manifest.json")})
    staging.rename(output)
    print(f"Published {output} with {converted} shots and {sum(counts.values())} radial arrays", flush=True)
    if scratch is not None and _scratch is None:
        print(json.dumps({"phase": "radial_scratch", **scratch.summary()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True, help="Pilot view, in priority order from low to high")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=65)
    parser.add_argument("--mast-q-flux-dir", type=Path, help="Directory of native FAIR-MAST qpsi_c extracts")
    parser.add_argument("--grid-reference", type=Path, help="Reuse radial grids from a previously published manifest")
    parser.add_argument("--scratch-dir", type=Path, help="Stage generated shot arrays in an existing local directory")
    parser.add_argument("--scratch-max-mib", type=int, default=SCRATCH_MAX_MIB, help="Total active generated-array scratch MiB")
    args = parser.parse_args()
    if args.points < 2:
        parser.error("--points must be at least 2")
    run([p.resolve() for p in args.source], args.output.resolve(), args.points, args.mast_q_flux_dir,
        args.grid_reference, scratch_dir=args.scratch_dir, scratch_max_mib=args.scratch_max_mib)


if __name__ == "__main__":
    main()
