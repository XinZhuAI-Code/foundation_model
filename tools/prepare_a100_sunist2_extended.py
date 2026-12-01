"""按冻结网格重建 SUNIST-2 视图，补入非主区域与名称核验的静态几何。"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from a100_data_types import Signal
from a100_sunist_reader import _EQ, _REGION_FIELDS, _region_value, _sample_outline, _string, _unit, read_sunist
from prepare_a100_data import _axis, _hash_file, _parallel_shots, _shot_argument, _write_shot, write_json
from radialize_a100_corpus_batches import _digest_json
from verify_a100_radial_view import _manifest


DEVICE = "SUNIST2"
OUTLINE = "boundary/outline"
NATIVE_FILE = "auxiliary_regions.native.npz"


def _named_geometry(path, table, id_key, columns):
    document = json.loads(path.read_bytes())
    if document["device"] != "SUNIST-2" or any(document["units"].get(axis) != "m" for axis in ("r", "z")):
        raise ValueError(f"Unexpected SUNIST-2 geometry registry: {path}")
    aliases = {}
    for record in document[table]:
        coordinates = {name: float(record[name]) for name in columns}
        if not all(np.isfinite(list(coordinates.values()))):
            raise ValueError(f"Nonfinite registered geometry: {path} {record[id_key]}")
        row = {"id": record[id_key], "source_row": record["source_row"], **coordinates}
        for name in (record[id_key], str(record["channel_number"])):
            if name in aliases and aliases[name] != row:
                raise ValueError(f"Ambiguous SUNIST-2 geometry channel {name}: {path}")
            aliases[name] = row
    return aliases, {"path": str(path), "sha256": _hash_file(path), "source": document["source"]}


def _outline(group):
    r, z = (np.asarray(group[name], dtype=np.float64) for name in ("r", "z"))
    if r.ndim != 1 or r.shape != z.shape or len(r) < 3 or not np.isfinite(r).all() or not np.isfinite(z).all():
        raise ValueError(f"Invalid static SUNIST-2 contour: {group.name}")
    return np.column_stack((r, z)).tolist()


def _machine_geometry(path):
    coils = defaultdict(list)
    with h5py.File(path, "r") as archive:
        machine = archive["machine"]
        currents = {_string(value) for value in machine["axes/coil_current_names"][()]}
        for key, coil in machine["pf_coils"].items():
            name = _string(coil.attrs["current_name"])
            r, z = (np.asarray(coil[axis], dtype=np.float64) for axis in ("r", "z"))
            turns = float(coil["turns"][()])
            if (name not in currents or r.ndim != 1 or r.shape != z.shape or not len(r)
                    or not np.isfinite(r).all() or not np.isfinite(z).all() or not np.isfinite(turns)):
                raise ValueError(f"Invalid registered SUNIST-2 coil element: {coil.name}")
            if name != "x":
                coils[name].append({"name": _string(coil.attrs["name"]), "R_m": r.tolist(), "Z_m": z.tolist(),
                                    "turns": turns, "source_path": f"machine/pf_coils/{key}"})
        boundary = {name: {"path": f"machine/boundary/{name}", "axes": ["R", "Z"], "unit": "m",
                           "outline": _outline(machine[f"boundary/{name}"])} for name in ("limiter", "wall")}
    return dict(coils), boundary, {"path": str(path), "sha256": _hash_file(path)}


def _geometry(probes, loops, machine):
    probe_rows, probe_source = _named_geometry(probes, "probes", "probe_id", ("r", "z", "theta"))
    loop_rows, loop_source = _named_geometry(loops, "flux_loops", "flux_loop_id", ("r", "z"))
    coil_rows, boundary, machine_source = _machine_geometry(machine)
    sources = {"magnetic_probe": probe_source, "flux_loop": loop_source, "coils": machine_source}
    digest = _digest_json({name: source["sha256"] for name, source in sources.items()})
    return {"magnetic_probe": probe_rows, "flux_loop": loop_rows, "coils": coil_rows}, boundary, sources, digest


def _attach_geometry(shot, registries):
    rows, boundary, sources, digest = registries
    shot.metadata.update(geometry_id="sunist2-tokevolve-static", geometry_version=digest,
                         geometry_sources=sources, **boundary)
    counts = {}
    for signal in shot.signals:
        name = signal.path.removeprefix("measurement/")
        if name not in rows or signal.axes != ("channel",):
            continue
        channels = [str(value) for value in signal.coords["channel"]]
        multiplicity = Counter(channels)
        matched = [rows[name].get(channel) if multiplicity[channel] == 1 else None for channel in channels]
        counts[name] = sum(entry is not None for entry in matched)
        signal.coords["geometry_matched"] = np.asarray([entry is not None for entry in matched], dtype=np.uint8)
        signal.metadata["geometry_match_policy"] = "unique_exact_channel_name_or_registered_numeric_channel_number"
        signal.metadata["geometry_registry_sha256"] = sources[name]["sha256"]
        if name == "coils":
            signal.metadata["coil_elements_by_source_channel"] = {
                channel: entry for channel, entry in zip(channels, matched, strict=True) if entry is not None}
            continue
        for axis in ("r", "z", "theta") if name == "magnetic_probe" else ("r", "z"):
            values = [entry[axis] if entry is not None else np.nan for entry in matched]
            signal.coords[f"geometry_{axis}"] = np.asarray(values, dtype=np.float64)
        signal.metadata["geometry_coordinate_units"] = {"geometry_r": "m", "geometry_z": "m"}
        if name == "magnetic_probe":
            signal.metadata["geometry_coordinate_units"]["geometry_theta"] = "rad"
        signal.metadata["geometry_registry_rows_by_source_channel"] = {
            channel: {"registry_id": entry["id"], "source_row": entry["source_row"]}
            for channel, entry in zip(channels, matched, strict=True) if entry is not None}
    return counts


def _region_observations(region):
    scalar = {}

    def visit(path, item):
        if path == OUTLINE or path.startswith(f"{OUTLINE}/"):
            return
        if "value" in item.attrs or isinstance(item, h5py.Dataset) and item.shape in ((), (1,)):
            value = _region_value(region, path)
            if np.isfinite(value):
                unit, scale = _REGION_FIELDS.get(path, (_unit(item), 1.))
                scalar[path] = (unit, scale, value, -1)

    region.visititems(visit)
    contour = _sample_outline(region)
    if contour is not None and np.isfinite(contour).all():
        scalar[OUTLINE] = ("m", 1., contour, len(region[f"{OUTLINE}/r/data"]))
    return scalar


def _extend_regions(shot, source):
    primary = shot.metadata.get("primary_region_id_by_native_frame")
    if primary is None:
        return {}, {"source_instances": 0, "usable_instances": 0, "fields": 0}
    with h5py.File(source, "r") as archive:
        native = archive[shot.shot_id]
        clock = np.asarray(native["t"], dtype=np.float64)
        regions = native["region"]
        observations = defaultdict(list)
        observed_regions, usable_regions = 0, 0
        for frame_index, primary_id in enumerate(primary):
            frame = regions.get(str(frame_index))
            if not isinstance(frame, h5py.Group):
                continue
            for region_id, region in frame.items():
                if region_id == primary_id or not isinstance(region, h5py.Group):
                    continue
                observed_regions += 1
                try:
                    fields = _region_observations(region)
                except (OSError, ValueError, TypeError) as error:
                    shot.skipped.append(f"{region.name}: {error}")
                    continue
                usable_regions += bool(fields)
                for path, (unit, scale, value, points) in fields.items():
                    observations[region_id, path].append((frame_index, unit, scale, value, points))

    assets = {}
    for (region_id, relative), records in sorted(observations.items()):
        path = f"region/secondary/{region_id}/{relative}"
        units = {(unit, scale) for _, unit, scale, _, _ in records}
        if len(units) != 1:
            shot.skipped.append(f"{path}: inconsistent source units across native frames")
            continue
        unit, scale = units.pop()
        frame_ids = np.asarray([frame for frame, *_ in records], dtype=np.int64)
        raw = np.asarray([value for _, _, _, value, _ in records], dtype=np.float64)
        times = clock[frame_ids]
        contour = relative == OUTLINE
        data_id = f"field{len(assets):04d}"
        members = {f"{data_id}_frame_index": frame_ids, f"{data_id}_values": raw, f"{data_id}_time_s": times}
        metadata = {"source_region_id": region_id, "source_path_template": f"region/<frame>/{region_id}/{relative}",
                    "source_role": "nonprimary_region_in_native_frame", "sparse": True, "scale": scale,
                    "native_snapshot_file": NATIVE_FILE, "native_snapshot_members": {
                        "frame_index": f"{data_id}_frame_index", "values": f"{data_id}_values", "time_s": f"{data_id}_time_s"},
                    "clock_alignment": "nearest_valid_native_snapshot_to_1ms_slot_without_temporal_interpolation"}
        if relative in _REGION_FIELDS or contour:
            metadata["candidate_ids_path"] = f"{_EQ}/{relative}"
        if contour:
            members[f"{data_id}_original_points"] = np.asarray([points for *_, points in records], dtype=np.int32)
            metadata["native_snapshot_members"]["original_outline_points"] = f"{data_id}_original_points"
            metadata["spatial_resampling"] = "32 points at uniform arclength, starting at maximum R"
        assets.update(members)
        shot.signals.append(Signal(path, times, raw * scale, "t", unit=unit, role="reconstructed",
                                   kind="profile" if contour else "equilibrium",
                                   axes=("boundary_point", "component") if contour else (),
                                   coords={"boundary_point": np.arange(32), "component": np.asarray(["R", "Z"])} if contour else {},
                                   metadata=metadata))
    report = {"source_instances": observed_regions, "usable_instances": usable_regions,
              "fields": sum(signal.path.startswith("region/secondary/") for signal in shot.signals)}
    shot.metadata["auxiliary_regions"] = report
    return assets, report


def _one(archive, staging, grids, geometry, psi_storage, shot_id):
    try:
        shot = read_sunist(archive, shot_id)
        geometry_counts = _attach_geometry(shot, geometry)
        assets, aux = _extend_regions(shot, archive)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"device": DEVICE, "shot_id": shot_id, "status": "source_error", "error": str(error)}
    temporary = staging / f"{DEVICE}-{shot_id}"
    record = _write_shot(temporary, shot, DEVICE, grids, psi_storage=psi_storage)
    if assets:
        np.savez_compressed(temporary / NATIVE_FILE, **assets)
    metadata = json.loads((temporary / "shot.json").read_bytes())
    auxiliary = [field for field in metadata["fields"] if field["path"].startswith("region/secondary/")]
    target = staging / DEVICE / "experiment" / record["split"] / record["layout_id"] / shot_id
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(target)
    return {**record, "directory": target.relative_to(staging).as_posix(), "geometry_matched_channels": geometry_counts,
            "auxiliary_region_instances": aux["usable_instances"], "auxiliary_fields": len(auxiliary),
            "auxiliary_valid_points": sum(field["valid_points"] for field in auxiliary)}


def run(archive, grid, output, probes, loops, machine, shots, *, workers=1, psi_storage="dense"):
    if (output.exists() or output.is_symlink() or not archive.is_file() or archive.is_relative_to(output)
            or not shots or len(shots) != len(set(shots)) or any(not shot.isascii() or not shot.isdecimal() for shot in shots)
            or workers < 1):
        raise ValueError("Choose a verified SUNIST-2 HDF5 source, distinct shot IDs and a new output directory")
    reference, reference_digest = _manifest(grid.parent)
    if grid.name != "manifest.json" or reference["dt_s"] != .001:
        raise ValueError("Use the verified frozen 1 kHz reference manifest")
    grids = {DEVICE: {axis: _axis(reference["devices"][DEVICE], axis) for axis in ("R", "Z")}}
    if any(len(values) != 65 for values in grids[DEVICE].values()):
        raise ValueError("Expected frozen SUNIST-2 65×65 R/Z grid")
    geometry = _geometry(probes, loops, machine)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.partial-", dir=output.parent) as work:
        staging = Path(work) / output.name
        staging.mkdir()
        convert = partial(_one, archive, staging, grids, geometry, psi_storage)
        results = map(convert, shots) if workers == 1 else _parallel_shots(convert, shots, workers)
        records = {}
        for record in results:
            records[record["shot_id"]] = record
            print(json.dumps(record), flush=True)
        ordered = [records[shot] for shot in shots]
        converted = sum(record["status"] == "converted" for record in ordered)
        if not converted:
            raise ValueError("No usable SUNIST-2 aligned shots in the selected archive")
        keys = ("dt_s", "psi_grid_shape", "window_lengths", "window_stride_ms", "window_kinds", "source_flags", "target_semantics")
        files = [{"path": path.relative_to(staging).as_posix(), "bytes": path.stat().st_size, "sha256": _hash_file(path)}
                 for path in sorted(staging.rglob("*")) if path.is_file()]
        manifest = {**{key: reference[key] for key in keys}, "dataset_id": output.name, "status": "pilot",
                    "created_utc": datetime.now(timezone.utc).isoformat(), "raw_root": str(archive), "devices": grids,
                    "source_kind": "experiment", "grid_reference": str(grid), "grid_reference_sha256": reference_digest,
                    "radial_grids": {}, "psi_storage_preference": psi_storage, "shots": ordered, "files": files,
                    "source_geometry": geometry[2], "source_geometry_version": geometry[3],
                    "code_sha256": {name: _hash_file(Path(__file__).with_name(name)) for name in
                                    (Path(__file__).name, "a100_sunist_reader.py", "prepare_a100_data.py", "a100_resampling.py")}}
        write_json(staging / "manifest.json", manifest)
        digest = _hash_file(staging / "manifest.json")
        write_json(staging / "PILOT_READY.json", {"dataset_id": output.name, "converted": converted, "manifest_sha256": digest})
        _manifest(staging)
        staging.rename(output)
    return {"dataset_id": output.name, "converted": converted, "manifest_sha256": digest,
            "auxiliary_region_instances": sum(record.get("auxiliary_region_instances", 0) for record in ordered),
            "auxiliary_fields": sum(record.get("auxiliary_fields", 0) for record in ordered)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--grid-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--magnetic-probes", type=Path, required=True)
    parser.add_argument("--flux-loops", type=Path, required=True)
    parser.add_argument("--machine-geometry", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--shot-list", type=Path, help="Frozen DEVICE:shot list; SUNIST2 shots are selected")
    selection.add_argument("--shot", action="append", help="Individual SUNIST-2 shot ID for a bounded test")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--psi-storage", choices=("dense", "compact"), default="dense")
    args = parser.parse_args()
    shots = args.shot
    if args.shot_list:
        keys = [_shot_argument(line.strip()) for line in args.shot_list.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()]
        shots = [shot for device, shot in keys if device == DEVICE]
    paths = (args.archive, args.grid_manifest, args.output, args.magnetic_probes, args.flux_loops, args.machine_geometry)
    result = run(*(path.resolve() for path in paths), shots, workers=args.workers, psi_storage=args.psi_storage)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
