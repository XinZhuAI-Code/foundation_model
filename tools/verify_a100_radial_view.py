"""Verify a radial pilot against its published source views without writing data."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


RADIAL_AXES = {"major_radius", "profile_r", "psi_norm", "rho_node_norm", "rho_cell_center_norm"}
VALID = 1


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _manifest(root):
    path = root / "manifest.json"
    ready = _json(root / "PILOT_READY.json")
    _require(ready["manifest_sha256"] == _sha256(path), f"Manifest digest mismatch in {root}")
    manifest = _json(path)
    _require(ready["dataset_id"] == manifest["dataset_id"] == root.name, f"Dataset ID mismatch in {root}")
    converted = sum(record["status"] == "converted" for record in manifest["shots"])
    _require(ready["converted"] == converted, f"Ready marker has an incorrect shot count in {root}")
    return manifest, ready["manifest_sha256"]


def _shot_key(record):
    return record["device"], str(record["shot_id"])


def _files(manifest):
    files = {entry["path"]: entry for entry in manifest["files"]}
    _require(len(files) == len(manifest["files"]), "Duplicate manifest file paths")
    return files


def _is_radial(field):
    return (field["kind"] == "profile" and len(field["shape"]) == 2
            and len(field["axes"]) == 1 and field["axes"][0] in RADIAL_AXES)


def _coordinate(shot, field, axis):
    entry = field["coordinates"][axis]
    if "values" in entry:
        return np.asarray(entry["values"], dtype=np.float64)
    return np.load(shot / entry["file"], allow_pickle=False)


def _check_samples(source_shot, source, values, flags, target_axis):
    axis = _coordinate(source_shot, source, source["axes"][0])
    source_values = np.load(source_shot / f'{source["storage"]}.values.npy', mmap_mode="r")
    source_flags = np.load(source_shot / f'{source["storage"]}.flags.npy', mmap_mode="r")
    if axis[0] > axis[-1]:
        axis = axis[::-1]
        source_values = source_values[:, ::-1]
        source_flags = source_flags[:, ::-1]
    seen = np.flatnonzero((flags & VALID).any(axis=1))
    rows = np.unique([0, len(flags) // 2, len(flags) - 1, *seen[::max(1, len(seen) // 4)]])
    nearest = np.abs(axis[:, None] - target_axis[None, :]).argmin(axis=0)
    tolerance = np.minimum(np.min(np.diff(axis)) / 10, 2e-7 * np.maximum(1., np.abs(target_axis)))
    aligned = np.abs(target_axis - axis[nearest]) <= tolerance
    inside = (target_axis >= axis[0]) & (target_axis <= axis[-1])
    high = np.searchsorted(axis, target_axis).clip(1, len(axis) - 1)
    low = high - 1
    for row in rows:
        valid = (source_flags[row] & VALID) != 0
        actual = (flags[row] & VALID) != 0
        expected = np.where(aligned, valid[nearest], inside & valid[low] & valid[high])
        _require(np.array_equal(expected, actual), f"{source_shot} {source['path']} row {row} validity mismatch")
        expected_flags = source_flags[row, low] | 16
        expected_flags |= np.where(source_flags[row, low] != source_flags[row, high], 32, 0).astype(np.uint8)
        expected_flags[aligned] = source_flags[row, nearest[aligned]]
        _require(np.array_equal(expected_flags[actual], flags[row, actual]),
                 f"{source_shot} {source['path']} row {row} provenance flag mismatch")
        interpolated = np.interp(target_axis, axis, source_values[row])
        interpolated[aligned] = source_values[row, nearest[aligned]]
        _require(np.allclose(values[row, actual], interpolated[actual], rtol=5e-6, atol=1e-10),
                 f"{source_shot} {source['path']} row {row} interpolation mismatch")


def _verify_radial(shot, field, grids, rows, points, source_shot, source_field):
    name = f"{shot} {field['path']}"
    grid = grids[field["radial_grid_id"]]
    axis, coords = grid["axis"], np.asarray(grid["values"], dtype=np.float64)
    _require(field["axes"] == [axis], f"{name} grid axis differs from field axis")
    _require(grid["points"] == points and coords.shape == (points,), f"{name} wrong grid size")
    _require(np.isfinite(coords).all() and np.all(np.diff(coords) > 0), f"{name} invalid radial coordinates")
    _require(np.array_equal(_coordinate(shot, field, axis), coords), f"{name} coordinate differs from registry")
    _require(field["shape"] == [rows, points], f"{name} wrong field shape")
    values = np.load(shot / f'{field["storage"]}.values.npy', mmap_mode="r", allow_pickle=False)
    flags = np.load(shot / f'{field["storage"]}.flags.npy', mmap_mode="r", allow_pickle=False)
    _require(values.shape == flags.shape == (rows, points), f"{name} wrong stored shape")
    _require(values.dtype == np.float32 and flags.dtype == np.uint8, f"{name} wrong dtypes")
    valid_points = 0
    for start in range(0, rows, 8192):
        data = values[start:start + 8192]
        mask = flags[start:start + 8192]
        valid = (mask & VALID) != 0
        valid_points += np.count_nonzero(valid)
        _require(np.isfinite(data[valid]).all(), f"{name} nonfinite valid values")
        _require(not data[~valid].any() and not mask[~valid].any(), f"{name} nonzero invalid values or flags")
        _require(not (mask & 192).any(), f"{name} flags contain undefined bits")
    _require(valid_points == field["valid_points"], f"{name} valid point count mismatch")
    if source_field is not None:
        original_axis = source_field["axes"][0]
        source_coordinate = field["source_radial_coordinate"]
        _require(source_coordinate["axis"] == original_axis
                 and np.array_equal(source_coordinate["values"], _coordinate(source_shot, source_field, original_axis)),
                 f"{name} source radial coordinate changed")
        for key in ("unit", "source_unit", "time_method", "time_path", "source_time_file"):
            _require(field[key] == source_field[key], f"{name} changed {key}")
        if axis == source_field["axes"][0]:
            _check_samples(source_shot, source_field, values, flags, coords)


def verify(root, sources, points, full_hash=False):
    manifest, _ = _manifest(root)
    grids = manifest["radial_grids"]
    expected, original_files, source_digests = {}, {}, {}
    for source in sources:
        source_manifest, source_digests[str(source)] = _manifest(source)
        original_files[source] = _files(source_manifest)
        for record in source_manifest["shots"]:
            key = _shot_key(record)
            if "directory" in record or key not in expected:
                expected[key] = source, record
    _require(manifest["source_manifests"] == source_digests, "Incorrect source manifest digests")
    records = {_shot_key(record): record for record in manifest["shots"]}
    _require(records.keys() == expected.keys(), f"Shot keys differ: {records.keys() ^ expected.keys()}")
    _require(len(records) == len(manifest["shots"]), "Duplicate shot keys")
    files = _files(manifest)
    linked_paths = set()
    counts = Counter()
    grid_counts = Counter()
    flux_q_grids = set()
    windows_changed = 0
    for key, record in records.items():
        source, original = expected[key]
        _require(record["status"] == original["status"], f"{key} source status changed")
        if "directory" not in original:
            continue
        old_dir, new_dir = original["directory"], record["directory"]
        old_shot, new_shot = source / old_dir, root / new_dir
        old_meta, new_meta = _json(old_shot / "shot.json"), _json(new_shot / "shot.json")
        old_fields = {field["path"]: field for field in old_meta["fields"]}
        new_fields = {field["path"]: field for field in new_meta["fields"]}
        _require(old_fields.keys() <= new_fields.keys(), f"{key} missing original fields")
        _require(record["rows"] == original["rows"] == new_meta["rows"], f"{key} row count changed")
        _require(record["first_tick"] == original["first_tick"] == new_meta["first_tick"], f"{key} clock changed")
        updated = set()
        if not (new_shot / "shot.json").samefile(old_shot / "shot.json"):
            updated.add("shot.json")
        if not (new_shot / "windows.npy").samefile(old_shot / "windows.npy"):
            updated.add("windows.npy")
            windows_changed += 1
        for path, field in new_fields.items():
            old_field = old_fields.get(path)
            if old_field is not None and not _is_radial(old_field):
                _require(field == old_field, f"{key} modified nonradial metadata for {path}")
                continue
            _verify_radial(new_shot, field, grids, record["rows"], points, old_shot, old_field)
            counts[(key[0], path, field["axes"][0])] += 1
            grid_counts[field["radial_grid_id"]] += 1
            if field["axes"] == ["psi_norm"] and field["ids_path"] == "equilibrium/time_slice[]/profiles_1d/q":
                flux_q_grids.add(field["radial_grid_id"])
            if old_field is not None:
                for suffix in ("values", "flags"):
                    original_name = f'{old_field["storage"]}.{suffix}.npy'
                    remapped_name = f'{field["storage"]}.{suffix}.npy'
                    _require(not (new_shot / remapped_name).samefile(old_shot / original_name),
                             f"{key} radial data should be independent from {original_name}")
                    updated.add(original_name)
        for old_path in old_shot.iterdir():
            if old_path.name in updated:
                continue
            relative = f"{new_dir}/{old_path.name}"
            new_path = root / relative
            _require(new_path.samefile(old_path), f"{relative} should be linked to its original")
            entry = original_files[source][f"{old_dir}/{old_path.name}"]
            _require(all(files[relative][key] == entry[key] for key in ("sha256", "bytes")),
                     f"{relative} differs from original manifest")
            linked_paths.add(relative)
    _require(dict(grid_counts) == manifest["radial_counts"], "Manifest radial counts mismatch")
    _require(len(flux_q_grids) <= 1, "Normalized-flux q fields use different radial grids")
    actual_paths = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    _require(actual_paths == files.keys() | {"manifest.json", "PILOT_READY.json"}, "Incomplete file inventory")
    for relative, entry in files.items():
        path = root / relative
        _require(path.stat().st_size == entry["bytes"], f"{relative} size mismatch")
        if full_hash or relative not in linked_paths:
            _require(_sha256(path) == entry["sha256"], f"{relative} checksum mismatch")
    return {
        "converted_shots": dict(Counter(device for (device, _), rec in records.items() if rec["status"] == "converted")),
        "radial_field_shots": [{"device": device, "path": path, "axis": axis, "shots": count}
                               for (device, path, axis), count in sorted(counts.items())],
        "unchanged_files_linked": len(linked_paths),
        "windows_regenerated": windows_changed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--source", action="append", type=Path, required=True,
                        help="Published source view in conversion precedence order, later views win")
    parser.add_argument("--points", type=int, default=65)
    parser.add_argument("--full-hash", action="store_true", help="Rehash unchanged linked files too")
    args = parser.parse_args()
    print(json.dumps(verify(args.dataset.resolve(), [p.resolve() for p in args.source], args.points, args.full_hash),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
