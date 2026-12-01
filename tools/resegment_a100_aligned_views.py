"""在打包前按整炮动态有效性修正分段，保留原行、字段值和掩码。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from a100_resampling import VALID
from assemble_a100_train_view import _atomic_json
import merge_a100_east_supplement_view as merge
from mirror_a100_train_view import _file, _locked, _safe_name, _size
from pack_a100_train_view import _layout, _open_source, _read_json
from prepare_a100_data import WINDOW_DTYPE, WINDOW_LENGTHS, _hash_file, write_json


POLICY = "interior_all_dynamic_valid_absent_v1"
MASK_BLOCK_BYTES = 16 * 1024 * 1024


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _source_array(source, path, *, verified=True, mmap=False):
    if verified:
        source.verified(path)
    return np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)


def _dense_support(source, path, shape, support):
    entry = source.entry(path)
    flags = _source_array(source, path, verified=False, mmap=True)
    _require(flags.dtype == np.uint8 and flags.shape == shape and flags.flags.c_contiguous
             and flags.offset + flags.nbytes == entry["bytes"], f"Unexpected aligned mask array: {path}")
    digest = sha256()
    with path.open("rb") as stream:
        digest.update(stream.read(flags.offset))
    width = prod(shape[1:])
    block = max(1, MASK_BLOCK_BYTES // width)
    for first in range(0, shape[0], block):
        stop = min(first + block, shape[0])
        values = flags[first:stop]
        digest.update(memoryview(values).cast("B"))
        support[first:stop] |= ((values & VALID).reshape(stop - first, width) != 0).any(axis=1)
    _require(digest.hexdigest() == entry["sha256"], f"Aligned mask checksum differs: {path}")


def _row_support(source, directory, layout, rows):
    support = np.zeros(rows, dtype=bool)
    for storage, tail in layout["arrays"].items():
        _dense_support(source, directory / f"{storage}.flags.npy", (rows, *tail), support)
        if support.all():
            return support
    for field in layout["fields"]:
        if not field.get("encoding"):
            continue
        native = _source_array(source, directory / field["native_values_file"], mmap=True)
        plan = _source_array(source, directory / field["provenance_file"], mmap=True)
        masks = merge._psi_frame_masks(native)
        block = max(1, MASK_BLOCK_BYTES // (32 * prod(native.shape[1:])))
        for first in range(0, rows, block):
            stop = min(first + block, rows)
            support[first:stop] |= merge._psi_window_presence(native, plan, slice(first, stop), masks).any(axis=1)
        if support.all():
            break
    return support


def _validate_indices(segments, windows, record, stride, label):
    rows = record["rows"]
    _require(segments.dtype == merge.SEGMENT and segments.ndim == 1 and len(segments) > 0
             and np.all(segments["n_rows"] > 0) and len(set(segments["segment_id"])) == len(segments)
             and np.array_equal(segments["start_row"], np.r_[0, np.cumsum(segments["n_rows"][:-1], dtype=np.uint64)])
             and int(segments["n_rows"].sum()) == rows, f"Invalid original shot segments: {label}")
    _require(windows.dtype == WINDOW_DTYPE and windows.ndim == 1 and len(windows) == record["windows"]
             and np.all(windows["kind"] <= 1)
             and np.count_nonzero(windows["kind"] == 0) == record["wave_windows"]
             and np.count_nonzero(windows["kind"] == 1) == record["equilibrium_windows"]
             and np.all((windows["window_length_flags"] >= 1) & (windows["window_length_flags"] <= 3)),
             f"Invalid original shot windows: {label}")
    order = np.argsort(segments["segment_id"])
    ordered_ids = segments["segment_id"][order]
    positions = np.searchsorted(ordered_ids, windows["segment_id"])
    _require(np.all(positions < len(segments)) and np.array_equal(ordered_ids[positions], windows["segment_id"]),
             f"Window refers to an unknown segment: {label}")
    parents = segments[order[positions]]
    ends = windows["end_row"]
    longest = np.where(windows["window_length_flags"] & 2, WINDOW_LENGTHS[1], WINDOW_LENGTHS[0]).astype(np.uint64)
    _require(np.all(ends + 1 >= parents["start_row"] + longest)
             and np.all(ends < parents["start_row"] + parents["n_rows"])
             and np.all((ends.astype(np.int64) - parents["start_row"].astype(np.int64)
                         + parents["first_tick"]) % stride == 0),
             f"Original window crosses a source segment or stride: {label}")


def resegment(segments, windows, support):
    """仅切开两侧有动态支持的全缺失区间，保留原有时间分段和窗口资格。"""
    records, gap_ids = [], []
    gap_rows = 0
    for original in segments:
        first = int(original["start_row"])
        stop = first + int(original["n_rows"])
        present = support[first:stop]
        cuts = ()
        if present.any():
            lo = int(present.argmax())
            hi = len(present) - int(present[::-1].argmax())
            inside = present[lo:hi]
            cuts = first + lo + np.flatnonzero(inside[1:] != inside[:-1]) + 1
        bounds = (first, *cuts, stop)
        for index, (left, right) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            segment_id = len(records)
            records.append((segment_id, left, right - left, int(original["first_tick"]) + left - first))
            if index % 2:
                gap_ids.append(segment_id)
                gap_rows += int(right - left)
    if not gap_ids:
        return segments, windows, None
    new_segments = np.array(records, dtype=merge.SEGMENT)
    ends = windows["end_row"]
    owners = np.searchsorted(new_segments["start_row"], ends, side="right") - 1
    room = ends + 1 - new_segments["start_row"][owners]
    flags = windows["window_length_flags"].copy()
    for bit, length in enumerate(WINDOW_LENGTHS):
        flags[room < length] &= np.uint8(255 ^ (1 << bit))
    gaps = np.zeros(len(new_segments), dtype=bool)
    gaps[gap_ids] = True
    flags[gaps[owners]] = 0
    eligible = flags != 0
    new_windows = windows[eligible].copy()
    new_windows["segment_id"] = owners[eligible]
    new_windows["window_length_flags"] = flags[eligible]
    dropped = [int(np.count_nonzero(windows["window_length_flags"] & (1 << bit))
                   - np.count_nonzero(flags & (1 << bit))) for bit in range(len(WINDOW_LENGTHS))]
    return new_segments, new_windows, {"gaps": len(gap_ids), "gap_rows": gap_rows,
                                       "dropped_10ms": dropped[0], "dropped_32ms": dropped[1]}


def _attach_geometry(metadata, record, east_geometry, mast_store_root, mast_registered):
    device = record["device"]
    source = metadata["source"]
    if source.get("source_kind", "experiment") != "experiment":
        return None
    before = dict(source)
    if device == "EAST" and east_geometry is not None:
        from a100_east_geometry import PCPF_SOURCE, attach_east_geometry_metadata

        existing = [(field["source_metadata"], dict(field["source_metadata"])) for field in metadata["fields"]
                    if field["path"].startswith(f"{PCPF_SOURCE}/")]
        mapped = len(attach_east_geometry_metadata(metadata, east_geometry))
        if source == before and all(current == original for current, original in existing):
            return None
    elif device == "MAST" and (mast_store_root is not None or mast_registered is not None):
        from a100_mast_geometry import attach_mast_geometry_metadata

        native = None
        if mast_store_root is not None:
            candidate = (mast_store_root / f"{record['shot_id']}.zarr").resolve()
            _require(candidate.parent == mast_store_root,
                     f"MAST geometry store redirects outside its registered root: {candidate}")
            native = candidate if candidate.is_dir() else None
        mapped = sum(attach_mast_geometry_metadata(metadata, native, registered_static=mast_registered).values())
        if source == before:
            return None
    else:
        return None
    return {"device": device, "shot_id": str(record["shot_id"]), "version": source["geometry_version"],
            "mapped_channels": mapped}


def _replacement_indexes(source, record, target, east_geometry, mast_store_root, mast_registered):
    directory = _file(source.root, record["directory"])
    _, layout, _ = _layout(source, directory, record)
    segments = _source_array(source, directory / "segments.npy")
    windows = _source_array(source, directory / "windows.npy")
    stride = source.manifest["window_stride_ms"]
    _validate_indices(segments, windows, record, stride, directory)
    support = _row_support(source, directory, layout, record["rows"])
    segments, windows, changes = resegment(segments, windows, support)
    geometry_devices = {"EAST": east_geometry, "MAST": mast_store_root or mast_registered}
    register_geometry = (geometry_devices.get(record["device"]) is not None
                         and source.manifest.get("source_kind", "experiment") == "experiment")
    if changes is None and not register_geometry:
        return record, {}, None, None
    metadata = _read_json(directory / "shot.json")
    geometry_report = (_attach_geometry(metadata, record, east_geometry, mast_store_root, mast_registered)
                       if register_geometry else None)
    if changes is None and geometry_report is None:
        return record, {}, None, None
    output = _file(target, record["directory"])
    output.mkdir(parents=True)
    names = ["shot.json"]
    if changes is not None:
        new_counts = {"windows": len(windows), "wave_windows": int(np.count_nonzero(windows["kind"] == 0)),
                      "equilibrium_windows": int(np.count_nonzero(windows["kind"] == 1))}
        record = {**record, **new_counts}
        _validate_indices(segments, windows, record, stride, directory)
        np.save(output / "segments.npy", segments, allow_pickle=False)
        np.save(output / "windows.npy", windows, allow_pickle=False)
        metadata.update(new_counts)
        names.extend(("segments.npy", "windows.npy"))
        changes = {"device": record["device"], "shot_id": str(record["shot_id"]), **changes}
    write_json(output / "shot.json", metadata)
    entries = {}
    for name in names:
        file = output / name
        relative = file.relative_to(target).as_posix()
        entries[relative] = {"path": relative, "bytes": file.stat().st_size, "sha256": _hash_file(file)}
    return record, entries, changes, geometry_report


def _validate_derivative(path, digest, original, policy):
    target = _open_source(path)
    lineage = target.manifest["window_segmentation"]
    _require(target.digest == digest and lineage["baseline_manifest_sha256"] == original.digest
             and lineage["policy"] == policy, f"Reindexed view differs from frozen source: {path}")
    original_by_shot = {(r["device"], str(r["shot_id"])): r for r in original.manifest["shots"]}
    changed = set()
    for shot in lineage["affected_shots"]:
        record = original_by_shot[(shot["device"], shot["shot_id"])]
        for name in ("segments.npy", "windows.npy", "shot.json"):
            relative = f"{record['directory']}/{name}"
            target.verified(_file(path, relative))
            changed.add(relative)
    for shot in lineage.get("geometry_affected_shots", ()):
        record = original_by_shot[(shot["device"], shot["shot_id"])]
        relative = f"{record['directory']}/shot.json"
        target.verified(_file(path, relative))
        changed.add(relative)
    _require(target.files.keys() == original.files.keys() and all(
        target.files[name] == entry for name, entry in original.files.items() if name not in changed
    ), f"Non-index payload digests differ from the original: {path}")
    return lineage["affected_shots"], lineage.get("geometry_affected_shots", [])


def _process(path, expected, output, policy, east_geometry, mast_store_root, mast_registered=None):
    source = _open_source(path)
    _require(expected is None or expected == source.digest, f"Input manifest no longer matches its source list: {path}")
    devices = {record["device"] for record in source.manifest["shots"]}
    policy = {key: value for key, value in policy.items()
              if not key.endswith("_geometry") or key.removesuffix("_geometry").upper() in devices}
    dataset_id = source.manifest["dataset_id"]
    _require(_safe_name(dataset_id).name == dataset_id and source.manifest["window_stride_ms"] == 8,
             f"Expected a safe 8 ms aligned view: {path}")
    result = {"original": str(path), "baseline_manifest_sha256": source.digest, "effective": str(path),
              "manifest_sha256": source.digest, "affected_shots": [], "geometry_affected_shots": []}
    target = output / "views" / source.digest / dataset_id
    receipt = output / "receipts" / f"{source.digest}.json"
    with _locked(output / ".claims" / source.digest):
        if receipt.exists():
            recorded = _read_json(receipt)
            _require(recorded["policy"] == policy and recorded["baseline_manifest_sha256"] == source.digest,
                     f"Existing index receipt differs from the frozen policy or source: {receipt}")
            if recorded["affected_shots"] or recorded["geometry_affected_shots"]:
                _require(recorded["effective"] == str(target), f"Index receipt points to another derivative: {receipt}")
                changes, registrations = _validate_derivative(target, recorded["manifest_sha256"], source, policy)
                _require(changes == recorded["affected_shots"] and registrations == recorded["geometry_affected_shots"],
                         f"Index receipt has different shot statistics: {receipt}")
                return {**recorded, "original": str(path)}
            _require(recorded["manifest_sha256"] == source.digest, f"Unchanged receipt has a different digest: {receipt}")
            return {**recorded, "original": str(path), "effective": str(path)}
        with TemporaryDirectory(prefix=".resegment-", dir=output) as work:
            staged = Path(work) / dataset_id
            staged.mkdir()
            records, changes, registrations, files = [], [], [], {}
            for record in source.manifest["shots"]:
                if record["status"] == "converted":
                    record, altered, evidence, geometry = _replacement_indexes(
                        source, record, staged, east_geometry, mast_store_root, mast_registered)
                    files.update(altered)
                    if evidence is not None:
                        changes.append(evidence)
                    if geometry is not None:
                        registrations.append(geometry)
                records.append(record)
            if files:
                _require(files.keys() <= source.files.keys(), f"Revised indexes are missing from source inventory: {path}")
                lineage = {"policy": policy, "baseline_manifest_sha256": source.digest, "affected_shots": changes,
                           "geometry_affected_shots": registrations}
                manifest = {**source.manifest, "shots": records, "window_segmentation": lineage,
                            "files": [files.get(entry["path"], entry) for entry in source.manifest["files"]]}
                write_json(staged / "manifest.json", manifest)
                digest = _hash_file(staged / "manifest.json")
                marker = _read_json(path / "PILOT_READY.json")
                write_json(staged / "PILOT_READY.json", {**marker, "manifest_sha256": digest})
                if target.exists():
                    _validate_derivative(target, digest, source, policy)
                else:
                    inherited = {}
                    for name, entry in source.files.items():
                        if name in files:
                            continue
                        original = _file(path, name)
                        _require(_size(original) == entry["bytes"], f"Unchanged source payload differs: {original}")
                        retained = _file(staged, name)
                        retained.parent.mkdir(parents=True, exist_ok=True)
                        merge._retain(original, entry, retained, inherited)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    staged.rename(target)
                    _validate_derivative(target, digest, source, policy)
                result.update(effective=str(target), manifest_sha256=digest, affected_shots=changes,
                              geometry_affected_shots=registrations)
        recorded = {**result, "policy": policy}
        _atomic_json(receipt, recorded, create=True)
        return recorded


def _inputs(sources, source_list):
    items = [(path.resolve(), None) for path in sources]
    if source_list is not None:
        document = _read_json(source_list)
        paths = document["sources"]
        records = {record["path"]: record["manifest_sha256"] for record in document["source_records"]}
        _require(len(records) == len(paths) and records.keys() == set(paths), "Invalid frozen source list")
        items.extend((Path(path).resolve(), records[path]) for path in paths)
    _require(items and len({path for path, _ in items}) == len(items), "Provide distinct published source views")
    return items


def _policy(east_geometry, mast_store_root, mast_registered=None):
    policy = {"id": POLICY, "code_sha256": _hash_file(Path(__file__)),
              "compact_presence_code_sha256": _hash_file(Path(merge.__file__))}
    if east_geometry is not None:
        policy["east_geometry"] = {"version": east_geometry.version, "sources": east_geometry.sources,
                                   "code_sha256": _hash_file(Path(__file__).with_name("a100_east_geometry.py"))}
    if mast_store_root is not None or mast_registered is not None:
        mast_policy = {"code_sha256": _hash_file(Path(__file__).with_name("a100_mast_geometry.py"))}
        if mast_store_root is not None:
            _require(mast_store_root.is_dir(), f"Missing registered MAST geometry source: {mast_store_root}")
            mast_policy["shot_store_root"] = str(mast_store_root)
            for name in ("GEOMETRY_READY.json", "manifest.json", "index.json"):
                if (mast_store_root / name).is_file():
                    mast_policy[f"{name}_sha256"] = _hash_file(mast_store_root / name)
        if mast_registered is not None:
            mast_policy["registered_range"] = {"reference_shot": mast_registered.reference,
                                                "manifest_sha256": mast_registered.manifest_sha}
        policy["mast_geometry"] = mast_policy
    return policy


def run(sources, source_list, output, *, workers=1, east_geometry=None, mast_store_root=None, mast_registered=None):
    inputs = _inputs(sources, source_list)
    output = output.resolve()
    mast_store_root = mast_store_root.resolve() if mast_store_root is not None else None
    _require(workers > 0 and not any(output.is_relative_to(path) or path.is_relative_to(output) for path, _ in inputs),
             "Use a separate output and positive worker count")
    output.mkdir(parents=True, exist_ok=True)
    policy = _policy(east_geometry, mast_store_root, mast_registered)
    by_baseline = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(
                lambda item: _process(*item, output, policy, east_geometry, mast_store_root, mast_registered), inputs):
            digest = result["baseline_manifest_sha256"]
            _require(digest not in by_baseline, f"Duplicate baseline manifest: {digest}")
            by_baseline[digest] = result
            print(json.dumps({"original": result["original"], "effective": result["effective"],
                              "affected_shots": len(result["affected_shots"]),
                              "geometry_affected_shots": len(result["geometry_affected_shots"])}), flush=True)
    index = {"schema": 1, "policy": policy, "sources": [result["effective"] for result in by_baseline.values()],
             "by_baseline_manifest_sha256": by_baseline}
    path = output / "index.json"
    with _locked(path):
        if path.exists():
            _require(_read_json(path) == index, f"Existing segmentation index describes a different scope: {path}")
        else:
            _atomic_json(path, index, create=True)
    return {"index": str(path), "views": len(by_baseline),
            "affected_shots": sum(len(result["affected_shots"]) for result in by_baseline.values()),
            "geometry_affected_shots": sum(len(result["geometry_affected_shots"]) for result in by_baseline.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", default=[])
    parser.add_argument("--source-list", type=Path, help="Exact JSON from follow_a100_pack_batches --list-sources")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--east-geometry", type=Path, nargs=2, metavar=("MACHINE", "PCPF_MAPPING"))
    parser.add_argument("--mast-geometry-store-root", type=Path)
    parser.add_argument("--mast-geometry-registered-bundle", type=Path)
    parser.add_argument("--mast-geometry-reference-shot")
    args = parser.parse_args()
    try:
        geometry = None
        registered = None
        if args.east_geometry:
            from a100_east_geometry import load_east_geometry

            geometry = load_east_geometry(*args.east_geometry)
        if bool(args.mast_geometry_registered_bundle) != bool(args.mast_geometry_reference_shot):
            raise ValueError("Supply the registered geometry bundle and its reference shot together")
        if args.mast_geometry_registered_bundle:
            from a100_mast_geometry import load_registered_static_mast_geometry

            registered = load_registered_static_mast_geometry(args.mast_geometry_registered_bundle,
                                                               args.mast_geometry_reference_shot)
        result = run(args.source, args.source_list, args.output, workers=args.workers, east_geometry=geometry,
                     mast_store_root=args.mast_geometry_store_root, mast_registered=registered)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
