"""按冻结炮号导出 FAIR-MAST Level 1 诊断的原生时间、半径和数据。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from a100_mast_level1_diagnostic_reader import (DIAGNOSTIC_FIELDS, DIAGNOSTIC_SOURCE_PATHS, NativeDiagnosticProfile,
                                                _RADIAL, _diagnostic_clock_rows, mast_diagnostic_object_root,
                                                read_mast_level1_diagnostic_profiles)
from a100_mast_level1_extra_reader import TIME_SCALES
from export_a100_mast_efm_supplement import _shot_list
from export_a100_mast_q_from_s3 import FetchError, HTTPS_ROOT, OfficialS3
from export_a100_mast_wave_supplement import read_receipt
from mirror_a100_train_view import _file, _size
from prepare_a100_data import _hash_file, write_json
from radialize_a100_corpus_batches import _atomic_json, _campaign_lock, _digest_json


FORMAT = "mast_level1_diagnostic_supplement_v1"
READY = "DIAGNOSTIC_SUPPLEMENT_READY.json"


def _validate_field(profile, shot):
    metadata = profile.metadata
    source = metadata.get("source_path")
    spec = DIAGNOSTIC_FIELDS.get(source)
    if (spec is None or profile.path != spec.path or profile.role != spec.role
            or metadata.get("source_uda_name") != spec.uda_name or metadata.get("source_shot_id") != shot
            or profile.unit != metadata.get("source_unit")):
        raise ValueError(f"Invalid diagnostic source identity: {shot} {source}")
    group = source.split("/")[0]
    radial_name, _, radial_uda = _RADIAL[group]
    time_unit = metadata.get("source_time_unit", "").casefold()
    if (metadata.get("source_time_path") != f"{group}/time"
            or metadata.get("source_radius_path") != f"{group}/{radial_name}"
            or metadata.get("source_radius_uda_name") != radial_uda or metadata.get("source_radius_unit") != "m"
            or time_unit not in TIME_SCALES or metadata.get("source_time_to_seconds") != TIME_SCALES[time_unit]
            or "".join(profile.unit.casefold().split()) not in spec.units):
        raise ValueError(f"Invalid diagnostic coordinate or unit provenance: {shot} {source}")
    time, values, radius, pairs = profile.time, profile.values, profile.radius, profile.valid_pairs
    if (time.dtype.kind not in "fiu" or values.dtype.kind not in "fiu" or radius.dtype.kind not in "fiu"
            or time.ndim != 1 or values.ndim != 2 or radius.ndim != (1 if group == "act" else 2)
            or values.shape[0] != len(time) or (radius.ndim == 2 and radius.shape != values.shape)
            or radius.shape[-1] != values.shape[-1] or pairs.shape != values.shape or pairs.dtype.kind != "b"
            or list(radius.shape) != metadata.get("source_radius_shape")):
        raise ValueError(f"Invalid native diagnostic array dimensions or type: {shot} {source}")
    expected = np.isfinite(values) & np.isfinite(radius) & (radius >= 0) & np.isfinite(time[:, None])
    if not np.array_equal(pairs, expected):
        raise ValueError(f"Invalid native diagnostic paired values: {shot} {source}")
    recorded_order = metadata.get("source_clock_row_order")
    _, row_order = _diagnostic_clock_rows(time, pairs, source, allow_act_clock_reorder=recorded_order is not None)
    if row_order != recorded_order:
        raise ValueError(f"Invalid native diagnostic clock row provenance: {shot} {source}")
    if "source_field_radius_columns" in metadata:
        columns = metadata["source_field_radius_columns"]
        original_shape = metadata.get("source_original_shape")
        if (group != "act" or not isinstance(original_shape, list) or len(original_shape) != 2
                or original_shape[1] != len(columns) or len(columns) >= values.shape[1]
                or columns != np.flatnonzero(pairs.any(axis=0)).tolist()):
            raise ValueError(f"Invalid ACT native field radius projection: {shot} {source}")


def _coordinate_key(array, source_path, prefix, arrays, coordinate_keys):
    if source_path in coordinate_keys:
        key = coordinate_keys[source_path]
        if array.dtype != arrays[key].dtype or not np.array_equal(array, arrays[key], equal_nan=True):
            raise ValueError(f"Multiple payloads use the same native coordinate: {source_path}")
    else:
        key = f"{prefix}_{len(coordinate_keys)}"
        coordinate_keys[source_path] = key
        arrays[key] = array
    return key


def _members(profiles, shot):
    arrays, fields, clocks, radii = {}, [], {}, {}
    for index, profile in enumerate(sorted(profiles, key=lambda item: item.path)):
        _validate_field(profile, shot)
        prefix = f"field_{index}"
        metadata = profile.metadata
        time_key = _coordinate_key(profile.time, metadata["source_time_path"], "clock", arrays, clocks)
        radius_key = _coordinate_key(profile.radius, metadata["source_radius_path"], "radius", arrays, radii)
        values_key, pairs_key = f"{prefix}_values", f"{prefix}_valid_pairs"
        arrays[values_key], arrays[pairs_key] = profile.values, profile.valid_pairs
        fields.append({"key": prefix, "path": profile.path, "role": profile.role, "unit": profile.unit,
                       "values_key": values_key, "time_key": time_key, "radius_key": radius_key,
                       "valid_pairs_key": pairs_key, "shape": list(profile.values.shape),
                       "finite_pairs": int(profile.valid_pairs.sum()), "metadata": metadata})
    if len({field["path"] for field in fields}) != len(fields):
        raise ValueError(f"Repeated source profile identity: {shot}")
    return arrays, fields


def _record(local_root, directory, unresolved, shot, digest, client, *, allow_act_clock_reorder=False):
    root, objects = mast_diagnostic_object_root(shot, local_root=local_root, client=client)
    before = client.requests if client is not None else 0
    pending = _file(unresolved, f"{shot}.json")
    try:
        profiles, audit = read_mast_level1_diagnostic_profiles(root, shot, allow_act_clock_reorder=allow_act_clock_reorder)
    except FetchError as error:
        if error.classification not in {"temporary_network", "access_error"}:
            raise
        _atomic_json(pending, {"shot_id": shot, "plan_sha256": digest, "status": error.classification,
                               "reason": str(error), "http_requests": client.requests - before,
                               "source_bytes_by_group": dict(objects.bytes_read)})
        return error.classification
    arrays, fields = _members(profiles, shot)
    outcome = "exported" if fields else "no_usable_fields"
    with TemporaryDirectory(prefix=f".{shot}.partial-", dir=directory) as temporary:
        staging = Path(temporary) / shot
        staging.mkdir()
        archive = None
        if arrays:
            path = staging / "native.npz"
            with ZipFile(path, mode="x", compression=ZIP_DEFLATED, compresslevel=1) as bundle:
                for key, array in arrays.items():
                    with bundle.open(f"{key}.npy", "w", force_zip64=True) as stream:
                        np.lib.format.write_array(stream, array, allow_pickle=False)
            archive = {"name": path.name, "bytes": path.stat().st_size, "sha256": _hash_file(path)}
        report = {"shot_id": shot, "plan_sha256": digest, "status": outcome, "archive": archive,
                  "fields": fields, "audit": audit, "source_objects": objects.objects,
                  "source_missing_objects": sorted(objects.missing), "source_bytes_by_group": dict(objects.bytes_read),
                  "source_read_bytes": sum(objects.bytes_read.values()),
                  "source_read_method": "local" if client is None else "official_s3_https"}
        if client is not None:
            report["http_requests"] = client.requests - before
        write_json(staging / "receipt.json", report)
        staging.rename(_file(directory, shot))
    pending.unlink(missing_ok=True)
    return outcome


def load_diagnostic_profiles(directory, shot, digest, *, existing_uda_names=(), prefer_native_ayc=False,
                             verify_payload=True):
    """校验归档后按已有 UDA 来源选取同炮补充剖面。"""
    shot = str(shot)
    directory = Path(directory).absolute()
    receipt, _ = read_receipt(directory, shot, digest, verify_payload=verify_payload)
    if not receipt["fields"]:
        return [], receipt
    existing = set(existing_uda_names)
    profiles, expected, seen, cache = [], set(), set(), {}
    path = _file(_file(directory, shot), "native.npz")
    with np.load(path, allow_pickle=False) as native:
        def array(key):
            if key not in cache:
                cache[key] = native[key]
            return cache[key]

        for field in receipt["fields"]:
            name = field["path"]
            if name in seen:
                raise ValueError(f"Repeated archived diagnostic identity: {shot} {name}")
            seen.add(name)
            keys = tuple(field[key] for key in ("time_key", "values_key", "radius_key", "valid_pairs_key"))
            expected.update(keys)
            metadata = dict(field["metadata"])
            profile = NativeDiagnosticProfile(name, *(array(key) for key in keys), field["unit"], field["role"], metadata)
            _validate_field(profile, shot)
            if list(profile.values.shape) != field["shape"] or int(profile.valid_pairs.sum()) != field["finite_pairs"]:
                raise ValueError(f"Diagnostic payload differs from its declared coverage: {shot} {name}")
            if "source_clock_row_order" in metadata:
                order = metadata["source_clock_row_order"]
                audit = receipt["audit"]["fields"][metadata["source_path"]]
                if (audit.get("clock_row_order_method") != order["method"]
                        or audit.get("native_inversion_source_rows") != order["native_inversion_source_rows"]):
                    raise ValueError(f"Diagnostic clock audit differs from its native payload: {shot} {name}")
            same_source = metadata["source_uda_name"] in existing
            if same_source:
                if not (prefer_native_ayc and metadata["source_path"].startswith("ayc/")):
                    continue
                metadata["same_source_replacement"] = True
            profiles.append(profile)
        if set(native.files) != expected or len(native.files) != len(expected):
            raise ValueError(f"Unexpected diagnostic NPZ payload inventory: {shot}")
    return profiles, receipt


def run(shot_list, output, *, local_root=None, offset=0, limit=None, workers=8, timeout=30, retries=3, max_new=None,
        allow_act_clock_reorder=False):
    if workers < 1 or timeout <= 0 or retries < 0 or (max_new is not None and max_new < 1):
        raise ValueError("Expected positive concurrency, timeout and optional attempt limit")
    output = output.resolve()
    if local_root is not None:
        local_root = local_root.resolve()
        if not local_root.is_dir() or output.is_relative_to(local_root):
            raise ValueError("Output must be separate from the source Level 1 archive")
    source_digest, selected = _shot_list(shot_list, offset, limit)
    tools = Path(__file__).parent
    files = (Path(__file__).name, "a100_mast_level1_diagnostic_reader.py", "a100_mast_level1_wave_reader.py",
             "a100_mast_level1_profiles.py", "export_a100_mast_wave_supplement.py", "export_a100_mast_q_from_s3.py")
    plan = {"format": FORMAT, "source": str(local_root) if local_root is not None else HTTPS_ROOT,
            "shot_list_sha256": source_digest, "requested_shots": selected, "offset": offset,
            "source_arrays": list(DIAGNOSTIC_SOURCE_PATHS), "code_sha256": {name: _hash_file(tools / name) for name in files}}
    if allow_act_clock_reorder:
        plan["allow_act_clock_reorder"] = True
    digest = _digest_json(plan)
    output.mkdir(parents=True, exist_ok=True)
    with _campaign_lock(output):
        plan_path = _file(output, "plan.json")
        if _size(plan_path) is None:
            _atomic_json(plan_path, plan)
        elif json.loads(plan_path.read_bytes()) != plan:
            raise ValueError(f"Existing diagnostic supplement uses another frozen scope: {output}")
        directory, unresolved = (_file(output, name) for name in ("shots", "unresolved"))
        directory.mkdir(exist_ok=True)
        unresolved.mkdir(exist_ok=True)
        remaining = []
        for shot in selected:
            if _file(directory, shot).exists():
                read_receipt(directory, shot, digest)
            else:
                remaining.append(shot)
        active = remaining if max_new is None else remaining[:max_new]
        thread, clients = local(), []

        def extract(shot):
            if local_root is None and not hasattr(thread, "client"):
                thread.client = OfficialS3(timeout, retries)
                clients.append(thread.client)
            return _record(local_root, directory, unresolved, shot, digest, getattr(thread, "client", None),
                           allow_act_clock_reorder=allow_act_clock_reorder)

        outcomes = Counter()
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for count, outcome in enumerate(pool.map(extract, active), 1):
                    outcomes[outcome] += 1
                    if count % 100 == 0 or count == len(active):
                        print(json.dumps({"attempted": count, "selected": len(active), "outcomes": dict(outcomes)}), flush=True)
        finally:
            for client in clients:
                client.close()

        pending = len(remaining) - outcomes["exported"] - outcomes["no_usable_fields"]
        summary = {"format": FORMAT, "plan_sha256": digest, "requested": len(selected), "pending": pending}
        if not pending:
            counts, pairs, receipts, source_bytes = Counter(), Counter(), {}, Counter()
            archive_bytes = 0
            for shot in selected:
                receipt, receipt_sha = read_receipt(directory, shot, digest, verify_payload=True)
                receipts[shot] = receipt_sha
                counts.update(field["path"] for field in receipt["fields"])
                for field in receipt["fields"]:
                    pairs[field["path"]] += field["finite_pairs"]
                source_bytes.update(receipt["source_bytes_by_group"])
                if receipt["archive"] is not None:
                    archive_bytes += receipt["archive"]["bytes"]
            summary.update(receipts=receipts, field_shots=dict(counts), field_finite_pairs=dict(pairs),
                           source_bytes_by_group=dict(source_bytes), source_read_bytes=sum(source_bytes.values()),
                           archive_bytes=archive_bytes)
            marker = _file(output, READY)
            if _size(marker) is None:
                _atomic_json(marker, summary)
            elif json.loads(marker.read_bytes()) != summary:
                raise ValueError(f"Diagnostic campaign marker differs from verified shot receipts: {marker}")
        return {**{key: value for key, value in summary.items() if key != "receipts"}, "outcomes": dict(outcomes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-root", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--allow-act-clock-reorder", action="store_true",
                        help="Project verified ACT clocks in stable chronological order when paired timestamps are finite and unique")
    args = parser.parse_args()
    result = run(**vars(args))
    print(json.dumps(result), flush=True)
    raise SystemExit(int(bool(set(result["outcomes"]) & {"temporary_network", "access_error"})))


if __name__ == "__main__":
    main()
