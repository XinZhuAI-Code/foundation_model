"""从训练视图的原生时钟生成可复核的平衡及剖面时间映射。"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import kaiserord

from a100_psi_codec import LINEAR_PSI_CODEC
from a100_resampling import DT, TIME_TOLERANCE, _coordinates
from pack_a100_train_view import _under
from prepare_a100_data import _hash_file, write_json


FORMAT = "a100_equilibrium_time_provenance_v1"
KINDS = {"equilibrium", "psi", "profile"}
METHODS = {"linear", "nearest_snapshot", "fir_then_linear", "segmented_fir_then_linear"}
TIME_DTYPE = np.dtype([("left_frame", "<i4"), ("right_frame", "<i4"), ("alpha", "<f8"),
                       ("first_support_frame", "<i4"), ("last_support_frame", "<i4"),
                       ("available_not_before_s", "<f8")])


def _empty(size):
    result = np.empty(size, dtype=TIME_DTYPE)
    result[:] = (-1, -1, 0., -1, -1, np.nan)
    return result


def _linear(result, time, ticks, *, offset=0, half_width=0):
    left, right, weight, _, supported = _coordinates(time, ticks)
    supported &= (left >= half_width) & (right + half_width < len(time))
    before = left[supported] - half_width
    after = right[supported] + half_width
    result[supported] = (np.rec.fromarrays([left[supported] + offset, right[supported] + offset,
                                          weight[supported], before + offset, after + offset, time[after]],
                                         dtype=TIME_DTYPE))


def _nearest(result, time, ticks):
    first = int(round(ticks[0] / DT))
    rows = np.rint(time / DT).astype(np.int64) - first
    order = np.argsort(-abs(time - (rows + first) * DT), kind="stable")
    valid = (rows[order] >= 0) & (rows[order] < len(ticks))
    ranks = np.full(len(ticks), -1, dtype=np.int64)
    np.maximum.at(ranks, rows[order[valid]], np.flatnonzero(valid))
    present = ranks >= 0
    indices = order[ranks[present]]
    result[present] = np.rec.fromarrays([indices, indices, np.zeros(len(indices)), indices, indices, time[indices]],
                                        dtype=TIME_DTYPE)


def build_mapping(time, first_tick, rows, method):
    """每个输出 tick 的时钟支持。空间单元的实际有效性以原分片 flags 为准。"""
    time = np.asarray(time, dtype=np.float64)
    if (time.ndim != 1 or not 1 <= len(time) <= np.iinfo(np.int32).max or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0) or rows <= 0 or method not in METHODS):
        raise ValueError("Expected a finite increasing native clock and a supported equilibrium mapping")
    target = (first_tick + np.arange(rows, dtype=np.int64)) * DT
    result = _empty(rows)
    if method == "nearest_snapshot":
        _nearest(result, time, target)
        return result
    if len(time) < 2:
        raise ValueError("Continuous mapping requires at least two native frames")
    if method == "linear":
        _linear(result, time, target)
        return result
    steps = np.diff(time)
    dt = float(np.median(steps))
    if dt >= 0.98 * DT:
        raise ValueError("FIR mapping requires the original fast equilibrium clock")
    count, _ = kaiserord(62, 150 / ((1 / dt) / 2))
    count |= 1
    breaks = np.r_[0, np.flatnonzero(abs(steps - dt) > 0.04 * dt) + 1, len(time)]
    if (len(breaks) == 2) != (method == "fir_then_linear"):
        raise ValueError("Stored FIR method differs from the native clock segmentation")
    for start, stop in zip(breaks[:-1], breaks[1:]):
        if stop - start < count:
            continue
        left = np.searchsorted(target, time[start] - TIME_TOLERANCE, side="left")
        right = np.searchsorted(target, time[stop - 1] + TIME_TOLERANCE, side="right")
        span = result[left:right]
        span[:] = (-1, -1, 0., -1, -1, np.nan)
        _linear(span, time[start:stop], target[left:right], offset=int(start), half_width=count // 2)
    return result


def _read_verified(view, name, files):
    path = _under(view, name)
    entry = files[name]
    if not path.is_file() or path.stat().st_size != entry["bytes"] or _hash_file(path) != entry["sha256"]:
        raise ValueError(f"Packed source checksum mismatch: {path}")
    return path


def _shot(view, root, shot, files, maps):
    metadata_name = f"{shot['directory']}/{shot['source_metadata']}"
    source = _read_verified(view, metadata_name, files)
    record = json.loads(source.read_bytes())
    rows, first = shot["rows"], shot["first_tick"]
    if record["rows"] != rows or record["first_tick"] != first:
        raise ValueError(f"Packed shot and field metadata disagree: {source}")
    clocks = {}
    for field in record["fields"]:
        if field["kind"] not in KINDS:
            continue
        method = field["time_method"]
        clock_name = f"{source.parent.relative_to(view).as_posix()}/{field['source_time_file']}"
        if clock_name not in clocks:
            clock = _read_verified(view, clock_name, files)
            clocks[clock_name] = np.load(clock, mmap_mode="r", allow_pickle=False)
        if len(clocks[clock_name]) != field["source_frames"]:
            raise ValueError(f"Incorrect native frame count: {clock_name}")
        item = {"field_path": field["path"], "method": method, "clock_path": clock_name,
                "clock_sha256": files[clock_name]["sha256"], "source_frames": field["source_frames"],
                "source_metadata_path": metadata_name, "source_metadata_sha256": files[metadata_name]["sha256"]}
        if field.get("encoding") == LINEAR_PSI_CODEC:
            name = f"{source.parent.relative_to(view).as_posix()}/{field['provenance_file']}"
            item.update(map_scope="packed", map_path=name, map_sha256=files[name]["sha256"])
        else:
            key = (files[clock_name]["sha256"], method, first, rows)
            if key not in maps:
                identity = sha256(json.dumps(key).encode()).hexdigest()
                name = f"maps/{identity[:2]}/{identity}.npy"
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                np.save(target, build_mapping(clocks[clock_name], first, rows, method), allow_pickle=False)
                maps[key] = (name, _hash_file(target))
            name, digest = maps[key]
            item.update(map_scope="artifact", map_path=name, map_sha256=digest)
        yield item


def run(view, output):
    view, output = view.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(view) or view.is_relative_to(output):
        raise ValueError("Choose a new, separate provenance directory")
    manifest_path = view / "manifest.json"
    ready = json.loads((view / "TRAIN_VIEWS_READY.json").read_bytes())
    digest = _hash_file(manifest_path)
    manifest = json.loads(manifest_path.read_bytes())
    if (ready["manifest_sha256"] != digest or ready["dataset_id"] != manifest["dataset_id"]
            or manifest["format"] != "packed_train_view_v1" or manifest["dt_s"] != DT):
        raise ValueError("Expected a verified packed 1 kHz view")
    files = {entry["path"]: entry for entry in manifest["files"]}
    if len(files) != len(manifest["files"]):
        raise ValueError("Duplicate packed file paths")
    shots = _read_verified(view, "shots.jsonl", files)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, maps = Counter(), {}
    with TemporaryDirectory(prefix=f".{output.name}.partial-", dir=output.parent) as temporary:
        root = Path(temporary) / output.name
        root.mkdir()
        with shots.open(encoding="utf-8") as source, (root / "fields.jsonl").open("w", encoding="utf-8") as stream:
            for line in source:
                shot = json.loads(line)
                for item in _shot(view, root, shot, files, maps):
                    stream.write(json.dumps({"device": shot["device"], "shot_id": shot["shot_id"],
                                             "source_kind": shot["source_kind"], **item}, ensure_ascii=False) + "\n")
                    counts[item["map_scope"]] += 1
        report = {"format": FORMAT, "dataset_id": manifest["dataset_id"], "manifest_sha256": digest,
                  "clock_availability_basis": "latest_native_timestamp_in_support_lower_bound",
                  "spatial_validity": "read_per_field_packed_flags_and_coordinates",
                  "counts": dict(counts), "distinct_derived_maps": len(maps),
                  "code_sha256": _hash_file(Path(__file__)),
                  "files": [{"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
                             "sha256": _hash_file(path)} for path in sorted(root.rglob("*")) if path.is_file()]}
        write_json(root / "manifest.json", report)
        root.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.view, args.output)
    print(json.dumps({"dataset_id": report["dataset_id"], "counts": report["counts"],
                      "distinct_derived_maps": report["distinct_derived_maps"]}), flush=True)


if __name__ == "__main__":
    main()
