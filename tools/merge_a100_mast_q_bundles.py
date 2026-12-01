"""核验并合并 MAST Level 1 q 提取包，输出覆盖冻结炮表的原子补源包。"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from export_a100_mast_q_receipts import _retain
from prepare_a100_data import _hash_file, _shot_argument, write_json


CONTROLS = ("provenance.json", "rejected.json", "export_summary.json")
ARRAYS = ("time", "psi_norm", "q")
SHA256 = re.compile(r"[a-f0-9]{64}")
RADIAL_AXES = {"efm/psi_norm", "efm/normalizedpsi"}
CLOCK_UNITS = {"s", "ms", "us", "µs", "μs"}
PUBLIC_REJECTIONS = ("confirmed_404:", "invalid_source:")


@dataclass(frozen=True)
class Bundle:
    path: Path
    provenance: dict
    rejected: dict
    summary: dict
    identity: dict


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Repeated key in MAST q bundle JSON")
    return obj


def _read_control(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular MAST q control file: {path}")
    data = path.read_bytes()
    result = json.loads(data, object_pairs_hook=_object)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return result, sha256(data).hexdigest()


def _shots(path):
    data = path.read_bytes()
    keys = dict.fromkeys(_shot_argument(line.strip()) for line in data.decode("utf-8-sig").splitlines() if line.strip())
    shots = [shot for device, shot in keys if device == "MAST"]
    if not shots or any(not shot.isascii() for shot in shots):
        raise ValueError(f"Expected a frozen list with numeric MAST shot IDs: {path}")
    return shots, sha256(data).hexdigest()


def _selection_hash(shots):
    return sha256("".join(f"MAST:{shot}\n" for shot in shots).encode("ascii")).hexdigest()


def _verify_scope(path, summary, outcomes, input_ids, input_sha):
    declared_sha = summary.get("shot_list_sha256")
    selected = [shot for shot in input_ids if shot in outcomes]
    selected_sha = _selection_hash(selected)
    if len(selected) != len(outcomes):
        raise ValueError(f"Unexpected MAST q outcomes outside the source shot list: {path}")
    if "scope" not in summary:
        if (declared_sha not in (None, input_sha, selected_sha)
                or (declared_sha == input_sha and len(selected) != len(input_ids))):
            raise ValueError(f"Legacy MAST q bundle does not match its declared shot list: {path}")
        return
    scope = summary["scope"]
    if (scope not in {"complete_input", "subset"} or summary.get("input_shot_list_sha256") != input_sha
            or summary.get("selected_ids_sha256") != selected_sha
            or declared_sha != (input_sha if scope == "complete_input" else selected_sha)
            or (scope == "complete_input" and len(selected) != len(input_ids))):
        raise ValueError(f"Public MAST q bundle does not match its declared selected scope: {path}")


def _input(path, requested, input_ids, input_sha):
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Expected immutable MAST q bundle directory: {path}")
    data = {name: _read_control(path / name) for name in CONTROLS}
    provenance, rejected, summary = (data[name][0] for name in CONTROLS)
    outcomes = provenance.keys() | rejected.keys()
    counts = {"requested": len(outcomes), "exported": len(provenance), "rejected": len(rejected)}
    if (not outcomes or provenance.keys() & rejected.keys() or outcomes - requested
            or any(type(summary.get(name)) is not int or summary[name] != count for name, count in counts.items())
            or summary.get("unresolved", 0) != 0):
        raise ValueError(f"Unaccounted or unexpected MAST q shot outcomes: {path}")
    _verify_scope(path, summary, outcomes, input_ids, input_sha)
    for shot, reasons in rejected.items():
        if (not isinstance(reasons, list) or not reasons
                or any(not isinstance(reason, str) or not reason.strip() for reason in reasons)
                or ("scope" in summary and any(not reason.startswith(PUBLIC_REJECTIONS) for reason in reasons))):
            raise ValueError(f"Missing explicit terminal rejection evidence for MAST:{shot} in {path}")
    expected = {f"{shot}.npz" for shot in provenance}
    actual = {file.name for file in path.iterdir() if file.suffix.lower() == ".npz"}
    if actual != expected:
        raise ValueError(f"MAST q NPZ inventory differs from provenance: {path}")
    identity = {"path": str(path), "control_sha256": {name: data[name][1] for name in CONTROLS}, **counts}
    return Bundle(path, provenance, rejected, summary, identity)


def _verify_provenance(source, shot, metadata):
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid Level 1 q provenance for MAST:{shot} in {source.path}")
    store_suffix = f"/{shot}.zarr"
    store = metadata.get("source_store", "")
    uri = metadata.get("source_uri", "")
    clock = metadata.get("source_time_path", "")
    digest = metadata.get("extract_sha256", "")
    if (not isinstance(store, str) or not store.replace("\\", "/").rstrip("/").endswith(store_suffix)
            or not isinstance(uri, str) or not uri.endswith(f"{store_suffix}/efm/qpsi_c")
            or metadata.get("source_path") != "efm/qpsi_c"
            or metadata.get("source_uda_name") != "EFM_Q(PSI)_(C)"
            or metadata.get("source_radial_axis") not in RADIAL_AXES
            or not isinstance(clock, str) or not re.fullmatch(r"efm/time(?:_[^/\\]*)?", clock)
            or metadata.get("source_time_unit") not in CLOCK_UNITS
            or not isinstance(digest, str) or not SHA256.fullmatch(digest)):
        raise ValueError(f"Invalid Level 1 q provenance for MAST:{shot} in {source.path}")


def _load_extract(source, shot):
    metadata = source.provenance[shot]
    _verify_provenance(source, shot, metadata)
    path = source.path / f"{shot}.npz"
    if path.is_symlink() or not path.is_file() or _hash_file(path) != metadata["extract_sha256"]:
        raise ValueError(f"MAST q NPZ checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(ARRAYS):
            raise ValueError(f"Unexpected MAST q NPZ members: {path}")
        time, psi, q = (archive[name] for name in ARRAYS)
    if (any(array.dtype.kind != "f" or array.dtype.itemsize != 8 for array in (time, psi))
            or q.dtype.kind not in "fiu"
            or time.ndim != 1 or len(time) == 0 or not np.isfinite(time).all()
            or not np.all(time[1:] > time[:-1])
            or psi.ndim != 1 or len(psi) < 2 or not np.isfinite(psi).all()
            or not np.all(psi[1:] > psi[:-1]) or psi[0] < 0 or psi[-1] > 1
            or q.shape != (len(time), len(psi)) or metadata.get("shape") != list(q.shape)):
        raise ValueError(f"Invalid native MAST q array schema: {path}")
    finite_frames = int(np.isfinite(q).any(axis=1).sum())
    if not finite_frames or type(metadata.get("finite_frames")) is not int or metadata["finite_frames"] != finite_frames:
        raise ValueError(f"MAST q finite frame count disagrees with provenance: {path}")
    return path, (time, psi, q)


def _merge_shot(staged, shot, inputs):
    preferred, preferred_arrays, evidence = None, None, []
    reasons = []
    for source in inputs:
        if shot in source.rejected:
            errors = source.rejected[shot]
            evidence.append({"bundle": str(source.path), "status": "rejected", "reasons": errors})
            reasons.extend(f"{source.path}: {reason}" for reason in errors)
        if shot not in source.provenance:
            continue
        path, arrays = _load_extract(source, shot)
        metadata = source.provenance[shot]
        evidence.append({"bundle": str(source.path), "status": "exported", "provenance": metadata})
        if preferred is None:
            preferred, preferred_arrays = (path, metadata), arrays
            continue
        for name, left, right in zip(ARRAYS, preferred_arrays, arrays, strict=True):
            if left.dtype != right.dtype or not np.array_equal(left, right, equal_nan=True):
                raise ValueError(f"Conflicting MAST:{shot} {name} arrays in {preferred[0]} and {path}")
    if preferred is None:
        return None, reasons, 0
    path, metadata = preferred
    _retain(path, staged / path.name, metadata["extract_sha256"])
    overlaps = sum(item["status"] == "exported" for item in evidence) - 1
    return {**metadata, "bundle_sources": evidence}, None, overlaps


def run(paths, shot_list, output, *, source_lists=None):
    source_lists = source_lists or {}
    if (not paths or len(paths) != len(set(paths)) or source_lists.keys() - set(paths)
            or output.exists() or output.is_symlink()
            or any(output.is_relative_to(path) or path.is_relative_to(output) for path in paths)):
        raise ValueError("Choose distinct immutable MAST q input bundles and a new separate output")
    shots, shot_sha = _shots(shot_list)
    requested = set(shots)
    inputs = [_input(path, requested, *(_shots(source_lists[path]) if path in source_lists else (shots, shot_sha)))
              for path in paths]
    provided = set().union(*(source.provenance.keys() | source.rejected.keys() for source in inputs))
    if provided != requested:
        missing = [shot for shot in shots if shot not in provided]
        raise ValueError(f"MAST q bundle has {len(missing)} unreported shots; first: {', '.join(missing[:10])}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.partial-", dir=output.parent) as work:
        staged = Path(work) / output.name
        staged.mkdir()
        provenance, rejected, overlaps = {}, {}, 0
        for shot in shots:
            metadata, reasons, matching = _merge_shot(staged, shot, inputs)
            if metadata is not None:
                provenance[shot] = metadata
                overlaps += bool(matching)
            else:
                rejected[shot] = reasons
        for source in inputs:
            reported = source.summary.get("finite_native_frames")
            if type(reported) is not int or reported != sum(meta["finite_frames"] for meta in source.provenance.values()):
                raise ValueError(f"MAST q finite frame summary differs: {source.path}")
        summary = {"shot_list_sha256": shot_sha, "requested": len(shots), "exported": len(provenance),
                   "rejected": len(rejected), "finite_native_frames": sum(meta["finite_frames"] for meta in provenance.values()),
                   "verified_accepted_overlap_shots": overlaps, "source_bundles": [source.identity for source in inputs],
                   "source_priority": "first_input_with_verified_extract"}
        write_json(staged / "provenance.json", provenance)
        write_json(staged / "rejected.json", rejected)
        write_json(staged / "export_summary.json", summary)
        staged.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", action="append", type=Path, required=True,
                        help="Input bundle; first accepted input supplies the output NPZ for a matching overlap")
    parser.add_argument("--shot-list", type=Path, required=True, help="Frozen global DEVICE:shot list")
    parser.add_argument("--bundle-shot-list", action="append", type=Path, nargs=2, metavar=("BUNDLE", "SHOT_LIST"),
                        default=[], help="Supply the original shot list if this input used a different one")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [path.parent.resolve() / path.name for path in args.bundle]
    source_lists = {path.parent.resolve() / path.name: shots.resolve() for path, shots in args.bundle_shot_list}
    if len(source_lists) != len(args.bundle_shot_list):
        parser.error("Supply one original shot list per input bundle")
    summary = run(paths, args.shot_list.resolve(), args.output.parent.resolve() / args.output.name,
                  source_lists=source_lists)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
