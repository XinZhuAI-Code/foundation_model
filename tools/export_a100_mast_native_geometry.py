"""导出同炮 MAST Level 2 Zarr 的静态几何文件及来源校验清单。"""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import file_digest, sha256
from itertools import product
import json
from os import scandir
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from a100_mast_geometry import COIL_PREFIXES


FORMAT = "mast-fair-mast-level2-native-geometry-v1"
COMPACT_FORMAT = "mast-fair-mast-level2-native-geometry-compact-v1"
MAGNETIC_EXTRAS = ("phi", "phi_1", "phi_2", "origin_r", "origin_z", "endpoint_r", "endpoint_z")


def _json_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file_hash(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sources(roots):
    result = defaultdict(list)
    seen = set()
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Source root does not exist: {root}")
        with scandir(root) as entries:
            for entry in entries:
                shot, suffix = entry.name[:-5], entry.name[-5:]
                if suffix != ".zarr" or not shot.isascii() or not shot.isdecimal() or not entry.is_dir(follow_symlinks=False):
                    continue
                path = root / entry.name
                if path not in seen:
                    seen.add(path)
                    result[shot].append(path)
    if not result:
        raise ValueError("Source roots contain no numeric MAST shot stores")
    return result


def _families(entries):
    yield "wall/limiter", ("r", "z"), ("geometry_channel",)
    for prefix in COIL_PREFIXES.values():
        yield f"pf_active/{prefix}", ("r", "z"), ("width", "height", "coordinate_element")
    stems = {"flux_loop"}
    for name in entries["magnetics"]:
        if name.startswith(("b_field_pol_probe_", "b_field_tor_probe_")) and name.endswith("_geometry_channel"):
            stems.add(name.removesuffix("_geometry_channel"))
    for stem in sorted(stems):
        yield f"magnetics/{stem}", ("geometry_channel", "r", "z"), MAGNETIC_EXTRAS


def _regular_chunks(shape, chunk_shape, dimensions, saddle):
    rank = len(shape)
    if not (rank in {1, 2} and len(chunk_shape) == len(dimensions) == rank
            and all(type(value) is int and value > 0 for value in (*shape, *chunk_shape))
            and isinstance(dimensions[0], str)
            and dimensions[0].endswith(("_geometry_channel", "_coordinate_element"))
            and (rank == 1 or (saddle and dimensions[1] == "coordinate"))):
        raise ValueError("Expected static geometry axes")
    return product(*(range((size + chunk - 1) // chunk) for size, chunk in zip(shape, chunk_shape, strict=True)))


@lru_cache(maxsize=512)
def _layout(meta, raw_attrs, saddle):
    spec = json.loads(meta)
    if raw_attrs is None:
        grid = spec.get("chunk_grid", {})
        key = spec.get("chunk_key_encoding", {})
        separator = key.get("configuration", {}).get("separator", "/" if key.get("name") == "default" else ".")
        if (spec.get("zarr_format") != 3 or spec.get("node_type") != "array"
                or grid.get("name") != "regular" or key.get("name") not in {"default", "v2"}
                or separator not in {"/", "."} or spec.get("storage_transformers")):
            raise ValueError("Unsupported static Zarr v3 layout")
        dimensions = spec.get("dimension_names")
        attributes = spec.get("attributes", {})
        chunks = _regular_chunks(spec["shape"], grid["configuration"]["chunk_shape"], dimensions, saddle)
        prefix = ("c",) if key["name"] == "default" else ()
        members = [separator.join([*prefix, *map(str, index)]) for index in chunks]
    else:
        attributes = json.loads(raw_attrs)
        separator = spec.get("dimension_separator", ".")
        if spec.get("zarr_format") != 2 or separator not in {".", "/"}:
            raise ValueError("Unsupported static Zarr v2 layout")
        dimensions = attributes.get("_ARRAY_DIMENSIONS")
        chunks = _regular_chunks(spec["shape"], spec["chunks"], dimensions, saddle)
        members = [separator.join(map(str, index)) for index in chunks]
    return spec["shape"], dimensions, attributes, members


def _read_payload(path, member):
    payload = path / member
    checked = payload
    while checked != path:
        if checked.is_symlink():
            raise ValueError(f"Linked array file or chunk directory: {member}")
        checked = checked.parent
    raw = payload.read_bytes()
    if not raw:
        raise ValueError(f"Empty array file: {member}")
    return raw


def _array(store, name):
    path = store / name
    raw_attrs = None
    try:
        meta = _read_payload(path, "zarr.json")
        raw_files = [("zarr.json", meta)]
    except FileNotFoundError:
        meta = _read_payload(path, ".zarray")
        raw_attrs = _read_payload(path, ".zattrs")
        raw_files = [(".zarray", meta), (".zattrs", raw_attrs)]
    shape, dimensions, attributes, members = _layout(meta, raw_attrs, "probe_saddle_" in name)
    raw_files.extend((member, _read_payload(path, member)) for member in members)
    files = [{"member": member, "bytes": len(raw), "sha256": sha256(raw).hexdigest()} for member, raw in raw_files]
    return {"files": files, "sha256": _json_hash(files), "shape": shape, "dimensions": dimensions,
            "source_attributes": {key: attributes[key] for key in ("source", "shotRangeStart", "shotRangeStop",
                                                                     "version", "revision") if key in attributes}}

def _entries(store, group):
    path = store / group
    if path.is_symlink():
        raise ValueError(f"Linked source geometry group: {path}")
    try:
        with scandir(path) as entries:
            return {entry.name for entry in entries if entry.is_dir(follow_symlinks=False)}
    except FileNotFoundError:
        return set()


def _inspect_store(store):
    candidates, issues = {}, []
    entries = {group: _entries(store, group) for group in ("wall", "pf_active", "magnetics")}
    for family, required, optional in _families(entries):
        arrays = {}
        for suffix in (*required, *optional):
            name = f"{family}_{suffix}"
            group, basename = name.split("/", 1)
            if basename not in entries[group]:
                continue
            try:
                arrays[suffix] = _array(store, name)
            except (OSError, ValueError, TypeError, KeyError) as error:
                issues.append({"array": name, "reason": str(error)})
        if not arrays:
            continue
        missing = sorted(set(required) - arrays.keys())
        if missing:
            issues.append({"family": family, "reason": "incomplete required arrays", "missing": missing})
            continue
        r, z = arrays["r"], arrays["z"]
        axes = (r["shape"], r["dimensions"])
        channel_axis = (r["shape"][:1], r["dimensions"][:1])
        if ((z["shape"], z["dimensions"]) != axes
                or ("geometry_channel" in required
                    and (arrays["geometry_channel"]["shape"], arrays["geometry_channel"]["dimensions"]) != channel_axis)):
            issues.append({"family": family, "reason": "inconsistent required geometry dimensions"})
            continue
        for key in optional:
            if key not in arrays:
                continue
            array = arrays[key]
            expected = channel_axis if key == "geometry_channel" else axes
            if (array["shape"], array["dimensions"]) != expected:
                issues.append({"array": f"{family}_{key}", "reason": "inconsistent optional geometry dimensions"})
                del arrays[key]
        candidates[family] = (required, arrays)
    return candidates, issues


def _select_shot(stores):
    families = defaultdict(list)
    sources = []
    for store in stores:
        candidates, issues = _inspect_store(store)
        for family, (required, arrays) in candidates.items():
            families[family].append((store, required, arrays))
        sources.append({"store": str(store), "issues": issues,
                        "families": {family: {key: array["sha256"] for key, array in arrays.items()}
                                     for family, (_, arrays) in candidates.items()}})

    selected, conflicts = {}, []
    for family, candidates in sorted(families.items()):
        required = candidates[0][1]
        keys = sorted({key for _, _, arrays in candidates for key in arrays})
        variants = defaultdict(dict)
        for key in keys:
            for store, _, arrays in candidates:
                if key in arrays:
                    variants[key].setdefault(arrays[key]["sha256"], []).append(str(store))
        disagreement = {key for key in keys if len(variants[key]) > 1}
        core_conflict = bool(disagreement.intersection(required))
        for key in sorted(disagreement):
            conflicts.append({"array": f"{family}_{key}", "variants": variants[key],
                              "excluded": "family" if core_conflict else "array"})
        if core_conflict:
            continue
        # 必需数组全部一致时，可保留其他同炮副本独有的可选静态坐标。
        for key in keys:
            if key in disagreement:
                continue
            store, _, arrays = next(candidate for candidate in candidates if key in candidate[2])
            selected[f"{family}_{key}"] = store, arrays[key]
    return selected, sources, conflicts


def _copy_geometry(target, selected):
    for name, (store, array) in selected.items():
        for member in array["files"]:
            relative = member["member"]
            dest = target / name / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(store / name / relative, dest)
            if dest.stat().st_size != member["bytes"] or _file_hash(dest) != member["sha256"]:
                raise ValueError(f"Source changed during export: {store / name / relative}")


def _profile_hash(arrays):
    return _json_hash({name: array["sha256"] for name, array in arrays.items()})


def _inspect_pending(scope, workers):
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for shot, stores in scope:
            pending.append((shot, pool.submit(_select_shot, stores)))
            if len(pending) >= 2 * workers:
                shot, result = pending.popleft()
                yield shot, result.result()
        for shot, result in pending:
            yield shot, result.result()


def _atomic_json(path, value):
    with TemporaryDirectory(prefix=".writing-", dir=path.parent) as staging:
        temp = Path(staging) / path.name
        _write_json(temp, value)
        temp.replace(path)


def _load_profiles(bundle):
    profiles = {}
    for path in sorted((bundle / "geometry").iterdir()):
        item = json.loads((path / "profile.json").read_bytes())
        arrays = item["arrays"]
        expected = _profile_hash(arrays)
        if path.name != expected or item["geometry_sha256"] != expected:
            raise ValueError(f"Invalid geometry profile identity: {path}")
        expected_path = f"geometry/{expected}/static.zarr"
        if item["store"] != expected_path or item["schema"] != 1:
            raise ValueError(f"Invalid geometry profile layout: {path}")
        for name, array in arrays.items():
            if _json_hash(array["files"]) != array["sha256"]:
                raise ValueError(f"Invalid geometry array identity: {path} {name}")
            for member in array["files"]:
                candidate = bundle / expected_path / name / member["member"]
                if (not candidate.resolve().is_relative_to(path.resolve()) or candidate.is_symlink()
                        or candidate.stat().st_size != member["bytes"] or _file_hash(candidate) != member["sha256"]):
                    raise ValueError(f"Invalid geometry profile payload: {candidate}")
        profiles[expected] = item
    return profiles


def _compact_shot(bundle, profiles, selection):
    selected, sources, conflicts = selection
    profile_sha = None
    if selected:
        arrays = {name: array for name, (_, array) in selected.items()}
        profile_sha = _profile_hash(arrays)
        if profile_sha not in profiles:
            profile = {"schema": 1, "geometry_sha256": profile_sha,
                       "store": f"geometry/{profile_sha}/static.zarr", "arrays": arrays}
            with TemporaryDirectory(prefix=".geometry-", dir=bundle.parent) as stage:
                path = Path(stage) / profile_sha
                _copy_geometry(path / "static.zarr", selected)
                _write_json(path / "profile.json", profile)
                path.rename(bundle / "geometry" / profile_sha)
            profiles[profile_sha] = profile
    for source in sources:
        source["inventory_sha256"] = _json_hash(source.pop("families"))
    sources_used = defaultdict(list)
    for name, (store, _) in selected.items():
        sources_used[str(store)].append(name)
    return {"geometry_sha256": profile_sha, "sources": sources, "conflicts": conflicts,
            "array_sources": {path: "all" if len(sources_used) == 1 else names
                              for path, names in sources_used.items()}}


def _summary(profiles, shots):
    arrays = [array for profile in profiles.values() for array in profile["arrays"].values()]
    files = [member for array in arrays for member in array["files"]]
    return {"input_stores": sum(len(shot["sources"]) for shot in shots.values()), "input_shots": len(shots),
            "exported_shots": sum(shot["geometry_sha256"] is not None for shot in shots.values()),
            "geometry_profiles": len(profiles), "geometry_arrays": len(arrays), "files": len(files),
            "bytes": sum(member["bytes"] for member in files),
            "conflicting_arrays": sum(len(shot["conflicts"]) for shot in shots.values())}


def export_compact(roots, output, workers, offset=0, limit=None):
    roots = [Path(root).resolve() for root in roots]
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new versioned output path: {output}")
    inputs = _sources(roots)
    ordered = sorted(inputs, key=lambda shot: (int(shot), shot))
    if workers < 1 or offset < 0 or (limit is not None and limit < 1):
        raise ValueError("Invalid workers, offset or limit")
    ordered = ordered[offset:None if limit is None else offset + limit]
    if not ordered:
        raise ValueError("No shot stores in the selected scope")
    scope = {shot: list(map(str, inputs[shot])) for shot in ordered}
    plan = {"schema": 1, "format": COMPACT_FORMAT, "roots": list(map(str, roots)), "scope": scope}
    work = output.with_name(f".{output.name}.partial")
    bundle = work / "bundle"
    receipt_dir = work / "receipts"
    (bundle / "geometry").mkdir(parents=True, exist_ok=True)
    receipt_dir.mkdir(exist_ok=True)
    plan_path = work / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_bytes()) != plan:
            raise ValueError(f"Existing compact work has a different frozen source scope: {work}")
    else:
        _atomic_json(plan_path, plan)
    plan_hash = _file_hash(plan_path)
    profiles = _load_profiles(bundle)
    shots = {}
    for receipt in receipt_dir.glob("*.json"):
        shot = receipt.stem
        item = json.loads(receipt.read_bytes())
        if (item["plan_sha256"] != plan_hash or item["shot"] != shot or shot not in scope
                or [source["store"] for source in item["record"]["sources"]] != scope[shot]
                or item["record"]["geometry_sha256"] not in {None, *profiles}):
            raise ValueError(f"Invalid compact shot receipt: {receipt}")
        shots[shot] = item["record"]
    print(f"MAST geometry {len(shots)}/{len(scope)} from {len(roots)} roots; workers={workers}", flush=True)
    pending = ((shot, inputs[shot]) for shot in ordered if shot not in shots)
    for shot, selection in _inspect_pending(pending, workers):
        record = _compact_shot(bundle, profiles, selection)
        _atomic_json(receipt_dir / f"{shot}.json", {"plan_sha256": plan_hash, "shot": shot, "record": record})
        shots[shot] = record
        if len(shots) % 100 == 0:
            print(f"MAST geometry {len(shots)}/{len(scope)}; unique profiles={len(profiles)}", flush=True)
    selected = {shot["geometry_sha256"] for shot in shots.values()} - {None}
    if selected != set(profiles):
        raise ValueError("Compact geometry contains profiles outside the completed shot scope")
    summary = _summary(profiles, shots)
    manifest = {"schema": 1, "format": COMPACT_FORMAT, "roots": plan["roots"], "source_plan_sha256": plan_hash,
                "profiles": profiles, "shots": shots, "summary": summary}
    _write_json(bundle / "manifest.json", manifest)
    ready = {"schema": 1, "format": COMPACT_FORMAT, "manifest_sha256": _file_hash(bundle / "manifest.json"),
             **summary}
    _write_json(bundle / "GEOMETRY_READY.json", ready)
    bundle.rename(output)
    return ready


def export(roots, output):
    roots = [Path(root).resolve() for root in roots]
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new versioned output path: {output}")
    inputs = _sources(roots)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as work:
        bundle = Path(work) / "bundle"
        bundle.mkdir()
        shots = {}
        summary = {"input_stores": sum(map(len, inputs.values())), "input_shots": len(inputs), "exported_shots": 0,
                   "geometry_arrays": 0, "files": 0, "bytes": 0, "conflicting_arrays": 0}
        for shot, stores in sorted(inputs.items(), key=lambda item: (int(item[0]), item[0])):
            selected, sources, conflicts = _select_shot(stores)
            _copy_geometry(bundle / f"{shot}.zarr", selected)
            arrays = {}
            for name, (store, array) in selected.items():
                for member in array["files"]:
                    summary["files"] += 1
                    summary["bytes"] += member["bytes"]
                arrays[name] = {**array, "source_store": str(store)}
            shots[shot] = {"store": f"{shot}.zarr" if arrays else None, "arrays": arrays,
                           "sources": sources, "conflicts": conflicts}
            summary["exported_shots"] += bool(arrays)
            summary["geometry_arrays"] += len(arrays)
            summary["conflicting_arrays"] += len(conflicts)

        manifest = {"schema": 1, "format": FORMAT, "roots": list(map(str, roots)), "shots": shots,
                    "summary": summary}
        _write_json(bundle / "manifest.json", manifest)
        ready = {"schema": 1, "format": FORMAT, "manifest_sha256": _file_hash(bundle / "manifest.json"),
                 **summary}
        _write_json(bundle / "GEOMETRY_READY.json", ready)
        bundle.rename(output)
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", action="append", type=Path, required=True,
                        help="Directory containing numeric same-shot Zarr stores. Repeat for multiple local copies.")
    parser.add_argument("--output", type=Path, required=True, help="New versioned geometry-only bundle directory")
    parser.add_argument("--compact", action="store_true", help="Deduplicate exact geometry by hash and retain resumable shot receipts")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent source shot checks in compact mode (default: 2)")
    parser.add_argument("--offset", type=int, default=0, help="Skip this many sorted source shots in compact mode")
    parser.add_argument("--limit", type=int, help="Process at most this many sorted source shots in compact mode")
    args = parser.parse_args()
    if args.compact:
        result = export_compact(args.source_root, args.output, args.workers, args.offset, args.limit)
    else:
        result = export(args.source_root, args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
