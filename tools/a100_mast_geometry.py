"""按同炮档案的显式通道名、已登记别名和原始坐标补充 MAST 几何。"""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath

from numcodecs import VLenUTF8, Zstd
import numpy as np
from zarr.errors import BaseZarrError

from a100_mast_reader import _array_metadata, _has_payload, _read_array


COIL_PREFIXES = {"P2IL": "p2_inner_lower", "P2IU": "p2_inner_upper", "P2OL": "p2_outer_lower",
                 "P2OU": "p2_outer_upper", "P3L": "p3_lower", "P3U": "p3_upper", "P4L": "p4_lower",
                 "P4U": "p4_upper", "P5L": "p5_lower", "P5U": "p5_upper", "P6L": "p6_lower",
                 "P6U": "p6_upper", "SOL": "sol"}
GEOMETRY_ID = "mast-fair-mast-level2-native"
REGISTERED_STATIC_ID = "mast-fair-mast-level2-registered-static-range"
GEOMETRY_BUNDLE_FORMAT = "mast-fair-mast-level2-native-geometry-v1"
COMPACT_GEOMETRY_BUNDLE_FORMAT = "mast-fair-mast-level2-native-geometry-compact-v1"
MEQ_ALIASES = "MEQ tools/mast_zarr2S.py COIL_MAP and build_loops"


def _read_small(path):
    """同步读取常用的单块 Zarr v3 坐标，其余布局交还原读入器。"""
    descriptor = path / "zarr.json"
    if descriptor.is_file():
        spec = json.loads(descriptor.read_bytes())
        grid = spec.get("chunk_grid", {})
        key = spec.get("chunk_key_encoding", {})
        separator = key.get("configuration", {}).get("separator", "/")
        codecs = spec.get("codecs", [])
        codec_names = [codec["name"] for codec in codecs]
        if (spec.get("zarr_format") == 3 and len(spec["shape"]) == 1 and grid.get("name") == "regular"
                and grid["configuration"]["chunk_shape"] == spec["shape"] and key.get("name") == "default"
                and separator in {"/", "."} and not spec.get("storage_transformers")
                and codec_names in (["bytes"], ["bytes", "zstd"], ["vlen-utf8"], ["vlen-utf8", "zstd"])):
            content = (path / f"c{separator}0").read_bytes()
            if codec_names[-1] == "zstd":
                content = Zstd().decode(content)
            if codec_names[0] == "vlen-utf8":
                values = VLenUTF8().decode(content)
            else:
                kind = spec["data_type"]
                if isinstance(kind, dict) and kind.get("name") == "fixed_length_utf32":
                    kind = "U" + str(kind["configuration"]["length_bytes"] // 4)
                endian = codecs[0].get("configuration", {}).get("endian", "little")
                values = np.frombuffer(content, dtype=np.dtype(kind).newbyteorder("<" if endian == "little" else ">"))
            if list(values.shape) != spec["shape"]:
                raise ValueError(f"Native geometry chunk differs from its declared shape: {path}")
            return values
    return _read_array(path)


class _Native:
    def __init__(self, path):
        self.path = path
        self.arrays = {}

    def get(self, name):
        if name not in self.arrays:
            path = self.path / name
            result = None
            try:
                description = _array_metadata(path)
                if description is not None and len(description[0]) == 1:
                    values = _read_small(path)
                    if values.ndim == 1:
                        result = (description[0][0], values)
            except (OSError, ValueError, TypeError, RuntimeError, BaseZarrError):
                pass
            self.arrays[name] = result
        return self.arrays[name]

    def aligned(self, names):
        arrays = [self.get(name) for name in names]
        if any(item is None for item in arrays):
            return None
        if len({(axis, len(values)) for axis, values in arrays}) != 1:
            return None
        return [values for _, values in arrays]


def _content_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _bundle_path(root, relative):
    path = PurePosixPath(relative)
    if (not path.parts or path.is_absolute() or path.as_posix() != relative
            or any(part in {"..", "."} or ":" in part or "\\" in part for part in path.parts)):
        raise ValueError(f"Invalid MAST geometry bundle path: {relative}")
    current = root
    for part in path.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"Linked MAST geometry bundle path: {current}")
    return current


def _bundle_arrays(manifest, record):
    if manifest["format"] == COMPACT_GEOMETRY_BUNDLE_FORMAT:
        identity = record["geometry_sha256"]
        if identity is None:
            return None, {}
        profile = manifest["profiles"][identity]
        if (profile["geometry_sha256"] != identity or profile["store"] != f"geometry/{identity}/static.zarr"
                or _content_hash({name: array["sha256"] for name, array in profile["arrays"].items()}) != identity):
            raise ValueError("Invalid compact MAST geometry profile identity")
        return profile["store"], profile["arrays"]
    return record["store"], record["arrays"]


def _declared_bounds(attrs):
    start, stop = attrs.get("shotRangeStart"), attrs.get("shotRangeStop")
    if (type(start) is not int or type(stop) is not int or start < 0 or start > stop
            or attrs.get("device") != "MAST" or attrs.get("configuration") != "geometry"
            or not isinstance(attrs.get("source"), str) or not attrs["source"]):
        return None
    return start, stop


def _corroboration(name, fingerprint, bounds, reference, samples):
    matches = set()
    for shot, arrays, conflicts in samples:
        if not bounds[0] <= int(shot) <= bounds[1]:
            continue
        if name in conflicts:
            return None
        if name in arrays:
            if arrays[name]["sha256"] != fingerprint:
                return None
            matches.add(int(shot))
    if int(reference) not in matches or len(matches) < 2:
        return None
    return {"count": len(matches), "shot_ids_sha256": _content_hash([str(shot) for shot in sorted(matches)])}


def _verify_registered_array(store, name, array):
    path = _bundle_path(store, name)
    files = array["files"]
    members = {item["member"] for item in files}
    actual_members = {file.relative_to(path).as_posix() for file in path.rglob("*") if file.is_file() or file.is_symlink()}
    if (_content_hash(files) != array["sha256"] or len(members) != len(files) or members != actual_members
            or ("zarr.json" not in members and not {".zarray", ".zattrs"}.issubset(members))):
        raise ValueError(f"Invalid MAST geometry array identity: {name}")
    for item in files:
        file = _bundle_path(path, item["member"])
        with file.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if file.stat().st_size != item["bytes"] or actual != item["sha256"]:
            raise ValueError(f"MAST geometry bundle payload changed: {file}")
    info = _array_metadata(path)
    if info is None or list(info[0]) != array["dimensions"]:
        raise ValueError(f"MAST geometry dimensions differ from the bundle: {name}")
    return info[1]


class RegisteredStaticMASTGeometry:
    """已核验的原生静态数组和适用炮次范围。"""

    def __init__(self, reference, relative_store, manifest_sha, native, proofs):
        self.reference = reference
        self.relative_store = relative_store
        self.manifest_sha = manifest_sha
        self.native = native
        self.proofs = proofs

    def for_shot(self, shot_id):
        return _RegisteredStaticShot(self, int(shot_id))


class _RegisteredStaticShot(_Native):
    def __init__(self, geometry, shot_id):
        self.geometry = geometry
        self.shot_id = shot_id

    def get(self, name):
        proof = self.geometry.proofs.get(name)
        if proof is not None and proof["valid_shot_range"][0] <= self.shot_id <= proof["valid_shot_range"][1]:
            return self.geometry.native.get(name)
        return None

    def provenance(self, names):
        return {"kind": "registered_static_range", "reference_shot_id": self.geometry.reference,
                "reference_store": self.geometry.relative_store, "geometry_bundle_manifest_sha256": self.geometry.manifest_sha,
                "arrays": {name: self.geometry.proofs[name] for name in sorted(names)}}


def load_registered_static_mast_geometry(bundle, reference_shot_id):
    """从只含几何的已核验包中加载显式覆盖范围及同名坐标。"""
    bundle = Path(bundle)
    reference = str(reference_shot_id)
    if not reference.isascii() or not reference.isdecimal():
        raise ValueError("Static MAST geometry requires a numeric reference shot")
    raw = _bundle_path(bundle, "manifest.json").read_bytes()
    manifest = json.loads(raw)
    ready = json.loads(_bundle_path(bundle, "GEOMETRY_READY.json").read_bytes())
    manifest_sha = sha256(raw).hexdigest()
    if (manifest.get("schema") != 1 or ready.get("schema") != 1 or ready.get("manifest_sha256") != manifest_sha
            or manifest.get("format") != ready.get("format")
            or manifest["format"] not in {GEOMETRY_BUNDLE_FORMAT, COMPACT_GEOMETRY_BUNDLE_FORMAT}):
        raise ValueError("Unverified MAST geometry bundle")
    relative_store, arrays = _bundle_arrays(manifest, manifest["shots"][reference])
    if not arrays or (manifest["format"] == GEOMETRY_BUNDLE_FORMAT and relative_store != f"{reference}.zarr"):
        raise ValueError(f"MAST geometry bundle has no matching reference store for {reference}")
    store = _bundle_path(bundle, relative_store)
    native = _Native(store)
    samples = []
    for shot, record in manifest["shots"].items():
        if not shot.isascii() or not shot.isdecimal():
            raise ValueError(f"Invalid reference sample shot ID: {shot}")
        _, sample_arrays = _bundle_arrays(manifest, record)
        samples.append((shot, sample_arrays, {conflict["array"] for conflict in record["conflicts"]}))
    proofs = {}
    labels = {}
    for name, array in arrays.items():
        if len(array["shape"]) != 1 or name.endswith("_coordinate_element"):
            continue
        attrs = _verify_registered_array(store, name, array)
        bounds = _declared_bounds(attrs)
        if name.endswith("_geometry_channel"):
            labels[name] = attrs
        if bounds is None:
            continue
        confirmed = _corroboration(name, array["sha256"], bounds, reference, samples)
        if confirmed is not None and native.get(name) is not None:
            proofs[name] = {"valid_shot_range": list(bounds), "corroborating_shots": confirmed,
                            "source": attrs["source"], "version": attrs.get("version"), "revision": attrs.get("revision"),
                            "sha256": array["sha256"], "files": array["files"]}
    for name, attrs in labels.items():
        stem = name.removesuffix("_geometry_channel")
        bases = (f"{stem}_r", f"{stem}_z")
        if name in proofs or any(base not in proofs for base in bases):
            continue
        if "shotRangeStart" in attrs or "shotRangeStop" in attrs:
            continue
        axes = (arrays[name]["shape"], arrays[name]["dimensions"])
        if any((arrays[base]["shape"], arrays[base]["dimensions"]) != axes for base in bases):
            continue
        ranges = [proofs[base]["valid_shot_range"] for base in bases]
        bounds = max(bounds[0] for bounds in ranges), min(bounds[1] for bounds in ranges)
        confirmed = _corroboration(name, arrays[name]["sha256"], bounds, reference, samples)
        if confirmed is not None and native.get(name) is not None:
            proofs[name] = {"valid_shot_range": list(bounds), "corroborating_shots": confirmed,
                            "bound_by_coordinate_arrays": list(bases), "sha256": arrays[name]["sha256"],
                            "files": arrays[name]["files"]}
    return RegisteredStaticMASTGeometry(reference, relative_store, manifest_sha, native, proofs)


def _names(values):
    return [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in values]


def _alias(path, channel):
    text = channel.strip()
    if path == "magnetics/flux_loop_flux" and text.startswith("AMB_FL/"):
        return ("FL_" + text.removeprefix("AMB_FL/").replace(" ", "").replace("/", "_")).casefold()
    if path.startswith(("magnetics/b_field_pol_probe_", "magnetics/b_field_tor_probe_")) and text.startswith("AMB_"):
        return text.removeprefix("AMB_").casefold()
    return text.casefold()


def _magnetics(native, path, channels):
    stem, separator, quantity = path.rpartition("_")
    if not separator or quantity not in {"field", "voltage", "flux"}:
        return {}
    paths = [f"{stem}_{suffix}" for suffix in ("geometry_channel", "r", "z")]
    arrays = native.aligned(paths)
    if arrays is None:
        return {}
    ids, r, z = arrays
    if ids.dtype.kind not in "OSUT" or any(values.dtype.kind not in "fiu" for values in (r, z)):
        return {}
    geometry_ids = _names(ids)
    indices = {identifier.strip().casefold(): i for i, identifier in enumerate(geometry_ids)}
    if len(indices) != len(ids):
        return {}
    extra = {}
    for suffix in ("phi", "phi_1", "phi_2", "origin_r", "origin_z", "endpoint_r", "endpoint_z"):
        asset = f"{stem}_{suffix}"
        aligned = native.aligned([paths[0], asset])
        if aligned is not None and aligned[1].dtype.kind in "fiu":
            extra[suffix] = asset, aligned[1]
    counts = Counter(channels)
    result = {}
    for channel in channels:
        key = channel.strip().casefold()
        alias = _alias(path, channel)
        if counts[channel] != 1 or (key in indices and alias in indices and indices[key] != indices[alias]):
            continue
        index = indices.get(key, indices.get(alias))
        if index is None or not np.isfinite([r[index], z[index]]).all():
            continue
        found = {suffix: float(values[index]) for suffix, (_, values) in extra.items() if np.isfinite(values[index])}
        result[channel] = {"geometry_name": geometry_ids[index], "R_m": float(r[index]), "Z_m": float(z[index]),
                           "source_paths": [*paths, *(extra[suffix][0] for suffix in found)],
                           "match": "exact_geometry_id" if key in indices else "registered_source_alias"}
        if found:
            result[channel]["additional_native_coordinates"] = found
    return result


def _coil(native, circuit):
    prefix = COIL_PREFIXES[circuit]
    paths = [f"pf_active/{prefix}_{suffix}" for suffix in ("r", "z", "width", "height")]
    arrays = native.aligned(paths[:2])
    if arrays is None or not all(values.dtype.kind in "fiu" and np.isfinite(values).all() for values in arrays):
        return None
    r, z = arrays
    result = {"circuit_id": circuit, "R_m": r.tolist(), "Z_m": z.tolist(), "source_paths": paths[:2]}
    extra = native.aligned(paths)
    if extra is not None and all(values.dtype.kind in "fiu" and np.isfinite(values).all() for values in extra[2:]):
        result.update(width_m=extra[2].tolist(), height_m=extra[3].tolist(), source_paths=paths)
    return result


def _coils(native, path, channels, metadata):
    if path == "pf_active/solenoid_current":
        geometry = _coil(native, "SOL") if metadata.get("source_uda_name") == "AMC_SOL CURRENT" else None
        return {"AMC_SOL CURRENT": geometry} if geometry is not None else {}
    if path != "pf_active/coil_current":
        return {}
    names = {f"AMC_{circuit} FEED CURRENT": circuit for circuit in COIL_PREFIXES if circuit != "SOL"}
    counts = Counter(channels)
    result = {}
    for channel in channels:
        if counts[channel] == 1 and channel in names:
            geometry = _coil(native, names[channel])
            if geometry is not None:
                result[channel] = geometry
    return result


def _limiter(native):
    paths = ["wall/limiter_r", "wall/limiter_z"]
    arrays = native.aligned(paths)
    if arrays is None or any(values.dtype.kind not in "fiu" or len(values) < 3 or not np.isfinite(values).all()
                             for values in arrays):
        return None
    return {"path": "wall/limiter_r,z", "source_paths": paths, "axes": ["R", "Z"], "unit": "m",
            "outline": np.column_stack(arrays).tolist()}


def _attach_native(shot_id, source, fields, native):
    registered = isinstance(native, _RegisteredStaticShot)
    limiter = _limiter(native)
    updates, geometry = [], {}
    for path, channels, metadata in fields:
        if path.startswith(("magnetics/flux_loop_", "magnetics/b_field_pol_probe_", "magnetics/b_field_tor_probe_")):
            matches = _magnetics(native, path, channels)
        else:
            matches = _coils(native, path, channels, metadata)
        if matches:
            geometry[path] = matches
            field_update = {"native_channel_geometry": matches, "geometry_alias_evidence": MEQ_ALIASES}
            if registered:
                field_update["geometry_source_kind"] = "registered_static_range"
            updates.append((metadata, field_update))
    if not geometry and limiter is None:
        return {}, False
    version_fields = {"limiter": limiter, "channels": geometry}
    if registered:
        names = {name for matches in geometry.values() for match in matches.values() for name in match["source_paths"]}
        if limiter is not None:
            names.update(limiter["source_paths"])
        provenance = native.provenance(names)
        version_fields["registered_static_geometry"] = provenance
        identity = {"geometry_id": REGISTERED_STATIC_ID, "registered_static_geometry": provenance}
    else:
        identity = {"geometry_id": GEOMETRY_ID, "native_geometry_store": str(native.path)}
    identity["geometry_version"] = _content_hash(version_fields)
    if limiter is not None:
        identity["limiter"] = limiter
    updates.append((source, identity))
    for metadata, update in updates:
        if any(key in metadata and metadata[key] != value for key, value in update.items()):
            raise ValueError(f"Conflicting registered geometry for MAST:{shot_id}")
    for metadata, update in updates:
        metadata.update(deepcopy(update))
    return {path: len(matches) for path, matches in geometry.items()}, True


def _attach(shot_id, source, fields, shot_store, registered_static=None):
    if not str(shot_id).isascii() or not str(shot_id).isdecimal():
        raise ValueError("MAST geometry must come from the same numeric source shot store")
    if shot_store is not None and shot_store.name != f"{shot_id}.zarr":
        raise ValueError("MAST geometry must come from the same numeric source shot store")
    if registered_static is not None:
        fields = tuple(fields)
    if shot_store is not None:
        counts, applied = _attach_native(shot_id, source, fields, _Native(shot_store))
        if applied:
            return counts
    if registered_static is not None:
        return _attach_native(shot_id, source, fields, registered_static.for_shot(shot_id))[0]
    return {}


def attach_mast_geometry(shot, shot_store, *, registered_static=None):
    """补原生 Shot 的源元数据，信号和归一化标识保留。"""
    if shot.device != "MAST":
        raise ValueError("Native MAST geometry requires a MAST shot")
    fields = ((signal.path, _names(signal.coords.get(signal.axes[0], [])) if len(signal.axes) == 1 else [],
               signal.metadata) for signal in shot.signals)
    return _attach(shot.shot_id, shot.metadata, fields, shot_store, registered_static)


def attach_mast_geometry_metadata(payload, shot_store, *, registered_static=None):
    """在内存中补已对齐的 shot.json，只增补来源几何元数据。"""
    if payload.get("device") != "MAST" or not isinstance(payload.get("source"), dict):
        raise ValueError("Expected aligned MAST shot metadata")
    fields = []
    for field in payload["fields"]:
        axes = field["axes"]
        names = field["coordinates"].get(axes[0], {}).get("values", []) if len(axes) == 1 else []
        fields.append((field["path"], names, field["source_metadata"]))
    return _attach(payload["shot_id"], payload["source"], fields, shot_store, registered_static)


def _inspect(shot_store):
    native = _Native(shot_store)
    fields = []
    for group in ("magnetics", "pf_active"):
        for entry in sorted((shot_store / group).glob("*")):
            info = _array_metadata(entry)
            if info is None:
                continue
            dims, attrs = info
            channels = [axis for axis in dims if axis.endswith("_channel")]
            geometry_field = (group == "magnetics" and entry.name.startswith(("b_field_pol_probe_", "b_field_tor_probe_", "flux_loop_"))
                              and entry.name.endswith(("_flux", "_field", "_voltage")))
            if ((not geometry_field and entry.name not in {"coil_current", "solenoid_current"})
                    or not _has_payload(entry)):
                continue
            names = native.get(f"{group}/{channels[0]}") if len(channels) == 1 else None
            fields.append((f"{group}/{entry.name}", _names(names[1]) if names is not None else [],
                           {"source_uda_name": attrs.get("uda_name")}))
    source = {}
    counts = _attach(shot_store.name.removesuffix(".zarr"), source, fields, shot_store)
    return {"matched_channels": counts, "geometry_version": source.get("geometry_version"),
            "limiter_points": len(source.get("limiter", {}).get("outline", []))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot-store", type=Path, help="Same-shot FAIR-MAST Level 2 Zarr directory")
    parser.add_argument("--aligned-shot", type=Path, help="Optional existing shot.json for read-only metadata verification")
    parser.add_argument("--registered-static-bundle", type=Path, help="Verified MAST geometry bundle for declared-range fallback")
    parser.add_argument("--registered-static-reference", default="12144", help="Reference shot ID in the fallback geometry bundle")
    args = parser.parse_args()
    if args.shot_store is None and (args.aligned_shot is None or args.registered_static_bundle is None):
        parser.error("Provide --shot-store or both --aligned-shot and --registered-static-bundle")
    shot_store = args.shot_store.resolve() if args.shot_store is not None else None
    if args.aligned_shot:
        payload = json.loads(args.aligned_shot.read_bytes())
        registered = (load_registered_static_mast_geometry(args.registered_static_bundle, args.registered_static_reference)
                      if args.registered_static_bundle is not None else None)
        counts = attach_mast_geometry_metadata(payload, shot_store, registered_static=registered)
        print(json.dumps({"matched_channels": counts, "geometry_version": payload["source"].get("geometry_version"),
                          "geometry_id": payload["source"].get("geometry_id")}), flush=True)
    else:
        print(json.dumps(_inspect(shot_store)), flush=True)


if __name__ == "__main__":
    main()
