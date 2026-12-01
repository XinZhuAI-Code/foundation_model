"""读取 FAIR-MAST Level 1 线圈、壁电流、辐射和 NBI 补充波形。"""

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

from numcodecs import get_codec
import numpy as np
from zarr.errors import BaseZarrError

from a100_data_types import Signal
from a100_mast_level1_extra_reader import TIME_SCALES
from a100_mast_level1_profiles import _read_array


@dataclass(frozen=True)
class Wave:
    uda_name: str | None
    source_unit: str
    unit: str
    scale: float
    role: str
    channel_axis: str | None = None


_PF_FEEDS = ("p2il", "p2iu", "p2ol", "p2ou", "p3l", "p3u", "p4l", "p4u", "p5l", "p5u")
_PF_SECTIONS = ("p2l", "p2u", "p3l", "p3u", "p4l", "p4u", "p5l", "p5u")
_WALL_SCALARS = ("botcol", "topcol", "endcrown_l", "endcrown_u", "p2larm1", "p2larm2", "p2larm3", "p2ldivpl1",
                 "p2ldivpl2", "p2uarm1", "p2uarm2", "p2uarm3", "p2udivpl1", "p2udivpl2")
_WALL_ARRAYS = ("incon", "lhorw", "mid", "ring", "rodgr", "uhorw", "vertw")
_EARLY_WALL_SCALARS = (
    *(f"{name}{index}" for name in ("botcol", "topcol") for index in range(1, 7)),
    *(f"p2{side}arm{index}" for side in "lu" for index in range(4, 12)),
    *(f"p2{side}divpl{index}" for side in "lu" for index in range(3, 7)),
)
_BOLOMETRY_COORDS = {
    "channel_status": ("ABM_CHANNEL_STATUS", ""),
    "channel_type": ("ABM_CHANNEL_TYPE", ""),
    "phi-chords": ("ABM_PHI-CHORDS", "deg"),
}

WAVE_FIELDS = {
    "amc/tf_current": Wave("AMC_TF CURRENT", "ka", "A", 1000.0, "readback"),
    "amc/efps_current": Wave("AMC_EFPS CURRENT", "ka", "A", 1000.0, "readback"),
    **{f"amc/error_field_{i}": Wave(f"AMC_ERROR FIELD/{i}", "ka*turn", "A·turn", 1000.0, "source_native")
       for i in ("02", "05")},
    **{f"amc/{name}_coil_current": Wave(f"AMC_{name.upper()} COIL CURRENT", "ka*turn", "A·turn", 1000.0, "source_native")
       for name in _PF_FEEDS},
    **{f"amc/{name}_case_current": Wave(f"AMC_{name.upper()} CASE CURRENT", "ka", "A", 1000.0, "source_native")
       for name in _PF_SECTIONS},
    **{f"amc/{name}_current": Wave(f"AMC_{name.upper()} CURRENT", "ka*turn", "A·turn", 1000.0, "source_native")
       for name in (*_PF_SECTIONS, "p6l", "p6u")},
    **{f"amm/{name}": Wave(f"AMM_{name.upper()}", "ka", "A", 1000.0, "reconstructed") for name in _WALL_SCALARS},
    **{f"amm/{name}": Wave(None, "ka", "A", 1000.0, "reconstructed", f"{name}_channel") for name in _WALL_ARRAYS},
    "abm/i-bol": Wave("ABM_I-BOL", "w/m**2", "W/m^2", 1.0, "diagnostic", "dim_0"),
    "abm/v-bol": Wave("ABM_V-BOL", "v", "V", 1.0, "diagnostic", "dim_0"),
    "abm/prad_pol": Wave("ABM_PRAD_POL", "w", "W", 1.0, "derived"),
    **{f"anb/ss_{name}_power": Wave(f"ANB_SS_{name.upper()}_POWER", "mw", "W", 1e6, "derived")
       for name in ("full", "half", "third", "sum")},
}
EXTENDED_WAVE_FIELDS = {
    **WAVE_FIELDS,
    **{f"amm/{name}": Wave(f"AMM_{name.upper()}", "ka", "A", 1000.0, "reconstructed") for name in _EARLY_WALL_SCALARS},
    "abm/tco_emis": Wave("ABM_TCO_EMIS", "w/m**3", "W/m^3", 1.0, "derived", "chord"),
    **{f"anb/sw_{name}_power": Wave(f"ANB_SW_{name.upper()}_POWER", "mw", "W", 1e6, "derived")
       for name in ("full", "half", "third", "sum")},
    "anb/tot_sum_power": Wave("ANB_TOT_SUM_POWER", "mw", "W", 1e6, "derived"),
}


def _source_paths(fields):
    return tuple(sorted({*fields, *(f"{path.split('/')[0]}/time" for path in fields),
                         *(f"{path.split('/')[0]}/{spec.channel_axis}" for path, spec in fields.items() if spec.channel_axis),
                         *(f"abm/{name}" for name in _BOLOMETRY_COORDS)}))


WAVE_SOURCE_PATHS = _source_paths(WAVE_FIELDS)
EXTENDED_WAVE_SOURCE_PATHS = _source_paths(EXTENDED_WAVE_FIELDS)
EXCLUDED_WAVE_CANDIDATES = {
    **{f"amc/{name}_feed_current": {"reason": "same_source_lineage_as_toka_mark_coil_current",
                                  "source_uda_name": f"AMC_{name.upper()} FEED CURRENT"} for name in _PF_FEEDS},
    "amc/plasma_current": {"reason": "same_source_lineage_as_toka_mark_ip", "source_uda_name": "AMC_PLASMA CURRENT"},
    "amc/sol_current": {"reason": "same_source_lineage_as_toka_mark_solenoid_current", "source_uda_name": "AMC_SOL CURRENT"},
    "amm/substeps": {"reason": "wall_model_integration_counter", "source_uda_name": "AMM_SUBSTEPS"},
}
_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError, EOFError, BaseZarrError)


def _has_descriptor(path):
    return (path / ".zarray").is_file() or (path / "zarr.json").is_file()


def _read_wave_array(path):
    attrs, data = _read_array(path)
    descriptor = path / ".zarray"
    if not descriptor.is_file():
        return attrs, data
    spec = json.loads(descriptor.read_bytes())
    if spec.get("fill_value") == "NaN":
        return attrs, data
    shape, chunks = data.shape, spec["chunks"]
    separator = spec.get("dimension_separator", ".")
    for index in product(*(range((n + c - 1) // c) for n, c in zip(shape, chunks, strict=True))):
        if (path / separator.join(map(str, index))).is_file():
            continue
        if data.dtype.kind != "f":
            data = data.astype(np.float64)
        missing = tuple(slice(i * c, min((i + 1) * c, n)) for i, c, n in zip(index, chunks, shape, strict=True))
        data[missing] = np.nan
    return attrs, data


def _read_channel(path):
    descriptor = path / ".zarray"
    if descriptor.is_file():
        spec = json.loads(descriptor.read_bytes())
        dtype = np.dtype(spec["dtype"])
        if dtype.kind in "SU":
            attrs = json.loads((path / ".zattrs").read_bytes())
            if (spec["zarr_format"] != 2 or len(spec["shape"]) != 1 or spec["chunks"] != spec["shape"]
                    or spec.get("filters")):
                raise ValueError("Unsupported native Zarr string channel layout")
            raw = (path / "0").read_bytes()
            if spec["compressor"]:
                raw = get_codec(spec["compressor"]).decode(raw)
            labels = np.frombuffer(raw, dtype=dtype)
            if labels.shape != tuple(spec["shape"]):
                raise ValueError("Native label chunk differs from its declared size")
            return attrs, labels.astype(str)
    return _read_wave_array(path)


def _cached(path, key, cache, read):
    if key not in cache:
        cache[key] = read(path)
    return cache[key]


def _clock(group, name, cache):
    key = ("time", str(group), name)
    if key not in cache:
        attrs, source = _read_wave_array(group / name)
        unit = str(attrs.get("units") or "").strip()
        scale = TIME_SCALES.get(unit.casefold())
        if source.ndim != 1 or tuple(attrs.get("_ARRAY_DIMENSIONS", ())) != (name,) or scale is None:
            raise ValueError(f"Unsupported native clock {name!r}")
        finite = source[np.isfinite(source)]
        if not len(finite) or np.any(np.diff(finite) <= 0):
            raise ValueError(f"Native clock {name!r} is empty or not strictly increasing")
        cache[key] = source, np.asarray(source, dtype=np.float64) * scale, unit, scale
    return cache[key]


def _coordinates(group, archive, channel, count, shot_id, cache):
    coordinates, paths, issues = {}, {}, {}
    bolometer_channel = archive == "abm" and channel == "dim_0"
    candidates = {channel: None, **(_BOLOMETRY_COORDS if bolometer_channel else {})}
    for name, identity in candidates.items():
        try:
            attrs, data = _cached(group / name, ("channel", str(group), name), cache, _read_channel)
            if data.shape != (count,) or tuple(attrs.get("_ARRAY_DIMENSIONS", ())) != (channel,):
                raise ValueError("Coordinate does not share the native channel axis")
            if identity is not None:
                unit = str(attrs.get("units") or "").strip()
                if (attrs.get("uda_name"), unit) != identity or str(attrs.get("shot_id")) != shot_id:
                    raise ValueError("Coordinate source identity, unit or shot ID differs")
            elif (len(np.unique(data)) != count or (data.dtype.kind in "fiu" and not np.isfinite(data).all())
                  or (data.dtype.kind in "SU" and any(not str(label).strip() for label in data))):
                raise ValueError("Source channel labels are incomplete or ambiguous")
        except _READ_ERRORS as error:
            issues[name] = str(error)
            continue
        coordinates[name] = data
        paths[name] = {"source_path": f"{archive}/{name}",
                       "source_unit": str(attrs.get("units") or "").strip(), "source_uda_name": attrs.get("uda_name")}
    return coordinates, paths, issues


def _signal(store, path, spec, shot_id, cache, *, source_native):
    archive, name = path.split("/")
    group = store / archive
    attrs, source = _read_wave_array(group / name)
    aliases = {path}
    if archive == "amm" and spec.channel_axis:
        aliases.add(name)
    if archive == "anb":
        aliases.add(f"amb/{name}")  # 原档部分 ANB 字段的 name 属性采用 amb 前缀。
    if (str(attrs.get("shot_id")) != shot_id or attrs.get("uda_name") != spec.uda_name
            or attrs.get("name", path) not in aliases or attrs.get("source", archive) != archive):
        raise ValueError("Source UDA identity, archive or shot ID differs")
    native_unit = str(attrs.get("units") or "").strip()
    if "".join(native_unit.casefold().split()) != spec.source_unit:
        raise ValueError(f"Unexpected native units: {native_unit!r}")
    dims = tuple(attrs.get("_ARRAY_DIMENSIONS", ()))
    time_axes = [dim for dim in dims if isinstance(dim, str) and (dim == "time" or dim.startswith("time_"))]
    if len(dims) != source.ndim or len(time_axes) != 1:
        raise ValueError(f"Unsupported native time axis: {dims}")
    time_axis, = time_axes
    spatial_axes = tuple(dim for dim in dims if dim != time_axis)
    expected_axes = (spec.channel_axis,) if spec.channel_axis else ()
    if spatial_axes != expected_axes:
        raise ValueError(f"Native channel axes differ from the registered field: {spatial_axes}")
    raw_time, time_s, time_unit, time_scale = _clock(group, time_axis, cache)
    time = raw_time if source_native else time_s
    values = np.moveaxis(source, dims.index(time_axis), 0)
    if values.shape[0] != len(time):
        raise ValueError("Waveform dimensions do not match its native clock")
    finite = np.isfinite(values) & np.isfinite(time).reshape((-1,) + (1,) * len(spatial_axes))
    if not finite.any():
        raise ValueError("No finite values on the native clock")
    time_path = f"{archive}/{time_axis}"
    metadata = {"source_store": str(store), "source_scope": f"fair_mast_level1_{archive}", "source_path": path,
                "source_shot_id": shot_id, "source_uda_name": spec.uda_name, "source_unit": native_unit,
                "source_time_path": time_path, "source_time_unit": time_unit, "source_time_to_seconds": time_scale}
    for key in ("name", "label", "description", "mds_name", "uuid", "version"):
        if attrs.get(key) is not None:
            metadata[f"source_{key}"] = attrs[key]
    if archive == "amm":
        metadata["source_role_evidence"] = "AMM calculates induced currents in EFIT's toroidal vessel wall model"
    metadata.update(scale=spec.scale, source_unit_conversion={"source_unit": native_unit, "target_unit": spec.unit,
                                                              "scale": spec.scale})
    if not source_native and spec.scale != 1:
        values = values * spec.scale
    coords = {}
    coordinate_issues = {}
    if spec.channel_axis:
        coords, paths, coordinate_issues = _coordinates(group, archive, spec.channel_axis, values.shape[1], shot_id, cache)
        metadata["source_channel_coordinates"] = paths
    signal = Signal(path=path, time=time, values=values, time_path=time_path, unit=native_unit if source_native else spec.unit, role=spec.role,
                    kind="wave", axes=spatial_axes, coords=coords, metadata=metadata)
    counts = {"native_shape": list(source.shape), "native_axes": list(dims), "finite_points": int(finite.sum()),
              "coordinate_issues": coordinate_issues, "source_time_path": time_path, "source_unit": native_unit,
              "invalid_source_clock_rows": int(np.count_nonzero(~np.isfinite(time)))}
    return signal, counts


def read_mast_level1_waves(level1_root: Path, shot_id: str, *, existing_uda_names=(), source_native=False,
                          include_early_fields=False) -> tuple[list[Signal], dict]:
    """按同炮来源读取波形。归档模式保留原时间和值的数值及量纲。"""
    shot_id = str(shot_id)
    if not shot_id.isascii() or not shot_id.isdecimal():
        raise ValueError("MAST source shot ID must be numeric")
    existing = set(existing_uda_names)
    store = level1_root / f"{shot_id}.zarr"
    cache, signals, records = {}, [], {}
    scope = EXTENDED_WAVE_FIELDS if include_early_fields else WAVE_FIELDS
    for path, spec in scope.items():
        archive, name = path.split("/")
        source = store / archive / name
        record = {"source_uda_name": spec.uda_name, "role": spec.role}
        records[path] = record
        if spec.uda_name is not None and spec.uda_name in existing:
            record["status"] = "existing_source_lineage"
            continue
        try:
            if not _has_descriptor(source):
                record["status"] = "source_absent"
                continue
            signal, counts = _signal(store, path, spec, shot_id, cache, source_native=source_native)
        except _READ_ERRORS as error:
            record.update(status="source_invalid", reason=str(error))
            continue
        signals.append(signal)
        record.update(counts, status="available")
    audit = {"schema": 1, "shot_id": shot_id, "source_store": str(store), "fields": records,
             "excluded_candidates": EXCLUDED_WAVE_CANDIDATES}
    return signals, audit
