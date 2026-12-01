"""读取 FAIR-MAST Level 1 的实测 Thomson 和 CXRS 原生时空配对。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from zarr.errors import BaseZarrError

from a100_data_types import Signal
from a100_mast_level1_extra_reader import TIME_SCALES
from a100_mast_level1_wave_reader import _read_wave_array


@dataclass(frozen=True)
class Diagnostic:
    uda_name: str
    path: str
    units: tuple[str, ...]
    role: str = "diagnostic"


@dataclass(frozen=True)
class NativeDiagnosticProfile:
    path: str
    time: np.ndarray
    values: np.ndarray
    radius: np.ndarray
    valid_pairs: np.ndarray
    unit: str
    role: str
    metadata: dict


_DENSITY_UNITS = ("1/m**3", "m**-3", "m^-3", "u*a", "")
_PRESSURE_UNITS = ("pa", "ev/m**3", "ev/m^3", "u*a", "")
_ACT_FIELDS = {"temperature": ("t_i", ("ev",)), "velocity": ("v_i", ("m/s",))}
DIAGNOSTIC_FIELDS = {
    "ayc/ne": Diagnostic("AYC_NE", "thomson_scattering/n_e", _DENSITY_UNITS),
    "ayc/te": Diagnostic("AYC_TE", "thomson_scattering/t_e", ("ev",)),
    "ayc/pe": Diagnostic("AYC_PE", "thomson_scattering/p_e", _PRESSURE_UNITS, "derived"),
    "aye/ne": Diagnostic("AYE_NE", "thomson_scattering/edge/n_e", _DENSITY_UNITS),
    "aye/te": Diagnostic("AYE_TE", "thomson_scattering/edge/t_e", ("ev",)),
    "aye/pe": Diagnostic("AYE_PE", "thomson_scattering/edge/p_e", _PRESSURE_UNITS, "derived"),
    **{f"act/{beam}_{name}": Diagnostic(f"ACT_{beam.upper()}_{name.upper()}",
                                       f"charge_exchange/{'' if beam == 'ss' else beam + '/'}{output}", units)
       for beam in ("ss", "sw", "pla") for name, (output, units) in _ACT_FIELDS.items()},
}
_RADIAL = {"ayc": ("radius", "radial_index", "AYC_R"),
           "aye": ("r", "radial_index", "AYE_R"),
           "act": ("majorradius", "majorradius", None)}
DIAGNOSTIC_SOURCE_PATHS = tuple(sorted({*DIAGNOSTIC_FIELDS, *(f"{group}/time" for group in _RADIAL),
                                       *(f"{group}/{name}" for group, (name, _, _) in _RADIAL.items())}))
_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError, EOFError, BaseZarrError)


def mast_diagnostic_object_root(shot_id, *, local_root=None, client=None):
    """创建按固定字段范围读取原始 Zarr v2 的本地或官方对象入口。"""
    from export_a100_mast_wave_supplement import WaveObjects, WavePath

    shot_id = _shot_id(shot_id)
    if (local_root is None) == (client is None):
        raise ValueError("Supply exactly one local root or official object client")
    root = Path(local_root).resolve() if local_root is not None else None
    if root is not None and not root.is_dir():
        raise ValueError("The local Level 1 source root does not exist")
    objects = WaveObjects(shot_id, root, client)
    objects.source_paths = DIAGNOSTIC_SOURCE_PATHS
    objects.source_scope = frozenset(DIAGNOSTIC_SOURCE_PATHS)
    objects.active_groups = set(_RADIAL)
    return WavePath(objects), objects


def _shot_id(shot_id):
    shot_id = str(shot_id)
    if not shot_id.isascii() or not shot_id.isdecimal():
        raise ValueError("MAST source shot ID must be numeric")
    return shot_id


def _group_axes(store, group, shot_id, cache):
    if group in cache:
        return cache[group]
    radial_path, radial_axis, radial_uda = _RADIAL[group]
    time_attrs, time = _read_wave_array(store / group / "time")
    time_unit = str(time_attrs.get("units") or "").strip()
    if (time.ndim != 1 or tuple(time_attrs.get("_ARRAY_DIMENSIONS", ())) != ("time",)
            or time_unit.casefold() not in TIME_SCALES):
        raise ValueError(f"Unsupported native {group}/time coordinate")
    radius_attrs, radius = _read_wave_array(store / group / radial_path)
    radius_axes = ("time", radial_axis) if radial_uda is not None else (radial_axis,)
    if (tuple(radius_attrs.get("_ARRAY_DIMENSIONS", ())) != radius_axes
            or radius_attrs.get("uda_name") != radial_uda or radius.ndim != len(radius_axes)
            or str(radius_attrs.get("units") or "").strip() != "m"
            or (radius.ndim == 2 and radius.shape[0] != len(time))):
        raise ValueError(f"Incompatible native {group}/{radial_path} radius coordinate")
    if radial_uda is not None and str(radius_attrs.get("shot_id")) != shot_id:
        raise ValueError(f"Radius coordinate does not identify the same native shot: {group}/{radial_path}")
    cache[group] = time, radius, time_unit, radial_path, radial_axis, radial_uda
    return cache[group]


def _diagnostic_clock_rows(time, pairs, source, *, allow_act_clock_reorder=False):
    """返回投影使用的原生行号，保留原始时钟和数据行序。"""
    rows = np.flatnonzero(pairs.any(axis=1))
    if not len(rows):
        raise ValueError("Physically paired diagnostic rows are empty")
    clock = np.asarray(time[rows], dtype=np.float64)
    if not np.isfinite(clock).all():
        raise ValueError("Physically paired diagnostic rows have non-finite timestamps")
    if np.all(clock[1:] > clock[:-1]):
        return rows, None
    order = np.argsort(clock, kind="stable")
    chronological = clock[order]
    if np.any(chronological[1:] == chronological[:-1]):
        raise ValueError("Physically paired diagnostic rows have duplicate native timestamps")
    if not allow_act_clock_reorder or not source.startswith("act/"):
        raise ValueError("Physically paired diagnostic rows have unverified native timestamp order")
    inversions = np.flatnonzero(clock[1:] < clock[:-1])
    left = inversions[0]
    ordered_rows = rows[order]
    provenance = {"method": "stable_time_sort_of_unique_paired_act_rows",
                  "native_inversion_source_rows": rows[left:left + 2].tolist(),
                  "chronological_source_rows": ordered_rows.tolist()}
    if len(inversions) > 1:
        provenance["native_inversion_source_row_pairs"] = [rows[i:i + 2].tolist() for i in inversions]
    return ordered_rows, provenance


def _field(store, source, spec, shot_id, cache, *, allow_act_clock_reorder=False):
    group, name = source.split("/")
    attrs, values = _read_wave_array(store / group / name)
    if (attrs.get("uda_name") != spec.uda_name or str(attrs.get("shot_id")) != shot_id
            or attrs.get("name", source) != source or attrs.get("source", group) != group):
        raise ValueError("Diagnostic source path, UDA identity or shot ID differs")
    time, radius, time_unit, radial_path, radial_axis, radial_uda = _group_axes(store, group, shot_id, cache)
    if (tuple(attrs.get("_ARRAY_DIMENSIONS", ())) != ("time", radial_axis) or values.ndim != 2
            or values.shape != (len(time), radius.shape[-1])):
        raise ValueError("Diagnostic values do not match their native time and radius dimensions")
    unit = str(attrs.get("units") or "").strip()
    normalized_unit = "".join(unit.casefold().split())
    if normalized_unit not in spec.units:
        raise ValueError(f"Unexpected native unit {unit!r}")
    pairs = np.isfinite(values) & np.isfinite(radius) & (radius >= 0) & np.isfinite(time[:, None])
    rows, row_order = _diagnostic_clock_rows(time, pairs, source, allow_act_clock_reorder=allow_act_clock_reorder)
    metadata = {"source_store": str(store), "source_scope": f"fair_mast_level1_{group}", "source_path": source,
                "source_shot_id": shot_id, "source_uda_name": spec.uda_name, "source_unit": unit,
                "source_time_path": f"{group}/time", "source_time_unit": time_unit,
                "source_time_to_seconds": TIME_SCALES[time_unit.casefold()],
                "source_radius_path": f"{group}/{radial_path}", "source_radius_uda_name": radial_uda,
                "source_radius_unit": "m", "source_radius_shape": list(radius.shape),
                "source_radial_coordinate_kind": "geometric_major_radius", "source_channel_axis": radial_axis}
    original_shape = attrs.get("shape")
    if isinstance(original_shape, list) and len(original_shape) == 2 and all(type(size) is int and size > 0 for size in original_shape):
        metadata["source_original_shape"] = original_shape
        if group == "act" and original_shape[1] < values.shape[1]:
            columns = np.flatnonzero(pairs.any(axis=0))
            if len(columns) == original_shape[1]:
                # 合并后的 ACT 半径轴交错存放不同束的测点，声明的原始列数校验该字段的投影。
                metadata["source_field_radius_columns"] = columns.tolist()
    for key in ("label", "description", "mds_name", "uuid", "version"):
        if attrs.get(key) is not None:
            metadata[f"source_{key}"] = attrs[key]
    if normalized_unit in {"", "u*a"}:
        metadata["mapping_status"] = "pending_source_units"
    if group == "aye":
        metadata["source_clock_selection"] = "aye/time on rows with jointly finite values and measured R"
    if row_order is not None:
        metadata["source_clock_row_order"] = row_order
    audit = {"native_shape": list(values.shape), "native_radius_shape": list(radius.shape),
             "finite_pairs": int(pairs.sum()), "paired_frames": len(rows), "unsupported_rows": len(time) - len(rows),
             "source_unit": unit, "source_time_path": metadata["source_time_path"],
             "source_radius_path": metadata["source_radius_path"],
             "first_paired_time": float(time[rows[0]]), "last_paired_time": float(time[rows[-1]])}
    if row_order is not None:
        audit["clock_row_order_method"] = row_order["method"]
        audit["native_inversion_source_rows"] = row_order["native_inversion_source_rows"]
        if "native_inversion_source_row_pairs" in row_order:
            audit["native_inversion_source_row_pairs"] = row_order["native_inversion_source_row_pairs"]
    if "source_field_radius_columns" in metadata:
        audit["verified_original_radius_points"] = len(metadata["source_field_radius_columns"])
    return NativeDiagnosticProfile(spec.path, time, values, radius, pairs, unit, spec.role, metadata), audit


def read_mast_level1_diagnostic_profiles(level1_root: Path, shot_id: str, *, existing_uda_names=(),
                                        prefer_native_ayc=False, allow_act_clock_reorder=False) -> tuple[list[NativeDiagnosticProfile], dict]:
    """仅按同炮原始字段身份读取，保留测点随时间变化和逐点配对掩码。"""
    shot_id = _shot_id(shot_id)
    store = level1_root / f"{shot_id}.zarr"
    existing = set(existing_uda_names)
    records, profiles, cache = {}, [], {}
    for source, spec in DIAGNOSTIC_FIELDS.items():
        group, name = source.split("/")
        record = {"source_uda_name": spec.uda_name, "path": spec.path}
        records[source] = record
        same_source = spec.uda_name in existing
        if same_source and not (group == "ayc" and prefer_native_ayc):
            record["status"] = "existing_source_lineage"
            continue
        path = store / group / name
        try:
            if not ((path / ".zarray").is_file() or (path / "zarr.json").is_file()):
                record["status"] = "source_absent"
                continue
            profile, coverage = _field(store, source, spec, shot_id, cache, allow_act_clock_reorder=allow_act_clock_reorder)
        except _ERRORS as error:
            record.update(status="source_invalid", reason=str(error))
            continue
        if same_source:
            profile.metadata["same_source_replacement"] = True
        record.update(coverage, status="available", same_source_replacement=same_source)
        profiles.append(profile)
    return profiles, {"schema": 1, "shot_id": shot_id, "source_store": str(store), "fields": records}


def radialize_native_diagnostic_profile(profile, target_radius):
    """按实际测点逐帧插值到已冻结的 65 点 R 网格，同时返回径向插值掩码。"""
    target = np.asarray(target_radius, dtype=np.float64)
    if (target.shape != (65,) or not np.isfinite(target).all() or target[0] < 0 or np.any(np.diff(target) <= 0)):
        raise ValueError("Expected a fixed, increasing 65-point physical major-radius grid in m")
    recorded_order = profile.metadata.get("source_clock_row_order")
    rows, row_order = _diagnostic_clock_rows(profile.time, profile.valid_pairs, profile.metadata["source_path"],
                                             allow_act_clock_reorder=recorded_order is not None)
    if row_order != recorded_order:
        raise ValueError(f"Diagnostic chronological row provenance differs from its native payload: {profile.path}")
    values = np.full((len(rows), len(target)), np.nan)
    interpolated = np.zeros(values.shape, dtype=bool)
    columns = profile.metadata.get("source_field_radius_columns", slice(None))
    for output_index, source_index in enumerate(rows):
        source_radius = profile.radius[source_index] if profile.radius.ndim == 2 else profile.radius[columns]
        indices = np.flatnonzero(np.isfinite(source_radius) & (source_radius >= 0))
        if not len(indices):
            continue
        indices = indices[np.argsort(source_radius[indices], kind="stable")]
        radii = source_radius[indices]
        repeated = np.diff(radii) == 0
        unique = ~(np.r_[False, repeated] | np.r_[repeated, False])
        good = profile.valid_pairs[source_index, columns][indices] & unique
        right = np.searchsorted(radii, target, side="left")
        left = np.maximum(right - 1, 0)
        high = np.minimum(right, len(radii) - 1)
        exact = (radii[high] == target) & good[high]
        between = ((right > 0) & (right < len(radii)) & (target > radii[left]) & (target < radii[high])
                   & good[left] & good[high] & (abs(indices[left] - indices[high]) == 1))
        source = profile.values[source_index, columns][indices]
        values[output_index, exact] = source[high[exact]]
        lo, hi = left[between], high[between]
        weight = (target[between] - radii[lo]) / (radii[hi] - radii[lo])
        values[output_index, between] = source[lo] + weight * (source[hi] - source[lo])
        interpolated[output_index, between] = True
    supported = np.isfinite(values).any(axis=1)
    if not supported.any():
        raise ValueError(f"No actual measured pairs overlap the fixed radial grid: {profile.path}")
    rows = rows[supported]
    metadata = {**profile.metadata, "sparse": True, "source_valid_snapshot_rows": rows.tolist(),
                "source_native_frames": len(profile.time), "source_radius_support": "framewise_native_measured_pairs",
                "spatial_resampling": "linear_between_adjacent_valid_native_radius_samples"}
    signal = Signal(path=profile.path, time=np.asarray(profile.time[rows], dtype=np.float64) * metadata["source_time_to_seconds"],
                    values=values[supported], time_path=metadata["source_time_path"], unit=profile.unit,
                    role=profile.role, kind="profile", axes=("major_radius",), coords={"major_radius": target}, metadata=metadata)
    return signal, interpolated[supported]
