"""Read the native times, fields and coordinates of a FAIR-MAST/TokaMark shot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import zarr
from zarr.errors import BaseZarrError

from a100_data_types import Shot, Signal
from a100_resampling import sample_lcfs


_EXPECTED = {
    "magnetics": ("ip", "flux_loop_flux"),
    "pf_active": ("coil_current", "coil_voltage"),
    "equilibrium": ("psi", "lcfs_r", "lcfs_z"),
    "summary": ("power_radiated",),
    "thomson_scattering": ("t_e", "n_e"),
    "charge_exchange": ("t_i", "v_i"),
}
_IDS_PATHS = {
    "magnetics/ip": "magnetics/ip[]/data",
    "magnetics/flux_loop_flux": "magnetics/flux_loop[]/flux/data",
    "pf_active/coil_current": "pf_active/coil[]/current/data",
    "pf_active/solenoid_current": "pf_active/coil[]/current/data",
    "interferometer/n_e_line": "interferometer/channel[]/n_e_line/data",
    "summary/ip": "summary/global_quantities/ip/value",
    "summary/line_average_n_e": "summary/line_average/n_e/value",
    "summary/power_radiated": "summary/global_quantities/power_radiated/value",
    "thomson_scattering/t_e": "thomson_scattering/channel[]/t_e/data",
    "thomson_scattering/n_e": "thomson_scattering/channel[]/n_e/data",
    "charge_exchange/t_i": "charge_exchange/channel[]/ion[]/t_i/data",
    "equilibrium/psi": "equilibrium/time_slice[]/profiles_2d[]/psi",
    "equilibrium/j_phi": "equilibrium/time_slice[]/profiles_2d[]/j_phi",
    "equilibrium/magnetic_axis_r": "equilibrium/time_slice[]/global_quantities/magnetic_axis/r",
    "equilibrium/magnetic_axis_z": "equilibrium/time_slice[]/global_quantities/magnetic_axis/z",
    "equilibrium/minor_radius": "equilibrium/time_slice[]/boundary/minor_radius",
    "equilibrium/elongation": "equilibrium/time_slice[]/boundary/elongation",
    "equilibrium/triangularity_lower": "equilibrium/time_slice[]/boundary/triangularity_lower",
    "equilibrium/triangularity_upper": "equilibrium/time_slice[]/boundary/triangularity_upper",
    "equilibrium/x_point_r": "equilibrium/time_slice[]/contour_tree/node[]/r",
    "equilibrium/x_point_z": "equilibrium/time_slice[]/contour_tree/node[]/z",
    "equilibrium/q": "equilibrium/time_slice[]/profiles_1d/q",
    "equilibrium/q_axis": "equilibrium/time_slice[]/global_quantities/q_axis",
    "equilibrium/q95": "equilibrium/time_slice[]/global_quantities/q_95",
    "equilibrium/beta_pol": "equilibrium/time_slice[]/global_quantities/beta_pol",
    "equilibrium/beta_tor": "equilibrium/time_slice[]/global_quantities/beta_tor",
}
_TIME_SCALE = {
    "": 1.0,
    "s": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "µs": 1e-6,
    "μs": 1e-6,
    "ns": 1e-9,
}


def _array_metadata(path: Path) -> tuple[tuple[str, ...], dict] | None:
    v3 = path / "zarr.json"
    v2 = path / ".zarray"
    if v3.is_file():
        record = json.loads(v3.read_text(encoding="utf-8"))
        if record.get("node_type") != "array":
            return None
        attrs = record.get("attributes", {})
        dims = attrs.get("_ARRAY_DIMENSIONS") or record.get("dimension_names") or ()
    elif v2.is_file():
        attributes = path / ".zattrs"
        attrs = json.loads(attributes.read_text(encoding="utf-8")) if attributes.is_file() else {}
        dims = attrs.get("_ARRAY_DIMENSIONS") or ()
    else:
        return None
    return tuple(dims), attrs


def _has_payload(path: Path) -> bool:
    """Recognize materialized v2 and v3 chunks without trusting consolidation."""
    for entry in path.iterdir():
        if entry.name.startswith(".") or entry.name == "zarr.json":
            continue
        if entry.is_file() or (entry.is_dir() and _has_payload(entry)):
            return True
    return False


def _read_array(path: Path) -> np.ndarray:
    if not _has_payload(path):
        raise ValueError("no materialized Zarr chunks")
    array = zarr.open_array(path, mode="r")
    values = np.asarray(array[...])
    if values.dtype.kind == "O":
        if not all(isinstance(x, (str, bytes)) for x in values.flat):
            raise ValueError("unsupported object coordinate")
    if values.dtype.kind in "OST":
        values = np.asarray(values.tolist(), dtype=str)
    return values


def _ids_path(group: str, name: str) -> str | None:
    if group == "magnetics" and name.startswith(("b_field_pol_probe_", "b_field_tor_probe_")):
        if name.endswith(("_field", "_voltage")):
            ids_probe = "b_field_pol_probe" if name.startswith("b_field_pol_probe_") else "b_field_phi_probe"
            return f"magnetics/{ids_probe}[]/{name.rsplit('_', 1)[-1]}/data"
    return _IDS_PATHS.get(f"{group}/{name}")


def _classify(group: str, name: str, axes: tuple[str, ...], attrs: dict) -> tuple[str, str]:
    label = str(attrs.get("label", "")).lower()
    uda_name = str(attrs.get("uda_name", "")).upper()
    if group == "equilibrium":
        kind = "psi" if name == "psi" else "profile" if axes else "equilibrium"
        return "reconstructed", kind
    if group in {"thomson_scattering", "charge_exchange"} and axes:
        role = "derived" if name == "p_e" else "diagnostic"
        return role, "profile"
    if group == "pulse_schedule" or "target" in name or "pcs target" in label:
        return "reference", "wave"
    if "fpcommand" in label or "/xdc/pf/f/" in label or uda_name.startswith("XDC_PF_F_"):
        return "command", "wave"
    if group == "pf_active":
        return "source_native" if name == "coil_voltage" else "readback", "wave"
    return ("derived" if group == "summary" else "diagnostic"), "wave"


def _matched_geometry(name: str, axes: tuple[str, ...], coords: dict, read) -> dict:
    if len(axes) != 1 or axes[0] not in coords or coords[axes[0]].dtype.kind not in "SU":
        return {}
    stem = name
    if name.endswith(("_field", "_voltage", "_flux")):
        stem = name.rsplit("_", 1)[0]
    geometry_names = read(f"{stem}_geometry_channel")
    if geometry_names is None or geometry_names.ndim != 1:
        return {}
    ids = [str(value).strip().casefold() for value in geometry_names]
    if len(set(ids)) != len(ids):
        return {}
    index = {channel: position for position, channel in enumerate(ids)}
    indices = np.array([index.get(str(value).strip().casefold(), -1) for value in coords[axes[0]]])
    if not np.any(indices >= 0):
        return {}
    result = {}
    for source_name, output_name in (
        ("r", "R"), ("z", "Z"), ("phi", "phi"), ("phi_1", "phi_1"), ("phi_2", "phi_2"),
        ("origin_r", "origin_R"), ("origin_z", "origin_Z"),
        ("endpoint_r", "endpoint_R"), ("endpoint_z", "endpoint_Z"),
    ):
        geometry = read(f"{stem}_{source_name}")
        if geometry is not None and geometry.dtype.kind in "iuf" and geometry.shape == geometry_names.shape:
            matched = np.full(len(indices), np.nan)
            known = indices >= 0
            matched[known] = geometry[indices[known]]
            result[output_name] = matched
    return result


def _read_group(path: Path, skipped: list[str]) -> list[Signal]:
    arrays = {}
    for entry in sorted(path.iterdir()):
        if not entry.is_dir():
            continue
        try:
            meta = _array_metadata(entry)
        except (OSError, ValueError) as exc:
            skipped.append(f"{path.name}/{entry.name}: {exc}")
            continue
        if meta is not None:
            arrays[entry.name] = meta
    for name in _EXPECTED.get(path.name, ()):
        if name not in arrays:
            skipped.append(f"{path.name}/{name}: source array absent")

    coordinate_cache = {}

    def read_coord(name):
        if name in arrays and name not in coordinate_cache:
            try:
                coordinate_cache[name] = _read_array(path / name)
            except (OSError, ValueError, TypeError, RuntimeError, BaseZarrError) as exc:
                skipped.append(f"{path.name}/{name}: {exc}")
                coordinate_cache[name] = None
        return coordinate_cache.get(name)

    signals = []
    for name, (dims, attrs) in arrays.items():
        if name in dims or not dims:
            continue
        time_dims = [dim for dim in dims if isinstance(dim, str) and (dim == "time" or dim.startswith("time_"))]
        if len(time_dims) != 1:
            continue
        time_dim = time_dims[0]
        full_path = f"{path.name}/{name}"
        time_path = f"{path.name}/{time_dim}"
        try:
            native_time = read_coord(time_dim)
            if native_time is None or native_time.ndim != 1:
                raise ValueError(f"missing or unsupported time coordinate {time_path}")
            unit = str(attrs.get("units") or "").strip()
            time_unit = str(arrays[time_dim][1].get("units") or "").strip()
            scale = _TIME_SCALE.get(time_unit.casefold())
            if scale is None:
                raise ValueError(f"unsupported time unit {time_unit!r}")
            time = np.asarray(native_time, dtype=np.float64) * scale
            values = _read_array(path / name)
            if values.dtype.kind not in "biuf" or values.ndim != len(dims):
                raise ValueError("unsupported value dtype or rank")
            values = np.moveaxis(values, dims.index(time_dim), 0)
            if values.shape[0] != len(time) or not len(time):
                raise ValueError(f"length mismatch against {time_path}")
            axes = tuple(dim for dim in dims if dim != time_dim)
            coords = {}
            for axis, length in zip(axes, values.shape[1:]):
                coordinate = read_coord(axis)
                if coordinate is not None and coordinate.shape == (length,):
                    coords[axis] = coordinate
            metadata = {"source_time_unit": time_unit or "s (archive convention)"}
            for key in ("label", "description", "imas", "uda_name", "uda_path", "source", "signal", "signal_name"):
                if isinstance(attrs.get(key), str) and attrs[key]:
                    metadata[f"source_{key}"] = attrs[key]
            role, kind = _classify(path.name, name, axes, attrs)
            if full_path in {"equilibrium/psi", "equilibrium/j_phi"}:
                if set(axes) != {"major_radius", "z"} or not set(axes) <= coords.keys():
                    raise ValueError("missing spatial coordinates for 2D equilibrium field")
                values = np.transpose(values, (0, axes.index("z") + 1, axes.index("major_radius") + 1))
                coords = {"R": coords["major_radius"], "Z": coords["z"]}
                axes = ("Z", "R")
                if kind == "psi":
                    metadata.update(source_cocos=None, target_cocos=17, canonical_conversion="pending")
            elif axes:
                coords.update(_matched_geometry(name, axes, coords, read_coord))
            if not np.isfinite(values).any():
                raise ValueError("no finite values")
            signals.append(Signal(
                path=full_path, time=time, values=values, time_path=time_path,
                unit=unit, role=role, kind=kind, axes=axes, coords=coords,
                ids_path=_ids_path(path.name, name), metadata=metadata,
            ))
        except (OSError, ValueError, TypeError, RuntimeError, BaseZarrError) as exc:
            skipped.append(f"{full_path}: {exc}")
    return signals


def _merge_lcfs(signals: list[Signal], skipped: list[str]) -> list[Signal]:
    by_path = {signal.path: signal for signal in signals}
    r = by_path.get("equilibrium/lcfs_r")
    z = by_path.get("equilibrium/lcfs_z")
    if r is None or z is None:
        return signals
    if r.values.shape != z.values.shape or not np.array_equal(r.time, z.time, equal_nan=True):
        skipped.append("equilibrium/lcfs: source R/Z use incompatible coordinates")
        return signals
    native = np.stack((r.values, z.values), axis=-1)
    contour = np.stack([sample_lcfs(frame) for frame in native])
    remaining = [signal for signal in signals if signal.path not in {r.path, z.path}]
    if not np.isfinite(contour).any():
        skipped.append("equilibrium/lcfs: no usable closed contours")
        return signals
    remaining.append(Signal(
        path="equilibrium/lcfs", time=r.time, values=contour, time_path=r.time_path,
        unit=r.unit, role="reconstructed", kind="profile", axes=("point", "component"),
        coords={"point": np.arange(contour.shape[1]), "component": np.asarray(["R", "Z"])},
        ids_path="equilibrium/time_slice[]/boundary/outline/{r,z}",
        metadata={"source_paths": [r.path, z.path], "spatial_resampling": "closed_outline_arclength"},
    ))
    return remaining


def _read_store(path: Path, shot_id: str) -> Shot:
    if not path.is_dir():
        raise FileNotFoundError(f"MAST source shot absent: {path}")
    groups = sorted(entry for entry in path.iterdir() if entry.is_dir() and not entry.name.startswith("."))
    present = {group.name for group in groups}
    skipped = [f"{name}: source group absent" for name in _EXPECTED if name not in present]
    signals = []
    for group in groups:
        signals.extend(_read_group(group, skipped))
    signals = _merge_lcfs(signals, skipped)
    return Shot(
        device="MAST", shot_id=shot_id, signals=signals, skipped=skipped,
        metadata={"source_store": str(path), "source_cocos": None, "target_cocos": 17,
                  "static_geometry_sources": [str(path / name) for name in ("wall", "pf_active", "pf_passive", "magnetics") if name in present]},
    )


def read_mast(root: Path, shot_id: str) -> Shot:
    """Read a mounted TokaMark shot, using individual stores as the authority."""
    return _read_store(root / "MAST" / "tokamark_v1" / f"{shot_id}.zarr", shot_id)
