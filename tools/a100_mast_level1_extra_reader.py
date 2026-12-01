"""读取 FAIR-MAST Level 1 中有原生坐标的补充 EFM 剖面。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from zarr.errors import BaseZarrError

from a100_data_types import Signal
from a100_mast_level1_profiles import _read_array


PROFILE_IDS = "equilibrium/time_slice[]/profiles_1d"
RADIAL_AXES = {"psi_norm", "normalizedpsi"}
TIME_SCALES = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "μs": 1e-6}
LEGACY_FFPRIME_UNIT = "m^2-T^2-rad/"
LEGACY_FFPRIME_AXES = ("time", "normalizedpsi")
FFPRIME_INTERIOR = (0.05, 0.90)
FFPRIME_RELATIVE_TOLERANCE = 0.01


@dataclass(frozen=True)
class Profile:
    uda_name: str
    quantity: str
    source_units: tuple[str, ...]
    derivative_of: str | None = None


EFM_EXTRA_FIELDS = {
    "ppsi_c": Profile("EFM_P(PSI)_(C)", "pressure", ("pa",)),
    "fpsi_c": Profile("EFM_F(PSI)_(C)", "f", ("t-m", "t*m", "t·m", "tm")),
    "pprime": Profile("EFM_PPRIME", "dpressure_dpsi", ("pa-rad/wb", "pa*rad/wb", "pa·rad/wb"), "pressure"),
    "ffprime": Profile("EFM_FFPRIME", "f_df_dpsi", ("t-rad", "t*rad", "t·rad"), "f_squared_over_2"),
}
EFM_ROTATION_CANDIDATES = {
    "pwpsi_c": Profile("EFM_PW(PSI)_(C)", "rotational_pressure", ("pa",)),
    "pprimew": Profile("EFM_PPRIMEW", "rotational_dpressure_dpsi",
                       ("pa-ra/wb", "pa-rad/wb", "pa*rad/wb"), "rotational_pressure"),
}
EFM_SCALAR_FIELDS = {
    "q_90": ("EFM_Q_90", "q90", ("", "1"), 1.0),
    "betat": ("EFM_BETAT", "beta_tor", ("%",), 0.01),
}


def _axis(group, name, cache):
    if name not in cache:
        attrs, source = _read_array(group / name)
        if source.ndim != 1 or tuple(attrs.get("_ARRAY_DIMENSIONS", ())) != (name,):
            raise ValueError(f"Source coordinate {name} has an incompatible dimension")
        values = np.asarray(source, dtype=np.float64)
        if not len(values) or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
            raise ValueError(f"Source coordinate {name} is empty, nonfinite or not strictly increasing")
        cache[name] = values, str(attrs.get("units") or "").strip()
    return cache[name]


def _source(group, name, uda_name, shot_id):
    attrs, values = _read_array(group / name)
    source_path = f"efm/{name}"
    if (attrs.get("uda_name") != uda_name or str(attrs.get("shot_id")) != shot_id
            or attrs.get("name", source_path) != source_path):
        raise ValueError("Source UDA identity, path or shot ID does not match")
    return attrs, values


def _clock(group, name, cache):
    if not isinstance(name, str) or not (name == "time" or name.startswith("time_")):
        raise ValueError(f"Unrecognized EFM clock: {name!r}")
    time, unit = _axis(group, name, cache)
    scale = TIME_SCALES.get(unit.casefold())
    if scale is None:
        raise ValueError(f"Unsupported EFM clock unit: {unit!r}")
    return time * scale, unit


def _provenance(group, name, attrs, shot_id, unit, time_path, time_unit):
    metadata = {"source_store": str(group.parent), "source_scope": "fair_mast_level1_efm", "source_path": f"efm/{name}",
                "source_shot_id": shot_id, "source_uda_name": attrs["uda_name"], "source_unit": unit,
                "source_time_path": time_path, "source_time_unit": time_unit}
    for key in ("label", "description", "mds_name", "uuid", "version"):
        if attrs.get(key) is not None:
            metadata[f"source_{key}"] = attrs[key]
    return metadata


def _unit_key(unit):
    return "".join(unit.casefold().split())


def _legacy_ffprime_evidence(group, shot_id, axes, coordinate, values):
    if axes != LEGACY_FFPRIME_AXES:
        raise ValueError(f"Legacy FFprime units require native axes {LEGACY_FFPRIME_AXES}")
    f_spec = EFM_EXTRA_FIELDS["fpsi_c"]
    f_attrs, native_f = _source(group, "fpsi_c", f_spec.uda_name, shot_id)
    if (tuple(f_attrs.get("_ARRAY_DIMENSIONS", ())) != axes or native_f.shape != values.shape
            or _unit_key(str(f_attrs.get("units") or "")) not in f_spec.source_units):
        raise ValueError("Legacy FFprime requires the same native F grid and T·m units")
    flux, units = {}, {}
    for name, uda_name in (("psi_axis", "EFM_PSI_AXIS"), ("psi_boundary", "EFM_PSI_BOUNDARY")):
        attrs, source = _source(group, name, uda_name, shot_id)
        unit = str(attrs.get("units") or "").strip()
        if (tuple(attrs.get("_ARRAY_DIMENSIONS", ())) != (axes[0],) or source.shape != (values.shape[0],)
                or _unit_key(unit) != "wb/rad"):
            raise ValueError(f"Legacy FFprime requires {name} on the same clock in Wb/rad")
        flux[name], units[name] = source.astype(np.float64), unit

    # 在原生坐标上检验 d(F²/2)/dψ，保留 ψ_boundary − ψ_axis 的符号。
    span = flux["psi_boundary"] - flux["psi_axis"]
    midpoint = (coordinate[1:] + coordinate[:-1]) * 0.5
    interior = (midpoint >= FFPRIME_INTERIOR[0]) & (midpoint <= FFPRIME_INTERIOR[1])
    min_intervals = max(16, int(np.ceil(np.count_nonzero(interior) * 0.8)))
    f, ffprime = native_f.astype(np.float64), values.astype(np.float64)
    nonzero = (np.isfinite(ffprime) & (ffprime != 0)).any(axis=1)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        implied = np.diff(f * f * 0.5, axis=1) / (span[:, None] * np.diff(coordinate)[None, :])
        reported = (ffprime[:, 1:] + ffprime[:, :-1]) * 0.5
    valid = (np.isfinite(implied) & np.isfinite(reported) & interior[None, :]
             & np.isfinite(span[:, None]) & (np.abs(span[:, None]) > 1e-7))
    covered = valid.sum(axis=1) >= min_intervals
    observed, expected = np.where(valid, implied, 0.), np.where(valid, reported, 0.)
    expected_norm = np.linalg.norm(expected, axis=1)
    observed_norm = np.linalg.norm(observed, axis=1)
    inconsistent = covered & ~nonzero & (observed_norm > 1e-6)
    supported = nonzero & covered & np.isfinite(expected_norm) & (expected_norm > 1e-6)
    count = int(supported.sum())
    if count < 3 or np.any(nonzero & ~supported) or np.any(inconsistent):
        raise ValueError(f"Legacy FFprime unit lacks consistent nonzero native closure on all supported frames "
                         f"({count} checked of {int(nonzero.sum())} nonzero frames)")
    residual = np.linalg.norm((observed - expected)[supported], axis=1) / expected_norm[supported]
    scale = np.sum(observed[supported] * expected[supported], axis=1) / expected_norm[supported] ** 2
    if (not np.isfinite(residual).all() or not np.isfinite(scale).all()
            or np.any(residual > FFPRIME_RELATIVE_TOLERANCE)
            or np.any(np.abs(scale - 1) > FFPRIME_RELATIVE_TOLERANCE)):
        raise ValueError(f"Legacy FFprime signed native Wb/rad closure fails (max relative L2 error {residual.max():.6g})")
    return {
        "method": "same_shot_signed_flux_f_squared_interval_closure_v1",
        "source_unit": LEGACY_FFPRIME_UNIT, "resolved_native_unit": "T-rad", "numeric_scale": 1.0,
        "source_paths": ["efm/fpsi_c", "efm/psi_axis", "efm/psi_boundary"],
        "source_f_unit": str(f_attrs["units"]), "source_flux_units": units,
        "formula": "delta(F^2/2)/((psi_boundary-psi_axis)*delta(psi_norm))",
        "comparison": "trapezoidal_average_of_raw_ffprime",
        "normalized_flux_midpoint_range": list(FFPRIME_INTERIOR), "minimum_intervals_per_frame": min_intervals,
        "checked_frames": count, "negative_flux_span_frames": int((span[supported] < 0).sum()),
        "signed_scale_range": [float(scale.min()), float(scale.max())],
        "max_relative_l2_error": float(residual.max()), "relative_tolerance": FFPRIME_RELATIVE_TOLERANCE,
    }


def _profile(group, name, spec, shot_id, cache, *, rotation):
    attrs, source = _source(group, name, spec.uda_name, shot_id)
    axes = tuple(attrs.get("_ARRAY_DIMENSIONS", ()))
    radial_axes = RADIAL_AXES.intersection(axes)
    if source.ndim != 2 or len(axes) != 2 or len(radial_axes) != 1:
        raise ValueError(f"Unrecognized EFM profile axes: {axes}")
    radial_axis, = radial_axes
    radial_index = axes.index(radial_axis)
    time_axis = axes[1 - radial_index]
    time, time_unit = _clock(group, time_axis, cache)
    coordinate, radial_unit = _axis(group, radial_axis, cache)
    if radial_unit not in {"", "1"}:
        raise ValueError(f"Unsupported normalized-flux unit: {radial_unit!r}")
    if len(coordinate) < 2 or coordinate[0] < 0 or coordinate[-1] > 1:
        raise ValueError("Normalized poloidal flux coordinates fall outside [0, 1]")
    values = np.moveaxis(source, radial_index, 1)
    if values.shape != (len(time), len(coordinate)):
        raise ValueError("Profile dimensions do not match its native clock and radial axis")
    unit = str(attrs.get("units") or "").strip()
    legacy = None
    if name == "ffprime" and unit == LEGACY_FFPRIME_UNIT:
        legacy = _legacy_ffprime_evidence(group, shot_id, axes, coordinate, values)
    elif _unit_key(unit) not in spec.source_units:
        raise ValueError(f"Unexpected native units for {spec.uda_name}: {unit!r}")
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("No finite source values")
    ids = None if rotation else f"{PROFILE_IDS}/{spec.quantity}"
    time_path = f"efm/{time_axis}"
    metadata = _provenance(group, name, attrs, shot_id, unit, time_path, time_unit)
    metadata.update(source_radial_axis=f"efm/{radial_axis}", source_radial_coordinate_kind="normalized_poloidal_flux")
    if legacy is not None:
        metadata["native_unit_evidence"] = legacy
    if spec.quantity == "pressure":
        metadata["mapping_status"] = "verified"
    elif spec.derivative_of is not None or spec.quantity == "f":
        metadata.update(mapping_status="pending_cocos", canonical_conversion="pending",
                        source_cocos=None, target_cocos=17, canonical_cocos_confirmed=False)
    if spec.derivative_of is not None:
        coordinate_kind = "pending_source_confirmation" if rotation else "signed_poloidal_flux_per_toroidal_radian"
        metadata.update(native_derivative_quantity=spec.derivative_of,
                        native_derivative_coordinate=coordinate_kind, native_derivative_rescaled=False)
        if not rotation:
            metadata["native_derivative_flux_unit"] = "Wb/rad"
    signal = Signal(path=f"equilibrium/{spec.quantity}", time=time, values=values, time_path=time_path,
                    unit=legacy["resolved_native_unit"] if legacy else unit, role="reconstructed", kind="profile", axes=("psi_norm",),
                    coords={"psi_norm": coordinate}, ids_path=ids, metadata=metadata)
    counts = {"native_frames": len(time), "radial_points": len(coordinate),
              "finite_frames": int(np.count_nonzero(finite.any(axis=1))), "finite_points": int(finite.sum()),
              "nonzero_finite_points": int(np.count_nonzero(finite & (values != 0)))}
    return signal, counts


def _scalar(group, name, spec, shot_id, cache):
    uda_name, quantity, source_units, scale = spec
    attrs, native = _source(group, name, uda_name, shot_id)
    axes = tuple(attrs.get("_ARRAY_DIMENSIONS", ()))
    if native.ndim != 1 or len(axes) != 1:
        raise ValueError(f"Unrecognized EFM scalar axes: {axes}")
    time_axis, = axes
    time, time_unit = _clock(group, time_axis, cache)
    if native.shape != time.shape:
        raise ValueError("Scalar dimensions do not match the native clock")
    unit = str(attrs.get("units") or "").strip()
    if unit not in source_units:
        raise ValueError(f"Unexpected native units for {uda_name}: {unit!r}")
    finite = np.isfinite(native)
    if not finite.any():
        raise ValueError("No finite source values")
    time_path = f"efm/{time_axis}"
    metadata = _provenance(group, name, attrs, shot_id, unit, time_path, time_unit)
    ids = None
    if quantity == "beta_tor":
        ids = "equilibrium/time_slice[]/global_quantities/beta_tor"
        metadata.update(mapping_status="verified", scale=scale,
                        source_unit_conversion={"source_unit": unit, "target_unit": "1", "scale": scale})
    else:
        metadata.update(mapping_status="pending_cocos", source_cocos=None, target_cocos=17, canonical_conversion="pending",
                        normalized_poloidal_flux=0.9)
    signal = Signal(path=f"equilibrium/{quantity}", time=time, values=native * scale if scale != 1 else native,
                    time_path=time_path, unit="1", role="reconstructed", kind="equilibrium", ids_path=ids,
                    metadata=metadata)
    count = int(finite.sum())
    return signal, {"native_frames": len(time), "finite_frames": count, "finite_points": count,
                    "nonzero_finite_points": int(np.count_nonzero(finite & (native != 0)))}


def read_mast_level1_efm_extras(level1_root: Path, shot_id: str) -> tuple[list[Signal], dict]:
    """返回同炮有效剖面及逐字段来源、缺失和全零记录。"""
    shot_id = str(shot_id)
    if not shot_id.isascii() or not shot_id.isdecimal():
        raise ValueError("MAST source shot ID must be numeric")
    group = level1_root / f"{shot_id}.zarr" / "efm"
    cache, records, signals = {}, {}, []
    for name, spec in {**EFM_EXTRA_FIELDS, **EFM_ROTATION_CANDIDATES, **EFM_SCALAR_FIELDS}.items():
        rotation = name in EFM_ROTATION_CANDIDATES
        scalar = name in EFM_SCALAR_FIELDS
        source_path = f"efm/{name}"
        record = {"source_uda_name": spec[0] if scalar else spec.uda_name,
                  "family": "rotation" if rotation else "equilibrium"}
        records[source_path] = record
        path = group / name
        if not ((path / ".zarray").is_file() or (path / "zarr.json").is_file()):
            record["status"] = "source_absent"
            continue
        try:
            if scalar:
                signal, counts = _scalar(group, name, spec, shot_id, cache)
            else:
                signal, counts = _profile(group, name, spec, shot_id, cache, rotation=rotation)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, BaseZarrError) as error:
            record.update(status="source_invalid", reason=str(error))
            continue
        all_zero = counts["nonzero_finite_points"] == 0
        included = not (rotation and all_zero)
        record.update(counts, source_time_path=signal.time_path, source_unit=signal.metadata["source_unit"],
                      status="all_zero" if all_zero else "available", included=included)
        if not scalar:
            record["source_radial_axis"] = signal.metadata["source_radial_axis"]
        if "native_unit_evidence" in signal.metadata:
            record["native_unit_evidence"] = signal.metadata["native_unit_evidence"]
        if included:
            signals.append(signal)
    return signals, {"schema": 1, "shot_id": shot_id, "source_store": str(group.parent), "fields": records}
