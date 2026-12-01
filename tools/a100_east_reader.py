"""Read EAST pilot records on the source archives' native clocks."""

import re
from pathlib import Path

import h5py
import numpy as np

from a100_data_types import Shot, Signal
from a100_resampling import sample_lcfs


_WAVE = "EAST_lastest_data"
_EFIT = "EFIT_lastest_data"
_ARCHIVES = (
    _EFIT,
    _WAVE,
    "EAST2nd",
    "USTC/PCSFASTDiag",
    "USTC/USTCMisNodes",
    "USTC/GASDiag",
    "USTC/USTCMisShots",
    "2026_3_24_new/Da",
    "Da",
)
_GLOBAL = "equilibrium/time_slice[]/global_quantities"
_BOUNDARY = "equilibrium/time_slice[]/boundary"
_PROFILE = "equilibrium/time_slice[]/profiles_1d"
_EFIT_FIELDS = {
    "AMINOR": (f"{_BOUNDARY}/minor_radius", "m"),
    "BETAN": (f"{_GLOBAL}/beta_tor_norm", ""),
    "BETAP": (f"{_GLOBAL}/beta_pol", ""),
    "BETAT": (f"{_GLOBAL}/beta_tor", ""),
    "EFIT_MFILE:CPASMA": (f"{_GLOBAL}/ip", "A"),
    "EFIT_MFILE:PLASMA": ("magnetics/ip[]/data", "A"),
    "FFPRIM": (f"{_PROFILE}/f_df_dpsi", ""),
    "FPOL": (f"{_PROFILE}/f", ""),
    "KAPPA": (f"{_BOUNDARY}/elongation", "1"),
    "PPRIME": (f"{_PROFILE}/dpressure_dpsi", ""),
    "PRES": (f"{_PROFILE}/pressure", ""),
    "Q0": (f"{_GLOBAL}/q_axis", "1"),
    "Q95": (f"{_GLOBAL}/q_95", "1"),
    "QPSI": (f"{_PROFILE}/q", "1"),
    "RMAXIS": (f"{_GLOBAL}/magnetic_axis/r", "m"),
    "SSIBRY": (f"{_BOUNDARY}/psi", "Wb/rad"),
    "SSIMAG": (f"{_GLOBAL}/psi_magnetic_axis", "Wb/rad"),
    "TRIBOT": (f"{_BOUNDARY}/triangularity_lower", "1"),
    "TRITOP": (f"{_BOUNDARY}/triangularity_upper", "1"),
    "ZMAXIS": (f"{_GLOBAL}/magnetic_axis/z", "m"),
}
_EFIT_PROFILES = {"FFPRIM", "FPOL", "PPRIME", "PRES", "QPSI"}
_X_POINT = re.compile(r"([RZ])XPT\d+")
_DUPLICATE_CANDIDATES = {
    "BETAN", "BETAP", "BETAT", "GAPBOT", "GAPIN", "GAPOUT", "GAPTOP", "KAPPA",
    "LI", "Q0", "Q95", "WMHD", "RXPT1", "RXPT2", "ZXPT1", "ZXPT2", "AMINOR",
    "BMINOR", "ELONG", "RSURF", "SQLI", "SQLO", "SQUI", "SQUO", "TRIL", "TRIU", "ZSURF",
}
_TIME_KEY = re.compile(r"^(?:atime|gtime|time(?:_.*)?|.*_time)$", re.IGNORECASE)
_TIME_SCALES = {"": 1.0, "s": 1.0, "sec": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


def _text_attr(dataset: h5py.Dataset, *keys: str) -> str:
    for key in keys:
        value = dataset.attrs.get(key)
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace").strip()
        if isinstance(value, str):
            return value.strip()
    return ""


def _clock_defaults(archive: str, key: str) -> tuple[str, ...]:
    if archive == _EFIT:
        return ("GTIME", "ATIME", "TIME")
    if archive == "EAST2nd":
        if key.endswith("_interp"):
            return ("time_interp",)
        if key.endswith("_valid"):
            return ("time_valid",)
    return ("time", "TIME")


def _find_clock(dataset: h5py.Dataset, archive: str):
    """Prefer explicit HDF5 dimensions and field clocks over archive defaults."""
    for axis, dim in enumerate(dataset.dims):
        for _, coordinate in dim.items():
            if _TIME_KEY.fullmatch(coordinate.name.rsplit("/", 1)[-1]):
                if coordinate.shape == (dataset.shape[axis],):
                    return coordinate, axis
    key = dataset.name.rsplit("/", 1)[-1]
    explicit = _text_attr(dataset, "time_path", "time_dataset", "time_coordinate", "time")
    for name in (explicit, f"{key}_time", f"time_{key}"):
        if not name:
            continue
        coordinate = dataset.parent.get(name)
        if coordinate is None:
            coordinate = dataset.file.get(name)
        if isinstance(coordinate, h5py.Dataset) and coordinate.ndim == 1:
            axes = [axis for axis, size in enumerate(dataset.shape) if size == coordinate.shape[0]]
            if axes:
                return coordinate, axes[0]
        if name == explicit:
            return None
    for name in _clock_defaults(archive, key):
        coordinate = dataset.parent.get(name)
        if coordinate is None:
            coordinate = dataset.file.get(name)
        if isinstance(coordinate, h5py.Dataset) and coordinate.shape == (dataset.shape[0],):
            return coordinate, 0
    return None


def _read_values(dataset: h5py.Dataset, axis: int) -> np.ndarray:
    values = np.moveaxis(dataset[()], axis, 0)
    for key in ("_FillValue", "missing_value"):
        if key in dataset.attrs:
            sentinels = np.asarray(dataset.attrs[key]).reshape(-1)
            if sentinels.dtype.kind in "iuf":
                values = np.where(np.isin(values, sentinels), np.nan, values)
    return values


def _radial_grid(file: h5py.File, size: int) -> tuple[str, np.ndarray]:
    for key in ("psi_norm", "PSIN", "PSI_N"):
        if key in file and file[key].shape == (size,):
            return "psi_norm", file[key][()]
    # The archived gEQDSK profiles use uniform normalized flux when their Q95
    # field agrees with the QPSI trace at psi_norm = 0.95.
    if all(isinstance(file.get(key), h5py.Dataset) and file[key].shape is not None
           for key in ("QPSI", "Q95")):
        q, q95 = file["QPSI"][()], file["Q95"][()]
        if q.ndim == 2 and q.shape[1] == size and q95.shape == (q.shape[0],):
            grid = np.linspace(0, 1, size)
            at_95 = np.array([np.interp(0.95, grid, row) for row in q])
            valid = np.isfinite(at_95) & np.isfinite(q95) & (np.abs(q95) > 1e-6)
            if np.any(valid) and np.median(np.abs(at_95[valid] / q95[valid] - 1)) < 0.03:
                return "psi_norm", grid
    return "radial_index", np.arange(size)


def _equilibrium_signal(dataset: h5py.Dataset, values: np.ndarray, metadata: dict):
    key = dataset.name.rsplit("/", 1)[-1]
    file = dataset.file
    ids_path, inferred_unit = _EFIT_FIELDS.get(key, (None, ""))
    unit = _text_attr(dataset, "units", "unit") or inferred_unit
    role = "diagnostic" if key == "EFIT_MFILE:PLASMA" else "reconstructed"
    metadata["source_cocos"] = None
    axes = tuple(f"axis_{i}" for i in range(1, values.ndim))
    coords = {}
    kind = "equilibrium"
    if key == "PSIRZ":
        r, z = (file.get(name) for name in ("R", "Z"))
        if not all(isinstance(a, h5py.Dataset) and a.ndim == 1 for a in (r, z)):
            raise ValueError("PSIRZ requires R and Z coordinates")
        coords = {"R": r[()], "Z": z[()]}
        if values.ndim != 3:
            raise ValueError("PSIRZ requires time and two spatial axes")
        if values.shape[1:] != (len(z), len(r)):
            if values.shape[1:] != (len(r), len(z)):
                raise ValueError("PSIRZ spatial axes do not match R and Z")
            values = values.transpose(0, 2, 1)
            metadata["source_spatial_axes"] = ["R", "Z"]
        else:
            metadata["source_spatial_axes"] = ["Z", "R"]
        metadata["source_convention_evidence"] = "EAST EFIT 100000 axis/boundary and Ampere audit"
        return values, "psi", ("Z", "R"), coords, "equilibrium/time_slice[]/profiles_2d[]/psi", unit or "Wb/rad", role
    if key == "BDRY":
        if values.ndim != 3 or values.shape[2] != 2:
            raise ValueError("BDRY requires [time,point,(R,Z)]")
        counts = file.get("NBDRY")
        if not isinstance(counts, h5py.Dataset) or counts.shape != (len(values),):
            raise ValueError("BDRY requires a per-frame NBDRY count")
        count_data = counts[()]
        metadata["source_point_count_path"] = f"{_EFIT}/NBDRY"
        metadata["source_point_counts"] = count_data.tolist()
        outlines = []
        for row, count in zip(values, count_data):
            outlines.append(sample_lcfs(row[:int(count)]) if np.isfinite(count) and 3 <= count <= len(row) else np.full((32, 2), np.nan))
        return np.stack(outlines), "profile", ("boundary_point", "coordinate"), {"coordinate": np.array(["R", "Z"])}, f"{_BOUNDARY}/outline", unit or "m", role
    match = _X_POINT.fullmatch(key)
    if match:
        # This documented source sentinel is an absent coordinate.
        values = np.where(np.isclose(values, -9.99, rtol=0, atol=1e-6), np.nan, values)
        ids_path = f"equilibrium/time_slice[]/contour_tree/node[]/{match.group(1).lower()}"
        unit = unit or "m"
    if key in _EFIT_PROFILES and values.ndim == 2:
        axis_name, radial = _radial_grid(file, values.shape[1])
        kind, axes, coords = "profile", (axis_name,), {axis_name: radial}
        if axis_name == "radial_index":
            metadata["mapping_status"] = "pending_radial_coordinate"
            metadata["candidate_ids_path"] = ids_path
            ids_path = None
    elif values.ndim > 1:
        # Diagnostics arrays in the EFIT archive are reconstructor values,
        # constraints, or weights. Preserve source IDs and column ordering.
        kind = "profile"
    return values, kind, axes, coords, ids_path, unit, role


def _wave_identity(archive: str, key: str) -> tuple[str | None, str, str, str]:
    if key == "PCRL01":
        return "magnetics/ip[]/data", "A", "diagnostic", "wave"
    if re.fullmatch(r"PCPF(?:[1-8]|1[1-4])", key):
        return "pulse_schedule/pf_active/supply[]/current/reference", "A", "command", "command"
    if re.fullmatch(r"pcbp[lv]\d+t", key, re.IGNORECASE):
        return "magnetics/b_field_pol_probe[]/field/data", "", "diagnostic", "wave"
    if re.fullmatch(r"pcfl\d+", key, re.IGNORECASE):
        return "magnetics/flux_loop[]/flux/data", "", "diagnostic", "wave"
    if archive.endswith("PCSFASTDiag") and key in {"BTEBETAN", "BTEBETAP", "BTEBETAT", "BTELI", "DPSQ95", "PFSAMINOR", "PFSWMHD", "lmsr", "lmsz", "lmsrx1", "lmsrx2", "lmszx1", "lmszx2"}:
        return None, "", "reconstructed", "wave"
    return None, "", "source_native", "wave"


def _remove_duplicate_overlap(values, time, reference_values, reference_time):
    if values.ndim != 1 or len(reference_time) < 2 or np.any(np.diff(reference_time) <= 0):
        return values, False
    overlap = (time >= reference_time[0]) & (time <= reference_time[-1])
    if np.count_nonzero(overlap) < 2:
        return values, False
    predicted = np.interp(time[overlap], reference_time, reference_values)
    observed = values[overlap]
    if not np.any(np.isfinite(observed)) or not np.allclose(predicted, observed, rtol=2e-5, atol=2e-6, equal_nan=True):
        return values, False
    outside = ~overlap & np.isfinite(values)
    outside &= ~np.isclose(values, 0) & ~np.isclose(values, -9.99)
    outside &= ~np.isclose(values, reference_values[0]) & ~np.isclose(values, reference_values[-1])
    if not np.any(outside):
        return None, True
    return np.where(outside, values, np.nan), True


def _read_archive(file: h5py.File, archive: str, shot: Shot, references: dict) -> None:
    if archive == _EFIT:
        limiter, count = file.get("LIM"), file.get("LIMITR")
        if (isinstance(limiter, h5py.Dataset) and limiter.shape is not None
                and limiter.ndim == 2 and limiter.shape[1] == 2
                and isinstance(count, h5py.Dataset) and count.shape in {(), (1,)}):
            n = np.asarray(count[()]).item()
            if np.isfinite(n) and 3 <= n <= len(limiter):
                shot.metadata["limiter"] = {"path": f"{archive}/LIM", "axes": ["R", "Z"],
                                             "unit": "m", "outline": limiter[:int(n)].tolist()}
    clocks = {}
    names = []
    file.visititems(lambda name, item: names.append(name) if isinstance(item, h5py.Dataset) else None)
    for name in names:
        key = name.rsplit("/", 1)[-1]
        if _TIME_KEY.fullmatch(key) or key in {"R", "Z", "NBDRY", "LIM", "LIMITR", "shot", "psi_norm", "PSIN", "PSI_N"}:
            continue
        dataset = file[name]
        path = f"{archive}/{name}"
        if dataset.shape is None:
            shot.skipped.append(f"{path}: empty dataset")
            continue
        if dataset.ndim == 0 or dataset.dtype.kind not in "biuf":
            continue
        try:
            linked = _find_clock(dataset, archive)
            if linked is None:
                shot.skipped.append(f"{path}: no associated time coordinate")
                continue
            clock, axis = linked
            time_unit = _text_attr(clock, "units", "unit").lower().replace("µ", "u").replace("μ", "u")
            if time_unit not in _TIME_SCALES:
                shot.skipped.append(f"{path}: unsupported time unit {time_unit!r}")
                continue
            if clock.name not in clocks:
                clocks[clock.name] = np.asarray(clock[()], dtype=np.float64) * _TIME_SCALES[time_unit]
            time = clocks[clock.name]
            values = _read_values(dataset, axis)
            metadata = {"source_file": str(file.filename), "source_time_unit": time_unit or "s"}
            if archive == _EFIT:
                if key.upper() in _DUPLICATE_CANDIDATES and values.ndim == 1:
                    references[key.upper()] = values, time, path
                values, kind, axes, coords, ids_path, unit, role = _equilibrium_signal(dataset, values, metadata)
            else:
                ids_path, fallback_unit, role, kind = _wave_identity(archive, key)
                unit = _text_attr(dataset, "units", "unit") or fallback_unit
                axes = tuple(f"axis_{i}" for i in range(1, values.ndim))
                coords = {}
                if kind == "command":
                    metadata["interpolation"] = "linear"
                if archive == _WAVE and key.upper() in references:
                    ref_values, ref_time, ref_path = references[key.upper()]
                    values, duplicate = _remove_duplicate_overlap(values, time, ref_values, ref_time)
                    if duplicate:
                        shot.metadata["duplicate_relationships"].append({"source": path, "native": ref_path})
                        if values is None:
                            shot.skipped.append(f"{path}: duplicate of {ref_path}")
                            continue
                        metadata["duplicate_overlap_removed_with"] = ref_path
                if _X_POINT.fullmatch(key):
                    values = np.where(np.isclose(values, -9.99, rtol=0, atol=1e-6), np.nan, values)
            shot.signals.append(Signal(path, time, values, f"{archive}{clock.name}", unit=unit,
                                       role=role, kind=kind, axes=axes, coords=coords,
                                       ids_path=ids_path, metadata=metadata))
        except (OSError, ValueError) as exc:
            shot.skipped.append(f"{path}: {exc}")


def read_east(root: Path, shot_id: str) -> Shot:
    """Read native EAST arrays from the data root or a local EAST sample root."""
    east = root / "EAST"
    if not east.is_dir():
        east = root
    shot = Shot("EAST", str(shot_id), [], [], {"source_files": [], "duplicate_relationships": []})
    references = {}
    for archive in _ARCHIVES:
        path = east / archive / f"{shot_id}.h5"
        if not path.is_file():
            if archive in (_WAVE, _EFIT):
                shot.skipped.append(f"{path}: source archive not found")
            continue
        try:
            with h5py.File(path, "r") as file:
                _read_archive(file, archive, shot, references)
            shot.metadata["source_files"].append(str(path))
        except OSError as exc:
            shot.skipped.append(f"{path}: {exc}")
    return shot
