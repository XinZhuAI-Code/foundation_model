"""读取 SUNIST-2 单炮磁测与平衡数据，保留源时间和通道身份。"""

from pathlib import Path

import h5py
import numpy as np

from a100_data_types import Shot, Signal
from a100_resampling import sample_lcfs


_ARCHIVE = Path("SUNIST2/dataset250624-251101.h5")
_EQ = "equilibrium/time_slice[]"
_R_GRID = np.linspace(0.1, 1.2, 65)
_Z_GRID = np.linspace(-0.9, 0.9, 65)
_LCFS_POINTS = 32
_REGION_FIELDS = {
    "boundary/minor_radius": ("m", 1.0),
    "boundary/elongation": ("1", 0.5),
    "boundary/triangularity_upper": ("1", 1.0),
    "boundary/triangularity_lower": ("1", 1.0),
    "boundary/geometric_axis/r": ("m", 1.0),
    "boundary/geometric_axis/z": ("m", 1.0),
    "global_quantities/magnetic_axis/r": ("m", 1.0),
    "global_quantities/magnetic_axis/z": ("m", 1.0),
    "global_quantities/beta_pol": ("", 1.0),
    "global_quantities/beta_tor": ("", 1.0),
    "global_quantities/beta_tor_norm": ("", 1.0),
    "global_quantities/q_axis": ("", 1.0),
    "global_quantities/q_95": ("", 1.0),
    "global_quantities/li_3": ("", 1.0),
    "global_quantities/energy_mhd": ("", 1.0),
}
_MEASUREMENT_IDS = {
    "coils": "pf_active/circuit[]/current/data",
    "flux_loop": "magnetics/flux_loop[]/flux/data",
    "magnetic_probe": "magnetics/b_field_pol_probe[]/field/data",
    "rogowski": "magnetics/rogowski_coil[]/current/data",
}


def _string(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _dataset_strings(group, name):
    item = group.get(name)
    if isinstance(item, h5py.Dataset) and item.shape is not None:
        return [_string(value) for value in np.asarray(item).ravel()]
    return []


def _unit(item):
    return _string(item.attrs.get("units", item.attrs.get("unit", "")))


def _measurement_signals(shot, times, skipped):
    measurement = shot.get("measurement")
    if not isinstance(measurement, h5py.Group):
        skipped.append("measurement: absent group")
        return []

    signals = []
    for name, source in measurement.items():
        path = f"measurement/{name}"
        if not isinstance(source, h5py.Dataset) or source.shape is None:
            skipped.append(f"{path}: absent numeric dataset")
            continue
        if source.dtype.kind not in "iuf":
            skipped.append(f"{path}: unsupported dtype {source.dtype}")
            continue

        values = np.asarray(source)
        names = _dataset_strings(shot, f"msr_names/{name}")
        source_invalid = _dataset_strings(shot, f"msr_invalid/{name}")
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != times.size:
            skipped.append(f"{path}: expected [channel,time], got {source.shape}")
            continue
        if values.shape[0] == 0:
            skipped.append(f"{path}: zero source channels")
            continue
        if len(names) != values.shape[0]:
            skipped.append(f"{path}: channel names unavailable or inconsistent, using source indices")
            names = [f"index_{idx}" for idx in range(values.shape[0])]

        source_unit = _unit(source)
        metadata = {"source_axes": ["channel", "time"], "source_invalid_channels": source_invalid}
        if not source_unit and name in ("flux_loop", "magnetic_probe", "rogowski"):
            metadata["mapping_status"] = "pending_source_calibration"

        # OF1 is the documented SUNIST-2 plasma current reference. Keep other
        # Rogowski coils as separate diagnostic channels in the archive order.
        if name == "rogowski" and "of1" in names:
            index = names.index("of1")
            signals.append(Signal(
                path=f"{path}/of1",
                time=times,
                values=values[index],
                time_path="t",
                unit=source_unit or "A",
                ids_path="magnetics/ip[]/data",
                metadata={
                    "source_dataset": path,
                    "source_channel": "of1",
                    "source_invalid": "of1" in source_invalid,
                    "source_unit_evidence": "TokEvolve docs/machines/sunist2.md, OF1 Ip",
                },
            ))
            indices = [idx for idx in range(len(names)) if idx != index]
            values = values[indices]
            names = [names[idx] for idx in indices]
            if not names:
                continue

        signals.append(Signal(
            path=path,
            time=times,
            values=values.T,
            time_path="t",
            unit=source_unit or ("A" if name == "coils" else ""),
            axes=("channel",),
            coords={"channel": np.asarray(names)},
            ids_path=_MEASUREMENT_IDS.get(name),
            metadata=metadata,
        ))
    return signals


def _region_value(region, path):
    item = region.get(path)
    if item is None:
        return np.nan
    value = item.attrs.get("value")
    if value is None and isinstance(item, h5py.Dataset) and item.shape in ((), (1,)):
        value = item[()]
    if value is None:
        return np.nan
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in "iuf":
        return np.nan
    return float(array.item())


def _sample_outline(region):
    r = region.get("boundary/outline/r/data")
    z = region.get("boundary/outline/z/data")
    if not isinstance(r, h5py.Dataset) or not isinstance(z, h5py.Dataset):
        return None
    if r.ndim != 1 or r.shape != z.shape:
        return None

    return sample_lcfs(np.column_stack((r[:], z[:])), _LCFS_POINTS)


def _region_signals(shot, times, skipped):
    archive = shot.get("region")
    if not isinstance(archive, h5py.Group):
        skipped.append("region: absent group")
        return [], {}

    values = {name: np.full(times.size, np.nan) for name in _REGION_FIELDS}
    outlines = np.full((times.size, _LCFS_POINTS, 2), np.nan)
    selected_regions = [None] * times.size
    region_counts = [0] * times.size
    for index in range(times.size):
        frame = archive.get(str(index))
        if not isinstance(frame, h5py.Group):
            continue
        regions = [(key, item) for key, item in frame.items() if isinstance(item, h5py.Group)]
        region_counts[index] = len(regions)
        if not regions:
            continue

        if len(regions) == 1:
            region_id, region = regions[0]
        else:
            radii = np.asarray([_region_value(item, "boundary/minor_radius") for _, item in regions])
            if not np.isfinite(radii).any():
                continue
            region_id, region = regions[int(np.argmax(np.where(np.isfinite(radii), radii, -np.inf)))]
        selected_regions[index] = region_id
        for path, (_, scale) in _REGION_FIELDS.items():
            values[path][index] = scale * _region_value(region, path)
        outline = _sample_outline(region)
        if outline is not None:
            outlines[index] = outline

    signals = []
    for path, (unit, scale) in _REGION_FIELDS.items():
        if not np.isfinite(values[path]).any():
            skipped.append(f"region/primary/{path}: no finite source value")
            continue
        signals.append(Signal(
            path=f"region/primary/{path}",
            time=times,
            values=values[path],
            time_path="t",
            unit=unit,
            role="reconstructed",
            kind="equilibrium",
            ids_path=f"{_EQ}/{path}",
            metadata={"source_path_template": f"region/<frame>/<region_id>/{path}", "scale": scale},
        ))

    if np.isfinite(outlines).any():
        signals.append(Signal(
            path="region/primary/boundary/outline",
            time=times,
            values=outlines,
            time_path="t",
            unit="m",
            role="reconstructed",
            kind="profile",
            axes=("boundary_point", "component"),
            coords={"boundary_point": np.arange(_LCFS_POINTS), "component": np.asarray(("R", "Z"))},
            ids_path=f"{_EQ}/boundary/outline",
            metadata={
                "source_path_template": "region/<frame>/<region_id>/boundary/outline/{r,z}/data",
                "spatial_resampling": "32 points at uniform arclength, starting at maximum R",
            },
        ))
    else:
        skipped.append("region/primary/boundary/outline: no usable source outline")

    metadata = {
        "primary_region_rule": "largest finite minor radius when multiple source regions exist",
        "primary_region_id_by_native_frame": selected_regions,
        "region_count_by_native_frame": region_counts,
    }
    return signals, metadata


def read_sunist(root: Path, shot_id: str) -> Shot:
    """从 GPFS 档案读取一炮。也接受单个 HDF5 文件作为本地验证输入。"""
    root = Path(root)
    path = root if root.is_file() else root / _ARCHIVE
    shot_id = str(shot_id)
    skipped = []
    with h5py.File(path, "r") as archive:
        if shot_id not in archive:
            raise KeyError(f"SUNIST-2 shot {shot_id!r} is absent from {path}")
        shot = archive[shot_id]
        times = np.asarray(shot["t"], dtype=np.float64)
        if times.ndim != 1 or not times.size:
            raise ValueError(f"SUNIST-2 shot {shot_id}: invalid t shape {times.shape}")

        signals = _measurement_signals(shot, times, skipped)
        psi = shot.get("psi")
        if isinstance(psi, h5py.Dataset) and psi.shape == (times.size, 65, 65):
            values = np.asarray(psi, dtype=np.float64)
            values *= 2.0 * np.pi
            signals.append(Signal(
                path="psi",
                time=times,
                values=values,
                time_path="t",
                unit="Wb",
                role="reconstructed",
                kind="psi",
                axes=("Z", "R"),
                coords={"R": _R_GRID.copy(), "Z": _Z_GRID.copy()},
                ids_path=f"{_EQ}/profiles_2d[]/psi",
                metadata={
                    "source_unit": "Wb/rad",
                    "source_cocos": None,
                    "scale": 2.0 * np.pi,
                    "target_cocos_for_psi": 17,
                    "coordinate_and_unit_evidence": "TokEvolve docs/machines/sunist2.md, reconstructed psi",
                },
            ))
        else:
            skipped.append(f"psi: expected [{times.size},65,65], got {getattr(psi, 'shape', None)}")

        regions, region_metadata = _region_signals(shot, times, skipped)
        signals.extend(regions)

    return Shot(
        device="SUNIST-2",
        shot_id=shot_id,
        signals=signals,
        skipped=skipped,
        metadata={"source_file": str(path), **region_metadata},
    )
