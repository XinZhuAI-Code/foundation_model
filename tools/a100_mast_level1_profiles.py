"""读取 FAIR-MAST Level1 的安全因子磁通剖面。"""

from itertools import product
import json
from math import prod
from pathlib import Path

from numcodecs import get_codec
from numcodecs.compat import ensure_ndarray_like
import numpy as np
import zarr

from a100_data_types import Signal


_SOURCE_NAME = "EFM_Q(PSI)_(C)"
_RADIAL_AXES = {"psi_norm", "normalizedpsi"}
_TIME_SCALES = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "μs": 1e-6}


def _read_array(path):
    """直接读取 Level 1 的数值 Zarr v2 块，保留原始 dtype 和缺块填充值。"""
    metadata = path / ".zarray"
    if not metadata.is_file():
        if not (path / "zarr.json").is_file():
            raise FileNotFoundError(f"Array metadata missing: {path}")
        array = zarr.open_array(path, mode="r", zarr_format=3)
        return dict(array.attrs), np.asarray(array[:])
    spec = json.loads(metadata.read_text(encoding="utf-8"))
    attrs = json.loads((path / ".zattrs").read_text(encoding="utf-8"))
    shape, chunks = tuple(spec["shape"]), tuple(spec["chunks"])
    dtype = np.dtype(spec["dtype"])
    separator = spec.get("dimension_separator", ".")
    if (spec["zarr_format"] != 2 or not 1 <= len(shape) == len(chunks) <= 2
            or any(n <= 0 for n in (*shape, *chunks)) or dtype.kind not in "fiu"
            or separator not in {".", "/"} or spec["order"] not in {"C", "F"}):
        raise ValueError(f"Unsupported numeric Zarr v2 array: {path}")
    fill = dtype.type(0 if spec["fill_value"] is None else spec["fill_value"])
    result = np.full(shape, fill, dtype=dtype)
    compressor = get_codec(spec["compressor"]) if spec["compressor"] else None
    filters = [get_codec(f) for f in (spec.get("filters") or [])]
    found = False
    for index in product(*(range((n + c - 1) // c) for n, c in zip(shape, chunks))):
        chunk_path = path / separator.join(map(str, index))
        try:
            blob = chunk_path.read_bytes()
        except FileNotFoundError:
            continue
        decoded = compressor.decode(blob) if compressor is not None else blob
        for codec in reversed(filters):
            decoded = codec.decode(decoded)
        data = ensure_ndarray_like(decoded).view(dtype).reshape(-1, order="A")
        if data.size != prod(chunks):
            raise ValueError(f"Wrong decoded chunk size: {chunk_path}")
        offset = [i * c for i, c in zip(index, chunks)]
        stop = [min(first + c, n) for first, c, n in zip(offset, chunks, shape)]
        target = tuple(slice(first, end) for first, end in zip(offset, stop))
        source = tuple(slice(0, end - first) for first, end in zip(offset, stop))
        result[target] = data.reshape(chunks, order=spec["order"])[source]
        found = True
    if not found:
        raise FileNotFoundError(f"No data chunks in {path}")
    return attrs, result


def read_mast_level1_q(root: Path, shot_id: str) -> Signal:
    """读取同炮 Level1 的 q(ψ_N)、径向坐标及字段自带时钟。"""
    group = root / f"{shot_id}.zarr" / "efm"
    q_attrs, q = _read_array(group / "qpsi_c")
    if q_attrs.get("uda_name") != _SOURCE_NAME or str(q_attrs.get("shot_id")) != shot_id:
        raise ValueError(f"Unexpected source identity for {group / 'qpsi_c'}")
    axes = tuple(q_attrs.get("_ARRAY_DIMENSIONS", ()))
    radial_axes = _RADIAL_AXES.intersection(axes)
    if len(axes) != 2 or len(radial_axes) != 1:
        raise ValueError(f"Unknown q profile axes {axes} in {group}")
    radial_axis, = radial_axes
    radial_index = axes.index(radial_axis)
    time_axis = axes[1 - radial_index]
    if time_axis != "time" and not time_axis.startswith("time_"):
        raise ValueError(f"Unknown q profile clock {time_axis} in {group}")

    clock_attrs, clock = _read_array(group / time_axis)
    unit = str(clock_attrs.get("units", "")).strip().lower()
    if unit not in _TIME_SCALES:
        raise ValueError(f"Unknown q profile clock unit {unit!r} in {group}")
    time = np.asarray(clock, dtype=np.float64) * _TIME_SCALES[unit]
    _, coordinate = _read_array(group / radial_axis)
    psi_norm = np.asarray(coordinate, dtype=np.float64)
    values = np.moveaxis(q, radial_index, 1)
    if time.ndim != 1 or psi_norm.ndim != 1 or values.shape != (time.size, psi_norm.size):
        raise ValueError(f"q profile dimensions do not match its coordinates in {group}")
    if (psi_norm.size < 2 or not np.isfinite(psi_norm).all()
            or not np.all(np.diff(psi_norm) > 0)
            or psi_norm[0] < 0 or psi_norm[-1] > 1):
        raise ValueError(f"Invalid normalized poloidal flux coordinate in {group}")
    if not np.isfinite(values[np.isfinite(time)]).any():
        raise ValueError(f"No finite q profile on the source clock in {group}")

    return Signal(
        path="equilibrium/q", time=time, values=values, time_path=f"efm/{time_axis}",
        unit="1", role="reconstructed", kind="profile", axes=("psi_norm",),
        coords={"psi_norm": psi_norm}, ids_path="equilibrium/time_slice[]/profiles_1d/q",
        metadata={
            "source_store": str(group.parent), "source_path": "efm/qpsi_c",
            "source_uda_name": _SOURCE_NAME, "source_radial_axis": f"efm/{radial_axis}",
            "source_time_path": f"efm/{time_axis}", "source_time_unit": unit,
        },
    )
