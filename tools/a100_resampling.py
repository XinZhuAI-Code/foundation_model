"""离线 1 kHz 时间映射与固定物理 R/Z 网格转换。"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import firwin, kaiserord, oaconvolve


DT = 0.001
TIME_TOLERANCE = 5e-7
VALID = 1
NATIVE = 1
FILTERED = 2
INTERPOLATED = 3
HELD = 4
PROJECTED = 5


def time_grid(signals):
    bounds = []
    seen = {}
    for signal in signals:
        key = id(signal.time)
        if key in seen:
            continue
        seen[key] = signal.time
        finite = np.asarray(signal.time, dtype=np.float64).reshape(-1)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            bounds.append((float(finite.min()), float(finite.max())))
    if not bounds:
        return 0, np.empty(0)
    first = int(np.floor(min(b[0] for b in bounds) / DT + TIME_TOLERANCE / DT))
    last = int(np.ceil(max(b[1] for b in bounds) / DT - TIME_TOLERANCE / DT))
    if last - first > 10_000_000:
        raise ValueError(f"Invalid 1 kHz shot span: {first} to {last}")
    return first, np.arange(first, last + 1, dtype=np.float64) * DT


def grid_psi(values, source_r, source_z, target_r, target_z, *, method="linear"):
    if values.ndim != 3 or values.shape[1:] != (len(source_z), len(source_r)):
        raise ValueError("Expected psi[time,Z,R] and matching coordinates")
    if np.array_equal(source_r, target_r) and np.array_equal(source_z, target_z):
        return values
    z, r = np.meshgrid(target_z, target_r, indexing="ij")
    interpolate = RegularGridInterpolator(
        (source_z, source_r), np.moveaxis(values, 0, -1), method=method, bounds_error=False,
        fill_value=np.nan,
    )
    return np.moveaxis(interpolate((z, r)), -1, 0)


def sample_lcfs(outline, size=32):
    points = np.asarray(outline, dtype=np.float64).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) > 1 and np.allclose(points[0], points[-1], rtol=0, atol=1e-8):
        points = points[:-1]
    if len(points) < 3:
        return np.full((size, 2), np.nan)
    signed_area = np.sum(points[:, 0] * np.roll(points[:, 1], -1)
                         - points[:, 1] * np.roll(points[:, 0], -1))
    if abs(signed_area) <= 1e-12:
        return np.full((size, 2), np.nan)
    if signed_area < 0:
        points = points[::-1]
    start = np.lexsort((points[:, 1], -points[:, 0]))[0]
    points = np.roll(points, -start, axis=0)
    points = np.vstack((points, points[0]))
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distance) > 0]
    uniform = np.linspace(0, distance[-1], size, endpoint=False)
    return np.column_stack([np.interp(uniform, distance[keep], points[keep, i]) for i in range(2)])


def _coordinates(time, target):
    right = np.clip(np.searchsorted(time, target, side="left"), 0, len(time) - 1)
    left = np.clip(right - 1, 0, len(time) - 1)
    closest = np.where(abs(time[left] - target) < abs(time[right] - target), left, right)
    exact = abs(time[closest] - target) <= TIME_TOLERANCE
    supported = exact | ((time[left] < target) & (target < time[right]))
    left = np.where(exact, closest, left)
    right = np.where(exact, closest, right)
    gap = time[right] - time[left]
    weight = np.divide(target - time[left], gap, out=np.zeros_like(target), where=gap > 0)
    return left, right, weight, exact, supported


def _align(time, values, target, method, cutoff=None):
    left, right, weight, exact, supported = _coordinates(time, target)
    out = np.zeros((len(target), values.shape[1]), dtype=np.float32)
    flags = np.zeros(out.shape, dtype=np.uint8)
    if method == "hold":
        right = left
        weight.fill(0)
    origin = np.where(exact, NATIVE, HELD if method == "hold" else INTERPOLATED)
    stride = max(1, 2_000_000 // max(len(time), len(target), 1))
    for lo in range(0, values.shape[1], stride):
        hi = min(values.shape[1], lo + stride)
        block = values[:, lo:hi]
        if cutoff is not None:
            block = _filter(block, cutoff)
        a, b = block[left], block[right]
        with np.errstate(invalid="ignore", over="ignore"):
            result = a + weight[:, None] * (b - a)
        valid = supported[:, None] & np.isfinite(result)
        valid &= abs(result) <= np.finfo(np.float32).max
        out[:, lo:hi] = np.where(valid, result, 0)
        flag = ((FILTERED if cutoff is not None else origin) << 1) | VALID
        flags[:, lo:hi] = np.where(valid, np.broadcast_to(np.asarray(flag).reshape(-1, 1), valid.shape), 0)
    return out, flags


def _filter(values, taps):
    finite = np.isfinite(values)
    filtered = oaconvolve(np.where(finite, values, 0), taps[:, None], mode="same", axes=0)
    half = len(taps) // 2
    rows = np.arange(len(values))
    count = np.vstack((np.zeros((1, values.shape[1]), dtype=np.int32),
                       np.cumsum(~finite, axis=0, dtype=np.int32)))
    good = count[np.minimum(rows + half + 1, len(values))] == count[np.maximum(rows - half, 0)]
    good &= ((rows >= half) & (rows + half < len(values)))[:, None]
    return np.where(good, filtered, np.nan)


def resample(time, values, target, *, kind="wave", sparse=False):
    time = np.asarray(time, dtype=np.float64).reshape(-1)
    values = np.asarray(values)
    if values.ndim == 0 or values.shape[0] != len(time):
        raise ValueError(f"time/value mismatch: {len(time)} vs {values.shape}")
    shape = values.shape[1:]
    values = values.reshape(len(time), int(np.prod(shape, dtype=int)))
    if len(time) == 0 or not np.all(np.isfinite(time)):
        raise ValueError("Time axis must be non-empty and finite")
    if np.any(np.diff(time) <= 0):
        raise ValueError("Time axis must increase in source order")
    if len(time) == 1 or sparse:
        out = np.zeros((len(target), values.shape[1]), dtype=np.float32)
        flags = np.zeros(out.shape, dtype=np.uint8)
        first = int(round(target[0] / DT))
        rows = np.rint(time / DT).astype(np.int64) - first
        for n in np.argsort(-abs(time - (rows + first) * DT), kind="stable"):
            row = rows[n]
            if 0 <= row < len(target):
                finite = np.isfinite(values[n]) & (abs(values[n]) <= np.finfo(np.float32).max)
                out[row] = np.where(finite, values[n], 0)
                origin = NATIVE if abs(time[n] - target[row]) <= TIME_TOLERANCE else PROJECTED
                flags[row] = np.where(finite, (origin << 1) | VALID, 0)
        return out.reshape((len(target), *shape)), flags.reshape((len(target), *shape)), "nearest_snapshot"

    steps = np.diff(time)
    dt = float(np.median(steps))
    method = "hold" if kind == "command" else "linear"
    if kind not in {"command", "linear_command"} and dt < 0.98 * DT:
        fs = 1 / dt
        length, beta = kaiserord(62, 150 / (fs / 2))
        taps = firwin(length | 1, 425, window=("kaiser", beta), fs=fs)
        breaks = np.r_[0, np.flatnonzero(abs(steps - dt) > 0.04 * dt) + 1, len(time)]
        out = np.zeros((len(target), values.shape[1]), dtype=np.float32)
        flags = np.zeros(out.shape, dtype=np.uint8)
        for start, stop in zip(breaks[:-1], breaks[1:]):
            if stop - start < len(taps):
                continue
            selected = (target >= time[start] - TIME_TOLERANCE) & (target <= time[stop - 1] + TIME_TOLERANCE)
            if selected.any():
                out[selected], flags[selected] = _align(
                    time[start:stop], values[start:stop], target[selected], method, cutoff=taps,
                )
        method = "fir_then_linear" if len(breaks) == 2 else "segmented_fir_then_linear"
    else:
        out, flags = _align(time, values, target, method)
    return out.reshape((len(target), *shape)), flags.reshape((len(target), *shape)), method
