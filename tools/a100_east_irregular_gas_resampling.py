"""使用 GASDiag 原生观测时钟插值，再复用标准 1 kHz 抗混叠处理。"""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from a100_resampling import DT, resample


NATIVE_STEP = .0001
# GASDiag 在零点两侧有约 1 ns 的源记录偏差。该容差仅用于验证采样支持。
NUMERICAL_TOLERANCE = 2e-9
MIN_ADJACENT_FRACTION = .95
CHUNK = 262_144
METHOD = "native_gasdiag_interpolation_10khz_then_standard_fir_1khz"


@dataclass(frozen=True)
class _Support:
    native_start: int
    native_stop: int
    first_mesh_index: int
    stop_mesh_index: int


@dataclass(frozen=True)
class GasDiagClock:
    native: np.ndarray
    origin: float
    supports: tuple[_Support, ...]


def _ulp(values):
    above = np.nextafter(values, np.float32(np.inf)).astype(np.float64) - values
    below = values - np.nextafter(values, np.float32(-np.inf)).astype(np.float64)
    return np.maximum(above, below)


def prepare_east_gasdiag_clock(clock, *, allow_widened=False):
    """验证时钟、定位真正的时间断点，并生成可供各通道共享的处理计划。"""
    source = np.asarray(clock)
    receipt = {"applied": False, "source_samples": source.size, "input_dtype": source.dtype.str}
    if source.ndim != 1 or len(source) < 2 or source.dtype.kind != "f":
        return None, {**receipt, "status": "unsupported_clock_shape_or_dtype"}
    widened = allow_widened and source.dtype.itemsize == 8
    if source.dtype.itemsize != 4 and not widened:
        return None, {**receipt, "status": "input_is_not_raw_float32"}
    original_dtype = np.dtype("<f4") if widened else source.dtype
    digest = sha256()
    breaks = []
    maximum_breaks = (len(source) - 1) * (1 - MIN_ADJACENT_FRACTION)
    for first in range(0, len(source) - 1, CHUNK):
        stop = min(first + CHUNK, len(source) - 1)
        observed = source[first:stop + 1]
        if not np.isfinite(observed).all():
            return None, {**receipt, "status": "nonfinite_clock", "chunk_start": first}
        with np.errstate(over="ignore"):
            raw = observed.astype(np.float32, copy=False)
        if widened and not np.array_equal(observed, raw):
            return None, {**receipt, "status": "input_is_not_losslessly_widened_float32", "chunk_start": first}
        steps = np.diff(observed.astype(np.float64, copy=False))
        if np.any(steps <= 0):
            return None, {**receipt, "status": "nonmonotone_clock", "chunk_start": first}
        ulp = _ulp(raw)
        bounds = (ulp[:-1] + ulp[1:]) / 2 + NUMERICAL_TOLERANCE
        if np.any(steps < NATIVE_STEP - bounds):
            return None, {**receipt, "status": "cadence_faster_than_10khz", "chunk_start": first}
        adjacent = steps <= NATIVE_STEP + bounds
        if np.any(adjacent & (steps >= 2 * NATIVE_STEP - bounds)):
            return None, {**receipt, "status": "ambiguous_adjacent_or_missing_sample", "chunk_start": first}
        detected = np.flatnonzero(~adjacent)
        if len(breaks) + len(detected) > maximum_breaks:
            return None, {**receipt, "status": "insufficient_10khz_cadence", "tested_intervals": stop,
                          "clock_breaks_observed": len(breaks) + len(detected)}
        breaks.extend((first + 1 + detected).tolist())
        digest.update(np.ascontiguousarray(raw[:-1], dtype=original_dtype))
    digest.update(np.ascontiguousarray(raw[-1:], dtype=original_dtype))
    adjacent_fraction = 1 - len(breaks) / (len(source) - 1)
    receipt.update(source_clock_bytes_sha256=digest.hexdigest(), source_dtype=original_dtype.str,
                   adjacent_fraction=adjacent_fraction, clock_breaks=len(breaks))
    origin = float(source[0])
    starts, stops = [0, *breaks], [*breaks, len(source)]
    supports = []
    for first, stop in zip(starts, stops):
        endpoints = source[[first, stop - 1]].astype(np.float32)
        tolerance = _ulp(endpoints) / 2 + NUMERICAL_TOLERANCE
        first_mesh = int(np.ceil((float(endpoints[0]) - origin - tolerance[0]) / NATIVE_STEP))
        stop_mesh = int(np.floor((float(endpoints[1]) - origin + tolerance[1]) / NATIVE_STEP)) + 1
        if stop_mesh - first_mesh >= 2:
            supports.append(_Support(first, stop, first_mesh, stop_mesh))
    if not supports:
        return None, {**receipt, "status": "no_usable_contiguous_support"}
    return GasDiagClock(source, origin, tuple(supports)), {
        **receipt, "applied": True, "status": "qualified", "method": METHOD, "source_unit": "s",
        "source_first_s": origin, "source_last_s": float(source[-1]), "processing_mesh_step_s": NATIVE_STEP,
        "processing_mesh_anchor_s": origin, "processing_supports": len(supports),
        "processing_samples": sum(support.stop_mesh_index - support.first_mesh_index for support in supports),
        "endpoint_tolerance": "half_float32_ulp_plus_2ns",
        "boundary_policy": "nearest_native_endpoint_only_within_timestamp_quantization_bound",
        "gap_policy": "never_interpolate_or_filter_across_separate_native_supports",
        "missing_value_policy": "propagate_nonfinite_native_brackets_and_mark_nearest_processing_sample",
    }


def resample_east_gasdiag(plan, values, target):
    """逐个真实连续区间重采样。保留时间断点、缺测值及 FIR 边缘的无效标记。"""
    values, target = np.asarray(values), np.asarray(target, dtype=np.float64)
    if values.ndim == 0 or len(values) != len(plan.native):
        raise ValueError("GASDiag values must follow the verified native clock")
    if (target.ndim != 1 or not np.isfinite(target).all()
            or np.any(np.abs(np.diff(target) - DT) > 1e-10)):
        raise ValueError("GASDiag target must be a finite consecutive 1 kHz grid")
    dimensions = values.shape[1:]
    flattened = values.reshape(len(values), -1)
    shape = (len(target), *dimensions)
    aligned, flags = np.zeros(shape, np.float32), np.zeros(shape, np.uint8)
    for support in plan.supports:
        start, stop = support.native_start, support.native_stop
        source = plan.native[start:stop]
        left, right = np.searchsorted(target, [float(source[0]), float(source[-1])], side="left")
        if left == right:
            continue
        mesh = np.arange(support.first_mesh_index, support.stop_mesh_index, dtype=np.float64)
        mesh *= NATIVE_STEP
        mesh += plan.origin
        native = source.astype(np.float64, copy=False)
        samples = np.empty((len(mesh), flattened.shape[1]), np.float32)
        for column, channel in enumerate(flattened[start:stop].T):
            with np.errstate(over="ignore", invalid="ignore"):
                samples[:, column] = np.interp(mesh, native, channel)
            missing = np.flatnonzero(~np.isfinite(channel))
            if len(missing):
                nearest = np.rint((native[missing] - plan.origin) / NATIVE_STEP).astype(np.int64)
                nearest -= support.first_mesh_index
                samples[np.clip(nearest, 0, len(mesh) - 1), column] = np.nan
        samples = samples.reshape(len(mesh), *dimensions)
        aligned[left:right], flags[left:right], _ = resample(mesh, samples, target[left:right], kind="wave")
    return aligned, flags, METHOD
