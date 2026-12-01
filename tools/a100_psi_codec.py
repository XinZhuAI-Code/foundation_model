"""保存原生帧与 1 kHz 线性磁通重建索引。"""

import numpy as np

from a100_resampling import DT, INTERPOLATED, NATIVE, VALID, _coordinates


LINEAR_PSI_CODEC = "native_linear_v1"
PSI_PROVENANCE_DTYPE = np.dtype([
    ("left_frame", "<i4"),
    ("right_frame", "<i4"),
    ("alpha", "<f8"),
    ("available_time_s", "<f8"),
])


def can_encode_psi(time):
    """检查源时间轴是否进入原有重采样器的连续线性分支。"""
    time = np.asarray(time, dtype=np.float64).reshape(-1)
    if not 2 <= len(time) <= np.iinfo(np.int32).max or not np.isfinite(time).all():
        return False
    steps = np.diff(time)
    return bool(np.all(steps > 0) and np.median(steps) >= 0.98 * DT)


def encode_psi_provenance(time, target):
    """生成逐 tick 原生帧索引、右帧权重和时钟上的最早可用时刻。"""
    time = np.asarray(time, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64)
    if not can_encode_psi(time):
        raise ValueError("PSI codec requires a finite, increasing, slow linear source clock")
    if target.ndim != 1 or not np.isfinite(target).all():
        raise ValueError("PSI target clock must be one-dimensional and finite")

    left, right, weight, _, supported = _coordinates(time, target)
    result = np.empty(len(target), dtype=PSI_PROVENANCE_DTYPE)
    result["left_frame"] = np.where(supported, left, -1)
    result["right_frame"] = np.where(supported, right, -1)
    result["alpha"] = np.where(supported, weight, 0)
    result["available_time_s"] = np.where(supported, time[right], np.nan)
    return result


def decode_psi(native_values, provenance, rows=slice(None), *, region=None):
    """重建所选行的 float32 磁通与 uint8 掩码，可读取单个 R/Z 空间块。"""
    native_values = np.asanyarray(native_values)
    if native_values.ndim != 3 or len(native_values) < 2 or native_values.dtype.kind not in "fiu":
        raise ValueError("Expected numeric native PSI with shape [frames,Z,R]")
    if provenance.ndim != 1 or provenance.dtype != PSI_PROVENANCE_DTYPE:
        raise ValueError("Invalid linear PSI provenance array")
    if region is not None:
        if len(region) != 2 or not all(isinstance(axis, slice) for axis in region):
            raise ValueError("PSI region requires Z and R slices")
        native_values = native_values[(slice(None), *region)]

    records = np.atleast_1d(provenance[rows])
    if records.ndim != 1:
        raise ValueError("PSI rows must be a scalar, a slice, or a one-dimensional selection")
    left, right = records["left_frame"], records["right_frame"]
    supported = left >= 0
    if np.any((left < -1) | (right < left) | ((right >= 0) != supported) | (right >= len(native_values))):
        raise ValueError("PSI provenance references an invalid source frame")

    a = native_values[np.maximum(left, 0)]
    b = native_values[np.maximum(right, 0)]
    weight = records["alpha"][:, None, None]
    # 减法沿用原生精度，与 1 kHz 密集重采样的运算顺序一致。
    with np.errstate(invalid="ignore", over="ignore"):
        values = a + weight * (b - a)
    valid = supported[:, None, None] & np.isfinite(values)
    valid &= abs(values) <= np.finfo(np.float32).max
    origin = np.where(left == right, NATIVE, INTERPOLATED)
    flags = ((origin[:, None, None] << 1) | VALID)
    return np.where(valid, values, 0).astype(np.float32), np.where(valid, flags, 0).astype(np.uint8)
