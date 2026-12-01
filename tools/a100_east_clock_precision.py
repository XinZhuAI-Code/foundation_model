"""逐点验证 EAST 10 kHz 时间生成公式后，恢复用于重采样的 float64 时钟。"""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np


STEP64 = 0.0001
STEP32 = float(np.float32(STEP64))
EXACT_FLOAT32_INDEX = 2**24
VERIFY_CHUNK = 262_144


@dataclass(frozen=True)
class _Recipe:
    name: str
    step: float
    origin: float
    index0: int
    arithmetic: type

    def evaluate(self, start, stop, *, native):
        dtype = self.arithmetic if native else np.float64
        time = np.arange(self.index0 + start, self.index0 + stop, dtype=dtype)
        time *= self.step
        if self.origin:
            time += self.origin
        return time.astype(np.float32, copy=False) if native else time

    def grid(self):
        return self.origin + self.index0 * self.step, self.step


def _candidates(origin, samples):
    nominal = [_Recipe("float64_index_times_step_plus_origin_rounded_to_float32", STEP64, origin, 0, np.float64)]
    effective = (origin + STEP64) - origin
    if effective > 0 and effective != STEP64:
        nominal.append(_Recipe("float64_arange_effective_step_rounded_to_float32", effective, origin, 0, np.float64))
    recipes = []
    if samples - 1 <= EXACT_FLOAT32_INDEX:
        recipes.append(_Recipe("float32_index_times_step_plus_origin", STEP32, origin, 0, np.float32))
    absolute_index = round(origin / STEP32)
    if absolute_index and max(abs(absolute_index), abs(absolute_index + samples - 1)) <= EXACT_FLOAT32_INDEX:
        recipes.append(_Recipe("float32_absolute_index_times_step", STEP32, 0., absolute_index, np.float32))
    return recipes + nominal


def recover_east_10khz_clock(clock, *, allow_widened=False):
    """返回处理时钟和校验记录。未完整匹配的时钟原样返回。

    allow_widened 适用于上游将 float32 原样扩宽成 float64 保存的时钟。
    本函数不估计起点或步长，也不改写调用方保存的原始时间戳。
    """
    source = np.asarray(clock)
    receipt = {"applied": False, "input_dtype": source.dtype.str, "samples": source.size}
    if source.ndim != 1 or len(source) < 2 or source.dtype.kind != "f":
        return source, {**receipt, "status": "unsupported_clock_shape_or_dtype"}
    widened = source.dtype.itemsize == 8 and allow_widened
    if source.dtype.itemsize != 4 and not widened:
        return source, {**receipt, "status": "input_is_not_raw_float32"}
    origin = float(source[0])
    if not np.isfinite(origin):
        return source, {**receipt, "status": "nonfinite_start"}
    if widened and abs(origin) > np.finfo(np.float32).max:
        return source, {**receipt, "status": "input_is_not_losslessly_widened_float32"}

    recipes = _candidates(origin, len(source))
    receipt["candidate_recipes"] = [recipe.name for recipe in recipes]
    original_dtype = np.dtype("<f4") if widened else source.dtype
    digest, ties, previous = sha256(), 0, None
    for start in range(0, len(source), VERIFY_CHUNK):
        stop = min(start + VERIFY_CHUNK, len(source))
        observed = source[start:stop]
        with np.errstate(over="ignore", invalid="ignore"):
            raw = observed.astype(np.float32, copy=False)
        if widened and not np.array_equal(observed, raw):
            return source, {**receipt, "status": "input_is_not_losslessly_widened_float32", "chunk_start": start}
        bits = raw.view(np.uint32)
        recipes = [recipe for recipe in recipes if np.array_equal(recipe.evaluate(start, stop, native=True).view(np.uint32), bits)]
        if not recipes:
            return source, {**receipt, "status": "no_exact_recipe", "chunk_start": start}
        digest.update(np.ascontiguousarray(observed, dtype=original_dtype))
        ties += int(np.count_nonzero(raw[1:] == raw[:-1])) + int(previous is not None and raw[0] == previous)
        previous = raw[-1]

    receipt.update(source_dtype=original_dtype.str, source_clock_bytes_sha256=digest.hexdigest(),
                   original_count=len(source), adjacent_equal_count=ties,
                   generator_verified_samples=len(source), matched_recipes=[recipe.name for recipe in recipes])
    if len({recipe.grid() for recipe in recipes}) != 1:
        return source, {**receipt, "status": "ambiguous_recovered_grid"}
    selected = recipes[0]
    recovered = selected.evaluate(0, len(source), native=False)
    for start in range(1, len(recovered), VERIFY_CHUNK):
        stop = min(start + VERIFY_CHUNK, len(recovered))
        if np.any(recovered[start:stop] <= recovered[start - 1:stop - 1]):
            return source, {**receipt, "status": "recovered_grid_not_strictly_increasing"}
    return recovered, {**receipt, "applied": True, "status": "verified", "policy": selected.name,
                       "source_unit": "s", "source_first_s": origin, "source_last_s": float(source[-1]),
                       "recovered_first_s": float(recovered[0]), "recovered_last_s": float(recovered[-1]),
                       "step_s": selected.step, "offset_s": selected.origin, "first_sample_index": selected.index0}
