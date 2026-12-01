"""恢复 EAST Da 106915 炮的六路信号，并保存可逐点还原的原生时钟。"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np

from a100_data_types import Shot
from a100_east_reader import _read_archive
from a100_resampling import VALID
import prepare_a100_data as prepare
from prepare_a100_east_supplements import SOURCE_SCOPE, _verify
from radialize_a100_corpus_batches import _atomic_json, _campaign_lock, _clear_work, _digest_json
from verify_a100_radial_view import _manifest


SHOT = "106915"
BATCH = "batch-00000"
FIELDS = tuple(f"Da/DA{side}{i}" for side in "LU" for i in (1, 2, 3))
CLOCK_STEP = np.float32(0.0001)
CLOCK_POLICY = "bit_exact_float32_index_times_float32_step_then_evaluate_product_in_float64"


def recover_da_clock(clock):
    """验证每个原生时间戳后，以 float64 评估同一采样索引和步长的乘积。"""
    clock = np.asarray(clock)
    if clock.ndim != 1 or clock.dtype.kind != "f" or clock.dtype.itemsize != 4 or not 2 <= len(clock) <= 2**24:
        raise ValueError("Expected a one-dimensional float32 Da clock with exactly representable sample indices")
    represented = np.arange(len(clock), dtype=np.float32)
    represented *= CLOCK_STEP
    if not np.array_equal(represented.view(np.uint32), clock.astype(np.float32, copy=False).view(np.uint32)):
        raise ValueError("Da clock differs from its verified float32 sample-index generator")
    del represented
    ties = np.flatnonzero(clock[1:] == clock[:-1])
    time = np.arange(len(clock), dtype=np.float64)
    time *= float(CLOCK_STEP)
    metadata = {
        "source_dtype": clock.dtype.str, "source_unit": "s", "original_count": len(clock),
        "unique_count": len(clock) - len(ties), "adjacent_equal_count": len(ties),
        "first_time_s": float(clock[0]), "last_time_s": float(clock[-1]),
        "first_equal_time_s": float(clock[ties[0]]) if len(ties) else None,
        "source_clock_bytes_sha256": sha256(np.ascontiguousarray(clock)).hexdigest(),
        "policy": CLOCK_POLICY, "generator_verified_samples": len(clock), "step_s": float(CLOCK_STEP),
        "step_float32_bits": f"0x{CLOCK_STEP.view(np.uint32):08x}", "last_recovered_time_s": float(time[-1]),
        "source_time_file_encoding": "original_float32_sequence_stored_losslessly_as_float64_seconds",
    }
    return time, metadata


def _read(source, source_digest):
    metadata = {"source_kind": "experiment", "source_scope": SOURCE_SCOPE, "source_files": [str(source)],
                "duplicate_relationships": [], "supplement_archive_status": {"Da": "read"}}
    shot = Shot("EAST", SHOT, [], [], metadata)
    with h5py.File(source, "r") as archive:
        if archive["shot"][()] != int(SHOT):
            raise ValueError(f"Expected EAST Da shot {SHOT}: {source}")
        clock = archive["time"][()]
        control = {name: float(archive[name][()]) for name in ("valid_control_start", "valid_control_end")}
        _read_archive(archive, "Da", shot, {})
    if tuple(signal.path for signal in shot.signals) != FIELDS or shot.skipped:
        raise ValueError(f"Expected the six verified Da fields: {shot.skipped}")
    time = shot.signals[0].time
    if not np.array_equal(time, clock) or any(signal.time is not time or signal.time_path != "Da/time"
                                            or signal.values.shape != clock.shape for signal in shot.signals):
        raise ValueError("Expected the same native seconds clock for every Da field")
    recovered, receipt = recover_da_clock(clock)
    metadata["native_clock_recovery"] = {**receipt, "source_file_sha256": source_digest, "source_dataset": "/time",
                                         "control_interval_s": control}
    return shot, recovered


def _write_aligned(directory, shot, recovered):
    fields = {id(signal.values): signal for signal in shot.signals}
    raw_clock = shot.signals[0].time
    receipt = shot.metadata["native_clock_recovery"]
    original_resample = prepare.resample

    def take_aligned(time, data, target, *, kind, sparse):
        if not np.shares_memory(time, raw_clock) or kind != "wave" or sparse or id(data) not in fields:
            raise ValueError("Unexpected source or target passed to the isolated Da resampler")
        values, flags, method = original_resample(recovered, data, target, kind=kind, sparse=sparse)
        valid = np.flatnonzero(flags & VALID)
        if not len(valid):
            raise ValueError("No 1 kHz samples supported after filtering")
        fields[id(data)].metadata["native_clock_recovery"] = {**receipt, "first_valid_tick_s": float(target[valid[0]]),
                                                              "last_valid_tick_s": float(target[valid[-1]])}
        return values, flags, method

    # 此入口单进程处理一炮，复用原写入器及窗口规则，并让它直接保存原始时钟。
    prepare.resample = take_aligned
    try:
        record = prepare._write_shot(directory, shot, "EAST", {})
    finally:
        prepare.resample = original_resample
    if record["status"] != "converted" or record["field_count"] != len(FIELDS):
        raise ValueError(f"Failed to align all six Da fields: {record}")
    return record


def _build(source, staged, reference, grid, source_digest, scope):
    shot, recovered = _read(source, source_digest)
    temporary = staged / f"EAST-{SHOT}"
    record = _write_aligned(temporary, shot, recovered)
    target = staged / "EAST" / "experiment" / record["split"] / record["layout_id"] / SHOT
    target.parent.mkdir(parents=True)
    temporary.rename(target)
    record.update(directory=target.relative_to(staged).as_posix(), source_scope=SOURCE_SCOPE,
                  archive_status=shot.metadata["supplement_archive_status"])
    keys = ("dt_s", "psi_grid_shape", "window_lengths", "window_stride_ms", "window_kinds",
            "source_flags", "target_semantics")
    files = [{"path": path.relative_to(staged).as_posix(), "bytes": path.stat().st_size,
              "sha256": prepare._hash_file(path)} for path in sorted(staged.rglob("*")) if path.is_file()]
    manifest = {**{key: reference[key] for key in keys}, "dataset_id": BATCH, "status": "pilot",
                "created_utc": datetime.now(timezone.utc).isoformat(), "raw_root": str(source.parent),
                "source_kind": "experiment", "source_scope": SOURCE_SCOPE, "devices": {"EAST": reference["devices"]["EAST"]},
                "grid_reference": str(grid), "radial_grids": {}, "psi_storage_preference": "dense",
                "supplement_batch_input": scope, "shots": [record], "files": files}
    prepare.write_json(staged / "manifest.json", manifest)
    prepare.write_json(staged / "PILOT_READY.json", {"dataset_id": BATCH, "converted": 1,
                                                    "manifest_sha256": prepare._hash_file(staged / "manifest.json")})


def run(source, grid, output):
    if source.name != f"{SHOT}.h5" or source.is_relative_to(output):
        raise ValueError(f"Expected original Da/{SHOT}.h5 and separate output directory")
    reference, grid_digest = _manifest(grid.parent)
    if grid.name != "manifest.json" or reference["dt_s"] != .001 or "EAST" not in reference["devices"]:
        raise ValueError("Use a verified 1 kHz reference manifest containing EAST")
    source_digest = prepare._hash_file(source)
    scripts = (Path(__file__), Path(prepare.__file__), Path(__file__).with_name("a100_east_reader.py"),
               Path(__file__).with_name("a100_resampling.py"))
    plan = {"schema": 1, "device": "EAST", "source_scope": SOURCE_SCOPE, "raw_root": str(source.parent),
            "shots": 1, "batch_size": 1, "grid_manifest_sha256": grid_digest,
            "shot_list_sha256": sha256(f"EAST:{SHOT}\n".encode()).hexdigest(), "source_file_sha256": source_digest,
            "clock_recovery": CLOCK_POLICY,
            "code_sha256": {path.name: prepare._hash_file(path) for path in scripts}}
    plan_digest = _digest_json(plan)
    scope = {"plan_sha256": plan_digest, "source_membership_sha256": _digest_json([(SHOT, ["Da"])])}
    output.mkdir(parents=True, exist_ok=True)
    with _campaign_lock(output):
        path = output / "conversion-plan.json"
        if path.exists() and json.loads(path.read_bytes()) != plan:
            raise ValueError(f"Frozen recovery plan differs: {path}")
        if not path.exists():
            _atomic_json(path, plan)
        destination, work_root = output / BATCH, output / ".working"
        work, staged = work_root / BATCH, work_root / BATCH / BATCH
        if any(path.is_symlink() for path in (work_root, work, staged, destination)):
            raise ValueError("Recovery work and batch directories must be regular directories")
        if not destination.exists():
            if work.exists() and not (staged / "PILOT_READY.json").is_file():
                _clear_work(work, work_root)
            if not staged.exists():
                _build(source, staged, reference, grid, source_digest, scope)
            counts, digest = _verify(staged, [SHOT], scope, True)
            staged.rename(destination)
        else:
            counts, digest = _verify(destination, [SHOT], scope, True)
        if work.exists():
            _clear_work(work, work_root)
        result = {"device": "EAST", "source_scope": SOURCE_SCOPE, "complete_batches": 1, "planned_batches": 1,
                  "status": counts, "plan_sha256": plan_digest, "batches": {BATCH: digest}}
        _atomic_json(output / "SUPPLEMENTS_READY.json", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original Da/106915.h5")
    parser.add_argument("--grid-manifest", type=Path, required=True, help="Verified EAST pilot manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="Dedicated versioned recovery campaign directory")
    args = parser.parse_args()
    run(args.source.resolve(), args.grid_manifest.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
