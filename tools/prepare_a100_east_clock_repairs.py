"""按已对齐批次的时钟证据重算受影响的 EAST 炮，生成可校验的替换视图。"""

import argparse
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from a100_east_clock_precision import recover_east_10khz_clock
from a100_east_irregular_gas_resampling import prepare_east_gasdiag_clock, resample_east_gasdiag
from a100_east_reader import read_east
from a100_resampling import resample
from index_a100_east_clock_precision import _archive, _shot
from prepare_a100_data import _hash_file, _parallel_shots, _shot_argument, _write_shot, write_json
from prepare_a100_east_supplements import SOURCE_SCOPE, _read_supplements
from verify_a100_radial_view import _files, _manifest


class WaveClockRepair:
    def __init__(self, baseline, evidence):
        self.required = {}
        self.stored_clocks = {}
        for clock in evidence["clocks"]:
            for field in clock["fields"]:
                if field["fir_affected"]:
                    self.required[field["path"]] = field["valid_points"]
                    self.stored_clocks[field["time_path"]] = baseline / clock["source_time_file"]
        self.other = {item["field_path"] for key in ("invalid_clock_rejects", "segmented_fir_drops")
                      for item in evidence[key] if item["archive"] and item["field_path"]}
        self.plans = {}
        self.unresolved = {}

    def plan(self, signal):
        if (signal.kind != "wave" or signal.metadata.get("sparse")
                or signal.path not in self.required and signal.path not in self.other):
            return None
        key = (signal.time_path, id(signal.time))
        if key not in self.plans:
            source = signal.time
            prior = self.stored_clocks.get(signal.time_path)
            if prior is not None and not np.array_equal(source, np.load(prior, mmap_mode="r", allow_pickle=False)):
                raise RuntimeError(f"Raw clock differs from the registered native timestamps: {signal.time_path}")
            gas = None
            if signal.metadata.get("source_time_unit") in {"s", "sec"}:
                recovered, receipt = recover_east_10khz_clock(source, allow_widened=True)
                archive = _archive(signal.path)
                if not receipt["applied"] and archive and archive.endswith("/GASDiag"):
                    gas, receipt = prepare_east_gasdiag_clock(source, allow_widened=True)
            else:
                recovered, receipt = source, {"applied": False, "status": "source_clock_unit_is_not_seconds"}
            self.plans[key] = recovered, gas, receipt
        recovered, gas, receipt = self.plans[key]
        if not receipt["applied"]:
            if signal.path in self.required:
                raise RuntimeError(f"Unable to qualify affected clock {signal.time_path}: {receipt['status']}")
            self.unresolved[signal.path] = receipt["status"]
            return None
        return recovered, gas, receipt

    def accept_native_clock(self, signal):
        return self.plan(signal) is not None

    def resample_wave(self, signal, source_time, values, ticks):
        plan = self.plan(signal)
        if plan is None:
            return None
        recovered, gas, receipt = plan
        policy = "verified_sample_generator" if gas is None else "irregular_native_timestamp_support"
        signal.metadata = {**signal.metadata, "native_clock_recovery": {**receipt, "processing_policy": policy}}
        if gas is None:
            return resample(recovered, values, ticks)
        return resample_east_gasdiag(gas, values, ticks)

    def verify(self, metadata, *, allow_unresolved):
        corrected = {field["path"]: field for field in metadata["fields"]
                     if field["source_metadata"].get("native_clock_recovery")}
        if not corrected and (self.required or not allow_unresolved):
            raise ValueError("No affected waveforms could be recovered for the selected shot")
        missing = self.required.keys() - corrected.keys()
        if missing:
            raise ValueError(f"Recovered clocks have no supported points for {sorted(missing)}")
        coverage_reductions = {
            path: {"previous_valid_points": before, "corrected_valid_points": corrected[path]["valid_points"]}
            for path, before in self.required.items() if corrected[path]["valid_points"] < before
        }
        unresolved = {field: self.unresolved.get(field, "no_supported_repair") for field in self.other - corrected.keys()}
        return {"corrected_fields": len(corrected), "previous_valid_points": sum(self.required.values()),
                "corrected_valid_points": sum(field["valid_points"] for field in corrected.values()),
                "coverage_reductions": coverage_reductions, "unqualified_fields": unresolved}


def _convert(baseline, raw, staging, devices, storage, supplementary, allow_unresolved, task):
    record, evidence = task
    shot_id = str(record["shot_id"])
    repair = WaveClockRepair(baseline, evidence)
    if supplementary:
        archives = list(record.get("archive_status", {}))
        if not archives:
            raise ValueError(f"Supplementary archive membership missing for EAST:{shot_id}")
        shot = _read_supplements(raw, shot_id, archives, accept_native_clock=repair.accept_native_clock)
    else:
        shot = read_east(raw, shot_id)
    if allow_unresolved and not repair.required and not any(repair.plan(signal) for signal in shot.signals):
        return shot_id, None, repair.verify({"fields": []}, allow_unresolved=True)
    with TemporaryDirectory(prefix=f".EAST-{shot_id}-", dir=staging) as temporary:
        working = Path(temporary) / shot_id
        result = _write_shot(working, shot, "EAST", devices, psi_storage=storage, wave_resampler=repair.resample_wave)
        metadata = json.loads((working / "shot.json").read_bytes())
        metrics = repair.verify(metadata, allow_unresolved=allow_unresolved)
        if not metrics["corrected_fields"]:
            return shot_id, None, metrics
        target = staging / "EAST" / "experiment" / result["split"] / result["layout_id"] / shot_id
        target.parent.mkdir(parents=True, exist_ok=True)
        working.rename(target)
        result["directory"] = target.relative_to(staging).as_posix()
        if supplementary:
            result.update(source_scope=SOURCE_SCOPE, archive_status=shot.metadata["supplement_archive_status"])
    print(json.dumps({"shot_id": shot_id, **metrics}), flush=True)
    return shot_id, result, metrics


def run(baseline, output, shots, workers=1, *, allow_unresolved=False):
    baseline, output = baseline.resolve(strict=True), output.parent.resolve() / output.name
    if output.exists() or output.is_symlink() or output.is_relative_to(baseline):
        raise ValueError("Use a new output directory outside the immutable baseline batch")
    if workers < 1 or not shots or len(set(shots)) != len(shots) or any(key[0] != "EAST" for key in shots):
        raise ValueError("Provide distinct EAST shot IDs and a positive worker count")
    manifest, baseline_digest = _manifest(baseline)
    if manifest["dt_s"] != .001 or manifest.get("radial_grids"):
        raise ValueError("Use the original aligned EAST batch before radial conversion")
    files = _files(manifest)
    wanted, tasks = set(shots), []
    for record in manifest["shots"]:
        key = (record["device"], str(record["shot_id"]))
        if key not in wanted:
            continue
        evidence, _ = _shot(baseline, record, files, 0)
        if evidence is None:
            raise ValueError(f"No clock defect evidence for {key} in {baseline}")
        tasks.append((record, evidence))
        wanted.remove(key)
    if wanted:
        raise ValueError(f"Selected shots are outside the baseline batch: {sorted(wanted)}")
    raw = Path(manifest["raw_root"]).resolve()
    supplementary = manifest.get("source_scope") == SOURCE_SCOPE
    if not raw.is_dir() or not supplementary and not (raw / "RAW_DATA_READY.json").is_file():
        raise ValueError(f"Expected the registered primary raw root: {raw}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.clock-repair-", dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        staging.mkdir()
        convert = partial(_convert, baseline, raw, staging, manifest["devices"],
                          manifest["psi_storage_preference"], supplementary, allow_unresolved)
        results = map(convert, tasks) if workers == 1 else _parallel_shots(convert, tasks, workers)
        converted = {shot_id: (result, report) for shot_id, result, report in results}
        ordered = [str(record["shot_id"]) for record, _ in tasks]
        manifest.pop("supplement_batch_input", None)
        code = Path(__file__).parent
        names = (Path(__file__).name, "a100_east_clock_precision.py", "a100_east_irregular_gas_resampling.py",
                 "a100_east_reader.py", "a100_resampling.py", "prepare_a100_data.py", "prepare_a100_east_supplements.py")
        manifest.update(dataset_id=output.name, created_utc=datetime.now(timezone.utc).isoformat(),
                        shots=[converted[shot_id][0] for shot_id in ordered if converted[shot_id][0] is not None],
                        files=[{"path": path.relative_to(staging).as_posix(), "bytes": path.stat().st_size,
                                "sha256": _hash_file(path)} for path in sorted(staging.rglob("*")) if path.is_file()],
                        clock_repair={"baseline": str(baseline), "baseline_manifest_sha256": baseline_digest,
                                      "shots": {shot_id: converted[shot_id][1] for shot_id in ordered},
                                      "code_sha256": {name: _hash_file(code / name) for name in names}})
        write_json(staging / "manifest.json", manifest)
        digest = _hash_file(staging / "manifest.json")
        write_json(staging / "PILOT_READY.json", {"dataset_id": output.name, "manifest_sha256": digest,
                                                 "converted": sum(r["status"] == "converted" for r in manifest["shots"])})
        staging.rename(output)
    return {"output": str(output), "manifest_sha256": digest, "repaired_shots": len(manifest["shots"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shot", type=_shot_argument, action="append", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run(args.baseline, args.output, args.shot, args.workers)), flush=True)


if __name__ == "__main__":
    main()
