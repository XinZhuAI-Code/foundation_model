"""将已就绪的对齐批次转换成可核验、可续跑的固定径向网格批次。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from shutil import rmtree
from time import sleep

import numpy as np

import unify_a100_profiles as unifier
from prepare_a100_data import DEVICES, _hash_file, write_json
from verify_a100_radial_view import _manifest, verify


POINTS = 65
BATCH = re.compile(r"batch-(\d{5})")
PRE_SCRATCH_MAST_CODE = "6d2fe003ba0983ebf1dce4f50bd9335f517a429548ee7e2bf7071dae7a16796e"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest_json(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _atomic_json(path, data):
    temporary = path.with_name(f".{path.name}.partial")
    write_json(temporary, data)
    temporary.replace(path)


@contextmanager
def _campaign_lock(output):
    """锁由文件描述符持有，进程退出后可自动接续。"""
    with (output / ".radialization.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.lockf(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _q_inputs(directory, raw_plan):
    if directory is None:
        status = "pending_bundle" if raw_plan["device"] == "MAST" else "not_applicable"
        return {"status": status}, {}, {}
    if raw_plan["device"] != "MAST":
        raise ValueError("Only MAST has a q(psi_norm) supplement")
    files = {name: directory / name for name in ("provenance.json", "rejected.json", "export_summary.json")}
    provenance = _json(files["provenance.json"])
    rejected = _json(files["rejected.json"]) if files["rejected.json"].is_file() else {}
    if provenance.keys() & rejected.keys():
        raise ValueError(f"Accepted and rejected q IDs overlap in {directory}")
    summary = _json(files["export_summary.json"]) if files["export_summary.json"].is_file() else {}
    status = "partial_bundle"
    if summary.get("shot_list_sha256") == raw_plan["shot_list_sha256"]:
        if (summary.get("requested") != raw_plan["shots"] or summary.get("exported") != len(provenance)
                or summary.get("rejected") != len(rejected) or len(provenance) + len(rejected) != raw_plan["shots"]):
            raise ValueError(f"q export summary does not account for all requested MAST shots in {directory}")
        status = "corpus_surveyed"
    return {"status": status, "directory": str(directory),
            "manifest_sha256": {name: _hash_file(path) for name, path in files.items() if path.is_file()}}, provenance, rejected


def _scope(batch, raw, raw_digest, plan, q_dir, provenance, rejected):
    available, missing, rejected_here = {}, [], []
    for shot in raw["shots"]:
        if shot["device"] != plan["device"]:
            raise ValueError(f"Wrong device in raw batch {batch}: {shot['device']}")
        if plan["device"] != "MAST" or shot["status"] != "converted":
            continue
        shot_id = shot["shot_id"]
        if not shot_id.isdecimal():
            raise ValueError(f"Invalid MAST shot ID in {batch}: {shot_id}")
        if q_dir is not None:
            extract = q_dir / f"{shot_id}.npz"
            if extract.is_file() != (shot_id in provenance):
                raise ValueError(f"q extract and provenance disagree for {shot_id} in {q_dir}")
            if shot_id in provenance:
                digest = _hash_file(extract)
                if provenance[shot_id].get("extract_sha256", digest) != digest:
                    raise ValueError(f"q extract checksum mismatch: {extract}")
                available[shot_id] = digest
                continue
        (rejected_here if shot_id in rejected else missing).append(shot_id)
    if missing and plan["mast_q_supplement"]["status"] == "corpus_surveyed":
        raise ValueError(f"q corpus survey does not cover MAST shots {missing}")
    return {"plan_sha256": _digest_json(plan), "raw_manifest_sha256": raw_digest,
            "radial_code_sha256": plan["code_sha256"]["unify_a100_profiles.py"],
            "mast_q_status": plan["mast_q_supplement"]["status"], "mast_q_extracts_sha256": available,
            "mast_q_rejected_shots": rejected_here, "mast_q_unresolved_shots": missing}


def _verify_scope(target, batch, scope, grid, reference, *, unstamped=False, runtime_code=None):
    manifest, _ = _manifest(target)
    if manifest.get("source_manifests") != {str(batch): scope["raw_manifest_sha256"]}:
        raise ValueError(f"Incorrect raw source digest in {target}")
    if manifest.get("radial_grid_reference") != str(grid):
        raise ValueError(f"Incorrect radial grid reference in {target}")
    compatible_unstamped = (unstamped and "radial_batch_input" not in manifest
                             and scope["radial_code_sha256"] == PRE_SCRATCH_MAST_CODE
                             and runtime_code is not None and manifest.get("radial_code_sha256") == runtime_code)
    if manifest.get("radial_code_sha256") != scope["radial_code_sha256"] and not compatible_unstamped:
        raise ValueError(f"Incorrect radial implementation digest in {target}")
    if manifest.get("radial_batch_input") != scope and not (unstamped and "radial_batch_input" not in manifest):
        raise ValueError(f"Radial batch scope differs in {target}; use the corresponding versioned campaign")
    for key, spec in manifest["radial_grids"].items():
        if key in reference:
            if any(spec.get(name) != reference[key].get(name)
                   for name in ("axis", "coord_kind", "unit", "points", "values", "sha256")):
                raise ValueError(f"Grid {key} in {target} differs from the frozen registry")
        elif spec["axis"] == "major_radius" or spec["values"] != np.linspace(0, 1, POINTS).tolist():
            raise ValueError(f"Grid {key} in {target} requires a frozen registry entry")
    attempts = {r["shot_id"]: r["mast_q_psi_norm_added"] for r in manifest["shots"] if "mast_q_psi_norm_added" in r}
    if (attempts.keys() != scope["mast_q_extracts_sha256"].keys()
            or {shot for shot, added in attempts.items() if added} != set(manifest["mast_q_psi_norm_shots"])):
        raise ValueError(f"q supplement accounting differs in {target}")
    for record in manifest["shots"]:
        if not record.get("mast_q_psi_norm_added"):
            continue
        shot = _json(target / record["directory"] / "shot.json")
        extracted = [field["source_metadata"].get("bundle_sha256") for field in shot["fields"]
                     if field["path"] == unifier.Q_FLUX_PATH]
        if extracted != [scope["mast_q_extracts_sha256"][record["shot_id"]]]:
            raise ValueError(f"q extract lineage differs for {record['shot_id']} in {target}")
    return manifest


def _clear_work(work, work_root):
    if work.is_symlink() or work.resolve().parent != work_root.resolve() or not BATCH.fullmatch(work.name):
        raise ValueError(f"Unsafe radial transaction directory: {work}")
    rmtree(work)


def _convert(task, output, work_root, grid, reference, q_dir, full_hash, scratch=None, runtime_code=None):
    batch, scope = task
    target = output / batch.name
    work = work_root / batch.name
    if target.exists():
        _verify_scope(target, batch, scope, grid, reference)
        report = verify(target, [batch], POINTS, full_hash)
        if work.exists():
            _clear_work(work, work_root)
        return batch.name, "verified", _hash_file(target / "manifest.json"), report

    staged = work / batch.name
    if work.exists():
        if not staged.is_dir():
            _clear_work(work, work_root)
        else:
            try:
                _manifest(staged)
            except (OSError, ValueError, KeyError):
                _clear_work(work, work_root)
    if not staged.exists():
        unifier.run([batch], staged, POINTS, q_dir, grid, _scratch=scratch)
    manifest = _verify_scope(staged, batch, scope, grid, reference, unstamped=True, runtime_code=runtime_code)
    if "radial_batch_input" not in manifest:
        if manifest["radial_code_sha256"] != scope["radial_code_sha256"]:
            # 保留冻结计划的兼容标识，同时登记此次实际运行的实现。
            manifest["radial_runtime_code_sha256"] = manifest["radial_code_sha256"]
            manifest["radial_code_sha256"] = scope["radial_code_sha256"]
        manifest["radial_batch_input"] = scope
        _atomic_json(staged / "manifest.json", manifest)
        ready = _json(staged / "PILOT_READY.json")
        ready["manifest_sha256"] = _hash_file(staged / "manifest.json")
        _atomic_json(staged / "PILOT_READY.json", ready)
    report = verify(staged, [batch], POINTS, full_hash)
    digest = _hash_file(staged / "manifest.json")
    staged.rename(target)
    _clear_work(work, work_root)
    return batch.name, "converted", digest, report


def _frozen_plan(existing, current):
    if existing == current:
        return existing
    compatible = {**current, "code_sha256": {**current["code_sha256"], "unify_a100_profiles.py": PRE_SCRATCH_MAST_CODE}}
    if current["device"] == "MAST" and existing == compatible:
        return existing
    raise ValueError("Frozen radial campaign differs; use a new versioned output directory")


def run(source, output, grid, *, q_dir=None, workers=2, follow=False, poll_seconds=15, max_batches=None, full_hash=False,
        scratch_dir=None, scratch_max_mib=unifier.SCRATCH_MAX_MIB):
    if (source == output or source.is_relative_to(output) or output.is_relative_to(source)
            or (q_dir is not None and (q_dir.is_relative_to(output) or output.is_relative_to(q_dir)))):
        raise ValueError("Source, q export, and radial output campaigns require separate directories")
    if workers < 1 or poll_seconds <= 0 or (max_batches is not None and max_batches < 1):
        raise ValueError("Workers, polling interval and optional batch limit must be positive")
    scratch = unifier._scratch_budget(scratch_dir, scratch_max_mib,
                                      [source, output, grid, *([q_dir] if q_dir is not None else [])])
    raw_plan_path = source / "conversion-plan.json"
    raw_plan = _json(raw_plan_path)
    if raw_plan["device"] not in DEVICES or raw_plan["shots"] < 1 or raw_plan["batch_size"] < 1:
        raise ValueError(f"Invalid conversion plan in {source}")
    frozen, grid_digest = _manifest(grid.parent)
    if grid.name != "manifest.json" or raw_plan["grid_manifest_sha256"] != grid_digest:
        raise ValueError("The radial grid manifest must match the frozen conversion grid reference")
    reference = frozen["radial_grids"]
    q_state, provenance, rejected = _q_inputs(q_dir, raw_plan)
    dependencies = ("unify_a100_profiles.py", "prepare_a100_data.py", "a100_resampling.py", "a100_psi_codec.py")
    plan = {
        "schema": 1, "device": raw_plan["device"], "source": str(source),
        "conversion_plan_sha256": _hash_file(raw_plan_path), "grid_reference": str(grid),
        "grid_manifest_sha256": grid_digest, "points": POINTS, "mast_q_supplement": q_state,
        "code_sha256": {name: _hash_file(Path(__file__).with_name(name)) for name in dependencies},
    }
    runtime_code = plan["code_sha256"]["unify_a100_profiles.py"]
    total = (raw_plan["shots"] + raw_plan["batch_size"] - 1) // raw_plan["batch_size"]
    output.mkdir(parents=True, exist_ok=True)
    with _campaign_lock(output):
        plan_path = output / "radialization-plan.json"
        if plan_path.exists():
            plan = _frozen_plan(_json(plan_path), plan)
        else:
            _atomic_json(plan_path, plan)
        work_root = output / ".working"
        work_root.mkdir(exist_ok=True)
        if work_root.is_symlink() or work_root.resolve().parent != output:
            raise ValueError(f"Unsafe radial transaction root: {work_root}")
        processed, source_shots = {}, set()
        converted_now = 0
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            while True:
                tasks = []
                for batch in sorted(source.iterdir()):
                    match = BATCH.fullmatch(batch.name)
                    if not match or batch.name in processed or not (batch / "PILOT_READY.json").is_file():
                        continue
                    index = int(match[1])
                    if index >= total:
                        raise ValueError(f"Unexpected raw batch index: {batch}")
                    if not (output / batch.name).exists():
                        if max_batches is not None and converted_now >= max_batches:
                            continue
                        converted_now += 1
                    raw, digest = _manifest(batch)
                    expected = min(raw_plan["batch_size"], raw_plan["shots"] - index * raw_plan["batch_size"])
                    ids = {r["shot_id"] for r in raw["shots"]}
                    if len(ids) != expected or len(raw["shots"]) != expected or ids & source_shots:
                        raise ValueError(f"Unexpected or repeated shot scope in {batch}")
                    source_shots.update(ids)
                    tasks.append((batch, _scope(batch, raw, digest, plan, q_dir, provenance, rejected)))

                def convert(task):
                    return _convert(task, output, work_root, grid, reference, q_dir, full_hash, scratch, runtime_code)

                for batch_name, action, digest, report in pool.map(convert, tasks):
                    processed[batch_name] = digest
                    print(json.dumps({"batch": batch_name, "action": action, **report}), flush=True)
                if len(processed) == total or not follow or (max_batches is not None and converted_now >= max_batches):
                    break
                sleep(poll_seconds)
        finally:
            pool.shutdown(cancel_futures=True)
        result = {"device": plan["device"], "complete_batches": len(processed), "planned_batches": total,
                  "mast_q_status": q_state["status"], "plan_sha256": _digest_json(plan)}
        if len(processed) == total:
            ready = output / "RADIALIZATION_READY.json"
            expected = {**result, "batches": processed}
            if not ready.exists():
                _atomic_json(ready, expected)
            elif _json(ready) != expected:
                raise ValueError(f"Committed radial campaign READY differs: {ready}")
        if scratch is not None:
            print(json.dumps({"phase": "radial_scratch", **scratch.summary()}), flush=True)
        print(json.dumps(result), flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Device directory from convert_a100_corpus_batches.py")
    parser.add_argument("--output", type=Path, required=True, help="Versioned radial batch campaign")
    parser.add_argument("--grid-reference", type=Path, required=True, help="Verified pilot manifest.json")
    parser.add_argument("--mast-q-flux-dir", type=Path, help="Completed native MAST q extraction directory")
    parser.add_argument("--workers", type=int, default=2, help="Maximum concurrently active batches")
    parser.add_argument("--follow", action="store_true", help="Wait for additional raw batch commits")
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--max-batches", type=int, help="Maximum new batches for this invocation")
    parser.add_argument("--full-hash", action="store_true", help="Rehash even files hard-linked to the immutable raw batch")
    parser.add_argument("--scratch-dir", type=Path, help="Existing local directory for generated shot arrays")
    parser.add_argument("--scratch-max-mib", type=int, default=unifier.SCRATCH_MAX_MIB,
                        help="Total generated-array scratch budget across this process's workers")
    args = parser.parse_args()
    q_dir = args.mast_q_flux_dir.resolve() if args.mast_q_flux_dir else None
    run(args.source.resolve(), args.output.resolve(), args.grid_reference.resolve(), q_dir=q_dir,
        workers=args.workers, follow=args.follow, poll_seconds=args.poll_seconds, max_batches=args.max_batches,
        full_hash=args.full_hash, scratch_dir=args.scratch_dir, scratch_max_mib=args.scratch_max_mib)


if __name__ == "__main__":
    main()
