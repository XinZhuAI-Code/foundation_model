"""按冻结炮表完成候选训练视图、归一化和验收产物，支持按阶段续跑。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import assemble_a100_train_view as assembly
import audit_a100_train_view_fields as field_audit
import build_a100_equilibrium_time_provenance as time_audit
import fit_a100_normalization as normalization
import follow_a100_pack_batches as follow
import resegment_a100_aligned_views as segmentation
import seal_a100_train_view as acceptance
import verify_a100_packed_view as verifier
from mirror_a100_train_view import HASH, _file, _locked, _safe_name, _size
from pack_a100_train_view import READY, _read_json, _read_split
from prepare_a100_data import _hash_file


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _emit(phase, action, **details):
    print(json.dumps({"finalize_phase": phase, "action": action, **details}, ensure_ascii=False), flush=True)


def _record(path, data):
    if path.exists():
        _require(_read_json(path) == data, f"Existing phase receipt differs: {path}")
    else:
        assembly._atomic_json(path, data, create=True)


def _phase(receipts, name, binding, action, *, reverify=False):
    path = receipts / f"{name}.json"
    started = monotonic()
    previous = _read_json(path) if path.exists() else None
    if previous is not None:
        _require(previous["schema"] == 1 and previous["phase"] == name and previous["binding"] == binding,
                 f"Existing receipt binds another phase input: {path}")
    _emit(name, "checking" if previous else "started")
    try:
        result = action(None if reverify or not previous else previous["result"])
        _record(path, {"schema": 1, "phase": name, "binding": binding, "result": result})
    except Exception as error:
        _emit(name, "failed", error=str(error))
        raise
    _emit(name, "verified_again" if previous and reverify else "reused" if previous else "complete",
          elapsed_seconds=round(monotonic() - started, 3), receipt=str(path))
    return result


def _paths(work, staging, candidate, inputs):
    outputs = (work, staging, candidate)
    for index, output in enumerate(outputs):
        _require(all(not output.is_relative_to(other) and not other.is_relative_to(output)
                     for other in (*outputs[:index], *inputs)), f"Use a separate output path: {output}")


def _simulation_requirement(text):
    parts = text.split(":")
    if len(parts) != 5 or not all(parts) or parts[-1] not in {"train", "val", "test"}:
        raise argparse.ArgumentTypeError("Expected DEVICE:TRAJECTORY:PARENT_DEVICE:PARENT_SHOT:SPLIT")
    device, trajectory, parent_device, parent_shot, split = parts
    return {"device": device, "trajectory_id": trajectory, "parent_device": parent_device,
            "parent_shot_id": parent_shot, "split": split}


def _ordered_simulations(items):
    return sorted(items, key=lambda item: (item["device"], item["trajectory_id"]))


def _segmented(work, list_path, source_list, workers, east_geometry, mast_store_root):
    result = segmentation.run([], list_path, work / "segmentation", workers=workers, east_geometry=east_geometry,
                              mast_store_root=mast_store_root)
    index = Path(result["index"])
    report = _read_json(index)
    entries = report["by_baseline_manifest_sha256"]
    original = source_list["source_records"]
    effective = [entries[record["manifest_sha256"]] for record in original]
    _require(len(original) == len(entries) and [item["effective"] for item in effective] == report["sources"],
             "Segmentation index does not preserve the exact selected source list")
    return {"index": str(index), "index_sha256": _hash_file(index), "views": result["views"],
            "affected_shots": result["affected_shots"], "geometry_affected_shots": result["geometry_affected_shots"],
            "sources": [{"path": item["effective"], "manifest_sha256": item["manifest_sha256"]} for item in effective]}


def _stage(sources, split, split_hash, staging, target_mib, workers, wait_seconds):
    target_bytes = int(target_mib * 1024 * 1024)

    def stage_one(item):
        path = Path(item["path"])
        deadline = monotonic() + wait_seconds
        while True:
            result = follow._stage_source(path, split, split_hash, staging, target_mib,
                                          expected_digest=item["manifest_sha256"])
            if result["action"] != "busy":
                break
            remaining = deadline - monotonic()
            _require(remaining > 0, f"Timed out waiting for another staging worker: {path}")
            sleep(min(5, remaining))
        part = Path(result["part"])
        source = result["source"]
        _, digest = assembly._read_part(part, source, split_hash, target_bytes)
        _emit("staged", result["action"], source=str(path), part=str(part))
        return {**source, "packed_manifest_sha256": digest}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        lineage = list(pool.map(stage_one, sources))
    return {"sources": lineage}


def _candidate(candidate, paths, split, split_hash, staging, target_mib, lineage, census, simulations):
    if not candidate.exists():
        assembly.assemble(paths, split, staging, candidate, target_mib)
    manifest_path = _file(candidate, "manifest.json")
    digest = _hash_file(manifest_path)
    manifest = _read_json(manifest_path)
    ready_path = _file(candidate, READY)
    identity = {"dataset_id": candidate.name, "manifest_sha256": digest}
    _require(_read_json(ready_path) == {**identity, "status": "candidate"}
             and manifest["dataset_id"] == candidate.name and manifest["status"] == "candidate"
             and manifest["format"] == "packed_train_view_v1" and manifest["normalization"] is None
             and manifest["sources"] == lineage and manifest["split_manifest_sha256"] == split_hash
             and manifest["experiment_coverage"] == {"mode": "complete", "shots": census["experiment_shots"]}
             and manifest["target_shard_bytes"] == int(target_mib * 1024 * 1024),
             f"Candidate does not bind the frozen source list, split or packing settings: {candidate}")
    sim = []
    with _file(candidate, "shots.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["source_kind"] == "simulation":
                sim.append({key: row[key] for key in ("device", "trajectory_id", "parent_device", "parent_shot_id", "split")})
    sim = _ordered_simulations(sim)
    _require(len(sim) == census["simulation_trajectories"] and (not simulations or sim == simulations),
             f"Candidate simulation trajectories, parent identities or splits differ: {sim}")
    return {**identity, "ready_sha256": _hash_file(ready_path), "experiment_shots": census["experiment_shots"],
            "simulations": sim, "inventory_files": len(manifest["files"]), "logical_bytes": manifest["logical_bytes"]}


def _full_verification(candidate, split, assembled, previous, hash_workers=1, shard_workers=1, *,
                       full_verifier=verifier):
    if previous is None:
        _emit("04-full-verification", "scope", files=assembled["inventory_files"], logical_bytes=assembled["logical_bytes"])
        report = full_verifier.run(candidate, full_hash=True, split_manifest=split, hash_workers=hash_workers,
                                   shard_workers=shard_workers)
    else:
        report = previous
    _require(report["full_hash"] is True and report["dataset_id"] == assembled["dataset_id"]
             and report["manifest_sha256"] == assembled["manifest_sha256"]
             and report["files"] == assembled["inventory_files"]
             and report["shots"] + report["rejected"] == assembled["experiment_shots"] + len(assembled["simulations"]),
             "Full verification report does not bind the candidate and its exact census")
    return report


def _normalization(candidate, path, identity, settings, workers, previous, *, group_waveforms=False):
    if previous is not None:
        _require(_hash_file(_file(path.parent, path.name)) == previous["sha256"], f"Normalization has changed: {path}")
        return previous
    names = {entry["path"] for entry in _read_json(candidate / "manifest.json")["files"]}

    def validate(produced):
        data, count = acceptance._normalization(candidate, produced, names, identity)
        report = json.loads(data)
        _require(report["sample_limit"] == settings["sample_limit"] and report["seed"] == settings["seed"]
                 and report["shared_ids_allowlist"] == settings["shared"], f"Normalization settings differ: {produced}")
        return {"path": str(path), "sha256": sha256(data).hexdigest(), "train_keys": count}

    if path.exists():
        return validate(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".normalization-", dir=path.parent) as directory:
        pending = Path(directory) / path.name
        normalization.run(candidate, pending, workers=workers, group_waveforms=group_waveforms, **settings)
        result = validate(pending)
        pending.rename(path)
    return result


def _evidence(candidate, path, identity, kind, previous):
    expected_format = field_audit.AUDIT_FORMAT if kind == "field" else time_audit.FORMAT
    if not path.exists():
        _require(previous is None, f"Completed evidence is missing: {path}")
        builder = field_audit.audit if kind == "field" else time_audit.run
        builder(candidate, path)
    header = _file(path, "manifest.json").read_bytes()
    digest = sha256(header).hexdigest()
    if previous is not None:
        _require(digest == previous["sha256"], f"Evidence manifest has changed: {path}")
    report = json.loads(header)
    _require(report["format"] == expected_format and all(report[key] == value for key, value in identity.items()),
             f"Evidence does not bind the candidate: {path}")
    if kind == "field" and previous is None:
        count = field_audit.verify(candidate, path)["verified_files"]
    else:
        listed = {"manifest.json"}
        for entry in report["files"]:
            name, size, checksum = entry["path"], entry["bytes"], entry["sha256"]
            _safe_name(name)
            payload = _file(path, name)
            _require(name not in listed and type(size) is int and size >= 0 and HASH.fullmatch(checksum)
                     and _size(payload) == size and (previous is not None or _hash_file(payload) == checksum),
                     f"Evidence payload differs: {payload}")
            listed.add(name)
        actual = set()
        for payload in path.rglob("*"):
            _require(not payload.is_symlink(), f"Redirected evidence path: {payload}")
            if payload.is_file():
                actual.add(payload.relative_to(path).as_posix())
        required = {"fields.jsonl"} if kind == "time" else field_audit.PAYLOADS
        _require(actual == listed and required <= listed, f"Evidence inventory differs: {path}")
        count = len(listed) - 1
    return {"path": str(path), "format": expected_format, "sha256": digest, "verified_files": count}


def run(args):
    work, staging, candidate, split = (path.resolve() for path in (args.work, args.staging, args.candidate, args.split_manifest))
    hash_workers = getattr(args, "hash_workers", 1)
    shard_workers = getattr(args, "shard_workers", 1)
    verifier_module = getattr(args, "full_verifier_module", None)
    full_verifier = import_module(verifier_module) if verifier_module else verifier
    _require(math.isfinite(args.target_mib) and args.target_mib >= 1 / (1024 * 1024)
             and math.isfinite(args.stage_wait_seconds) and args.stage_wait_seconds >= 0
             and min(args.resegment_workers, args.stage_workers, args.normalization_workers, args.sample_limit,
                     hash_workers, shard_workers) > 0
             and (args.expected_simulations is None or args.expected_simulations >= 0), "Invalid sizes, timeout or worker counts")
    east_paths = tuple(args.east_geometry or ())
    mast_store_root = args.mast_geometry_store_root.resolve() if args.mast_geometry_store_root is not None else None
    geometry_paths = (*east_paths, *([mast_store_root] if mast_store_root is not None else []))
    input_paths = tuple(path.resolve() for path in (*args.batch_root, *args.source, *geometry_paths,
                                                   *(path for pair in args.repair_source for path in pair), split))
    _paths(work, staging, candidate, input_paths)
    east_geometry = None
    if east_paths:
        import a100_east_geometry

        east_geometry = a100_east_geometry.load_east_geometry(*east_paths)
    required = _ordered_simulations(args.require_simulation)
    _require(len({(row["device"], row["trajectory_id"]) for row in required}) == len(required),
             "Duplicate required simulation identity")
    with _locked(work), _locked(candidate):
        _emit("source-list", "checking")
        census = follow.source_list(args.batch_root, args.source, repair_sources=args.repair_source,
                                    expected_shots=args.expected_shots, split_manifest=split)
        split_hash = census["split_manifest_sha256"]
        _, assignments, actual_split_hash = _read_split(split)
        _require(split_hash == actual_split_hash and all(assignments.get((row["parent_device"], row["parent_shot_id"])) == row["split"]
                                                        for row in required), "A required simulation has the wrong frozen parent split")
        simulations = census["simulation_trajectories"]
        _require((args.expected_simulations is None or simulations == args.expected_simulations)
                 and (not required or simulations == len(required)), "Selected simulation trajectory count differs")
        _paths(work, staging, candidate, tuple(Path(path) for path in census["sources"]))
        list_path = work / "source-list.json"
        _record(list_path, census)
        norm = {"sample_limit": args.sample_limit, "seed": args.normalization_seed, "shared": sorted(set(args.shared_ids))}
        phases = (follow, segmentation, assembly, assembly.packing, assembly.verifier, full_verifier,
                  normalization, acceptance, field_audit, time_audit)
        tool_digests = {module.__name__: _hash_file(Path(module.__file__)) for module in phases}
        tool_digests[Path(__file__).stem] = _hash_file(Path(__file__))
        plan = {"schema": 1, "candidate": str(candidate), "staging": str(staging), "split_manifest": str(split),
                "split_manifest_sha256": split_hash, "source_list_sha256": _hash_file(list_path),
                "required_simulations": required, "target_mib": args.target_mib, "normalization": norm,
                "tools_sha256": tool_digests, "segmentation": segmentation._policy(east_geometry, mast_store_root)}
        plan_path = work / "finalization-plan.json"
        _record(plan_path, plan)
        plan_hash = _hash_file(plan_path)
        _emit("source-list", "complete", experiment_shots=census["experiment_shots"], simulation_trajectories=simulations,
              sources=len(census["sources"]), path=str(list_path))
        receipts = work / "receipts"
        bind = {"plan_sha256": plan_hash}
        segmented = _phase(receipts, "01-segmentation", bind,
                           lambda _: _segmented(work, list_path, census, args.resegment_workers, east_geometry,
                                                mast_store_root))
        sources = segmented["sources"]
        staged = _phase(receipts, "02-staging", {**bind, "index_sha256": segmented["index_sha256"]},
                        lambda _: _stage(sources, split, split_hash, staging, args.target_mib,
                                         args.stage_workers, args.stage_wait_seconds))
        assembled = _phase(receipts, "03-candidate", bind,
                           lambda _: _candidate(candidate, [Path(item["path"]) for item in sources], split, split_hash,
                                                staging, args.target_mib, staged["sources"], census, required))
        identity = {key: assembled[key] for key in ("dataset_id", "manifest_sha256")}
        candidate_binding = {**bind, **identity, "ready_sha256": assembled["ready_sha256"]}
        full = _phase(receipts, "04-full-verification", candidate_binding,
                      lambda saved: _full_verification(candidate, split, assembled, saved, hash_workers, shard_workers,
                                                       full_verifier=full_verifier),
                      reverify=args.reverify)
        normalized = _phase(receipts, "05-normalization", candidate_binding,
                            lambda saved: _normalization(candidate, work / "normalization.json", identity,
                                                         norm, args.normalization_workers, saved,
                                                         group_waveforms=getattr(args, "group_waveforms", False)),
                            reverify=args.reverify)
        fields = _phase(receipts, "06-field-evidence", candidate_binding,
                        lambda saved: _evidence(candidate, work / "field-evidence", identity, "field", saved), reverify=args.reverify)
        times = _phase(receipts, "07-time-evidence", candidate_binding,
                       lambda saved: _evidence(candidate, work / "time-evidence", identity, "time", saved), reverify=args.reverify)
        report = {"schema": 1, "status": "candidate", "candidate": str(candidate), **candidate_binding,
                  "experiment_shots": assembled["experiment_shots"], "simulations": assembled["simulations"],
                  "full_verification": full, "normalization": normalized, "artifacts": [fields, times]}
        _record(work / "candidate-finalization.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, action="append", default=[])
    parser.add_argument("--source", type=Path, action="append", default=[])
    parser.add_argument("--repair-source", type=Path, nargs=2, action="append", default=[], metavar=("BASE", "REPAIR"))
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--expected-shots", type=int, help="Optional explicit expected experimental census count")
    parser.add_argument("--expected-simulations", type=int)
    parser.add_argument("--require-simulation", type=_simulation_requirement, action="append", default=[],
                        metavar="DEVICE:TRAJECTORY:PARENT_DEVICE:PARENT_SHOT:SPLIT",
                        help="Specify every allowed simulation and its required frozen parent split")
    parser.add_argument("--work", type=Path, required=True, help="Separate versioned work and evidence directory")
    parser.add_argument("--staging", type=Path, required=True, help="Existing or new versioned pack staging directory")
    parser.add_argument("--candidate", type=Path, required=True, help="Separate packed candidate directory")
    parser.add_argument("--target-mib", type=float, default=256)
    parser.add_argument("--resegment-workers", type=int, default=1)
    parser.add_argument("--stage-workers", type=int, default=2)
    parser.add_argument("--stage-wait-seconds", type=float, default=600)
    parser.add_argument("--east-geometry", type=Path, nargs=2, metavar=("MACHINE", "PCPF_MAPPING"))
    parser.add_argument("--mast-geometry-store-root", type=Path)
    parser.add_argument("--normalization-workers", type=int, default=1)
    parser.add_argument("--hash-workers", type=int, default=1, help="Concurrent candidate payload SHA-256 checks")
    parser.add_argument("--shard-workers", type=int, default=1, help="Concurrent candidate shard structure checks")
    parser.add_argument("--full-verifier-module", help="Use a separate full verifier while retaining staged receipt lineage")
    parser.add_argument("--group-waveforms", action="store_true", help="Group seeded waveform samples by storage shard")
    parser.add_argument("--sample-limit", type=int, default=8192)
    parser.add_argument("--normalization-seed", default="a100-normalization-v1")
    parser.add_argument("--shared-ids", action="append", default=[])
    parser.add_argument("--reverify", action="store_true", help="Rehash candidate and evidence payloads even with receipts")
    try:
        report = run(parser.parse_args())
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
