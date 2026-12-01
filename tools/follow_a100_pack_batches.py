"""发现已原子发布的批次，沿用冻结炮级划分逐批打包和校验。"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import errno
import json
import math
from pathlib import Path
import re
import stat
from time import monotonic, sleep

import assemble_a100_train_view as assembler
from follow_a100_east_merged_batches import _apply_repair, _receipt_path
from mirror_a100_train_view import _locked
from pack_a100_train_view import _group_key, _identity, _open_source, _read_json, _read_split, _under
from prepare_a100_data import _hash_file


BATCH_NAME = re.compile(r"batch-[0-9]+")
PILOT_READY = "PILOT_READY.json"


def _configuration(roots, sources, repair_sources):
    roots = dict.fromkeys(path.resolve() for path in roots)
    sources = tuple(path.resolve() for path in sources)
    repairs = {}
    for base, repair in repair_sources:
        base, repair = base.resolve(), repair.resolve()
        if base in repairs or base.is_relative_to(repair) or repair.is_relative_to(base):
            raise ValueError(f"Duplicate or overlapping repair source: {base} -> {repair}")
        roots[base] = None
        repairs[base] = repair
    for repair in repairs.values():
        if repair in roots or any(source.is_relative_to(repair) for source in sources):
            raise ValueError(f"Use the baseline route to discover repaired inputs: {repair}")
    if len(set(repairs.values())) != len(repairs):
        raise ValueError("Repair roots must be distinct")
    if not roots and not sources:
        raise ValueError("Provide at least one --batch-root, --source or --repair-source")
    return tuple(roots), sources, repairs


def _ready_stamp(marker):
    try:
        info = marker.stat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular readiness marker: {marker}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _ready_sources(roots, sources, repairs=()):
    paths = list(sources)
    for root in roots:
        if root.exists():
            if not root.is_dir():
                raise NotADirectoryError(root)
            paths.extend(path for path in sorted(root.iterdir()) if BATCH_NAME.fullmatch(path.name) and path.is_dir())
    ready = {}
    for path in paths:
        stamp = _ready_stamp(path / PILOT_READY)
        if stamp is not None:
            resolved = path.resolve()
            if path.parent in repairs and resolved != path:
                raise ValueError(f"Redirected baseline batch in repair scope: {path}")
            ready[resolved] = stamp
    return ready


def _ready_routes(available, repairs):
    ready, awaiting = {}, []
    for path, stamp in available.items():
        if path.parent in repairs:
            receipt = _receipt_path(repairs[path.parent], path.name)
            receipt_stamp = _ready_stamp(receipt)
            if receipt_stamp is None:
                awaiting.append(receipt)
                continue
            stamp = (stamp, receipt_stamp)
        ready[path] = stamp
    return ready, awaiting


def _effective_source(path, repairs):
    original = _open_source(path)
    if path.parent not in repairs:
        return original, None
    scopes = {path.parent: (repairs[path.parent], {path.name})}
    keys = [_group_key(record) for record in original.manifest["shots"]]
    effective, digest, evidence = _apply_repair(path, original.manifest, original.digest, keys, scopes)
    selected = original if effective == path else _open_source(effective)
    if selected.digest != digest:
        raise ValueError(f"Effective repair manifest changed while reading: {effective}")
    return selected, evidence


def _stage_routed(path, split_manifest, split_hash, staging, target_mib, repairs, transform=None):
    source, evidence = _effective_source(path, repairs)
    effective, digest = source.root, source.digest
    if transform is not None:
        revised = transform(effective, digest)
        effective, digest = Path(revised["effective"]), revised["manifest_sha256"]
    result = _stage_source(effective, split_manifest, split_hash, staging, target_mib, expected_digest=digest)
    return {**result, "baseline_source_path": str(path), "clock_repair": evidence}


def _stage_source(path, split_manifest, split_hash, staging, target_mib, *, expected_digest=None):
    source = assembler._source_header(path)
    if expected_digest is not None and source["manifest_sha256"] != expected_digest:
        raise ValueError(f"Effective repair manifest changed before staging: {path}")
    part, receipt_path = assembler._part_paths(staging, source["manifest_sha256"], split_hash)
    target_bytes = int(target_mib * 1024 * 1024)

    def receipt_matches():
        if not part.exists() or not receipt_path.exists():
            return False
        _, digest = assembler._read_part(part, source, split_hash, target_bytes)
        return _read_json(receipt_path) == assembler._receipt(source, digest, split_hash)

    result = {"source_path": str(path), "source": source, "part": str(part)}
    if _hash_file(split_manifest) != split_hash:
        raise ValueError(f"Frozen split changed while following batches: {split_manifest}")
    if receipt_matches():
        return {**result, "action": "reused"}
    with ExitStack() as claim:
        try:
            claim.enter_context(_locked(staging / ".pack-locks" / part.name))
        except OSError as exc:
            if exc.filename is not None or exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            return {**result, "action": "busy"}
        if receipt_matches():
            return {**result, "action": "reused"}
        assembler.stage([path], split_manifest, staging, target_mib)
        if not receipt_matches():
            raise ValueError(f"Packing did not produce the expected verification receipt: {receipt_path}")
    return {**result, "action": "staged"}


def run(roots, sources, split_manifest, staging, *, target_mib=256, workers=2, follow=False,
        poll_seconds=15, max_new=None, idle_timeout=None, repair_sources=(), segmentation_root=None,
        east_geometry=None, mast_store_root=None):
    if (workers < 1 or not math.isfinite(target_mib) or target_mib < 1 / (1024 * 1024)
            or not math.isfinite(poll_seconds) or poll_seconds <= 0 or (max_new is not None and max_new < 1)
            or (idle_timeout is not None and (not follow or not math.isfinite(idle_timeout) or idle_timeout <= 0))):
        raise ValueError("Invalid worker count, shard size, polling interval, batch limit or follow idle timeout")
    split_manifest, staging = split_manifest.resolve(), staging.resolve()
    roots, sources, repairs = _configuration(roots, sources, repair_sources)
    transform = None
    if segmentation_root is not None:
        import resegment_a100_aligned_views as segmentation

        segmentation_root = segmentation_root.resolve()
        mast_store_root = mast_store_root.resolve() if mast_store_root is not None else None
        if any(segmentation_root.is_relative_to(path) or path.is_relative_to(segmentation_root)
               for path in (*roots, *sources, *repairs.values(), staging)):
            raise ValueError("Use a separate root for effective aligned views")
        segmentation_root.mkdir(parents=True, exist_ok=True)
        policy = segmentation._policy(east_geometry, mast_store_root)

        def transform(path, digest):
            return segmentation._process(path, digest, segmentation_root, policy, east_geometry, mast_store_root)
    elif east_geometry is not None or mast_store_root is not None:
        raise ValueError("Supply --segmentation-root when registering geometry")
    _, _, split_hash = _read_split(split_manifest)
    snapshot = None if follow else _ready_routes(_ready_sources(roots, sources, repairs), repairs)
    counts = {"staged": 0, "reused": 0}
    active, active_paths, seen, retry_at = {}, set(), {}, {}
    awaiting = []
    last_stage = monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            if max_new is not None and counts["staged"] == max_new:
                stop = "max_new"
                break
            available, awaiting = (_ready_routes(_ready_sources(roots, sources, repairs), repairs)
                                   if follow else snapshot)
            now = monotonic()
            for path, stamp in available.items():
                if len(active) == workers or (max_new is not None and counts["staged"] + len(active) == max_new):
                    break
                if path in active_paths or seen.get(path) == stamp or now < retry_at.get(path, 0):
                    continue
                inputs = path, split_manifest, split_hash, staging, target_mib
                task = (pool.submit(_stage_routed, *inputs, repairs, transform) if path.parent in repairs or transform is not None
                        else pool.submit(_stage_source, *inputs))
                active[task] = (path, stamp)
                active_paths.add(path)
            if not active:
                if not follow:
                    stop = "snapshot"
                    break
                remaining = poll_seconds if idle_timeout is None else idle_timeout - (now - last_stage)
                if remaining <= 0:
                    stop = "idle_timeout"
                    break
                sleep(min(poll_seconds, remaining))
                continue

            done, _ = wait(active, timeout=poll_seconds if follow else None, return_when=FIRST_COMPLETED)
            for task in done:
                path, stamp = active.pop(task)
                active_paths.remove(path)
                result = task.result()
                action = result["action"]
                if action == "busy":
                    retry_at[path] = monotonic() + poll_seconds
                    if not follow:
                        seen[path] = stamp
                else:
                    retry_at.pop(path, None)
                    seen[path] = stamp
                    counts[action] += 1
                    if action == "staged":
                        last_stage = monotonic()
                print(json.dumps(result, ensure_ascii=False), flush=True)

    report = {**counts, "busy": len(retry_at), "stop": stop, "split_manifest_sha256": split_hash}
    if repairs:
        report.update(repair_sources={str(base): str(root) for base, root in sorted(repairs.items())},
                      awaiting_repair_receipts=len(awaiting))
    print(json.dumps(report), flush=True)
    return report


def _planned_batches(base):
    path = base / "conversion-plan.json"
    if not path.is_file():
        return None
    plan = _read_json(path)
    shots, size = plan["shots"], plan["batch_size"]
    if type(shots) is not int or type(size) is not int or shots < 1 or size < 1:
        raise ValueError(f"Invalid baseline batch plan: {path}")
    return {f"batch-{index:05d}": min(size, shots - first)
            for index, first in enumerate(range(0, shots, size))}


def _shot_identity(source, record):
    if "directory" not in record:
        if record["status"] == "converted":
            raise ValueError(f"Converted shot has no metadata directory: {source.root} {_group_key(record)}")
        return "experiment", _group_key(record), str(record["shot_id"])
    path = _under(source.root, record["directory"]) / "shot.json"
    source.verified(path)
    kind, parent, identity = _identity(record, _read_json(path)["source"])
    if kind == "simulation" and record["status"] != "converted":
        raise ValueError(f"Unconverted simulation is outside the training census: {path}")
    return kind, parent, identity


def source_list(roots, sources, *, repair_sources=(), expected_shots=None, split_manifest=None):
    """核对最终实验炮表并返回组装需要的逐批有效路径。"""
    roots, sources, repairs = _configuration(roots, sources, repair_sources)
    split_hash, assignments = None, None
    if split_manifest is not None:
        _, assignments, split_hash = _read_split(split_manifest.resolve())
        if expected_shots is not None and expected_shots != len(assignments):
            raise ValueError("Expected experiment count differs from the frozen split")
        expected_shots = len(assignments)
    if type(expected_shots) is not int or expected_shots < 1:
        raise ValueError("List sources with a positive --expected-shots or the exact --split-manifest")
    available = _ready_sources(roots, sources, repairs)
    for root in roots:
        if not any(path.parent == root for path in available):
            raise ValueError(f"No published batches under configured root: {root}")
    if missing := sorted(set(sources) - available.keys()):
        raise ValueError(f"Standalone inputs are not published: {[str(path) for path in missing]}")
    plans = {base: _planned_batches(base) for base in repairs}
    for base, plan in plans.items():
        if plan is None:
            continue
        actual = {path.name for path in available if path.parent == base}
        if actual != plan.keys():
            raise ValueError(f"Baseline plan is incomplete or differs for {base}: "
                             f"{len(plan.keys() - actual)} missing, {len(actual - plan.keys())} unexpected")
    available, awaiting = _ready_routes(available, repairs)
    if awaiting:
        raise ValueError(f"{len(awaiting)} required repair receipts pending: {[str(path) for path in awaiting[:5]]}")

    records, digests, experiments, simulations, parents = [], set(), set(), set(), set()
    for path in sorted(available):
        source, repair = _effective_source(path, repairs)
        if source.digest in digests:
            raise ValueError(f"Duplicate effective source manifest: {source.root}")
        digests.add(source.digest)
        count = 0
        shots = source.manifest["shots"]
        plan = plans.get(path.parent)
        if plan is not None and len(shots) != plan[path.name]:
            raise ValueError(f"Shot count differs from frozen baseline partition: {path}")
        for record in shots:
            kind, parent, identity = _shot_identity(source, record)
            if kind == "experiment":
                if parent in experiments:
                    raise ValueError(f"Experiment shot occurs in more than one selected source: {parent}")
                experiments.add(parent)
                count += 1
            else:
                key = record["device"], identity
                if key in simulations:
                    raise ValueError(f"Simulation trajectory occurs in more than one selected source: {key}")
                simulations.add(key)
                parents.add(parent)
        entry = {"baseline": str(path), "path": str(source.root), "manifest_sha256": source.digest,
                 "experiment_shots": count}
        if repair is not None:
            entry["clock_repair"] = repair
        records.append(entry)
    if len(experiments) != expected_shots:
        raise ValueError(f"Experiment census has {len(experiments)} shots, expected {expected_shots}")
    if assignments is not None and experiments != assignments.keys():
        raise ValueError(f"Experiment census differs from frozen split: {len(assignments.keys() - experiments)} missing, "
                         f"{len(experiments - assignments.keys())} unexpected")
    if parents - experiments:
        raise ValueError(f"Simulation parents absent from the selected experiment census: {sorted(parents - experiments)[:5]}")
    return {"schema": 1, "sources": [entry["path"] for entry in records], "source_records": records,
            "experiment_shots": len(experiments), "simulation_trajectories": len(simulations),
            "split_manifest_sha256": split_hash,
            "repair_sources": {str(base): str(root) for base, root in sorted(repairs.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, action="append", default=[],
                        help="Directory containing published batch-<number> subdirectories")
    parser.add_argument("--source", type=Path, action="append", default=[], help="Standalone published view")
    parser.add_argument("--repair-source", type=Path, nargs=2, action="append", default=[],
                        metavar=("BASE_ROOT", "REPAIR_ROOT"), help="Select each baseline batch through its repair receipt")
    parser.add_argument("--list-sources", action="store_true", help="Read-only JSON of exact inputs for final assembly")
    parser.add_argument("--expected-shots", type=int, help="Expected number of experimental shot records in the source list")
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--staging", type=Path, help="Assembler staging directory")
    parser.add_argument("--target-mib", type=float, default=256)
    parser.add_argument("--segmentation-root", type=Path, help="Prepare effective aligned views before packing")
    parser.add_argument("--east-geometry", type=Path, nargs=2, metavar=("MACHINE", "PCPF_MAPPING"))
    parser.add_argument("--mast-geometry-store-root", type=Path)
    parser.add_argument("--workers", type=int, default=2, help="Maximum concurrently active batches")
    parser.add_argument("--follow", action="store_true", help="Wait for newly published inputs")
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--max-new", type=int, help="Stop after this many new verification receipts")
    parser.add_argument("--idle-timeout", type=float, help="Stop following after this many seconds without new work")
    args = parser.parse_args()
    if args.list_sources:
        if args.follow or any((args.staging, args.segmentation_root, args.east_geometry, args.mast_geometry_store_root)):
            parser.error("--list-sources is read-only and cannot follow or write to staging")
        result = source_list(args.batch_root, args.source, repair_sources=args.repair_source,
                             expected_shots=args.expected_shots, split_manifest=args.split_manifest)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return
    if args.split_manifest is None or args.staging is None or args.expected_shots is not None:
        parser.error("Staging requires --split-manifest and --staging. --expected-shots is for --list-sources.")
    east_geometry = None
    if args.east_geometry:
        from a100_east_geometry import load_east_geometry

        east_geometry = load_east_geometry(*args.east_geometry)
    run(args.batch_root, args.source, args.split_manifest, args.staging, target_mib=args.target_mib,
        workers=args.workers, follow=args.follow, poll_seconds=args.poll_seconds, max_new=args.max_new,
        idle_timeout=args.idle_timeout, repair_sources=args.repair_source, segmentation_root=args.segmentation_root,
        east_geometry=east_geometry, mast_store_root=args.mast_geometry_store_root)


if __name__ == "__main__":
    main()
