"""按炮提交 MAST Level 1 q 提取回执，可从已校验的炮续跑。"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import errno
from itertools import islice
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from export_a100_mast_q import _export, _stores
from prepare_a100_data import _hash_file, _shot_argument, write_json
from radialize_a100_corpus_batches import _atomic_json, _campaign_lock, _digest_json


PLAN = "export-plan.json"
RECEIPT = "receipt.json"
COPY_FALLBACK = {errno.EXDEV, errno.EACCES, errno.EPERM, errno.ENOTSUP, errno.EMLINK, errno.ENOSYS}


def _json(path):
    if path.is_symlink():
        raise ValueError(f"Unexpected symbolic path in MAST q export: {path}")
    return json.loads(path.read_bytes())


def _verify(directory, shot, digest):
    if directory.is_symlink() or directory.name != shot:
        raise ValueError(f"Unsafe MAST q receipt directory: {directory}")
    receipt = _json(directory / RECEIPT)
    status = receipt["status"]
    if (receipt["schema"] != 1 or receipt["shot_id"] != shot or receipt["plan_sha256"] != digest
            or status not in {"exported", "rejected"} or not isinstance(receipt["candidate_roots"], list)
            or not isinstance(receipt["errors"], list)):
        raise ValueError(f"Invalid MAST q receipt scope: {directory}")
    expected = {RECEIPT}
    if status == "exported":
        expected.add(f"{shot}.npz")
        payload = directory / f"{shot}.npz"
        if (not receipt["candidate_roots"] or payload.is_symlink() or not payload.is_file()
                or _hash_file(payload) != receipt["provenance"]["extract_sha256"]):
            raise ValueError(f"MAST q payload checksum mismatch: {payload}")
    elif receipt["provenance"] is not None or not receipt["errors"]:
        raise ValueError(f"Missing MAST q rejection evidence: {directory}")
    if {path.name for path in directory.iterdir()} != expected:
        raise ValueError(f"Unexpected MAST q shot payload: {directory}")
    return receipt


def _one(shots, shot, candidates, digest):
    destination = shots / shot
    with TemporaryDirectory(prefix=f".{shot}.partial-", dir=shots) as work:
        staged = Path(work) / shot
        staged.mkdir()
        _, provenance, errors = _export(shot, candidates, staged)
        receipt = {"schema": 1, "shot_id": shot, "plan_sha256": digest,
                   "status": "exported" if provenance is not None else "rejected",
                   "candidate_roots": [str(root) for root in candidates], "errors": errors, "provenance": provenance}
        write_json(staged / RECEIPT, receipt)
        _verify(staged, shot, digest)
        staged.rename(destination)
    return receipt


def extract(roots, shot_list, output, *, workers=1, start=0, stop=None, limit=None):
    if not roots or len(roots) != len(set(roots)) or any(not root.is_dir() or root.is_relative_to(output)
            or output.is_relative_to(root) for root in roots):
        raise ValueError("Choose distinct Level 1 roots and an independent receipt directory")
    keys = dict.fromkeys(_shot_argument(line.strip()) for line in shot_list.read_text(encoding="utf-8-sig").splitlines()
                         if line.strip())
    requested = [shot for device, shot in keys if device == "MAST"]
    stop = len(requested) if stop is None else stop
    if not 0 <= start < stop <= len(requested) or workers < 1 or (limit is not None and limit < 1):
        raise ValueError("Choose a valid half-open MAST index range, positive workers and optional positive limit")
    if any(not shot.isascii() for shot in requested):
        raise ValueError("MAST shot IDs must contain ASCII decimal digits")
    code = (Path(__file__), Path(__file__).with_name("export_a100_mast_q.py"),
            Path(__file__).with_name("a100_mast_level1_profiles.py"))
    plan = {"schema": 1, "level1_roots": [str(root) for root in roots], "requested_shots": requested,
            "shot_list_sha256": _hash_file(shot_list), "code_sha256": {path.name: _hash_file(path) for path in code}}
    digest = _digest_json(plan)
    output.mkdir(parents=True, exist_ok=True)
    with _campaign_lock(output):
        path = output / PLAN
        if path.exists():
            if _json(path) != plan:
                raise ValueError(f"Frozen MAST q export plan differs: {path}")
        else:
            _atomic_json(path, plan)
        shots = output / "shots"
        if shots.is_symlink():
            raise ValueError(f"Unsafe MAST q receipt root: {shots}")
        shots.mkdir(exist_ok=True)
        missing, statuses = [], {"exported": 0, "rejected": 0}
        for shot in requested[start:stop]:
            if (shots / shot).exists():
                receipt = _verify(shots / shot, shot, digest)
                statuses[receipt["status"]] += 1
            else:
                missing.append(shot)
        selected = missing[:limit]
        if selected:
            sources = [(root, _stores(root)) for root in roots]
            tasks = iter((shot, [root for root, inventory in sources if shot in inventory]) for shot in selected)
            with ThreadPoolExecutor(max_workers=min(workers, len(selected))) as pool:
                pending = {pool.submit(_one, shots, shot, candidates, digest)
                           for shot, candidates in islice(tasks, workers)}
                while pending:
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        receipt = future.result()
                        statuses[receipt["status"]] += 1
                        print(json.dumps({"shot_id": receipt["shot_id"], "status": receipt["status"]}), flush=True)
                        task = next(tasks, None)
                        if task is not None:
                            shot, candidates = task
                            pending.add(pool.submit(_one, shots, shot, candidates, digest))
    return {"start": start, "stop": stop, "plan_sha256": digest, "new_receipts": len(selected),
            "pending_receipts_in_range": len(missing) - len(selected), **statuses}


def _retain(source, target, digest):
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno not in COPY_FALLBACK:
            raise
        copyfile(source, target)
        if _hash_file(target) != digest:
            raise ValueError(f"Copied MAST q payload checksum mismatch: {target}") from error


def bundle(receipts, output):
    if output.exists() or output.is_relative_to(receipts) or receipts.is_relative_to(output):
        raise ValueError("Choose a separate, new directory for the complete legacy MAST q bundle")
    plan = _json(receipts / PLAN)
    requested = plan["requested_shots"]
    if (plan["schema"] != 1 or not requested or len(requested) != len(set(requested))
            or any(not shot.isascii() or not shot.isdecimal() for shot in requested)):
        raise ValueError("Invalid frozen MAST q extraction plan")
    shots = receipts / "shots"
    if shots.is_symlink():
        raise ValueError(f"Unsafe MAST q receipt root: {shots}")
    missing = [shot for shot in requested if not (shots / shot / RECEIPT).is_file()]
    if missing:
        raise ValueError(f"MAST q bundle awaits {len(missing)} receipts (first: {missing[0]})")
    digest = _digest_json(plan)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.partial-", dir=output.parent) as work:
        staged = Path(work) / output.name
        staged.mkdir()
        provenance, rejected, paired = {}, {}, 0
        for shot in requested:
            receipt = _verify(shots / shot, shot, digest)
            paired += bool(receipt["candidate_roots"])
            if receipt["status"] == "exported":
                metadata = receipt["provenance"]
                name = f"{shot}.npz"
                _retain(shots / shot / name, staged / name, metadata["extract_sha256"])
                provenance[shot] = metadata
            else:
                rejected[shot] = receipt["errors"]
        if not provenance:
            raise ValueError("No usable MAST q extracts in the completed scope")
        write_json(staged / "provenance.json", provenance)
        write_json(staged / "rejected.json", rejected)
        summary = {"level1_roots": plan["level1_roots"], "level2_root": None,
                   "shot_list_sha256": plan["shot_list_sha256"], "requested": len(requested),
                   "level1_directory_matches": paired, "exported": len(provenance), "rejected": len(rejected),
                   "finite_native_frames": sum(record["finite_frames"] for record in provenance.values())}
        write_json(staged / "export_summary.json", summary)
        staged.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("extract", help="Resume a frozen shot scope")
    export.add_argument("--level1-root", type=Path, action="append", required=True)
    export.add_argument("--shot-list", type=Path, required=True, help="Frozen global DEVICE:shot list")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--workers", type=int, default=1)
    export.add_argument("--start", type=int, default=0, help="First MAST index in the frozen list")
    export.add_argument("--stop", type=int, help="Exclusive final MAST index in the frozen list")
    export.add_argument("--max-new-shots", type=int)
    publish = commands.add_parser("bundle", help="Publish legacy radialization input after all receipts exist")
    publish.add_argument("--receipts", type=Path, required=True)
    publish.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "extract":
        result = extract([path.resolve() for path in args.level1_root], args.shot_list.resolve(), args.output.resolve(),
                         workers=args.workers, start=args.start, stop=args.stop, limit=args.max_new_shots)
    else:
        result = bundle(args.receipts.resolve(), args.output.resolve())
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
