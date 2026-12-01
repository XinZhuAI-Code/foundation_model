"""核对单挂载容量，凭完整哈希和七节点同读验收晋升同挂载的暂存版本。"""

import argparse
from contextlib import ExitStack
import ctypes
from datetime import datetime, timezone
import errno
from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path, PurePosixPath
from shutil import disk_usage
import stat
import sys

import audit_a100_release_io as io_audit
import mirror_a100_train_view as mirror
from assemble_a100_train_view import _atomic_json


CAPACITY_FORMAT = "a100_release_capacity_v1"
PROMOTION_FORMAT = "a100_accepted_release_promotion_v1"
JOURNAL_FORMAT = "a100_accepted_release_hardlink_journal_v1"


def _absolute(path):
    absolute = path.absolute()
    mirror._require(absolute == absolute.resolve(), f"Symbolic link or path redirection: {absolute}")
    return absolute


def _separate(first, second):
    mirror._require(not first.is_relative_to(second) and not second.is_relative_to(first),
                    f"Use separate paths: {first}, {second}")


def _directory(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    mirror._require(stat.S_ISDIR(info.st_mode), f"Expected directory: {path}")
    return info


def _mount(path, unmetered):
    if unmetered:
        return {"source": "unmetered", "free_bytes": None, "free_inodes": None, "allocation_unit_bytes": None}
    if not hasattr(os, "statvfs"):
        return {"source": "disk_usage", "free_bytes": disk_usage(path).free,
                "free_inodes": None, "allocation_unit_bytes": None}
    info = os.statvfs(path)
    unit = info.f_frsize or info.f_bsize
    return {"source": "statvfs", "free_bytes": info.f_bavail * unit if info.f_bavail >= 0 and unit > 0 else None,
            "free_inodes": info.f_favail if info.f_files > 0 and info.f_favail >= 0 else None,
            "allocation_unit_bytes": unit if unit > 0 else None}


def _entry_map(contract):
    entries = dict(contract.entries)
    for name, data in ((mirror.MANIFEST, contract.manifest), (mirror.READY, contract.ready)):
        entries[name] = mirror.Entry(len(data), sha256(data).hexdigest())
    return entries


def _unexpected(tree, entries):
    count, sample = 0, []

    def onerror(error):
        raise error

    for directory, dirs, files in os.walk(tree, followlinks=False, onerror=onerror):
        parent = Path(directory)
        for name in dirs:
            mirror._require(not (parent / name).is_symlink(), f"Redirected placement directory: {parent / name}")
        for name in files:
            relative = (parent / name).relative_to(tree).as_posix()
            if relative not in entries:
                count += 1
                if len(sample) < 5:
                    sample.append(relative)
    return count, sample


def _placement(tree, entries, fs, device, unit, link_source, hash_workers=1):
    mirror._require(tree != fs and tree.is_relative_to(fs), f"Placement must be below the filesystem anchor: {tree}")
    dirs = set()
    for name in entries:
        parent = mirror._file(tree, name).parent
        while parent != fs and parent not in dirs:
            dirs.add(parent)
            parent = parent.parent
    missing_dirs = set()
    for path in dirs:
        found = _directory(path)
        mirror._require(found is None or found.st_dev == device, f"Placement crosses a different filesystem: {path}")
        if found is None:
            missing_dirs.add(path)
    if link_source is not None:
        _separate(link_source, tree)
        info = _directory(link_source)
        mirror._require(info is not None and info.st_dev == device, f"Hardlink source is not on this filesystem: {link_source}")
    totals = {"verified_files_present": 0, "existing_payload_bytes": 0, "files_to_write": 0,
              "logical_bytes_to_write": 0, "minimum_allocated_bytes_to_write": 0,
              "files_to_hardlink": 0, "logical_bytes_to_hardlink": 0, "files_to_replace": 0}
    def verify_entry(item):
        name, entry = item
        target = mirror._file(tree, name)
        size = mirror._size(target)
        mirror._require(size is None or target.stat().st_dev == device, f"Placement file crosses a different filesystem: {target}")
        if size == entry.size and mirror._digest(target) == entry.digest:
            return "present", entry.size, False
        if size is not None:
            mirror._require(name not in mirror.CONTROL, f"Existing placement belongs to another version: {target}")
        link = None if name in mirror.CONTROL or link_source is None else mirror._file(link_source, name)
        if link is not None and mirror._matches(link_source, name, entry, rehash=True):
            mirror._require(link.stat().st_dev == device, f"Hardlink entry crosses a different filesystem: {link}")
            return "hardlink", entry.size, size is not None
        return "write", entry.size, size is not None

    for action, size, replaces in mirror._ordered_map(verify_entry, entries.items(), hash_workers):
        totals["files_to_replace"] += int(replaces)
        if action == "present":
            totals["verified_files_present"] += 1
            totals["existing_payload_bytes"] += size
        elif action == "hardlink":
            totals["files_to_hardlink"] += 1
            totals["logical_bytes_to_hardlink"] += size
        else:
            totals["files_to_write"] += 1
            totals["logical_bytes_to_write"] += size
            totals["minimum_allocated_bytes_to_write"] += ((size + unit - 1) // unit) * unit
    extra, sample = _unexpected(tree, entries) if tree.is_dir() else (0, [])
    return ({"tree": str(tree), "hardlink_source": str(link_source) if link_source else None, **totals,
             "unexpected_files": extra, "unexpected_files_sample": sample,
             "directories_to_create": len(missing_dirs), "additional_inodes": len(missing_dirs) + totals["files_to_write"]},
            missing_dirs)


def _fit(free, required_bytes, required_inodes, complete):
    blocks, inodes = free["free_bytes"], free["free_inodes"]
    if complete:
        return "complete"
    if ((blocks is not None and required_bytes > blocks) or (inodes is not None and required_inodes > inodes)):
        return "no_fit"
    if blocks is None and (required_bytes > 0 or required_inodes > 0):
        return "capacity_unknown"
    if inodes is None and required_inodes > 0:
        return "fits_reported_bytes"
    return "fits_reported_capacity"


def capacity(metadata, filesystem, placements, *, hardlinks=(), transient_bytes=0, transient_inodes=0,
             unmetered=False, hash_workers=1):
    metadata, filesystem = _absolute(metadata), _absolute(filesystem)
    anchor = _directory(filesystem)
    mirror._require(anchor is not None and min(transient_bytes, transient_inodes) >= 0, "Invalid filesystem anchor or transient budget")
    contract = mirror._contract(metadata)
    entries = _entry_map(contract)
    targets = {name: _absolute(tree) for name, tree in placements}
    links = {name: _absolute(tree) for name, tree in hardlinks}
    mirror._require(targets and len(placements) == len(targets) and len(hardlinks) == len(links) and links.keys() <= targets.keys(),
                    "Provide distinct placements and valid hardlink placement names")
    for index, tree in enumerate(targets.values()):
        for other in tuple(targets.values())[:index]:
            _separate(tree, other)
    free = _mount(filesystem, unmetered)
    unit = free["allocation_unit_bytes"] or 1
    planned, directories = {}, set()
    for name, tree in targets.items():
        planned[name], missing = _placement(tree, entries, filesystem, anchor.st_dev, unit, links.get(name), hash_workers)
        directories.update(missing)
    # 以同一挂载上的额外预算计入备份或传输的实测临时占用，避免重复计入已存在的文件。
    bytes_to_write = sum(item["logical_bytes_to_write"] for item in planned.values())
    minimum = sum(item["minimum_allocated_bytes_to_write"] for item in planned.values()) + transient_bytes
    inodes = len(directories) + sum(item["files_to_write"] for item in planned.values()) + transient_inodes
    complete = not (transient_bytes or transient_inodes) and all(
        item["verified_files_present"] == len(entries) for item in planned.values())
    conflict = any(item["unexpected_files"] for item in planned.values())
    status = "inventory_conflict" if conflict else _fit(free, minimum, inodes, complete)
    return {"format": CAPACITY_FORMAT, **mirror._identity(contract), "dataset_status": contract.status,
            "ready_sha256": sha256(contract.ready).hexdigest(),
            "observed_utc": datetime.now(timezone.utc).isoformat(), "filesystem": str(filesystem),
            "filesystem_device": anchor.st_dev, "reported_capacity": free,
            "dataset_files_including_controls": len(entries), "dataset_logical_bytes_including_controls": sum(e.size for e in entries.values()),
            "placements": planned, "transient_bytes": transient_bytes, "transient_inodes": transient_inodes,
            "logical_bytes_to_write": bytes_to_write, "minimum_additional_allocated_bytes": minimum,
            "directories_to_create": len(directories), "additional_inodes": inodes, "status": status,
            "basis": {"allocation": "per_file_allocation_unit_when_reported; directory metadata bytes unmeasured",
                      "credit": "existing files and optional hardlink source are checksum-verified",
                      "quota": "unmetered or unreported mount quotas require separate evidence"}}


def _file_evidence(path):
    path = _absolute(path)
    size = mirror._size(path)
    mirror._require(size is not None, f"Missing read evidence: {path}")
    return {"path": str(path), "bytes": size, "sha256": mirror._digest(path)}


def _audit_cohorts(view, cohorts, aggregates):
    mirror._require(cohorts and (not aggregates or len(aggregates) == len(cohorts)),
                    "Provide the seven original receipts for each cohort and optionally each corresponding aggregate")
    seen, reports = set(), []
    for index, inputs in enumerate(cohorts):
        paths = [_absolute(path) for path in inputs]
        mirror._require(len(paths) == len(io_audit.NODES) == len(set(paths)) and seen.isdisjoint(paths),
                        "Each read cohort requires seven distinct, unused original receipts")
        seen.update(paths)
        paths.sort()
        evidence = [_file_evidence(path) for path in paths]
        audit = io_audit.verify(view, paths)
        mirror._require(evidence == [_file_evidence(path) for path in paths], "Read cohort changed while being verified")
        canonical = json.dumps(audit, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
        report = {"raw_receipts": evidence, "aggregate_canonical_sha256": sha256(canonical).hexdigest(), "aggregate": audit}
        if aggregates:
            registered = _file_evidence(aggregates[index])
            data = Path(registered["path"]).read_bytes()
            mirror._require(sha256(data).hexdigest() == registered["sha256"] and json.loads(data) == audit,
                            f"Registered cohort aggregate differs: {aggregates[index]}")
            report["registered_aggregate"] = registered
        reports.append(report)
    return reports


def _rename_new(source, destination):
    if os.name == "nt":
        os.rename(source, destination)
        return
    if sys.platform == "linux":
        # RENAME_NOREPLACE 阻止不使用工具锁的写入方抢占目标时被覆盖。
        function = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
        if function is not None:
            function.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
            function.restype = ctypes.c_int
            if function(-100, os.fsencode(source), -100, os.fsencode(destination), 1) == 0:
                return
            error = ctypes.get_errno()
            if error not in {errno.ENOSYS, errno.ENOTSUP, errno.EINVAL}:
                raise OSError(error, os.strerror(error), str(destination))
    raise OSError(errno.ENOTSUP, "Filesystem does not provide atomic no-overwrite directory rename", str(destination))


def _sealed(contract, expected_sha256):
    manifest = json.loads(contract.manifest)
    prior = manifest.get("sealed_from") or {}
    normalization = manifest.get("normalization") or {}
    mirror._require(contract.status == "ready" and contract.dataset_id == "v1" and contract.digest == expected_sha256
                    and prior.get("dataset_id") and isinstance(prior.get("manifest_sha256"), str)
                    and mirror.HASH.fullmatch(prior["manifest_sha256"]) and normalization.get("fit_split") == "train"
                    and manifest.get("io_acceptance") and manifest.get("experiment_coverage", {}).get("mode") == "complete",
                    "Expected the exact sealed v1 release with complete experimental census and acceptance evidence")


def _inode(info):
    return {"device": info.st_dev, "inode": info.st_ino}


def _journal_binding(stage, destination, contract, final):
    return {"format": JOURNAL_FORMAT, **mirror._identity(contract), "stage": str(stage), "destination": str(destination),
            "ready_sha256": sha256(contract.ready).hexdigest(), "destination_inode": _inode(final)}


def _check_journal(journal, stage, destination, contract, staged, final):
    binding = _journal_binding(stage, destination, contract, final)
    source = journal.get("stage_inode")
    mirror._require(isinstance(source, dict) and source.keys() == {"device", "inode"}
                    and type(source["inode"]) is int and source["inode"] > 0 and source["device"] == final.st_dev
                    and (staged is None or source == _inode(staged))
                    and journal == {**binding, "stage_inode": source},
                    f"Promotion journal does not own the staged and destination directory inodes: {destination}")


def _same_link(stage, destination, name):
    source = mirror._file(stage, name).lstat()
    target = mirror._file(destination, name).lstat()
    mirror._require(stat.S_ISREG(source.st_mode) and stat.S_ISREG(target.st_mode)
                    and _inode(source) == _inode(target) and source.st_size == target.st_size,
                    f"Existing promotion payload is not the immutable staged inode: {destination / name}")


def _check_partial(stage, destination, contract):
    expected = set(contract.entries) | {mirror.MANIFEST}
    directories = {parent.as_posix() for name in expected for parent in PurePosixPath(name).parents}

    def onerror(error):
        raise error

    for parent, dirs, files in os.walk(destination, followlinks=False, onerror=onerror):
        parent = Path(parent)
        for name in dirs:
            path = parent / name
            relative = path.relative_to(destination).as_posix()
            mirror._require(relative in directories and not path.is_symlink(), f"Unowned promotion directory: {path}")
        for name in files:
            path = parent / name
            relative = path.relative_to(destination).as_posix()
            mirror._require(relative in expected, f"Unowned promotion file: {path}")
            _same_link(stage, destination, relative)


def _hardlink_release(stage, destination, journal_path, journal, contract, staged, *, hash_workers=1):
    if journal is None:
        # 目录的排他创建与 inode 凭据绑定后，才允许链接任何文件。
        destination.mkdir()
        final = destination.lstat()
        journal = {**_journal_binding(stage, destination, contract, final), "stage_inode": _inode(staged)}
        _atomic_json(journal_path, journal, create=True)
    _check_journal(journal, stage, destination, contract, stage.lstat(), destination.lstat())
    mirror._published_metadata(stage, contract)
    parents = {destination}
    for name in chain(contract.entries, (mirror.MANIFEST,)):
        source = mirror._file(stage, name)
        target = mirror._file(destination, name)
        if mirror._size(target) is not None:
            _same_link(stage, destination, name)
        else:
            if target.parent not in parents:
                target.parent.mkdir(parents=True, exist_ok=True)
                parents.add(target.parent)
            os.link(source, target)
    _check_partial(stage, destination, contract)
    mirror._require(mirror._file(destination, mirror.MANIFEST).read_bytes() == contract.manifest,
                    f"Hardlinked destination manifest changed: {destination}")
    mirror._inventory(destination, contract, {mirror.MANIFEST}, hash_workers=hash_workers)
    _check_journal(journal, stage, destination, contract, stage.lstat(), destination.lstat())
    mirror._published_metadata(stage, contract)
    # 仅最终标记的创建使训练端看到完整版本，os.link 拒绝覆盖已有标记。
    os.link(mirror._file(stage, mirror.READY), mirror._file(destination, mirror.READY))


def promote(stage, destination, expected_sha256, cohorts, receipt, *, aggregates=(), dry_run=False, hash_workers=1):
    stage, destination, receipt = map(_absolute, (stage, destination, receipt))
    _separate(stage, destination)
    journal_path = mirror._file(destination.parent, f".{destination.name}.promotion-journal.json")
    for evidence in (receipt, *aggregates, *(path for cohort in cohorts for path in cohort)):
        evidence = _absolute(evidence)
        _separate(stage, evidence)
        _separate(destination, evidence)
        _separate(journal_path, evidence)
    mirror._require(isinstance(expected_sha256, str) and mirror.HASH.fullmatch(expected_sha256)
                    and stage.name == destination.name == "v1" and _directory(stage.parent) is not None
                    and _directory(destination.parent) is not None,
                    "Provide exact SHA-256 and existing parent directories for stage and destination v1")
    with ExitStack() as locks:
        if not dry_run:
            for path in sorted({stage, destination, receipt}):
                locks.enter_context(mirror._locked(path))
        staged, final = _directory(stage), _directory(destination)
        mirror._require(staged is not None or final is not None, "No stage or promoted version to verify")
        if staged is not None:
            mirror._require(staged.st_dev == destination.parent.stat().st_dev,
                            "Stage and destination parent are on different filesystems")
        journal = json.loads(journal_path.read_bytes()) if mirror._size(journal_path) is not None else None
        if journal is not None:
            mirror._require(final is not None, f"Promotion journal has no owned destination: {journal_path}")
        partial = journal is not None and mirror._size(mirror._file(destination, mirror.READY)) is None
        mirror._require(not partial or staged is not None, "Resuming hardlink promotion requires its immutable stage")
        view = stage if final is None or partial else destination
        contract = mirror._contract(view)
        _sealed(contract, expected_sha256)
        if journal is not None:
            _check_journal(journal, stage, destination, contract, staged, final)
        if partial:
            _check_partial(stage, destination, contract)
        elif staged is not None and final is not None:
            mirror._published_metadata(stage, contract)
        mirror._inventory(view, contract, mirror.CONTROL, hash_workers=hash_workers)
        reports = _audit_cohorts(view, cohorts, aggregates)
        mirror._published_metadata(view, contract)
        record = {"format": PROMOTION_FORMAT, **mirror._identity(contract), "stage": str(stage), "destination": str(destination),
                  "ready_sha256": sha256(contract.ready).hexdigest(), "full_hash": True, "files_verified": len(contract.entries),
                  "bytes_verified": sum(entry.size for entry in contract.entries.values()), "cohorts": reports}
        size = mirror._size(receipt)
        if size is not None:
            mirror._require(json.loads(receipt.read_bytes()) == record, f"Existing promotion receipt differs: {receipt}")
        state = "verified_partial_staging" if partial else "already_promoted" if final is not None else "verified_staging"
        method = "hardlink_ready_last" if journal is not None else "rename_noreplace"
        if not dry_run:
            if partial:
                _hardlink_release(stage, destination, journal_path, journal, contract, staged, hash_workers=hash_workers)
                state = "promoted"
            elif final is None:
                try:
                    _rename_new(stage, destination)
                except OSError as error:
                    if error.errno != errno.ENOTSUP:
                        raise
                    _hardlink_release(stage, destination, journal_path, None, contract, staged, hash_workers=hash_workers)
                    method = "hardlink_ready_last"
                state = "promoted"
            if size is None:
                _atomic_json(receipt, record, create=True)
        return {**mirror._identity(contract), "state": state, "method": method, "destination": str(destination),
                "journal": str(journal_path) if method == "hardlink_ready_last" else None, "files_verified": len(contract.entries),
                "cohorts_verified": len(reports), "receipt": str(receipt),
                "receipt_sha256": mirror._digest(receipt) if receipt.is_file() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cap = commands.add_parser("capacity", help="Check placements on one mounted filesystem")
    cap.add_argument("--metadata", type=Path, required=True)
    cap.add_argument("--filesystem", type=Path, required=True, help="Existing mount anchor on this node")
    cap.add_argument("--placement", nargs=2, action="append", required=True, metavar=("NAME", "TREE"))
    cap.add_argument("--hardlink-from", nargs=2, action="append", default=[], metavar=("NAME", "TREE"))
    cap.add_argument("--transient-bytes", type=int, default=0, help="Measured additional backup or transport bytes on this mount")
    cap.add_argument("--transient-inodes", type=int, default=0)
    cap.add_argument("--unmetered", action="store_true", help="Do not treat object-storage statvfs as a quota measurement")
    cap.add_argument("--hash-workers", type=int, default=1, help="Concurrent placement checksum checks")
    cap.add_argument("--receipt", type=Path, help="New external capacity snapshot JSON")
    ready = commands.add_parser("promote", help="Fully verify and promote a sealed v1 directory on the same filesystem")
    ready.add_argument("--stage", type=Path, required=True)
    ready.add_argument("--destination", type=Path, required=True)
    ready.add_argument("--expected-sha256", required=True)
    ready.add_argument("--cohort", nargs=len(io_audit.NODES), type=Path, action="append", required=True, metavar="RECEIPT")
    ready.add_argument("--io-audit", type=Path, action="append", default=[], help="Optional recorded aggregate, one per cohort")
    ready.add_argument("--receipt", type=Path, required=True)
    ready.add_argument("--dry-run", action="store_true", help="Verify files and read cohorts without publishing or writing receipts")
    ready.add_argument("--hash-workers", type=int, default=1, help="Concurrent publication checksum checks")
    args = parser.parse_args()
    try:
        if args.command == "capacity":
            placements = [(name, Path(path)) for name, path in args.placement]
            hardlinks = [(name, Path(path)) for name, path in args.hardlink_from]
            result = capacity(args.metadata, args.filesystem, placements, hardlinks=hardlinks,
                              transient_bytes=args.transient_bytes, transient_inodes=args.transient_inodes,
                              unmetered=args.unmetered, hash_workers=args.hash_workers)
            if args.receipt:
                receipt = _absolute(args.receipt)
                for tree in (args.metadata, *(path for _, path in placements), *(path for _, path in hardlinks)):
                    _separate(receipt, _absolute(tree))
                _atomic_json(receipt, result, create=True)
        else:
            result = promote(args.stage, args.destination, args.expected_sha256, args.cohort, args.receipt,
                             aggregates=args.io_audit, dry_run=args.dry_run, hash_workers=args.hash_workers)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    if args.command == "capacity" and result["status"] in {"no_fit", "inventory_conflict"}:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
