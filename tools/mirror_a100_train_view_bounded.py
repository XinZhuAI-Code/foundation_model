"""按明确的归档容量上限镜像封版数据，凭目标挂载回执回收临时归档。"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import tarfile
from time import monotonic, sleep
from types import SimpleNamespace
from uuid import uuid4

import mirror_a100_train_view as mirror
import mirror_a100_train_view_via_mount as mounted


FORMAT = "a100_bounded_mount_bridge_v2"
DIRECT_CONTROLS = "direct_fsync_v1"
FINAL = "TARGET_VERIFIED.json"
MIB = mounted.MIB
GZIP_WIRE_CODEC = mounted.GZIP_WIRE_CODEC


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(value):
    return sha256(_canonical(value)).hexdigest()


def _absolute(path):
    path = path.absolute()
    mirror._require(path == path.resolve(), f"Redirected bridge path: {path}")
    return path


def _settings(contract, batches, archive_bytes, resident_bytes, source, destination, control_write_mode=None):
    mirror._require(Path(source).is_absolute() and Path(destination).is_absolute()
                    and ".." not in Path(destination).parts and Path(destination).name == contract.dataset_id,
                    "Provide the exact destination path and dataset name")
    plan = {**mounted._plan(contract, batches, archive_bytes), "format": FORMAT,
            "source": str(source), "destination": str(destination), "resident_archive_bytes": resident_bytes}
    mirror._require(control_write_mode in {None, DIRECT_CONTROLS}, "Unknown bridge control write mode")
    if control_write_mode is not None:
        plan["control_write_mode"] = control_write_mode
    mirror._require(type(resident_bytes) is int and resident_bytes >= plan["largest_archive_bytes"],
                    f"Largest archive is {plan['largest_archive_bytes']} bytes and exceeds resident cap {resident_bytes}")
    return plan


def _prepare(source, destination, batch_mib, resident_mib, allow_candidate, *, direct_bridge_controls=False):
    source = _absolute(source)
    mirror._require(math.isfinite(batch_mib) and math.isfinite(resident_mib) and min(batch_mib, resident_mib) >= 1,
                    "Archive target and residency cap must each be at least 1 MiB")
    contract = mirror._contract(source)
    mounted._check_contract(contract, allow_candidate)
    archive_bytes, resident_bytes = int(batch_mib * MIB), int(resident_mib * MIB)
    batches = mounted._batches(contract, archive_bytes)
    mode = DIRECT_CONTROLS if direct_bridge_controls else None
    return contract, batches, _settings(contract, batches, archive_bytes, resident_bytes, source, destination, mode)


def _read(bridge, follow, poll):
    marker = mirror._file(bridge, mounted.BRIDGE_READY)
    while mirror._size(marker) is None:
        if not follow:
            raise FileNotFoundError(marker)
        sleep(poll)
    plan = mounted._visible_json(marker)
    contract = mounted._bridge_contract(bridge, plan)
    archive_bytes = plan["target_archive_bytes"]
    mirror._require(type(archive_bytes) is int and archive_bytes >= MIB, f"Invalid archive target: {marker}")
    batches = mounted._batches(contract, archive_bytes)
    expected = _settings(contract, batches, archive_bytes, plan["resident_archive_bytes"], plan["source"],
                         plan["destination"], plan.get("control_write_mode"))
    mirror._require(plan == expected, f"Bridge plan or metadata changed: {marker}")
    return contract, batches, plan


def _evidence(plan, batch=None):
    return {"schema": 1, "bridge_plan_sha256": _sha(plan), "dataset_id": plan["dataset_id"],
            "manifest_sha256": plan["manifest_sha256"], "destination": plan["destination"],
            **({"batch": batch.name} if batch is not None else {})}


def _path(bridge, scope, batch):
    return mirror._file(bridge, f"{scope}/{batch.name}.json")


def _optional(path):
    return mounted._visible_json(path, optional=True)


def _put(path, value):
    if _optional(path) != value:
        mounted._atomic_file(path, mirror._json_bytes(value))


def _bridge_put(path, value, plan):
    if plan.get("control_write_mode") == DIRECT_CONTROLS:
        previous = _optional(path)
        if previous != value:
            if previous is not None:
                mirror._require("request" in value and "request" in previous
                                and previous == {**value, "request": previous["request"]},
                                f"Existing bridge control conflicts with the exact binding: {path}")
            mounted._direct_file(path, mirror._json_bytes(value), replace=previous is not None)
    else:
        _put(path, value)


def _archive(bridge, plan, batch):
    return mirror._file(bridge, f"archives/{batch.name}-{_sha(plan)[:32]}.tar")


def _reservation(plan, batch, archive):
    return {**_evidence(plan, batch), "archive": archive.name, "archive_bytes": batch.archive_bytes}


def _reserve(bridge, plan, batch, *, existing=False):
    archive = _archive(bridge, plan, batch)
    marker = _path(bridge, "owned", batch)
    expected = _reservation(plan, batch, archive)
    recorded = _optional(marker)
    if recorded is None and not existing:
        mirror._require(mirror._size(archive) is None, f"Unowned archive: {archive}")
        _bridge_put(marker, expected, plan)
        recorded = _optional(marker)
    mirror._require(recorded == expected, f"Archive has no matching producer ownership reservation: {archive}")
    return archive


def _request(bridge, plan, batch):
    path = _path(bridge, "repair", batch)
    data = _optional(path)
    if data is None:
        return None
    token = data["request"]
    mirror._require(isinstance(token, str) and len(token) == 32 and all(char in "0123456789abcdef" for char in token)
                    and data == {**_evidence(plan, batch), "request": token}, f"Invalid repair request: {path}")
    return token


def _record(plan, batch, receipt, request):
    return {**_evidence(plan, batch), "archive_receipt_sha256": _sha(receipt), "request": request}


def _wire_bytes(receipt):
    return receipt.get("wire_bytes", receipt["archive_bytes"])


def _delivery(bridge, contract, plan, batch):
    path = _path(bridge, "delivery", batch)
    data = _optional(path)
    if data is None:
        return None, None
    receipt = mounted._receipt(bridge, contract, batch, visible=True, allow_wire=True)
    mirror._require(receipt is not None and receipt["archive"] == _archive(bridge, plan, batch).name
                    and data == _record(plan, batch, receipt, data["request"]), f"Invalid delivered archive: {path}")
    return receipt, data


def _acked(bridge, batch, delivery):
    if delivery is None:
        return False
    path = _path(bridge, "acks", batch)
    ack = _optional(path)
    if ack is None:
        return False
    # 修复请求变更时，上一代已验收的回执保留到新一代落盘。
    mirror._require(ack == {**delivery, "request": ack["request"]}, f"Invalid target acknowledgement: {path}")
    return ack == delivery


def _final(plan):
    return {**_evidence(plan), "full_hash": True, "files": plan["files"], "ready_sha256": plan["ready_sha256"]}


def _complete(bridge, plan):
    path = mirror._file(bridge, FINAL)
    found = _optional(path)
    mirror._require(found is None or found == _final(plan), f"Invalid final receiver verification: {path}")
    return found is not None


def _write(source, bridge, contract, plan, batch, request, *, wire_codec=None):
    archive = _reserve(bridge, plan, batch, existing=True)
    size = mirror._size(archive)
    original = mounted._receipt(bridge, contract, batch, visible=True, allow_wire=True)
    mirror._require(original is None or original["archive"] == archive.name, f"Unowned producer receipt: {archive}")
    current = None
    if size and (original is None or size == _wire_bytes(original)):
        try:
            current = mounted._read_batch_archive(archive, contract, batch,
                                                  wire_codec=original.get("wire_codec") if original else None,
                                                  detect_codec=original is None)
        except (OSError, ValueError, tarfile.TarError, EOFError):
            pass
    if current is None or (original is not None and current != original):
        if size is not None:
            archive.unlink()
        codec = original.get("wire_codec") if original is not None else wire_codec
        current = mounted._write_batch_archive(source, bridge, contract, batch, archive.name, wire_codec=codec)
    mirror._require(original is None or current == original, f"Recreated archive does not match original receipt: {archive}")
    if original is None:
        _bridge_put(mounted._receipt_path(bridge, batch), current, plan)
    delivered = _record(plan, batch, current, request)
    _bridge_put(_path(bridge, "delivery", batch), delivered, plan)
    return current, delivered


def _retire(bridge, plan, batch):
    archive = _archive(bridge, plan, batch)
    if mirror._size(archive) is not None:
        _reserve(bridge, plan, batch, existing=True)
        archive.unlink()
        mounted._log({"phase": "retired", "batch": batch.name, "archive_bytes": batch.archive_bytes})


def send(source, bridge, destination, *, batch_mib=1024, resident_mib=8192, workers=4, poll_seconds=2,
         idle_timeout=None, allow_candidate=False, direct_bridge_controls=False, wire_codec=None):
    source, bridge = _absolute(source), _absolute(bridge)
    mounted._separate(source, bridge)
    mirror._require(workers > 0 and math.isfinite(poll_seconds) and poll_seconds > 0
                    and (idle_timeout is None or math.isfinite(idle_timeout) and idle_timeout > 0), "Invalid worker or polling settings")
    mirror._require(wire_codec in (None, GZIP_WIRE_CODEC), "Unknown archive wire codec")
    contract, batches, plan = _prepare(source, destination, batch_mib, resident_mib, allow_candidate,
                                       direct_bridge_controls=direct_bridge_controls)
    cap = plan["resident_archive_bytes"]
    by_name = {batch.name: batch for batch in batches}
    suffix = _sha(plan)[:32]
    owned = {f"{batch.name}-{suffix}.tar": batch for batch in batches}
    with mirror._locked(source), ThreadPoolExecutor(max_workers=workers) as pool:
        bridge.mkdir(parents=True, exist_ok=True)
        for name in ("acks", "repair", "delivery", "owned"):
            mirror._file(bridge, name).mkdir(exist_ok=True)
        mounted._publish_plan(bridge, plan, contract, direct=direct_bridge_controls)
        files = set(mirror._file(bridge, "archives").iterdir())
        mirror._require(all(path.name in owned and 0 <= mirror._size(path) <= owned[path.name].archive_bytes for path in files),
                        "Unowned or oversized entries in this bounded bridge archive directory")
        charged = {owned[path.name] for path in files}
        for batch in charged:
            _reserve(bridge, plan, batch, existing=True)
        used = sum(batch.archive_bytes for batch in charged)
        mirror._require(used <= cap, f"Existing bridge archive reservation {used} exceeds cap {cap}")
        peak = used
        resident, active, done = {}, {}, {}
        # 优先处理已占用容量的批次，包含上一次进程退出时未落回执的归档。
        queue = deque(sorted(batches, key=lambda batch: (batch not in charged, batch.number)))
        last_progress = monotonic()
        mounted._log({"phase": "bounded_send_plan", **plan, "quota_known": False,
                      "bridge_statvfs_free_bytes_unverified": mounted._free(bridge), "reserved_archive_bytes": used})
        while True:
            progress = False
            for batch, task in tuple(active.items()):
                if task.done():
                    resident[batch] = task.result()
                    del active[batch]
                    progress = True
                    mounted._log({"phase": "sent", "batch": batch.name, "reserved_archive_bytes": used})
            if _complete(bridge, plan):
                if active:
                    sleep(poll_seconds)
                    continue
                for batch in sorted(charged, key=lambda batch: batch.number):
                    _retire(bridge, plan, batch)
                return {**mirror._identity(contract), "state": "target_verified", "batches": len(batches),
                        "peak_reserved_archive_bytes": peak, "resident_archive_bytes": 0}
            for batch, (receipt, delivery) in tuple(resident.items()):
                request = _request(bridge, plan, batch)
                if request != delivery["request"]:
                    queue.appendleft(batch)
                    del resident[batch]
                elif _acked(bridge, batch, delivery):
                    _retire(bridge, plan, batch)
                    charged.remove(batch)
                    used -= batch.archive_bytes
                    del resident[batch]
                    done[batch] = request
                    progress = True
                elif mirror._size(_archive(bridge, plan, batch)) != _wire_bytes(receipt):
                    queue.appendleft(batch)
                    del resident[batch]
            for path in mirror._file(bridge, "repair").glob("batch-*.json"):
                batch = by_name.get(path.stem)
                mirror._require(batch is not None, f"Unowned repair request: {path}")
                if batch in done and _request(bridge, plan, batch) != done[batch]:
                    del done[batch]
                    queue.append(batch)
            while queue and len(active) < workers:
                batch = queue[0]
                request = _request(bridge, plan, batch)
                receipt, delivery = _delivery(bridge, contract, plan, batch)
                if delivery is not None and delivery["request"] == request and _acked(bridge, batch, delivery):
                    queue.popleft()
                    _retire(bridge, plan, batch)
                    if batch in charged:
                        charged.remove(batch)
                        used -= batch.archive_bytes
                    done[batch] = request
                    progress = True
                elif (delivery is not None and delivery["request"] == request and batch in charged
                      and mirror._size(_archive(bridge, plan, batch)) == _wire_bytes(receipt)):
                    queue.popleft()
                    resident[batch] = receipt, delivery
                    progress = True
                else:
                    additional = 0 if batch in charged else batch.archive_bytes
                    if used + additional > cap:
                        break
                    _reserve(bridge, plan, batch)
                    queue.popleft()
                    charged.add(batch)
                    used += additional
                    peak = max(peak, used)
                    active[batch] = pool.submit(_write, source, bridge, contract, plan, batch, request, wire_codec=wire_codec)
                    progress = True
            if progress:
                last_progress = monotonic()
            elif idle_timeout is not None and not active and monotonic() - last_progress >= idle_timeout:
                return {**mirror._identity(contract), "state": "waiting_for_target", "verified_batches": len(done),
                        "peak_reserved_archive_bytes": peak, "resident_archive_bytes": used}
            sleep(poll_seconds)


def _sync_batch(payload, batch):
    # 回执在 GPFS 文件和目录落盘后才授权中转端回收归档。
    directories = {payload}
    for name in batch.names:
        path = mirror._file(payload, name)
        with path.open("r+b" if os.name == "nt" else "rb") as stream:
            os.fsync(stream.fileno())
        parent = path.parent
        while parent not in directories:
            directories.add(parent)
            parent = parent.parent
    if os.name != "nt":
        for directory in sorted(directories, key=lambda item: -len(item.parts)):
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)


def _receive_one(bridge, contract, plan, batch, receipt, delivery, stage, payload, local):
    path = mirror._file(local, batch.name + ".json")
    saved = _optional(path)
    mirror._require(saved is None or saved == receipt, f"Local batch receipt differs: {path}")
    if not _local_verify(payload, contract, batch):
        mounted._receive_batch(bridge, contract, batch, receipt, stage, payload, path)
    elif saved is None:
        if receipt.get("wire_codec") == GZIP_WIRE_CODEC:
            archive = mounted._archive_path(bridge, receipt)
            observed = mounted._read_batch_archive(archive, contract, batch, wire_codec=GZIP_WIRE_CODEC)
            mirror._require(observed == receipt, f"Archive receipt or content differs: {archive}")
        _put(path, receipt)
    _sync_batch(payload, batch)
    _bridge_put(_path(bridge, "acks", batch), delivery, plan)
    return batch


def _local_verify(payload, contract, batch):
    return all(mirror._matches(payload, name, contract.entries[name], rehash=True) for name in batch.names)


def receive(bridge, destination, *, follow=False, workers=4, poll_seconds=2, allow_candidate=False, hash_workers=1):
    bridge, destination = _absolute(bridge), _absolute(destination)
    mounted._separate(bridge, destination)
    mirror._require(workers > 0 and type(hash_workers) is int and hash_workers > 0
                    and math.isfinite(poll_seconds) and poll_seconds > 0, "Invalid worker or polling settings")
    contract, batches, plan = _read(bridge, follow, poll_seconds)
    mounted._check_contract(contract, allow_candidate)
    mirror._require(str(destination) == plan["destination"], "Bridge is bound to a different destination")
    mirror._require(not _complete(bridge, plan) or destination.exists(),
                    "Previously verified destination is missing; use a fresh transfer scope for a replacement")
    stage = mirror._stage(destination, contract)
    payload = mirror._validate_stage(stage)
    pending = {batch.name: batch for batch in batches}
    attempts = {}
    with mirror._locked(destination), ThreadPoolExecutor(max_workers=workers) as pool:
        if not destination.exists():
            payload = mirror._validate_stage(stage, create=True)
            local = mirror._file(stage, "bounded-mount-receipts")
            local.mkdir(exist_ok=True)
            local_plan = mirror._file(local, mounted.BRIDGE_READY)
            saved = _optional(local_plan)
            mirror._require(saved is None or saved == plan, f"Staging belongs to a different bounded transfer: {local_plan}")
            _put(local_plan, plan)
            delivered_names = {path.stem for path in mirror._file(bridge, "delivery").glob("batch-*.json")}
            local_names = {path.stem for path in local.glob("batch-*.json")}
            for name in sorted(delivered_names | local_names):
                batch = pending.get(name)
                mirror._require(batch is not None, f"Unowned local or bridge delivery: {name}")
                local_receipt = _optional(mirror._file(local, batch.name + ".json"))
                receipt, delivery = _delivery(bridge, contract, plan, batch)
                if local_receipt is None and delivery is None:
                    continue
                mirror._require(local_receipt is None or local_receipt == receipt,
                                f"Local and bridge receipt disagree for {batch.name}")
                request = _request(bridge, plan, batch)
                if delivery is None or delivery["request"] != request:
                    continue
                if local_receipt is not None and _local_verify(payload, contract, batch):
                    if not _acked(bridge, batch, delivery):
                        _sync_batch(payload, batch)
                        _bridge_put(_path(bridge, "acks", batch), delivery, plan)
                    pending.pop(batch.name)
                elif _acked(bridge, batch, delivery):
                    _bridge_put(_path(bridge, "repair", batch), {**_evidence(plan, batch), "request": uuid4().hex}, plan)
            mounted._log({"phase": "bounded_receive_plan", **plan, "batches_pending": len(pending),
                          "destination_filesystem_free_bytes": mounted._free(destination.parent)})

            def jobs():
                for path in mirror._file(bridge, "delivery").glob("batch-*.json"):
                    batch = pending.get(path.stem)
                    if batch is None:
                        continue
                    receipt, delivery = _delivery(bridge, contract, plan, batch)
                    if delivery is not None and delivery["request"] == _request(bridge, plan, batch):
                        if mirror._size(_archive(bridge, plan, batch)) == _wire_bytes(receipt):
                            yield batch, receipt, delivery

            def receive_job(batch, receipt, delivery):
                try:
                    return _receive_one(bridge, contract, plan, batch, receipt, delivery, stage, payload, local), None
                except (ValueError, tarfile.TarError, EOFError, FileNotFoundError) as error:
                    return batch, str(error)

            while pending:
                for batch, error in mounted._parallel(pool, receive_job, jobs(), workers):
                    if error is None:
                        pending.pop(batch.name)
                        mounted._log({"phase": "received", "batch": batch.name, "archive_bytes": batch.archive_bytes})
                    else:
                        attempts[batch] = attempts.get(batch, 0) + 1
                        mirror._require(attempts[batch] <= 2, f"Repeated corrupt archive {batch.name}: {error}")
                        _bridge_put(_path(bridge, "repair", batch), {**_evidence(plan, batch), "request": uuid4().hex}, plan)
                        mounted._log({"phase": "repair_requested", "batch": batch.name, "error": error})
                if not pending or not follow:
                    break
                sleep(poll_seconds)
    if pending and not destination.exists():
        return {**mirror._identity(contract), "state": "staging", "batches_pending": len(pending)}
    result = mirror._publish(SimpleNamespace(dry_run=False, allow_candidate=allow_candidate, hash_workers=hash_workers),
                             contract, destination, stage, payload)
    _bridge_put(mirror._file(bridge, FINAL), _final(plan), plan)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan_parser = commands.add_parser("plan", help="Calculate exact tar partitions and check the residency cap")
    sender = commands.add_parser("send", help="Send and retire only acknowledged archives")
    receiver = commands.add_parser("receive", help="Validate, durably stage, and acknowledge archive batches")
    for command in (plan_parser, sender):
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--batch-mib", type=float, default=1024)
        command.add_argument("--resident-mib", type=float, default=8192)
        command.add_argument("--direct-bridge-controls", action="store_true",
                             help="Use exact fsynced writes on TOS mounts with unreliable small-file rename")
    for command in (sender, receiver):
        command.add_argument("--bridge", type=Path, required=True)
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--poll-seconds", type=float, default=2)
    for command in (plan_parser, sender, receiver):
        command.add_argument("--destination", type=Path, required=True, help="Exact absolute staging path on the receiver")
        command.add_argument("--allow-candidate", action="store_true")
    sender.add_argument("--idle-timeout", type=float)
    sender.add_argument("--wire-codec", choices=(GZIP_WIRE_CODEC,),
                        help="Try lossless gzip-1 within the original tar reservation")
    receiver.add_argument("--follow", action="store_true")
    receiver.add_argument("--hash-workers", type=int, default=1, help="Concurrent checks of the complete destination")
    args = parser.parse_args()
    try:
        if args.command == "plan":
            _, _, result = _prepare(args.source, args.destination, args.batch_mib, args.resident_mib, args.allow_candidate,
                                    direct_bridge_controls=args.direct_bridge_controls)
        elif args.command == "send":
            result = send(args.source, args.bridge, args.destination, batch_mib=args.batch_mib, resident_mib=args.resident_mib,
                          workers=args.workers, poll_seconds=args.poll_seconds, idle_timeout=args.idle_timeout,
                          allow_candidate=args.allow_candidate, direct_bridge_controls=args.direct_bridge_controls,
                          wire_codec=args.wire_codec)
        else:
            result = receive(args.bridge, args.destination, follow=args.follow, workers=args.workers,
                             poll_seconds=args.poll_seconds, allow_candidate=args.allow_candidate,
                             hash_workers=args.hash_workers)
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError) as error:
        parser.exit(1, f"{error}\n")
    mounted._log(result)


if __name__ == "__main__":
    main()
