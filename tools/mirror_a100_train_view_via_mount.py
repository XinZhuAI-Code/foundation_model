"""经共同挂载目录分批镜像已封存的训练视图，校验后原子发布。"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import sleep
from types import SimpleNamespace
from uuid import uuid4
import zlib

import mirror_a100_train_view as mirror


BRIDGE_READY = "BRIDGE_READY.json"
ARCHIVE_NAME = re.compile(r"batch-[0-9]{6}-[a-f0-9]{32}\.tar")
MIB = 1024 * 1024
CONTROL_RETRY_SECONDS = (.05, .15, .35, .75, 1.5, 3)
GZIP_WIRE_CODEC = "gzip-1"


@dataclass(frozen=True)
class Batch:
    number: int
    names: tuple
    payload_bytes: int
    archive_bytes: int

    @property
    def name(self):
        return f"batch-{self.number:06d}"


class _ArchiveLimitExceeded(ValueError):
    pass


class ArchiveHash:
    def __init__(self, stream, *, limit=None):
        self.stream = stream
        self.digest = sha256()
        self.size = 0
        self.limit = limit

    def read(self, amount=-1):
        if self.limit is not None:
            maximum = self.limit - self.size + 1
            amount = maximum if amount < 0 else min(amount, maximum)
        data = self.stream.read(amount)
        self._check_limit(len(data))
        self.digest.update(data)
        self.size += len(data)
        return data

    def write(self, data):
        self._check_limit(len(data))
        written = self.stream.write(data)
        mirror._require(written == len(data), "Short write to bridge archive")
        self.digest.update(data)
        self.size += written
        return written

    def _check_limit(self, count):
        if self.limit is not None and self.size + count > self.limit:
            raise _ArchiveLimitExceeded(f"Bridge archive exceeds its {self.limit}-byte limit")


def _truncated(error, raw):
    if raw.endswith(b"\x00"):
        return True
    if isinstance(error, UnicodeDecodeError):
        return error.reason in {"unexpected end of data", "truncated data"} and error.end == len(raw)
    return (isinstance(error, json.JSONDecodeError) and not raw.endswith(b"\n")
            and (error.msg.startswith("Unterminated string") or error.pos == len(error.doc.rstrip())))


def _read_control(path, *, optional=False, parse=False, expected=None, checksum=None):
    observed = False
    for delay in (*CONTROL_RETRY_SECONDS, None):
        size = mirror._size(path)
        if size is None and optional and not observed:
            return None
        if size is not None:
            observed = True
        try:
            raw = path.read_bytes()
        except FileNotFoundError as error:
            issue = f"temporarily missing control: {error}"
        else:
            if expected is not None and raw == expected:
                return raw
            if checksum is not None and sha256(raw).hexdigest() == checksum:
                return raw
            if not raw or len(raw) != size or not any(raw):
                issue = f"empty, short, or zero-filled control ({len(raw)} bytes read, stat size {size})"
            elif expected is not None and len(raw) < len(expected) and expected.startswith(raw):
                issue = f"expected control prefix is incomplete ({len(raw)} of {len(expected)} bytes)"
            else:
                try:
                    value = json.loads(raw)
                except (UnicodeError, json.JSONDecodeError) as error:
                    if not _truncated(error, raw):
                        raise ValueError(f"Malformed bridge control {path}: {error}") from error
                    issue = f"truncated or zero-padded JSON: {error}"
                else:
                    if parse:
                        mirror._require(isinstance(value, dict), f"Expected a JSON object in bridge control: {path}")
                        return value
                    raise ValueError(f"Bridge control bytes differ from the exact expectation: {path}")
        if delay is None:
            raise ValueError(f"Bridge control did not become readable: {path}: {issue}")
        sleep(delay)


def _json(path):
    return json.loads(path.read_bytes())


def _visible_json(path, *, optional=False):
    return _read_control(path, parse=True, optional=optional)


def _bridge_contract(bridge, plan):
    try:
        return mirror._contract(bridge)
    except (ValueError, FileNotFoundError):
        # 异常时只接受计划中逐字节校验过的快照，常规路径仍直接读取。
        manifest = _read_control(mirror._file(bridge, mirror.MANIFEST), checksum=plan["manifest_sha256"])
        ready = _read_control(mirror._file(bridge, mirror.READY), checksum=plan["ready_sha256"])
        with TemporaryDirectory(prefix="teem-bridge-controls-") as temporary:
            root = Path(temporary).resolve()
            (root / mirror.MANIFEST).write_bytes(manifest)
            (root / mirror.READY).write_bytes(ready)
            return mirror._contract(root)


def _log(data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def _parallel(pool, worker, jobs, workers):
    jobs = iter(jobs)
    active = {pool.submit(worker, *arguments) for arguments in islice(jobs, workers)}
    try:
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for task in done:
                yield task.result()
                arguments = next(jobs, None)
                if arguments is not None:
                    active.add(pool.submit(worker, *arguments))
    finally:
        for task in active:
            task.cancel()


def _atomic_file(path, content):
    # 大归档只创建一次。需要重命名的只有控制文件和批次收据。
    with NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}.", suffix=".partial", delete=False) as pending:
        pending.write(content)
        pending.flush()
        os.fsync(pending.fileno())
    Path(pending.name).replace(path)


def _direct_file(path, content, *, replace=False):
    # TOS POSIX 挂载上小文件重命名可能留下零填充对象，直接写目标并读回校验。
    with path.open("wb" if replace else "xb") as stream:
        mirror._require(stream.write(content) == len(content), f"Short bridge control write: {path}")
        stream.flush()
        os.fsync(stream.fileno())
    _read_control(path, expected=content)


def _member_bytes(name, size):
    info = tarfile.TarInfo(name)
    info.size = size
    block = tarfile.BLOCKSIZE
    header = info.tobuf(format=tarfile.PAX_FORMAT, encoding="utf-8", errors="surrogateescape")
    return len(header) + (size + block - 1) // block * block


def _tar_bytes(members):
    length = members + 2 * tarfile.BLOCKSIZE
    return length + (-length % tarfile.RECORDSIZE)


def _header(contract, count):
    return mirror._json_bytes({**mirror._identity(contract), "count": count})


def _batches(contract, target):
    maximum_header = _member_bytes(mirror.BATCH, len(_header(contract, len(contract.entries))))
    batches, names, total, members = [], [], 0, 0
    for name, entry in sorted(contract.entries.items()):
        footprint = _member_bytes(name, entry.size)
        if names and _tar_bytes(maximum_header + members + footprint) > target:
            length = _tar_bytes(_member_bytes(mirror.BATCH, len(_header(contract, len(names)))) + members)
            batches.append(Batch(len(batches), tuple(names), total, length))
            names, total, members = [], 0, 0
        names.append(name)
        total += entry.size
        members += footprint
    if names:
        length = _tar_bytes(_member_bytes(mirror.BATCH, len(_header(contract, len(names)))) + members)
        batches.append(Batch(len(batches), tuple(names), total, length))
    mirror._require(len(batches) <= 1_000_000, "Too many bridge batches; raise --batch-mib")
    return batches


def _plan(contract, batches, target):
    return {"schema": 1, **mirror._identity(contract), "status": contract.status,
            "ready_sha256": sha256(contract.ready).hexdigest(), "target_archive_bytes": target,
            "batches": len(batches), "files": len(contract.entries),
            "payload_bytes": sum(batch.payload_bytes for batch in batches),
            "archive_bytes": sum(batch.archive_bytes for batch in batches),
            "largest_archive_bytes": max(batch.archive_bytes for batch in batches),
            "oversize_single_file_batches": sum(batch.archive_bytes > target for batch in batches)}


def _check_contract(contract, allow_candidate):
    mirror._require(contract.status == "ready" or allow_candidate,
                    "Mirror requires a sealed ready view. Use --allow-candidate for smoke testing.")


def _separate(left, right):
    mirror._require(not left.is_relative_to(right) and not right.is_relative_to(left),
                    f"Use separate bridge and GPFS paths: {left} and {right}")


def _publish_plan(bridge, plan, contract, *, direct=False):
    bridge.mkdir(parents=True, exist_ok=True)
    for directory in ("archives", "receipts"):
        mirror._file(bridge, directory).mkdir(exist_ok=True)
    marker = mirror._file(bridge, BRIDGE_READY)
    write = _direct_file if direct else _atomic_file
    if marker.exists():
        read = _visible_json if direct else _json
        mirror._require(read(marker) == plan, f"Bridge already contains a different transfer plan: {marker}")
        if direct:
            _read_control(mirror._file(bridge, mirror.MANIFEST), expected=contract.manifest)
            _read_control(mirror._file(bridge, mirror.READY), expected=contract.ready)
        else:
            mirror._published_metadata(bridge, contract)
        return
    for name, content in ((mirror.MANIFEST, contract.manifest), (mirror.READY, contract.ready)):
        target = mirror._file(bridge, name)
        if mirror._size(target) is not None:
            if direct:
                _read_control(target, expected=content)
            else:
                mirror._require(target.read_bytes() == content, f"Different source metadata already at {target}")
        else:
            write(target, content)
    write(marker, mirror._json_bytes(plan))


def _read_plan(bridge, follow, poll_seconds):
    marker = mirror._file(bridge, BRIDGE_READY)
    while not marker.exists():
        if not follow:
            raise FileNotFoundError(marker)
        sleep(poll_seconds)
    plan = _json(marker)
    target = plan["target_archive_bytes"]
    mirror._require(type(target) is int and target >= MIB, f"Invalid archive limit in {marker}")
    contract = mirror._contract(bridge)
    batches = _batches(contract, target)
    mirror._require(_plan(contract, batches, target) == plan, f"Bridge metadata or batch partition differs: {marker}")
    return contract, batches, plan


def _receipt_path(bridge, batch):
    return mirror._file(bridge, f"receipts/{batch.name}.json")


def _receipt_fields(contract, batch):
    # 相同清单下不同分批上限可能改变同一序号的文件范围。
    return {"schema": 1, **mirror._identity(contract), "batch": batch.name,
            "files": len(batch.names), "payload_bytes": batch.payload_bytes, "archive_bytes": batch.archive_bytes,
            "names_sha256": sha256(mirror._json_bytes(batch.names)).hexdigest()}


def _receipt(bridge, contract, batch, *, visible=False, allow_wire=False):
    path = _receipt_path(bridge, batch)
    if visible:
        receipt = _visible_json(path, optional=True)
        if receipt is None:
            return None
    else:
        if mirror._size(path) is None:
            return None
        receipt = _json(path)
    name, digest = receipt["archive"], receipt["archive_sha256"]
    expected = {**_receipt_fields(contract, batch), "archive": name, "archive_sha256": digest}
    if allow_wire and receipt.get("wire_codec") == GZIP_WIRE_CODEC:
        size, checksum = receipt["wire_bytes"], receipt["wire_sha256"]
        mirror._require(type(size) is int and 0 < size <= batch.archive_bytes
                        and isinstance(checksum, str) and mirror.HASH.fullmatch(checksum),
                        f"Invalid compressed bridge receipt: {path}")
        expected.update(wire_codec=GZIP_WIRE_CODEC, wire_bytes=size, wire_sha256=checksum)
    mirror._require(receipt == expected and ARCHIVE_NAME.fullmatch(name) and name.startswith(batch.name + "-")
                    and mirror.HASH.fullmatch(digest), f"Invalid bridge receipt: {path}")
    return receipt


def _archive_path(bridge, receipt):
    return mirror._file(bridge, "archives/" + receipt["archive"])


def _archive_receipt(contract, batch, archive_name, archive, wire=None):
    receipt = {**_receipt_fields(contract, batch), "archive": archive_name,
               "archive_sha256": archive.digest.hexdigest()}
    if wire is not None:
        receipt.update(wire_codec=GZIP_WIRE_CODEC, wire_bytes=wire.size, wire_sha256=wire.digest.hexdigest())
    return receipt


def _write_tar(source, contract, batch, output):
    header = _header(contract, len(batch.names))
    hashed = ArchiveHash(output)
    with tarfile.open(fileobj=hashed, mode="w|", format=tarfile.PAX_FORMAT, encoding="utf-8",
                      errors="surrogateescape", bufsize=mirror.BLOCK, copybufsize=mirror.BLOCK) as archive:
        mirror._tar_member(archive, mirror.BATCH, len(header), BytesIO(header))
        for name in batch.names:
            path = mirror._file(source, name)
            entry = contract.entries[name]
            mirror._require(mirror._size(path) == entry.size, f"Missing source file or size mismatch: {path}")
            with path.open("rb", buffering=mirror.BLOCK) as payload:
                member = ArchiveHash(payload)
                mirror._tar_member(archive, name, entry.size, member)
                mirror._require(member.digest.hexdigest() == entry.digest and not payload.read(1),
                                f"Source payload does not match the sealed manifest: {path}")
    mirror._require(hashed.size == batch.archive_bytes, f"Unexpected archive length for {batch.name}")
    return hashed


def _write_batch_archive(source, bridge, contract, batch, archive_name, *, wire_codec=None):
    path = mirror._file(bridge, "archives/" + archive_name)
    if wire_codec == GZIP_WIRE_CODEC:
        try:
            with path.open("xb", buffering=mirror.BLOCK) as stream:
                wire = ArchiveHash(stream, limit=batch.archive_bytes)
                with gzip.GzipFile(filename="", mode="wb", fileobj=wire, compresslevel=1, mtime=0) as compressed:
                    archive = _write_tar(source, contract, batch, compressed)
                stream.flush()
                os.fsync(stream.fileno())
            return _archive_receipt(contract, batch, archive_name, archive, wire)
        except _ArchiveLimitExceeded:
            # 压缩后超过原始预留量时回退。删除未发布的文件后才开始写 tar。
            path.unlink()
    with path.open("xb", buffering=mirror.BLOCK) as stream:
        archive = _write_tar(source, contract, batch, stream)
        stream.flush()
        os.fsync(stream.fileno())
    return _archive_receipt(contract, batch, archive_name, archive)


def _send_batch(source, bridge, contract, batch):
    receipt_path = _receipt_path(bridge, batch)
    receipt = _write_batch_archive(source, bridge, contract, batch, f"{batch.name}-{uuid4().hex}.tar")
    mirror._require(not receipt_path.exists(), f"Another sender published {receipt_path}")
    _atomic_file(receipt_path, mirror._json_bytes(receipt))
    return receipt


def _free(path):
    try:
        return mirror._free(path)
    except OSError:
        return None


def send(source, bridge, *, batch_mib=1024, workers=4, allow_candidate=False, rehash=False):
    source, bridge = source.resolve(), bridge.resolve()
    _separate(source, bridge)
    if workers < 1 or not math.isfinite(batch_mib) or batch_mib < 1:
        raise ValueError("Use at least one worker and an archive target of at least 1 MiB")
    contract = mirror._contract(source)
    _check_contract(contract, allow_candidate)
    target = int(batch_mib * MIB)
    batches = _batches(contract, target)
    plan = _plan(contract, batches, target)
    with mirror._locked(source):
        _publish_plan(bridge, plan, contract)
        pending = []
        for batch in batches:
            receipt = _receipt(bridge, contract, batch)
            if receipt is None:
                pending.append(batch)
                continue
            path = _archive_path(bridge, receipt)
            mirror._require(mirror._size(path) == batch.archive_bytes
                            and (not rehash or mirror._digest(path) == receipt["archive_sha256"]),
                            f"Existing receipt has a missing or changed archive: {path}")
        _log({"phase": "send_plan", **plan, "batches_pending": len(pending),
              "archive_bytes_pending": sum(batch.archive_bytes for batch in pending),
              "bridge_filesystem_free_bytes": _free(bridge)})
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = ((source, bridge, contract, batch) for batch in pending)
            for receipt in _parallel(pool, _send_batch, jobs, workers):
                _log({"phase": "sent", "batch": receipt["batch"], "bytes": receipt["archive_bytes"]})
    return {**mirror._identity(contract), "state": "bridge_complete", "batches": len(batches),
            "new_batches": len(pending), "archive_bytes": plan["archive_bytes"]}


def _read_tar(reader, contract, batch, stage, payload, archive_path):
    count, total = mirror._receive_archive(reader, contract, stage, payload, payload is None)
    # tarfile 停在结尾记录，剩余填充也必须纳入归档哈希。
    while reader.read(mirror.BLOCK):
        pass
    mirror._require(count == len(contract.entries) and total == batch.payload_bytes and reader.size == batch.archive_bytes,
                    f"Archive size or members differ: {archive_path}")


def _read_batch_archive(archive_path, contract, batch, *, stage=None, payload=None, wire_codec=None, detect_codec=False):
    entries = {name: contract.entries[name] for name in batch.names}
    subset = replace(contract, entries=entries)
    with archive_path.open("rb", buffering=mirror.BLOCK) as stream:
        if detect_codec and stream.peek(2).startswith(b"\x1f\x8b"):
            wire_codec = GZIP_WIRE_CODEC
        if wire_codec == GZIP_WIRE_CODEC:
            wire = ArchiveHash(stream, limit=batch.archive_bytes)
            try:
                with gzip.GzipFile(filename="", mode="rb", fileobj=wire) as decompressed:
                    reader = ArchiveHash(decompressed, limit=batch.archive_bytes)
                    _read_tar(reader, subset, batch, stage, payload, archive_path)
            except (gzip.BadGzipFile, zlib.error) as error:
                raise ValueError(f"Invalid compressed bridge archive: {archive_path}") from error
            return _archive_receipt(contract, batch, archive_path.name, reader, wire)
        reader = ArchiveHash(stream)
        _read_tar(reader, subset, batch, stage, payload, archive_path)
    return _archive_receipt(contract, batch, archive_path.name, reader)


def _receive_batch(bridge, contract, batch, receipt, stage, payload, local_receipt):
    archive_path = _archive_path(bridge, receipt)
    observed = _read_batch_archive(archive_path, contract, batch, stage=stage, payload=payload,
                                   wire_codec=receipt.get("wire_codec"))
    mirror._require(observed == receipt, f"Archive receipt or content differs: {archive_path}")
    _atomic_file(local_receipt, mirror._json_bytes(receipt))
    return receipt


def _available(bridge, contract, pending):
    for batch in pending:
        receipt = _receipt(bridge, contract, batch)
        if receipt is None:
            continue
        path = _archive_path(bridge, receipt)
        size = mirror._size(path)
        if size is not None:
            mirror._require(size == batch.archive_bytes, f"Bridge archive size differs from its receipt: {path}")
            yield batch, receipt


def receive(bridge, destination, *, follow=False, poll_seconds=10, workers=4, allow_candidate=False):
    bridge = bridge.resolve()
    destination = destination.parent.resolve() / destination.name
    _separate(bridge, destination)
    if workers < 1 or not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("Workers and poll interval must be positive")
    contract, batches, plan = _read_plan(bridge, follow, poll_seconds)
    _check_contract(contract, allow_candidate)
    destination = mirror._destination(destination, contract)
    stage = mirror._stage(destination, contract)
    payload = mirror._validate_stage(stage)
    publish_args = SimpleNamespace(dry_run=False, allow_candidate=allow_candidate)
    if destination.exists():
        return mirror._publish(publish_args, contract, destination, stage, payload)
    pending = {batch.name: batch for batch in batches}
    with mirror._locked(destination), ThreadPoolExecutor(max_workers=workers) as pool:
        if not destination.exists():
            payload = mirror._validate_stage(stage, create=True)
            local = mirror._file(stage, "mount-receipts")
            local.mkdir(exist_ok=True)
            local_plan = mirror._file(local, BRIDGE_READY)
            if local_plan.exists():
                mirror._require(_json(local_plan) == plan, f"Destination already stages a different bridge plan: {local_plan}")
            else:
                _atomic_file(local_plan, mirror._json_bytes(plan))
            for batch in batches:
                path = mirror._file(local, batch.name + ".json")
                if mirror._size(path) is None:
                    continue
                receipt = _receipt(bridge, contract, batch)
                mirror._require(receipt is not None and _json(path) == receipt,
                                f"Staged receipt differs from bridge: {path}")
                if all(mirror._matches(payload, name, contract.entries[name], rehash=True) for name in batch.names):
                    pending.pop(batch.name)
            _log({"phase": "receive_plan", **plan, "batches_pending": len(pending),
                  "payload_bytes_pending": sum(batch.payload_bytes for batch in pending.values()),
                  "destination_filesystem_free_bytes": _free(destination.parent)})
            while pending:
                jobs = ((bridge, contract, batch, receipt, stage, payload, mirror._file(local, batch.name + ".json"))
                        for batch, receipt in _available(bridge, contract, tuple(pending.values())))
                for receipt in _parallel(pool, _receive_batch, jobs, workers):
                    pending.pop(receipt["batch"])
                    _log({"phase": "received", "batch": receipt["batch"], "bytes": receipt["payload_bytes"]})
                if not pending or not follow:
                    break
                sleep(poll_seconds)
    if pending and not destination.exists():
        return {**mirror._identity(contract), "state": "staging", "batches_pending": len(pending),
                "batches_total": len(batches)}
    return mirror._publish(publish_args, contract, destination, stage, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sender = commands.add_parser("send", help="Publish immutable archives and receipts to a new versioned bridge")
    sender.add_argument("--source", type=Path, required=True)
    sender.add_argument("--batch-mib", type=float, default=1024, help="Archive target; an indivisible larger file gets its own batch")
    sender.add_argument("--rehash", action="store_true", help="Rehash archives bound by existing bridge receipts")
    receiver = commands.add_parser("receive", help="Verify bridge archives and publish the complete GPFS view")
    receiver.add_argument("--destination", type=Path, required=True)
    receiver.add_argument("--follow", action="store_true", help="Wait for the bridge plan and additional batch receipts")
    receiver.add_argument("--poll-seconds", type=float, default=10)
    for command in (sender, receiver):
        command.add_argument("--bridge", type=Path, required=True, help="Same versioned bridge directory on the shared mount")
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--allow-candidate", action="store_true", help="Accept a candidate for explicit smoke testing")
    args = parser.parse_args()
    try:
        if args.command == "send":
            result = send(args.source, args.bridge, batch_mib=args.batch_mib, workers=args.workers,
                          allow_candidate=args.allow_candidate, rehash=args.rehash)
        else:
            result = receive(args.bridge, args.destination, follow=args.follow, poll_seconds=args.poll_seconds,
                             workers=args.workers, allow_candidate=args.allow_candidate)
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    _log(result)


if __name__ == "__main__":
    main()
