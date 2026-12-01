"""通过 gzip/tar 流传输一批已对齐数据，验证后在目标文件系统原子发布。"""

import argparse
from contextlib import ExitStack
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
import tarfile

from mirror_a100_train_view import (
    BLOCK, HASH, Contract, Entry, _copy_verified, _file, _inventory, _locked, _matches,
    _member, _require, _safe_name, _size, _tar_member,
)


MANIFEST = "manifest.json"
READY = "PILOT_READY.json"
CONTROL = {MANIFEST, READY}
BATCH_NAME = re.compile(r"batch-[0-9]{5}")
MAX_MANIFEST = 128 * 1024 * 1024
MAX_READY = 64 * 1024


class _RegularTarInfo(tarfile.TarInfo):
    @classmethod
    def frombuf(cls, buf, encoding, errors):
        member = super().frombuf(buf, encoding, errors)
        _require(member.type in {tarfile.REGTYPE, tarfile.AREGTYPE}, f"Expected regular tar member: {member.name}")
        return member


def _contract(manifest, ready, expected_name=None, expected_digest=None):
    data, marker = json.loads(manifest), json.loads(ready)
    name, digest = data["dataset_id"], sha256(manifest).hexdigest()
    converted = sum(record["status"] == "converted" for record in data["shots"])
    _require(BATCH_NAME.fullmatch(name) and marker["dataset_id"] == name and marker["manifest_sha256"] == digest
             and type(marker["converted"]) is int and marker["converted"] == converted,
             "Invalid aligned batch identity, manifest digest or converted count")
    _require(expected_name is None or name == expected_name, f"Unexpected batch name: {name}")
    _require(expected_digest is None or digest == expected_digest, f"Unexpected manifest digest: {digest}")
    entries, normalized = {}, {key.casefold() for key in CONTROL}
    for item in data["files"]:
        filename, size, checksum = item["path"], item["bytes"], item["sha256"]
        _safe_name(filename)
        _require(filename.casefold() not in normalized and type(size) is int and size >= 0
                 and isinstance(checksum, str) and HASH.fullmatch(checksum), f"Invalid payload entry: {item!r}")
        normalized.add(filename.casefold())
        entries[filename] = Entry(size, checksum)
    for filename in entries:
        _require(all(str(parent).casefold() not in normalized for parent in _safe_name(filename).parents),
                 f"File is also a directory in manifest: {filename}")
    return Contract(name, data["status"], digest, entries, manifest, ready)


def _disk_contract(batch, expected_digest=None):
    _require(BATCH_NAME.fullmatch(batch.name) and batch.is_dir() and not batch.is_symlink(),
             f"Expected a regular aligned batch directory: {batch}")
    controls = []
    for name, limit in ((MANIFEST, MAX_MANIFEST), (READY, MAX_READY)):
        path = _file(batch, name)
        size = _size(path)
        _require(size is not None and 0 < size <= limit, f"Missing or oversized control file: {path}")
        controls.append(path.read_bytes())
    return _contract(*controls, batch.name, expected_digest)


def _summary(contract, state):
    return {"dataset_id": contract.dataset_id, "manifest_sha256": contract.digest, "state": state,
            "files": len(contract.entries), "bytes": sum(entry.size for entry in contract.entries.values())}


def send(batch, stream, level=1, expected_digest=None):
    contract = _disk_contract(batch, expected_digest)
    with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=level, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT, bufsize=BLOCK,
                          copybufsize=BLOCK) as archive:
            for name, blob in ((MANIFEST, contract.manifest), (READY, contract.ready)):
                _tar_member(archive, name, len(blob), BytesIO(blob))
            for name, entry in contract.entries.items():
                path = _file(batch, name)
                _require(_size(path) == entry.size, f"Missing source file or size mismatch: {path}")
                with path.open("rb") as source:
                    _tar_member(archive, name, entry.size, source)
    return _summary(contract, "sent")


def _control(archive, name, limit):
    member = archive.next()
    _require(member is not None and member.name == name and 0 < member.size <= limit,
             f"Expected bounded control file first: {name}")
    with _member(archive, member, member.size) as source:
        data = source.read()
    archive.members.clear()
    return data


def _end_of_archive(archive):
    # 检查完整 tar 结尾并读到 gzip EOF，同时验证 gzip 的长度和 CRC。
    stream = archive.fileobj
    stream.seek(archive.offset)
    length = 2 * tarfile.BLOCKSIZE
    length += -(archive.offset + length) % tarfile.RECORDSIZE
    _require(stream.read(length + 1) == bytes(length), "Incomplete or unexpected bytes after the final tar payload")


def _write_control(payload, name, blob):
    with _file(payload, name).open("wb") as target:
        target.write(blob)
        target.flush()
        os.fsync(target.fileno())


def _prepare_stage(destination, digest):
    stage = _file(destination.parent, f".{destination.name}.aligned-{digest[:20]}")
    stage.mkdir(exist_ok=True)
    for path in stage.iterdir():
        if path.name != "payload":
            _require(path.name.startswith(".inflight-") and path.name.endswith(".partial") and _size(path) is not None,
                     f"Unexpected staging entry: {path}")
            path.unlink()
    payload = _file(stage, "payload")
    payload.mkdir(exist_ok=True)
    return stage, payload


def receive(stream, output, *, batch_name=None, expected_digest=None, dry_run=False):
    with gzip.GzipFile(fileobj=stream, mode="rb") as compressed, ExitStack() as lock:
        with tarfile.open(fileobj=compressed, mode="r|", tarinfo=_RegularTarInfo, bufsize=BLOCK) as archive:
            manifest = _control(archive, MANIFEST, MAX_MANIFEST)
            ready = _control(archive, READY, MAX_READY)
            contract = _contract(manifest, ready, batch_name, expected_digest)
            destination = output / contract.dataset_id
            stage, payload = None, None
            if not dry_run:
                lock.enter_context(_locked(destination))
                _require(not destination.is_symlink(), f"Destination is a symbolic link: {destination}")
                if destination.exists():
                    existing = _disk_contract(destination, contract.digest)
                    _require(existing.ready == ready, f"Existing batch has different READY bytes: {destination}")
                    _inventory(destination, contract, CONTROL)
                else:
                    stage, payload = _prepare_stage(destination, contract.digest)
            for name, entry in contract.entries.items():
                member = archive.next()
                _require(member is not None and member.name == name, f"Expected archive payload: {name}")
                target = None
                if payload is not None and not _matches(payload, name, entry, rehash=True):
                    target = _file(payload, name)
                with _member(archive, member, entry.size) as source:
                    _copy_verified(source, entry, stage, target, name)
                archive.members.clear()
            _end_of_archive(archive)
        if payload is None:
            return _summary(contract, "stream_verified" if dry_run else "already_published")
        _write_control(payload, MANIFEST, manifest)
        _write_control(payload, READY, ready)
        _inventory(payload, contract, CONTROL)
        payload.rename(destination)
        stage.rmdir()
    return _summary(contract, "published")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    source = subs.add_parser("send", help="Write one gzip/tar batch to stdout")
    source.add_argument("--batch", type=Path, required=True)
    source.add_argument("--level", type=int, choices=range(1, 10), default=1)
    target = subs.add_parser("receive", help="Read one gzip/tar batch from stdin")
    target.add_argument("--output-root", type=Path, required=True)
    target.add_argument("--batch-name")
    target.add_argument("--dry-run", action="store_true")
    verify = subs.add_parser("verify", help="Verify an existing batch without writing data")
    verify.add_argument("--batch", type=Path, required=True)
    for command in (source, target, verify):
        command.add_argument("--manifest-sha256", help="Require the independently verified manifest digest")
    args = parser.parse_args()
    try:
        expected = args.manifest_sha256
        _require(expected is None or HASH.fullmatch(expected), "Expected a lowercase SHA-256 digest")
        if args.command == "receive":
            result = receive(sys.stdin.buffer, args.output_root.resolve(), batch_name=args.batch_name,
                             expected_digest=expected, dry_run=args.dry_run)
        else:
            batch = args.batch.parent.resolve() / args.batch.name
            if args.command == "send":
                result = send(batch, sys.stdout.buffer, args.level, expected)
            else:
                contract = _disk_contract(batch, expected)
                _inventory(batch, contract, CONTROL)
                result = _summary(contract, "verified")
    except (OSError, EOFError, ValueError, KeyError, TypeError, tarfile.TarError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result), file=sys.stderr if args.command == "send" else sys.stdout)


if __name__ == "__main__":
    main()
