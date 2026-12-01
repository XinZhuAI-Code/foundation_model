"""校验、传输并原子发布两处 GPFS 上的同一训练视图。

目标节点先以已传入的 manifest.json 和 TRAIN_VIEWS_READY.json 运行 plan。
供方节点用计划中的清单运行 send，按需通过可信 SSH 或对象存储传送 tar。
目标节点以 receive --archive - 读取流，或以 --tree 导入已下载的文件。
所有分批到齐后运行 publish，最后以 verify 对照供方的原始清单。
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from shutil import disk_usage
import stat
import sys
import tarfile
from tempfile import NamedTemporaryFile


MANIFEST = "manifest.json"
READY = "TRAIN_VIEWS_READY.json"
BATCH = ".a100-mirror-batch.json"
CONTROL = {MANIFEST, READY}
BLOCK = 4 * 1024 * 1024
HASH = re.compile(r"[a-f0-9]{64}")


@dataclass(frozen=True)
class Entry:
    size: int
    digest: str


@dataclass(frozen=True)
class Contract:
    dataset_id: str
    status: str
    digest: str
    entries: dict
    manifest: bytes
    ready: bytes


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _safe_name(name):
    _require(isinstance(name, str) and name and not re.search(r"[\\:\x00-\x1f\x7f]", name),
             f"Invalid path: {name!r}")
    path = PurePosixPath(name)
    _require(not path.is_absolute() and str(path) == name and all(
        part not in {".", ".."} and part.rstrip(". ") == part and not PureWindowsPath(part).is_reserved()
        for part in name.split("/")
    ), f"Noncanonical path: {name!r}")
    return path


def _file(root, name):
    path = root.joinpath(*PurePosixPath(name).parts)
    _require(path.resolve() == path, f"Symbolic link or path redirection: {path}")
    return path


def _size(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    _require(stat.S_ISREG(info.st_mode), f"Expected regular file: {path}")
    return info.st_size


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _contract(root):
    manifest = _file(root, MANIFEST).read_bytes()
    ready = _file(root, READY).read_bytes()
    digest = sha256(manifest).hexdigest()
    data, marker = json.loads(manifest), json.loads(ready)
    dataset_id, status = data["dataset_id"], data["status"]
    _require(_safe_name(dataset_id).name == dataset_id and status in {"ready", "candidate"},
             "Invalid dataset identity or status")
    _require(data["format"] == "packed_train_view_v1" and marker["dataset_id"] == dataset_id
             and marker["status"] == status and marker["manifest_sha256"] == digest,
             f"Incompatible or mismatched source manifest and READY: {root}")
    entries, filenames = {}, set()
    for item in data["files"]:
        name, size, checksum = item["path"], item["bytes"], item["sha256"]
        path = _safe_name(name)
        normalized = os.path.normcase(name)
        _require(path.parts[0] not in CONTROL | {BATCH} and normalized not in filenames
                 and type(size) is int and size >= 0 and isinstance(checksum, str) and HASH.fullmatch(checksum),
                 f"Invalid, reserved, or repeated entry: {item!r}")
        filenames.add(normalized)
        entries[name] = Entry(size, checksum)
    _require(entries, "Empty manifest inventory")
    for name in entries:
        _require(all(os.path.normcase(str(parent)) not in filenames for parent in PurePosixPath(name).parents),
                 f"File is also a directory in manifest: {name}")
    return Contract(dataset_id, status, digest, entries, manifest, ready)


def _identity(contract):
    return {"dataset_id": contract.dataset_id, "manifest_sha256": contract.digest}


def _destination(path, contract):
    root = path.parent.resolve() / path.name
    _require(path.name == contract.dataset_id, f"Destination name must be {contract.dataset_id!r}: {path}")
    _require(not root.is_symlink(), f"Destination is a symbolic link: {root}")
    return root


def _stage(destination, contract):
    return destination.parent / f".{destination.name}.mirror-{contract.digest[:20]}"


@contextmanager
def _locked(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    path = _file(destination.parent, f".{destination.name}.mirror.lock")
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # 文件关闭时释放锁，进程退出后也可续跑。
        yield


def _validate_stage(stage, create=False):
    payload = _file(stage.parent, stage.name + "/payload")
    if create:
        payload.mkdir(parents=True, exist_ok=True)
    return payload


def _published_metadata(root, contract):
    _require(_file(root, MANIFEST).read_bytes() == contract.manifest and _file(root, READY).read_bytes() == contract.ready,
             f"Existing version has different manifest or READY: {root}")


def _matches(root, name, entry, rehash):
    path = _file(root, name)
    return _size(path) == entry.size and (not rehash or _digest(path) == entry.digest)


def _missing(payload, contract, rehash):
    if not payload.exists():
        return list(contract.entries)
    return [name for name, entry in contract.entries.items() if not _matches(payload, name, entry, rehash)]


def _ordered_map(check, items, workers):
    """限制并发读取，并按输入顺序交付结果和错误。"""
    _require(type(workers) is int and workers > 0, "Expected a positive hash worker count")
    if workers == 1:
        yield from map(check, items)
        return
    items = iter(items)
    pending = deque()
    iteration_error = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while True:
                try:
                    item = next(items)
                except StopIteration:
                    break
                except Exception as error:
                    # 遍历错误排在已经提交的文件校验之后。
                    iteration_error = error
                    break
                pending.append(pool.submit(check, item))
                if len(pending) == 4 * workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()
    if iteration_error is not None:
        raise iteration_error


def _inventory(root, contract, control, *, hash_workers=1):
    _require(root.is_dir(), f"Missing payload directory: {root}")

    def onerror(exc):
        raise exc

    def files():
        for directory, dirs, names in os.walk(root, followlinks=False, onerror=onerror):
            path = Path(directory)
            for name in dirs:
                _require(not (path / name).is_symlink(), f"Unexpected symbolic directory: {path / name}")
            yield from (path / name for name in names)

    def check(file):
        key = file.relative_to(root).as_posix()
        entry = contract.entries.get(key)
        _require(entry is not None or key in control, f"Unexpected payload: {file}")
        size = _size(file)
        if entry is not None:
            _require(size == entry.size and _digest(file) == entry.digest, f"Payload checksum mismatch: {file}")

    count = sum(1 for _ in _ordered_map(check, files(), hash_workers))
    _require(count == len(contract.entries) + len(control), f"Incomplete file inventory: {root}")


def _free(path):
    while not path.exists():
        path = path.parent
    return disk_usage(path).free


def _plan(args, contract, destination, payload):
    if destination.exists():
        _published_metadata(destination, contract)
        needed = []
        state = "published"
    else:
        needed = _missing(payload, contract, args.rehash)
        state = "staging"
    request = {**_identity(contract), "files": needed}
    if args.request:
        with args.request.open("xb") as stream:
            stream.write(_json_bytes(request))
    return {**_identity(contract), "state": state, "files": len(contract.entries), "files_needed": len(needed),
            "bytes_needed": sum(contract.entries[name].size for name in needed),
            "largest_needed_file": max((contract.entries[name].size for name in needed), default=0),
            "filesystem_free_bytes": _free(destination.parent),
            **({"request": str(args.request)} if args.request else {"needed": needed})}


def _select(args, contract):
    request = json.loads(args.request.read_bytes())
    _require(all(request[key] == value for key, value in _identity(contract).items()),
             "Request belongs to a different manifest")
    files = request["files"]
    _require(isinstance(files, list) and len(files) == len(set(files)) and all(
        name in contract.entries for name in files
    ), "Request contains unexpected or repeated files")
    _require(0 <= args.offset <= len(files) and (args.limit_files is None or args.limit_files > 0)
             and (args.max_bytes is None or args.max_bytes > 0),
             "Invalid batch file range")
    end = len(files) if args.limit_files is None else min(len(files), args.offset + args.limit_files)
    if args.max_bytes is not None:
        total = 0
        for index in range(args.offset, end):
            total += contract.entries[files[index]].size
            if total > args.max_bytes:
                _require(index > args.offset, f"File exceeds batch byte limit: {files[index]}")
                end = index
                break
    return files[args.offset:end]


def _tar_member(archive, name, size, stream):
    info = tarfile.TarInfo(name)
    info.size = size
    info.mode = 0o644
    archive.addfile(info, stream)
    archive.members.clear()


def _send(args, contract, source):
    names = _select(args, contract)
    if args.dry_run:
        print(json.dumps({**_identity(contract), "offset": args.offset, "next_offset": args.offset + len(names),
                          "files": len(names),
                          "bytes": sum(contract.entries[n].size for n in names)}))
        return
    header = _json_bytes({**_identity(contract), "count": len(names)})
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|", format=tarfile.PAX_FORMAT) as archive:
        _tar_member(archive, BATCH, len(header), BytesIO(header))
        for name in names:
            path, entry = _file(source, name), contract.entries[name]
            _require(_size(path) == entry.size, f"Missing source file or size mismatch: {path}")
            with path.open("rb") as stream:
                _tar_member(archive, name, entry.size, stream)


def _copy_verified(stream, entry, stage, target, name):
    digest, remaining = sha256(), entry.size
    temporary = None
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = NamedTemporaryFile("wb", dir=stage, prefix=".inflight-", suffix=".partial", delete=False)
    try:
        with temporary if temporary is not None else nullcontext() as output:
            while remaining:
                block = stream.read(min(BLOCK, remaining))
                _require(block, f"Truncated payload: {name}")
                digest.update(block)
                if output is not None:
                    output.write(block)
                remaining -= len(block)
            if output is not None and name in CONTROL:
                output.flush()
                os.fsync(output.fileno())
        _require(not stream.read(1) and digest.hexdigest() == entry.digest, f"Payload checksum mismatch: {name}")
        if temporary is not None:
            Path(temporary.name).replace(target)
    finally:
        if temporary is not None:
            Path(temporary.name).unlink(missing_ok=True)


def _member(archive, member, size):
    _require(member is not None and member.type in {tarfile.REGTYPE, tarfile.AREGTYPE}
             and member.sparse is None and member.size == size,
             f"Invalid archive member: {member.name if member else 'end of stream'}")
    return archive.extractfile(member)


def _receive_archive(stream, contract, stage, payload, dry_run):
    seen, total = set(), 0
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        first = archive.next()
        _require(first is not None and first.name == BATCH and 0 < first.size <= 4096,
                 "Missing batch header")
        with _member(archive, first, first.size) as header:
            batch = json.load(header)
        archive.members.clear()
        count = batch["count"]
        _require(all(batch[key] == value for key, value in _identity(contract).items())
                 and type(count) is int and 0 <= count <= len(contract.entries),
                 "Batch belongs to a different manifest or has an invalid file count")
        while (member := archive.next()) is not None:
            name = member.name
            _require(name in contract.entries and name not in seen and len(seen) < count,
                     f"Unexpected or repeated batch payload: {name}")
            entry = contract.entries[name]
            with _member(archive, member, entry.size) as source:
                _copy_verified(source, entry, stage, None if dry_run else _file(payload, name), name)
            seen.add(name)
            total += entry.size
            archive.members.clear()
        _require(len(seen) == count, "Batch ended before all declared files arrived")
    return len(seen), total


def _receive_tree(tree, contract, stage, payload, dry_run, rehash):
    _require(tree.is_dir() and not tree.is_relative_to(stage) and not stage.is_relative_to(tree),
             "Prepared source tree and destination staging must be separate directories")
    count = total = 0
    for name in _missing(payload, contract, rehash):
        entry = contract.entries[name]
        path = _file(tree, name)
        size = _size(path)
        if size is None:
            continue
        _require(size == entry.size, f"Prepared payload size mismatch: {path}")
        with path.open("rb") as source:
            _copy_verified(source, entry, stage, None if dry_run else _file(payload, name), name)
        count += 1
        total += entry.size
    return count, total


def _receive(args, contract, destination, stage, payload):
    with nullcontext() if args.dry_run else _locked(destination):
        _require(not destination.exists(), f"Destination already exists: {destination}")
        if not args.dry_run:
            payload = _validate_stage(stage, create=True)
            for path in stage.glob(".inflight-*.partial"):
                _size(path)
                path.unlink()
        if args.tree is not None:
            count, total = _receive_tree(args.tree.resolve(), contract, stage, payload, args.dry_run, args.rehash)
        else:
            with nullcontext(sys.stdin.buffer) if args.archive == "-" else Path(args.archive).open("rb") as stream:
                count, total = _receive_archive(stream, contract, stage, payload, args.dry_run)
    return {**_identity(contract), "files_verified": count, "bytes_verified": total, "dry_run": args.dry_run}


def _publish(args, contract, destination, stage, payload):
    _require(args.dry_run or contract.status == "ready" or args.allow_candidate,
             "Publication requires ready status. --allow-candidate is for test destinations.")
    hash_workers = getattr(args, "hash_workers", 1)
    with nullcontext() if args.dry_run else _locked(destination):
        if destination.exists():
            _published_metadata(destination, contract)
            _inventory(destination, contract, CONTROL, hash_workers=hash_workers)
            state = "already_published"
        else:
            # 恢复上一次在最终重命名前中断的发布。
            for name, content in ((MANIFEST, contract.manifest), (READY, contract.ready)):
                path = _file(payload, name)
                if _size(path) is not None:
                    _require(path.read_bytes() == content, f"Unexpected staging metadata: {path}")
            control = {name for name in CONTROL if (payload / name).exists()}
            _require(not control or control == {MANIFEST} or control == CONTROL, "Staging READY has no manifest")
            _inventory(payload, contract, control, hash_workers=hash_workers)
            state = "verified_staging"
            if not args.dry_run:
                for name, content in ((MANIFEST, contract.manifest), (READY, contract.ready)):
                    if name not in control:
                        entry = Entry(len(content), sha256(content).hexdigest())
                        _copy_verified(BytesIO(content), entry, stage, _file(payload, name), name)
                payload.rename(destination)
                state = "published"
    return {**_identity(contract), "files_verified": len(contract.entries), "state": state}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="List missing files and free space")
    plan.add_argument("--request", type=Path, help="Write the request to a new JSON file")
    plan.add_argument("--rehash", action="store_true", help="Recheck checksums of staged files")
    send = commands.add_parser("send", help="Write a requested uncompressed batch to stdout")
    send.add_argument("--source", type=Path, required=True)
    send.add_argument("--request", type=Path, required=True)
    send.add_argument("--offset", type=int, default=0)
    send.add_argument("--limit-files", type=int)
    send.add_argument("--max-bytes", type=int, help="Maximum batch payload bytes")
    send.add_argument("--dry-run", action="store_true")
    receive = commands.add_parser("receive", help="Verify and stage a streamed batch or prepared tree")
    inputs = receive.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--archive", help="Archive path or - for stdin")
    inputs.add_argument("--tree", type=Path)
    receive.add_argument("--dry-run", action="store_true")
    receive.add_argument("--rehash", action="store_true", help="Recheck staged files when importing a tree")
    publish = commands.add_parser("publish", help="Verify all bytes and atomically publish the version")
    publish.add_argument("--dry-run", action="store_true")
    publish.add_argument("--allow-candidate", action="store_true")
    verify = commands.add_parser("verify", help="Rehash and compare the published destination with source metadata")
    for command in (publish, verify):
        command.add_argument("--hash-workers", type=int, default=1, help="Concurrent payload SHA-256 checks")
    for command in (plan, receive, publish, verify):
        command.add_argument("--metadata", type=Path, required=True, help="Directory containing source manifest and READY")
        command.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "send":
            source = args.source.resolve()
            _send(args, _contract(source), source)
            return
        contract = _contract(args.metadata.resolve())
        destination = _destination(args.destination, contract)
        if args.command == "verify":
            _published_metadata(destination, contract)
            _inventory(destination, contract, CONTROL, hash_workers=args.hash_workers)
            print(json.dumps({**_identity(contract), "files_verified": len(contract.entries),
                              "state": "published"}, ensure_ascii=False))
            return
        stage = _stage(destination, contract)
        payload = _validate_stage(stage)
        if args.command == "plan":
            result = _plan(args, contract, destination, payload)
        elif args.command == "receive":
            result = _receive(args, contract, destination, stage, payload)
        else:
            result = _publish(args, contract, destination, stage, payload)
        print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
