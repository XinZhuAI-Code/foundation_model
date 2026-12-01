"""在一条双向连接上逐批验证和传输已经发布的对齐数据。"""

import argparse
from contextlib import suppress
import errno
from io import BufferedReader, RawIOBase
import json
import math
import os
from pathlib import Path
import struct
from subprocess import PIPE, Popen, TimeoutExpired
import sys
import tarfile
from time import sleep

from mirror_a100_train_view import HASH, _file, _inventory
import transfer_a100_aligned_batch as aligned


VERSION = 1
CONTROL_LIMIT = 8192
CHUNK_LIMIT = 1024 * 1024
PIPE_BUFFER = 64 * 1024
FRAME_LENGTH = struct.Struct(">I")


class Disconnected(ConnectionError):
    pass


class ProtocolError(ValueError):
    pass


def _write(stream, data):
    data = memoryview(data)
    while data:
        try:
            written = stream.write(data)
        except OSError as error:
            raise Disconnected("Connection write failed") from error
        if not written:
            raise Disconnected("Connection stopped accepting data")
        data = data[written:]


def _flush(stream):
    try:
        stream.flush()
    except OSError as error:
        raise Disconnected("Connection flush failed") from error


def _send_control(stream, value):
    data = (json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")
    if len(data) > CONTROL_LIMIT:
        raise ProtocolError("Oversized protocol message")
    _write(stream, data)
    _flush(stream)


def _receive_control(stream, *, allow_eof=False):
    try:
        data = stream.readline(CONTROL_LIMIT + 1)
    except OSError as error:
        raise Disconnected("Connection read failed") from error
    if not data and allow_eof:
        return None
    if not data or (len(data) <= CONTROL_LIMIT and not data.endswith(b"\n")):
        raise Disconnected("Connection closed before a complete protocol message")
    if len(data) > CONTROL_LIMIT:
        raise ProtocolError("Oversized protocol message")
    try:
        value = json.loads(data)
    except (ValueError, UnicodeError) as error:
        raise ProtocolError("Expected JSON protocol data on stdout") from error
    if not isinstance(value, dict):
        raise ProtocolError("Expected a JSON protocol object")
    return value


class ChunkWriter:
    def __init__(self, stream):
        self.stream = stream

    def write(self, data):
        data = memoryview(data).cast("B")
        for first in range(0, len(data), CHUNK_LIMIT):
            chunk = data[first:first + CHUNK_LIMIT]
            _write(self.stream, FRAME_LENGTH.pack(len(chunk)))
            _write(self.stream, chunk)
        return len(data)

    def finish(self):
        _write(self.stream, FRAME_LENGTH.pack(0))
        _flush(self.stream)


class ChunkReader(RawIOBase):
    def __init__(self, stream):
        super().__init__()
        self.stream = stream
        self.remaining = 0
        self.ended = False

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.ended or not len(buffer):
            return 0
        try:
            if self.remaining == 0:
                header = self.stream.read(FRAME_LENGTH.size)
                if len(header) != FRAME_LENGTH.size:
                    raise Disconnected("Connection closed before the payload terminator")
                self.remaining = FRAME_LENGTH.unpack(header)[0]
                if self.remaining > CHUNK_LIMIT:
                    raise ProtocolError("Oversized payload chunk")
                if self.remaining == 0:
                    self.ended = True
                    return 0
            size = self.stream.readinto(memoryview(buffer)[:self.remaining])
        except Disconnected:
            raise
        except OSError as error:
            raise Disconnected("Connection read failed inside a payload chunk") from error
        if not size:
            raise Disconnected("Connection closed inside a payload chunk")
        self.remaining -= size
        return size


def _sync_publication(destination):
    if os.name == "posix":
        for path in (destination, destination.parent):
            descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)


def _offer(request):
    name, digest = request.get("batch"), request.get("manifest_sha256")
    if (request.get("op") != "offer" or not isinstance(name, str) or not aligned.BATCH_NAME.fullmatch(name)
            or not isinstance(digest, str) or not HASH.fullmatch(digest)):
        raise ProtocolError("Expected an offer with a batch name and SHA-256 digest")
    return name, digest


def serve(output, incoming, outgoing):
    output = output.resolve()
    _send_control(outgoing, {"op": "hello", "version": VERSION})
    while True:
        try:
            request = _receive_control(incoming, allow_eof=True)
            if request is None or request.get("op") == "finish":
                if request is not None:
                    _send_control(outgoing, {"op": "finished"})
                return
            name, digest = _offer(request)
            destination = _file(output, name)
            if destination.exists():
                contract = aligned._disk_contract(destination, digest)
                _inventory(destination, contract, aligned.CONTROL)
                result = aligned._summary(contract, "already_published")
            else:
                _send_control(outgoing, {"op": "send", "dataset_id": name, "manifest_sha256": digest})
                frames = ChunkReader(incoming)
                with BufferedReader(frames, buffer_size=PIPE_BUFFER) as payload:
                    result = aligned.receive(payload, output, batch_name=name, expected_digest=digest)
                    if not frames.ended:
                        raise ProtocolError("Archive ended before the payload terminator")
            _sync_publication(destination)
            _send_control(outgoing, {"op": "ack", **result})
        except Disconnected:
            raise
        except (OSError, EOFError, KeyError, TypeError, ValueError, tarfile.TarError) as error:
            busy = isinstance(error, OSError) and error.filename is None and error.errno in (errno.EACCES, errno.EAGAIN)
            _send_control(outgoing, {"op": "error", "retryable": busy, "reason": str(error)[:512]})
            raise


def _response(stream):
    response = _receive_control(stream)
    if response.get("op") == "error":
        message = str(response.get("reason", "Remote verification failed"))[:512]
        if response.get("retryable") is True:
            raise Disconnected(message)
        raise ProtocolError(message)
    return response


def _verify_reply(response, name, digest):
    if response.get("dataset_id") != name or response.get("manifest_sha256") != digest:
        raise ProtocolError("Remote response identifies a different batch or manifest")


def _transfer(process, batch, digest, level):
    _send_control(process.stdin, {"op": "offer", "batch": batch.name, "manifest_sha256": digest})
    response = _response(process.stdout)
    _verify_reply(response, batch.name, digest)
    if response.get("op") == "send":
        writer = ChunkWriter(process.stdin)
        try:
            aligned.send(batch, writer, level=level, expected_digest=digest)
            writer.finish()
        except Disconnected as disconnected:
            # 接收端可能在读到坏载荷后先发送错误，再关闭写入通道。
            with suppress(OSError):
                process.stdin.close()
            try:
                _response(process.stdout)
            except Disconnected:
                pass
            raise disconnected
        response = _response(process.stdout)
        _verify_reply(response, batch.name, digest)
    if response.get("op") != "ack" or response.get("state") not in {"published", "already_published"}:
        raise ProtocolError("Expected a durable aligned batch acknowledgement")
    return {key: value for key, value in response.items() if key != "op"}


def _close(process, *, clean=False):
    if process is None:
        return
    if clean:
        with suppress(Disconnected):
            _send_control(process.stdin, {"op": "finish"})
            if _response(process.stdout).get("op") != "finished":
                raise ProtocolError("Unexpected session completion response")
    with suppress(OSError):
        process.stdin.close()
    process.stdout.close()
    if not clean and process.poll() is None:
        with suppress(ProcessLookupError):
            process.terminate()
    try:
        process.wait(timeout=10)
    except TimeoutExpired:
        process.kill()
        process.wait()


def _batch_names(path):
    names = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not names or len(set(names)) != len(names) or not all(aligned.BATCH_NAME.fullmatch(name) for name in names):
        raise ValueError("Batch list must contain distinct batch-NNNNN names")
    return names


def send(root, batch_list, command, *, level=1, retries=4, retry_seconds=3):
    if not command or not 1 <= level <= 9 or retries < 0 or not math.isfinite(retry_seconds) or retry_seconds < 0:
        raise ValueError("Provide a command and valid compression and retry options")
    root = root.resolve()
    names = _batch_names(batch_list)
    counts = {"published": 0, "already_published": 0, "connections": 0}
    process = None
    try:
        for name in names:
            batch = _file(root, name)
            digest = aligned._disk_contract(batch).digest
            for attempt in range(retries + 1):
                try:
                    if process is None:
                        process = Popen(command, stdin=PIPE, stdout=PIPE, bufsize=PIPE_BUFFER, shell=False)
                        counts["connections"] += 1
                        if _response(process.stdout) != {"op": "hello", "version": VERSION}:
                            raise ProtocolError("Unexpected aligned batch stream protocol version")
                    result = _transfer(process, batch, digest, level)
                except Disconnected as error:
                    _close(process)
                    process = None
                    if attempt == retries:
                        raise Disconnected(f"Connection attempts exhausted for {name}") from error
                    print(json.dumps({"batch": name, "state": "reconnecting", "retry": attempt + 1}),
                          file=sys.stderr, flush=True)
                    sleep(min(30, retry_seconds * 2**min(attempt, 4)))
                else:
                    counts[result["state"]] += 1
                    print(json.dumps({"batch": name, **result}), flush=True)
                    break
        _close(process, clean=True)
        process = None
    finally:
        _close(process)
    return {"batches": len(names), **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    server = modes.add_parser("serve", help="Receive a framed session on stdin/stdout")
    server.add_argument("--output-root", type=Path, required=True)
    client = modes.add_parser("send", help="Send prepared batches over one subprocess connection")
    client.add_argument("--batch-root", type=Path, required=True)
    client.add_argument("--batch-list", type=Path, required=True)
    client.add_argument("--level", type=int, default=1)
    client.add_argument("--retries", type=int, default=4)
    client.add_argument("--retry-seconds", type=float, default=3)
    client.add_argument("--command", nargs=argparse.REMAINDER, required=True,
                        help="Final argument. Follow with the subprocess executable and its argv.")
    args = parser.parse_args()
    try:
        if args.mode == "serve":
            serve(args.output_root, sys.stdin.buffer, sys.stdout.buffer)
        else:
            result = send(args.batch_root, args.batch_list, args.command, level=args.level, retries=args.retries,
                          retry_seconds=args.retry_seconds)
            print(json.dumps(result), flush=True)
    except (OSError, EOFError, KeyError, TypeError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
