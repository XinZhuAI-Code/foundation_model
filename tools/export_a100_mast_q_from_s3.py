"""从 FAIR-MAST 官方匿名 S3 对象导出原生 q(ψₙ)，按炮校验和续跑。"""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException, HTTPSConnection
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import ssl
import sys
from tempfile import TemporaryDirectory
from threading import local
from time import monotonic, sleep
from urllib.parse import quote
from zlib import error as ZlibError

import numpy as np

from a100_mast_level1_profiles import read_mast_level1_q
from export_a100_mast_q_receipts import RECEIPT, _retain, _verify
from mirror_a100_train_view import _file, _size
from prepare_a100_data import _hash_file, _shot_argument, write_json
from radialize_a100_corpus_batches import _atomic_json, _campaign_lock, _digest_json


HOST = "s3.echo.stfc.ac.uk"
OBJECT_ROOT = "/mast/level1/shots"
HTTPS_ROOT = f"https://{HOST}{OBJECT_ROOT}"
TRANSIENT_STATUS = {408, 425, 429, 500, 502, 503, 504}
MAX_METADATA_BYTES = 256 * 1024
MAX_OBJECT_BYTES = 64 * 1024 * 1024
MAX_ARRAY_BYTES = 256 * 1024 * 1024
MAX_CHUNKS = 8192


class FetchError(Exception):
    def __init__(self, classification, message, retry_after=0):
        super().__init__(message)
        self.classification = classification
        self.retry_after = retry_after


class OfficialS3:
    """每个工作线程持有一条可复用的 HTTPS 连接。"""

    def __init__(self, timeout, retries):
        self.timeout = timeout
        self.retries = retries
        self.connection = None
        self.requests = 0

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def get(self, key, limit):
        path = OBJECT_ROOT + "/" + quote(key, safe="/._-")
        for attempt in range(self.retries + 1):
            try:
                return self._once(path, limit)
            except ssl.SSLCertVerificationError as exc:
                self.close()
                raise FetchError("access_error", f"HTTPS certificate verification failed: {path}") from exc
            except FileNotFoundError:
                raise
            except (OSError, HTTPException) as exc:
                self.close()
                error = FetchError("temporary_network", f"{type(exc).__name__}: {path}: {exc}")
            except FetchError as exc:
                self.close()
                if exc.classification != "temporary_network":
                    raise
                error = exc
            if attempt == self.retries:
                raise error
            sleep(min(30, max(error.retry_after, 0.5 * 2**min(attempt, 6))))

    def _once(self, path, limit):
        if self.connection is None:
            self.connection = HTTPSConnection(HOST, timeout=self.timeout)
        self.requests += 1
        self.connection.request("GET", path, headers={"User-Agent": "TEEM-FAIR-MAST-q/1", "Accept-Encoding": "identity"})
        with self.connection.getresponse() as response:
            status = response.status
            if status == 404:
                if len(response.read(MAX_METADATA_BYTES + 1)) > MAX_METADATA_BYTES:
                    self.close()
                raise FileNotFoundError(f"HTTP 404: https://{HOST}{path}")
            if status != 200:
                delay = response.getheader("Retry-After", "")
                retry_after = min(int(delay), 30) if re.fullmatch(r"[0-9]{1,8}", delay) else 0
                classification = "temporary_network" if status in TRANSIENT_STATUS else "access_error"
                raise FetchError(classification, f"HTTP {status}: https://{HOST}{path}", retry_after)
            raw_length = response.getheader("Content-Length")
            if raw_length is not None and not re.fullmatch(r"[0-9]{1,20}", raw_length):
                raise FetchError("access_error", f"Invalid Content-Length: https://{HOST}{path}")
            length = int(raw_length) if raw_length is not None else None
            if length is not None and length > limit:
                raise FetchError("invalid_source", f"Registered object exceeds the byte limit: https://{HOST}{path}")
            content = response.read(limit + 1)
            if len(content) > limit:
                raise FetchError("invalid_source", f"Registered object exceeds the byte limit: https://{HOST}{path}")
            if length is not None and length != len(content):
                raise FetchError("temporary_network", f"Truncated HTTP object: https://{HOST}{path}")
            return content


def _bound_array(content, key):
    spec = json.loads(content)
    shape, chunks = spec["shape"], spec["chunks"]
    dtype = np.dtype(spec["dtype"])
    if (spec["zarr_format"] != 2 or not 1 <= len(shape) == len(chunks) <= 2
            or any(type(n) is not int or n <= 0 for n in (*shape, *chunks)) or dtype.kind not in "fiu"
            or math.prod(shape) * dtype.itemsize > MAX_ARRAY_BYTES
            or math.prod(chunks) * dtype.itemsize > MAX_OBJECT_BYTES
            or math.prod((n + c - 1) // c for n, c in zip(shape, chunks, strict=True)) > MAX_CHUNKS):
        raise ValueError(f"Unsupported or oversized Zarr v2 array: {key}")


class ShotObjects:
    def __init__(self, client, shot, *, extra_arrays=()):
        self.client = client
        self.shot = shot
        self.extra_arrays = frozenset(extra_arrays)
        self.metadata = {}
        self.objects = {}
        self.missing = set()

    def read(self, parts):
        key = "/".join(parts)
        if (len(parts) < 4 or parts[:2] != (f"{self.shot}.zarr", "efm")
                or (parts[2] not in self.extra_arrays
                    and not re.fullmatch(r"(?:qpsi_c|psi_norm|normalizedpsi|time(?:_[A-Za-z0-9_]+)?)", parts[2]))
                or not re.fullmatch(r"(?:\.zarray|\.zattrs|[0-9]+(?:[./][0-9]+)?)", "/".join(parts[3:]))):
            raise ValueError(f"Unregistered FAIR-MAST object path: {key}")
        if key in self.missing:
            raise FileNotFoundError(f"HTTP 404: {HTTPS_ROOT}/{key}")
        if key in self.metadata:
            return self.metadata[key]
        metadata = parts[-1] in {".zarray", ".zattrs"}
        try:
            content = self.client.get(key, MAX_METADATA_BYTES if metadata else MAX_OBJECT_BYTES)
        except FileNotFoundError:
            self.missing.add(key)
            raise
        self.objects[key] = {"bytes": len(content), "sha256": sha256(content).hexdigest()}
        if parts[-1] == ".zarray":
            _bound_array(content, key)
        if metadata:
            self.metadata[key] = content
        return content


@dataclass(frozen=True)
class ObjectPath:
    """复用本地 Zarr v2 数值读取器的最小路径接口。"""

    store: ShotObjects
    parts: tuple = ()

    def __truediv__(self, child):
        return ObjectPath(self.store, self.parts + tuple(child.split("/")))

    @property
    def parent(self):
        return ObjectPath(self.store, self.parts[:-1])

    def __str__(self):
        return HTTPS_ROOT + "/" + "/".join(self.parts)

    def is_file(self):
        # 官方 Level 1 为 Zarr v2。缺失 v2 元数据时不另行探测其它布局。
        if self.parts[-1] == "zarr.json":
            return False
        try:
            self.read_bytes()
        except FileNotFoundError:
            return False
        return True

    def read_bytes(self):
        return self.store.read(self.parts)

    def read_text(self, encoding):
        return self.read_bytes().decode(encoding)


def _read(shot, client):
    store = ShotObjects(client, shot)
    try:
        signal = read_mast_level1_q(ObjectPath(store), shot)
        if not np.isfinite(signal.time).all() or not np.all(np.diff(signal.time) > 0):
            raise ValueError("Native q clock contains invalid, duplicate or out-of-order values")
    except FetchError as exc:
        return store, None, exc.classification, str(exc)
    except FileNotFoundError as exc:
        return store, None, "confirmed_404", f"{exc}; missing objects: {sorted(store.missing)}"
    except (ValueError, TypeError, KeyError, OverflowError, RuntimeError, EOFError, ZlibError) as exc:
        return store, None, "invalid_source", f"{type(exc).__name__}: {exc}"
    return store, signal, "exported", None


def _one(shots, unresolved, shot, digest, client):
    previous = client.requests
    store, signal, outcome, error = _read(shot, client)
    request_count = client.requests - previous
    pending = _file(unresolved, f"{shot}.json")
    if outcome in {"temporary_network", "access_error"}:
        _atomic_json(pending, {"schema": 1, "shot_id": shot, "plan_sha256": digest, "status": outcome,
                               "error": error, "http_requests": request_count})
        return outcome

    with TemporaryDirectory(prefix=f".{shot}.partial-", dir=shots) as temporary:
        staged = Path(temporary) / shot
        staged.mkdir()
        metadata = None
        if signal is not None:
            path = staged / f"{shot}.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream, time=signal.time, psi_norm=signal.coords["psi_norm"], q=signal.values)
                stream.flush()
                os.fsync(stream.fileno())
            metadata = {**signal.metadata, "source_uri": f"s3://mast/level1/shots/{shot}.zarr/efm/qpsi_c",
                        "source_https": HTTPS_ROOT, "source_objects": store.objects,
                        "source_missing_objects": sorted(store.missing), "shape": list(signal.values.shape),
                        "finite_frames": int(np.isfinite(signal.values).any(axis=1).sum()),
                        "extract_sha256": _hash_file(path)}
        receipt = {"schema": 1, "shot_id": shot, "plan_sha256": digest,
                   "status": "exported" if metadata is not None else "rejected", "outcome": outcome,
                   "candidate_roots": [HTTPS_ROOT] if f"{shot}.zarr/efm/qpsi_c/.zarray" in store.objects else [],
                   "errors": [] if error is None else [f"{outcome}: {error}"], "provenance": metadata,
                   "http_requests": request_count}
        write_json(staged / RECEIPT, receipt)
        _verify(staged, shot, digest)
        staged.rename(_file(shots, shot))
    pending.unlink(missing_ok=True)
    return outcome


def _plan(shot_list, offset, limit):
    data = shot_list.read_bytes()
    keys = dict.fromkeys(_shot_argument(line.strip()) for line in data.decode("utf-8-sig").splitlines() if line.strip())
    all_mast = [shot for device, shot in keys if device == "MAST"]
    if not 0 <= offset < len(all_mast) or (limit is not None and limit < 1) or any(not shot.isascii() for shot in all_mast):
        raise ValueError("Select a nonempty range of ASCII MAST shot IDs")
    selected = all_mast[offset:] if limit is None else all_mast[offset:offset + limit]
    full = selected == all_mast
    source_digest = sha256(data).hexdigest()
    selected_digest = sha256("".join(f"MAST:{shot}\n" for shot in selected).encode("utf-8")).hexdigest()
    tools = Path(__file__).parent
    code = (Path(__file__).name, "a100_mast_level1_profiles.py", "export_a100_mast_q_receipts.py")
    return {"schema": 1, "source_https": HTTPS_ROOT, "requested_shots": selected,
            "scope": "complete_input" if full else "subset", "input_shot_list_sha256": source_digest,
            "selected_ids_sha256": selected_digest, "shot_list_sha256": source_digest if full else selected_digest,
            "code_sha256": {name: _hash_file(tools / name) for name in code}}


def _bundle(shots, output, plan, digest):
    requested = plan["requested_shots"]
    records = {shot: _verify(_file(shots, shot), shot, digest) for shot in requested}
    provenance = {shot: record["provenance"] for shot, record in records.items() if record["status"] == "exported"}
    rejected = {shot: record["errors"] for shot, record in records.items() if record["status"] == "rejected"}
    rejection_counts = Counter(records[shot]["outcome"] for shot in rejected)
    summary = {key: plan[key] for key in ("source_https", "scope", "input_shot_list_sha256", "selected_ids_sha256", "shot_list_sha256")}
    summary.update(level1_roots=[HTTPS_ROOT], level2_root=None, requested=len(requested), exported=len(provenance),
                   rejected=len(rejected), level1_directory_matches=sum(bool(record["candidate_roots"]) for record in records.values()),
                   level1_match_basis="qpsi_c/.zarray object available", rejection_counts=dict(rejection_counts),
                   finite_native_frames=sum(item["finite_frames"] for item in provenance.values()),
                   http_requests_total=sum(record["http_requests"] for record in records.values()), plan_sha256=digest)
    controls = {"provenance.json": provenance, "rejected.json": rejected, "export_summary.json": summary}
    if output.exists():
        if ({path.name for path in output.iterdir()} != set(controls) | {f"{shot}.npz" for shot in provenance}
                or any(json.loads(_file(output, name).read_bytes()) != value for name, value in controls.items())
                or any(_hash_file(_file(output, f"{shot}.npz")) != item["extract_sha256"] for shot, item in provenance.items())):
            raise ValueError(f"Existing q export differs from the verified receipts: {output}")
        return summary
    with TemporaryDirectory(prefix=f".{output.name}.publish-", dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        staged.mkdir()
        for shot, item in provenance.items():
            name = f"{shot}.npz"
            _retain(_file(shots, f"{shot}/{name}"), staged / name, item["extract_sha256"])
        for name, value in controls.items():
            write_json(staged / name, value)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    return summary


def _fetch(shots, unresolved, selected, digest, workers, timeout, retries, progress_every):
    thread = local()
    outcomes = Counter()
    clients = []

    def initialize():
        thread.client = OfficialS3(timeout, retries)
        clients.append(thread.client)

    def fetch(shot):
        return _one(shots, unresolved, shot, digest, thread.client)

    try:
        with ThreadPoolExecutor(max_workers=workers, initializer=initialize) as pool:
            ids = iter(selected)
            pending = {pool.submit(fetch, shot) for shot in islice(ids, workers)}
            complete = 0
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    outcomes[future.result()] += 1
                    complete += 1
                    if complete % progress_every == 0 or complete == len(selected):
                        print(json.dumps({"processed": complete, "selected": len(selected), "outcomes": dict(outcomes)}), flush=True)
                    if (shot := next(ids, None)) is not None:
                        pending.add(pool.submit(fetch, shot))
    finally:
        for client in clients:
            client.close()
    return outcomes


def run(shot_list, output, *, offset=0, limit=None, max_new=None, workers=4, timeout=30, retries=3, progress_every=100):
    if (workers < 1 or not math.isfinite(timeout) or timeout <= 0 or retries < 0 or progress_every < 1
            or (max_new is not None and max_new < 1)):
        raise ValueError("Use positive workers/timeout/progress, nonnegative retries and positive optional max-new")
    output = output.parent.resolve() / output.name
    if output.is_symlink():
        raise ValueError(f"Symbolic q output: {output}")
    plan = _plan(shot_list, offset, limit)
    digest = _digest_json(plan)
    work = _file(output.parent, f".{output.name}.s3-q-work")
    work.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    with _campaign_lock(work):
        plan_path = _file(work, "export-plan.json")
        if _size(plan_path) is None:
            if output.exists():
                raise FileExistsError(f"Existing output has no matching frozen work plan: {output}")
            _atomic_json(plan_path, plan)
        elif json.loads(plan_path.read_bytes()) != plan:
            raise ValueError(f"Frozen q export scope differs: {plan_path}")
        shots, unresolved = (_file(work, name) for name in ("shots", "unresolved"))
        shots.mkdir(exist_ok=True)
        unresolved.mkdir(exist_ok=True)
        remaining = [shot for shot in plan["requested_shots"] if not _file(shots, shot).exists()]
        if remaining and output.exists():
            raise ValueError(f"Existing q bundle has incomplete receipts: {output}")
        selected = remaining if max_new is None else remaining[:max_new]
        outcomes = _fetch(shots, unresolved, selected, digest, workers, timeout, retries, progress_every) if selected else Counter()
        terminal = sum(outcomes[key] for key in ("exported", "confirmed_404", "invalid_source"))
        pending = len(remaining) - terminal
        result = {"state": "pending" if pending else "published", "output": str(output), "work": str(work),
                  "requested": len(plan["requested_shots"]), "pending": pending, "outcomes": dict(outcomes)}
        if not pending:
            result["summary"] = _bundle(shots, output, plan, digest)
        result["elapsed_seconds"] = round(monotonic() - start, 3)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot-list", type=Path, required=True, help="Registered DEVICE:shot list")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0, help="First MAST shot index in the list")
    parser.add_argument("--limit", type=int, help="Select only this many shots for an independent subset bundle")
    parser.add_argument("--max-new", type=int, help="Limit attempted shots in this invocation without changing the frozen scope")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--retries", type=int, default=3, help="Additional attempts per transient object failure")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()
    try:
        result = run(args.shot_list, args.output, offset=args.offset, limit=args.limit, max_new=args.max_new,
                     workers=args.workers, timeout=args.timeout, retries=args.retries, progress_every=args.progress_every)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(result), flush=True)
    raise SystemExit(int(bool(set(result["outcomes"]) & {"temporary_network", "access_error"})))


if __name__ == "__main__":
    main()
