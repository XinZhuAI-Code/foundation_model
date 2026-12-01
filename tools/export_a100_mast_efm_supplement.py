"""按冻结炮号提取 FAIR-MAST Level 1 EFM 平衡剖面。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local

import numpy as np

from a100_mast_level1_extra_reader import read_mast_level1_efm_extras
from export_a100_mast_q_from_s3 import FetchError, HTTPS_ROOT, ObjectPath, OfficialS3, ShotObjects
from mirror_a100_train_view import _file, _size
from prepare_a100_data import _hash_file, _shot_argument, write_json
from radialize_a100_corpus_batches import _atomic_json, _campaign_lock, _digest_json


FORMAT = "mast_level1_efm_supplement_v1"
ARRAYS = ("ppsi_c", "fpsi_c", "pprime", "ffprime", "pwpsi_c", "pprimew", "q_90", "betat", "psi_axis", "psi_boundary")
READY = "EFM_SUPPLEMENT_READY.json"


def _shot_list(path, offset, limit):
    raw = path.read_bytes()
    all_keys = [_shot_argument(line.strip()) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if len(all_keys) != len(set(all_keys)):
        raise ValueError(f"Repeated shot ID in frozen source list: {path}")
    mast = [str(shot) for device, shot in all_keys if device == "MAST"]
    if not 0 <= offset < len(mast) or (limit is not None and limit < 1) or any(not shot.isascii() for shot in mast):
        raise ValueError("Select a nonempty range of registered MAST shots")
    return sha256(raw).hexdigest(), mast[offset:] if limit is None else mast[offset:offset + limit]


def _record(store, directory, unresolved, shot, digest, *, client=None):
    objects = None
    before = 0
    if client is not None:
        before = client.requests
        objects = ShotObjects(client, shot, extra_arrays=ARRAYS)
        store = ObjectPath(objects)
    pending = _file(unresolved, f"{shot}.json")
    try:
        signals, audit = read_mast_level1_efm_extras(store, shot)
    except FetchError as error:
        if error.classification not in {"temporary_network", "access_error"}:
            raise
        _atomic_json(pending, {"shot_id": shot, "plan_sha256": digest, "status": error.classification,
                               "reason": str(error), "http_requests": client.requests - before})
        return error.classification
    if not isinstance(audit, dict) or len({signal.path for signal in signals}) != len(signals):
        raise ValueError(f"Ambiguous EFM supplement fields for {shot}")
    arrays, fields = {}, []
    for index, signal in enumerate(sorted(signals, key=lambda item: item.path)):
        values, time = np.asarray(signal.values), np.asarray(signal.time)
        prefix = f"field_{index}"
        if signal.kind == "profile" and signal.axes == ("psi_norm",):
            coordinate = np.asarray(signal.coords["psi_norm"])
            spatial = (coordinate.ndim == 1 and np.isfinite(coordinate).all() and np.all(np.diff(coordinate) > 0)
                       and values.shape == (time.size, coordinate.size))
            arrays[f"{prefix}_psi_norm"] = coordinate
        else:
            spatial = signal.kind == "equilibrium" and not signal.axes and values.shape == time.shape
        if (not spatial or values.dtype.kind not in "fiu" or time.ndim != 1
                or not np.isfinite(time).all() or not np.all(np.diff(time) > 0) or not np.isfinite(values).any()):
            raise ValueError(f"EFM signal does not match its native coordinates: {shot} {signal.path}")
        arrays.update({f"{prefix}_values": values, f"{prefix}_time": time})
        fields.append({"key": prefix, "path": signal.path, "role": signal.role, "kind": signal.kind,
                       "unit": signal.unit, "ids_path": signal.ids_path, "time_path": signal.time_path, "axes": signal.axes,
                       "shape": list(values.shape), "metadata": signal.metadata})
    outcome = "exported" if fields else "no_usable_fields"
    with TemporaryDirectory(prefix=f".{shot}.partial-", dir=directory) as temporary:
        staging = Path(temporary) / shot
        staging.mkdir()
        archive = None
        if arrays:
            path = staging / "native.npz"
            np.savez_compressed(path, **arrays)
            archive = {"name": path.name, "bytes": path.stat().st_size, "sha256": _hash_file(path)}
        report = {"shot_id": shot, "plan_sha256": digest, "status": outcome, "archive": archive,
                  "fields": fields, "audit": audit}
        if objects is not None:
            report.update(source_objects=objects.objects, source_missing_objects=sorted(objects.missing),
                          http_requests=client.requests - before)
        write_json(staging / "receipt.json", report)
        staging.rename(_file(directory, shot))
    pending.unlink(missing_ok=True)
    return outcome


def read_receipt(directory, shot, digest, *, verify_payload=False):
    root = _file(directory, shot)
    path = _file(root, "receipt.json")
    raw = path.read_bytes()
    receipt = json.loads(raw)
    if receipt["shot_id"] != shot or receipt["plan_sha256"] != digest or receipt["status"] not in {"exported", "no_usable_fields"}:
        raise ValueError(f"EFM receipt does not match its frozen shot: {path}")
    archive = receipt["archive"]
    expected = {"receipt.json"}
    if receipt["status"] == "exported":
        if not receipt["fields"] or archive["name"] != "native.npz":
            raise ValueError(f"Exported EFM receipt is incomplete: {path}")
        native = _file(root, archive["name"])
        if _size(native) != archive["bytes"] or (verify_payload and _hash_file(native) != archive["sha256"]):
            raise ValueError(f"EFM payload differs from its receipt: {native}")
        expected.add(archive["name"])
    elif archive is not None or receipt["fields"]:
        raise ValueError(f"Rejected EFM receipt declares a payload: {path}")
    if {item.name for item in root.iterdir()} != expected:
        raise ValueError(f"Unexpected EFM shot directory inventory: {root}")
    return receipt, sha256(raw).hexdigest()


def run(shot_list, output, *, local_root=None, offset=0, limit=None, workers=8, timeout=30, retries=3, max_new=None):
    if workers < 1 or timeout <= 0 or retries < 0 or (max_new is not None and max_new < 1):
        raise ValueError("Expected positive concurrency, timeout and optional attempt limit")
    output = output.resolve()
    if local_root is not None:
        local_root = local_root.resolve()
        if not local_root.is_dir() or output.is_relative_to(local_root):
            raise ValueError("Output must be separate from the Level 1 archive")
    source_digest, selected = _shot_list(shot_list, offset, limit)
    tools = Path(__file__).parent
    files = (Path(__file__).name, "a100_mast_level1_extra_reader.py", "a100_mast_level1_profiles.py",
             "export_a100_mast_q_from_s3.py")
    plan = {"format": FORMAT, "source": str(local_root) if local_root is not None else HTTPS_ROOT,
            "shot_list_sha256": source_digest, "requested_shots": selected, "offset": offset,
            "code_sha256": {name: _hash_file(tools / name) for name in files}}
    digest = _digest_json(plan)
    output.mkdir(parents=True, exist_ok=True)
    with _campaign_lock(output):
        plan_path = _file(output, "plan.json")
        if _size(plan_path) is None:
            _atomic_json(plan_path, plan)
        elif json.loads(plan_path.read_bytes()) != plan:
            raise ValueError(f"Existing EFM supplement uses another frozen scope: {output}")
        directory, unresolved = (_file(output, name) for name in ("shots", "unresolved"))
        directory.mkdir(exist_ok=True)
        unresolved.mkdir(exist_ok=True)
        remaining = [shot for shot in selected if not _file(directory, shot).exists()]
        active = remaining if max_new is None else remaining[:max_new]
        thread, clients = local(), []

        def extract(shot):
            if local_root is None and not hasattr(thread, "client"):
                thread.client = OfficialS3(timeout, retries)
                clients.append(thread.client)
            return _record(local_root, directory, unresolved, shot, digest, client=getattr(thread, "client", None))

        outcomes = Counter()
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for count, outcome in enumerate(pool.map(extract, active), 1):
                    outcomes[outcome] += 1
                    if count % 100 == 0 or count == len(active):
                        print(json.dumps({"attempted": count, "selected": len(active), "outcomes": dict(outcomes)}), flush=True)
        finally:
            for client in clients:
                client.close()

        pending = len(remaining) - outcomes["exported"] - outcomes["no_usable_fields"]
        summary = {"format": FORMAT, "plan_sha256": digest, "requested": len(selected), "pending": pending}
        if not pending:
            counts, receipts = Counter(), {}
            for shot in selected:
                receipt, receipt_sha = read_receipt(directory, shot, digest, verify_payload=True)
                receipts[shot] = receipt_sha
                counts.update(field["path"] for field in receipt["fields"])
            summary.update(receipts=receipts, field_shots=dict(counts))
            marker = _file(output, READY)
            if _size(marker) is None:
                _atomic_json(marker, summary)
            elif json.loads(marker.read_bytes()) != summary:
                raise ValueError(f"EFM campaign marker differs from verified shot receipts: {marker}")
        return {**{key: value for key, value in summary.items() if key != "receipts"}, "outcomes": dict(outcomes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-root", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()
    result = run(**vars(args))
    print(json.dumps(result), flush=True)
    raise SystemExit(int(bool(set(result["outcomes"]) & {"temporary_network", "access_error"})))


if __name__ == "__main__":
    main()
