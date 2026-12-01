"""在同一时段测量并核对七台训练节点读取同一发布视图。"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from time import sleep, time

from benchmark_a100_train_io import KINDS, _open_manifest, run
from mirror_a100_train_view import _locked
from pack_a100_train_view import READY
from prepare_a100_data import DEVICES, WINDOW_LENGTHS, write_json


FORMAT = "a100_release_io_v1"
NODES = tuple(range(1, 8))
SCOPE = ("devices", "source_kind", "split", "kind", "window_length", "batch_size", "workers",
         "samples_requested", "seed", "cache_files_per_worker")
PAYLOAD = ("available_windows", "sampled_shards", "window_sequence_sha256")


def _write_new(output, report):
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with _locked(output), TemporaryDirectory(dir=output.parent) as temporary:
        if output.exists():
            raise FileExistsError(output)
        path = Path(temporary) / output.name
        write_json(path, report)
        path.rename(output)


def _release(source, allow_candidate):
    manifest, digest = _open_manifest(source)
    marker = json.loads((source / READY).read_bytes())
    allowed = {"ready", "candidate"} if allow_candidate else {"ready"}
    if marker["status"] != manifest["status"] or manifest["status"] not in allowed:
        raise ValueError("Expected a sealed training view")
    return {"dataset_id": manifest["dataset_id"], "manifest_sha256": digest}


def measure(source, output, *, node, start_at, kind, length, samples, batch_size, workers, seed, cache_files,
            allow_candidate=False):
    source, output = source.resolve(), output.resolve()
    if output.is_relative_to(source) or output.exists():
        raise ValueError("Select a new receipt path outside the training view")
    if (node not in NODES or not math.isfinite(start_at) or start_at <= time()
            or kind not in KINDS or length not in WINDOW_LENGTHS
            or min(samples, batch_size, workers, cache_files) < 1 or seed < 0):
        raise ValueError("Select a node, future Unix start time, and valid benchmark parameters")
    identity = _release(source, allow_candidate)
    while (remaining := start_at - time()) > 0:
        sleep(min(remaining, 1.0))
    started = time()
    result = run(source, kind=kind, window_length=length, batch_size=batch_size, workers=workers, samples=samples,
                 seed=seed, split="train", source_kind="experiment", devices=DEVICES, cache_files=cache_files)
    stopped = time()
    if any(result[key] != value for key, value in identity.items()):
        raise ValueError("Dataset changed during the measurement")
    report = {"format": FORMAT, "node": node, "hostname": socket.gethostname(), "start_at_unix_s": start_at,
              "started_unix_s": started, "stopped_unix_s": stopped, "benchmark": result}
    _write_new(output, report)
    return report


def _pass_identity(benchmark, key):
    measurement = benchmark[key]
    samples = min(benchmark["samples_requested"], benchmark["available_windows"])
    expected_batches = (samples + benchmark["batch_size"] - 1) // benchmark["batch_size"]
    if (measurement["samples"] != samples or measurement["batches"] != expected_batches or samples < 1
            or measurement["materialized_bytes"] < 1 or measurement["wall_s"] <= 0
            or measurement["samples_per_s"] <= 0 or measurement["p95_batch_wait_ms"] < 0
            or not all(math.isfinite(measurement[k]) for k in ("wall_s", "samples_per_s", "p95_batch_wait_ms"))):
        raise ValueError(f"Invalid measurement for {key}")
    return tuple(measurement[k] for k in ("samples", "batches", "materialized_bytes", "compact_psi_samples",
                                        "decoded_psi_bytes"))


def verify(source, receipts, *, allow_candidate=False):
    identity = _release(source.resolve(), allow_candidate)
    expected, outcomes, hosts, intervals = None, {}, set(), []
    for receipt in receipts:
        report = json.loads(receipt.read_bytes())
        node, host = report["node"], report["hostname"]
        benchmark = report["benchmark"]
        if (report["format"] != FORMAT or node not in NODES or node in outcomes or not host or host in hosts
                or any(benchmark[k] != v for k, v in identity.items())):
            raise ValueError(f"Unexpected node or training view in {receipt}")
        first, replay = (_pass_identity(benchmark, phase) for phase in ("first", "replay"))
        metadata = {key: benchmark[key] for key in (*SCOPE, *PAYLOAD)}
        if (metadata["devices"] != sorted(DEVICES) or metadata["source_kind"] != "experiment"
                or metadata["split"] != "train" or metadata["kind"] not in KINDS
                or metadata["window_length"] not in WINDOW_LENGTHS):
            raise ValueError(f"Unexpected benchmark scope in {receipt}")
        cohort = (report["start_at_unix_s"], metadata, first)
        if expected is None:
            expected = cohort
        if cohort != expected or first != replay:
            raise ValueError(f"The read workload or payload differs in {receipt}")
        opened, closed = report["started_unix_s"], report["stopped_unix_s"]
        if not all(map(math.isfinite, (cohort[0], opened, closed))) or not cohort[0] <= opened < closed:
            raise ValueError(f"Invalid measurement interval in {receipt}")
        hosts.add(host)
        intervals.append((opened, closed))
        outcomes[node] = {"hostname": host, "source": benchmark["source"], "index_setup_s": benchmark["index_setup_s"],
                          "first": benchmark["first"], "replay": benchmark["replay"]}
    if set(outcomes) != set(NODES):
        raise ValueError("Seven distinct training nodes are required")
    latest_start, earliest_stop = max(i[0] for i in intervals), min(i[1] for i in intervals)
    if earliest_stop <= latest_start:
        raise ValueError("The seven measurement intervals do not overlap")
    start_at, metadata, pass_identity = expected
    return {"format": FORMAT, **identity, "scheduled_utc": datetime.fromtimestamp(start_at, timezone.utc).isoformat(),
            "measured_overlap_s": earliest_stop - latest_start, "workload": metadata,
            "materialized_bytes_per_pass": pass_identity[2],
            "nodes": [{"node": node, **outcomes[node]} for node in NODES]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measure_parser = commands.add_parser("measure")
    measure_parser.add_argument("--node", required=True, type=int, choices=NODES)
    measure_parser.add_argument("--start-at", required=True, type=float, help="UTC Unix seconds")
    measure_parser.add_argument("--kind", required=True, choices=tuple(KINDS))
    measure_parser.add_argument("--window-length", type=int, choices=WINDOW_LENGTHS, default=10)
    measure_parser.add_argument("--samples", type=int, default=2048)
    measure_parser.add_argument("--batch-size", type=int, default=64)
    measure_parser.add_argument("--workers", type=int, default=2)
    measure_parser.add_argument("--seed", type=int, default=20261112)
    measure_parser.add_argument("--cache-files", type=int, default=32)
    verify_parser = commands.add_parser("verify")
    verify_parser.add_argument("--receipt", type=Path, action="append", required=True)
    for action in (measure_parser, verify_parser):
        action.add_argument("--source", required=True, type=Path)
        action.add_argument("--output", required=True, type=Path)
        action.add_argument("--allow-candidate", action="store_true")
    args = parser.parse_args()
    if args.command == "measure":
        result = measure(args.source, args.output, node=args.node, start_at=args.start_at, kind=args.kind,
                         length=args.window_length, samples=args.samples, batch_size=args.batch_size,
                         workers=args.workers, seed=args.seed, cache_files=args.cache_files,
                         allow_candidate=args.allow_candidate)
    else:
        if args.output.resolve().is_relative_to(args.source.resolve()):
            parser.error("The audit must be outside the training view")
        result = verify(args.source, args.receipt, allow_candidate=args.allow_candidate)
        _write_new(args.output, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
