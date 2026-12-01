"""协调双挂载封版的容量预检、镜像、七节点并读和发布验收控制。"""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import sleep, time

import audit_a100_release_io as audit
import mirror_a100_train_view as mirror
import mirror_a100_train_view_bounded as bounded
import mirror_a100_train_view_via_mount as mounted
import publish_a100_accepted_release as publish


PROJECT = Path(os.environ.get("TEEM_RELEASE_ROOT", "/srv/teem"))
PRIMARY = PROJECT / os.environ.get("TEEM_RELEASE_PRIMARY", "primary")
SECONDARY = PROJECT / os.environ.get("TEEM_RELEASE_SECONDARY", "secondary")
RUNTIME = Path("teem_runtime/a100-v1/train-view-candidates/20261112-v1")
STAGE = RUNTIME / "sealed-stage/v1"
FORMAL = Path("magnetic_equilibrium_foundation_20261111/train_views/v1")
BRIDGE = Path(os.environ.get("TEEM_RELEASE_BRIDGE", "/srv/teem-bridge"))
CONTROL = "release-control"
FORMAT = "a100_staged_release_orchestration_v1"
CAPACITY_OK = {"fits_reported_capacity", "fits_reported_bytes", "complete"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _path(bridge, name):
    mirror._safe_name(name)
    return mirror._file(bridge, f"{CONTROL}/{name}")


def _write(path, data, *, shared=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if mirror._size(path) is not None:
        mounted._read_control(path, expected=data)
    elif shared:
        mounted._direct_file(path, data)
    else:
        mounted._atomic_file(path, data)


def _put(path, value, *, shared=False):
    _write(path, mirror._json_bytes(value), shared=shared)


def _wait(path, poll):
    while mirror._size(path) is None:
        sleep(poll)
    return mounted._visible_json(path)


def _identity(contract):
    return {**mirror._identity(contract), "ready_sha256": sha256(contract.ready).hexdigest()}


def _binding(launch):
    return {"format": FORMAT, **{key: launch[key] for key in ("dataset_id", "manifest_sha256", "ready_sha256",
                                                              "bridge_plan_sha256")}}


def _matches(document, expected):
    return all(document.get(key) == value for key, value in expected.items())


def _remote_path(path):
    _require(path.is_absolute() and ".." not in path.parts, f"Provide an absolute path on the owning node: {path}")
    return path


def _named_stage(path, anchor, *, remote=False):
    absolute = _remote_path if remote else bounded._absolute
    path, anchor = absolute(path), absolute(anchor)
    _require(path.name == "v1" and path != anchor and path.is_relative_to(anchor),
             f"Expected v1 below its GPFS mount anchor: {path}")
    return path, anchor


def _work(path, bridge, *views):
    path = bounded._absolute(path)
    for other in (bridge, *views):
        mounted._separate(path, other)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _capacity_ok(report, identity, anchor, name, tree):
    _require(_matches(report, {"format": publish.CAPACITY_FORMAT, **identity, "dataset_status": "ready",
                               "filesystem": str(anchor)}) and report.get("status") in CAPACITY_OK
             and report.get("placements", {}).get(name, {}).get("tree") == str(tree),
             f"Capacity receipt is missing, insufficient, or scoped to a different placement: {tree}")


def _capacity(metadata, path, identity, anchor, name, tree, *, hardlink=None, hash_workers=1):
    if mirror._size(path) is None:
        snapshot = publish.capacity(metadata, anchor, [(name, tree)], hardlinks=[(name, hardlink)] if hardlink else [],
                                    hash_workers=hash_workers)
        if snapshot["status"] not in CAPACITY_OK:
            _put(path.with_name(f"{path.stem}-blocked-{bounded._sha(snapshot)[:12]}.json"), snapshot)
        _capacity_ok(snapshot, identity, anchor, name, tree)
        _put(path, snapshot)
    report = mounted._visible_json(path)
    _capacity_ok(report, identity, anchor, name, tree)
    if hardlink is not None:
        _require(report["placements"][name]["hardlink_source"] == str(hardlink), f"Wrong hardlink source: {path}")
    return report


def _manifest_at(stage, identity):
    contract = mirror._contract(stage)
    _require(contract.status == "ready" and _matches(_identity(contract), identity),
             f"Stage does not match the sealed version: {stage}")
    return contract


def _routed(stage, target, overrides):
    paths = {str(node): str(stage) for node in audit.NODES}
    if stage.is_relative_to(PRIMARY):
        relative = stage.relative_to(PRIMARY)
        paths.update({"2": str(PROJECT / os.environ.get("TEEM_RELEASE_NODE2", "node2") / relative), "3": str(PROJECT / os.environ.get("TEEM_RELEASE_NODE3", "node3") / relative)})
    paths["7"] = str(target)
    for node, path in overrides:
        _require(node in paths and node not in {"1", "7"}, f"Cannot override stage route for node {node}")
        paths[node] = str(_remote_path(Path(path)))
    return paths


def primary(args):
    bridge = bounded._absolute(args.bridge)
    seal_path = bounded._absolute(args.seal)
    seal = _wait(seal_path, args.poll_seconds)
    stage, anchor = _named_stage(Path(seal["stage"]), args.anchor)
    formal, _ = _named_stage(args.formal, anchor)
    target, target_anchor = _named_stage(args.target_stage, args.target_anchor, remote=True)
    target_formal, _ = _named_stage(args.target_formal, target_anchor, remote=True)
    for first, second in ((stage, formal), (target, target_formal), (anchor, target_anchor), (bridge, anchor),
                          (bridge, target_anchor)):
        mounted._separate(first, second)
    work = _work(args.work, bridge, stage, formal)
    contract, _, plan = bounded._prepare(stage, target, args.batch_mib, args.resident_mib, False,
                                         direct_bridge_controls=True)
    identity = _identity(contract)
    _require(_matches(seal, {"dataset_id": "v1", "manifest_sha256": contract.digest,
                             "status": "sealed_stage", "stage": str(stage)}), f"Invalid staged seal: {seal_path}")
    publish._sealed(contract, contract.digest)
    metadata = json.loads(contract.manifest)
    experiments = metadata["experiment_coverage"]["shots"]
    simulations = metadata["converted"] + metadata["rejected"] - experiments
    _require((experiments, simulations) == (args.expected_shots, args.expected_simulations),
             "Sealed corpus does not match the expected experimental and simulation counts")
    capacity_path = bounded._absolute(Path(seal["capacity_receipt"]))
    capacity_bytes = capacity_path.read_bytes()
    capacity = json.loads(capacity_bytes)
    _capacity_ok(capacity, identity, anchor, "release", formal)
    _require(capacity["placements"]["release"]["hardlink_source"] == str(stage), "Primary capacity has wrong stage lineage")
    launch = {"format": FORMAT, **identity, "bridge_plan_sha256": bounded._sha(plan),
              "primary": {"anchor": str(anchor), "stage": str(stage), "formal": str(formal),
                          "seal_sha256": mirror._digest(seal_path), "capacity_sha256": sha256(capacity_bytes).hexdigest()},
              "target": {"anchor": str(target_anchor), "stage": str(target), "formal": str(target_formal)},
              "routes": _routed(stage, target, args.route), "experiment_shots": experiments, "simulations": simulations}
    with mirror._locked(work / "primary"):
        _put(work / "primary-launch.json", launch)
        _put(_path(bridge, "primary-launch.json"), launch, shared=True)
        for name in ("acks", "repair", "delivery", "owned"):
            mirror._file(bridge, name).mkdir(exist_ok=True)
        # 先发布清单供目标容量预检，收到目标回执后才写任何大归档。
        mounted._publish_plan(bridge, plan, contract, direct=True)
        target_capacity = _wait(_path(bridge, "target-incoming-capacity.json"), args.poll_seconds)
        _require(_matches(target_capacity, _binding(launch)), "Incoming capacity belongs to a different seal or destination")
        incoming = Path(target_capacity["incoming"])
        expected_incoming = {target, mirror._stage(target, contract) / "payload"}
        _require(incoming in expected_incoming, f"Unexpected target incoming path: {incoming}")
        _capacity_ok(target_capacity["report"], identity, target_anchor, "incoming", incoming)
        if incoming == target:
            _require(target_capacity["report"]["status"] == "complete", "Existing target stage is not a complete matching view")
            while not bounded._complete(bridge, plan):
                sleep(args.poll_seconds)
        report = bounded.send(stage, bridge, target, batch_mib=args.batch_mib, resident_mib=args.resident_mib,
                              workers=args.workers, poll_seconds=args.poll_seconds, direct_bridge_controls=True,
                              wire_codec=args.wire_codec)
        _require(_matches(report, {**mirror._identity(contract), "state": "target_verified", "resident_archive_bytes": 0}),
                 "Bounded sender did not finish exact target verification")
        details = work / "primary-first-transfer.json"
        if mirror._size(details) is None:
            _put(details, {**_binding(launch), "report": report})
        stable = {key: report[key] for key in ("dataset_id", "manifest_sha256", "state", "batches", "resident_archive_bytes")}
        result = {**_binding(launch), "report": stable}
        _put(work / "primary-mirror.json", result)
        _put(_path(bridge, "primary-mirror.json"), result, shared=True)
        return result


def _launch(bridge, poll):
    contract, _, plan = bounded._read(bridge, True, poll)
    launch = _wait(_path(bridge, "primary-launch.json"), poll)
    _require(_matches(launch, {"format": FORMAT, **_identity(contract), "bridge_plan_sha256": bounded._sha(plan)})
             and contract.status == "ready" and plan.get("control_write_mode") == bounded.DIRECT_CONTROLS
             and launch["primary"]["stage"] == plan["source"] and launch["target"]["stage"] == plan["destination"]
             and set(launch["routes"]) == {str(node) for node in audit.NODES}, "Launch does not match the exact sealed bridge plan")
    return contract, plan, launch


def target(args):
    bridge = bounded._absolute(args.bridge)
    hash_workers = getattr(args, "hash_workers", 1)
    _require(type(hash_workers) is int and hash_workers > 0, "Expected a positive hash worker count")
    contract, _, launch = _launch(bridge, args.poll_seconds)
    identity = _identity(contract)
    info = launch["target"]
    stage, anchor = _named_stage(args.stage, args.anchor)
    formal, _ = _named_stage(args.formal, anchor)
    _require(info == {"anchor": str(anchor), "stage": str(stage), "formal": str(formal)},
             "Node 7 stage, anchor or final path differs from the launch")
    mounted._separate(stage, formal)
    work = _work(args.work, bridge, stage, formal)
    with mirror._locked(work / "target"):
        metadata = work / "sealed-metadata"
        _write(metadata / mirror.MANIFEST, contract.manifest)
        _write(metadata / mirror.READY, contract.ready)
        snapshot = work / "target-incoming-capacity.json"
        if mirror._size(snapshot) is None:
            if stage.exists():
                _manifest_at(stage, identity)
            incoming = stage if stage.exists() else mirror._stage(stage, contract) / "payload"
        else:
            incoming = Path(mounted._visible_json(snapshot)["placements"]["incoming"]["tree"])
            _require(incoming in {stage, mirror._stage(stage, contract) / "payload"}, "Incoming snapshot has wrong staging path")
        report = _capacity(metadata, snapshot, identity, anchor, "incoming", incoming, hash_workers=hash_workers)
        _require(incoming != stage or report["status"] == "complete", "Existing target stage differs from its sealed inventory")
        proof = {**_binding(launch), "incoming": str(incoming), "report": report}
        _put(_path(bridge, "target-incoming-capacity.json"), proof, shared=True)
        received = bounded.receive(bridge, stage, follow=True, workers=args.workers, poll_seconds=args.poll_seconds,
                                   hash_workers=hash_workers)
        _require(received.get("state") in {"published", "already_published"}
                 and _matches(received, {**mirror._identity(contract), "files_verified": len(contract.entries)}),
                 "Node 7 stage did not pass full mirror verification")
        _manifest_at(stage, identity)
        release_path = work / "target-release-capacity.json"
        release = _capacity(metadata, release_path, identity, anchor, "release", formal, hardlink=stage,
                            hash_workers=hash_workers)
        result = {**_binding(launch), "stage": str(stage), "formal": str(formal), "full_hash": True,
                  "files_verified": len(contract.entries), "capacity_sha256": mirror._digest(release_path), "capacity": release}
        _put(work / "target-staged.json", result)
        _put(_path(bridge, "target-staged.json"), result, shared=True)
        return result


def _ready(bridge, poll):
    contract, plan, launch = _launch(bridge, poll)
    primary_report = _wait(_path(bridge, "primary-mirror.json"), poll)
    target_report = _wait(_path(bridge, "target-staged.json"), poll)
    _require(_matches(primary_report, _binding(launch)) and _matches(target_report, _binding(launch))
             and _matches(primary_report["report"], {**mirror._identity(contract), "state": "target_verified", "resident_archive_bytes": 0})
             and _matches(target_report, {"stage": launch["target"]["stage"], "formal": launch["target"]["formal"],
                                          "full_hash": True, "files_verified": len(contract.entries)})
             and bounded._complete(bridge, plan), "Both stages must bind the same fully verified sealed payload")
    capacity = target_report["capacity"]
    _require(sha256(mirror._json_bytes(capacity)).hexdigest() == target_report["capacity_sha256"],
             "Target release capacity does not match its exact receipt hash")
    _capacity_ok(capacity, _identity(contract), Path(launch["target"]["anchor"]), "release", Path(launch["target"]["formal"]))
    _require(capacity["placements"]["release"]["hardlink_source"] == launch["target"]["stage"],
             "Target capacity is scoped to another hardlink source")
    return contract, launch


def _cohort_file(bridge, name, file):
    _require(mirror._safe_name(name).name == name, "Use a single safe cohort attempt name")
    return _path(bridge, f"cohorts/{name}/{file}")


def schedule(args):
    bridge = bounded._absolute(args.bridge)
    _, launch = _ready(bridge, args.poll_seconds)
    path = _cohort_file(bridge, args.cohort, "schedule.json")
    report = {**_binding(launch), "cohort": args.cohort, "start_at": args.start_at, "routes": launch["routes"],
              "kind": args.kind, "length": args.length, "samples": args.samples, "batch_size": args.batch_size,
              "workers": args.workers, "seed": args.seed, "cache_files": args.cache_files}
    _require(math.isfinite(args.start_at) and min(args.samples, args.batch_size, args.workers, args.cache_files) > 0
             and args.seed >= 0 and (mirror._size(path) is not None or args.start_at > time()),
             "Use a future start and positive benchmark sizes for a new cohort attempt")
    _put(path, report, shared=True)
    return report


def _schedule(bridge, launch, cohort, poll):
    plan = _wait(_cohort_file(bridge, cohort, "schedule.json"), poll)
    _require(_matches(plan, {**_binding(launch), "cohort": cohort, "routes": launch["routes"]}),
             f"Cohort is bound to a different release or node routing: {cohort}")
    return plan


def _check_measurement(report, node, plan):
    expected = {"dataset_id": plan["dataset_id"], "manifest_sha256": plan["manifest_sha256"],
                "source": plan["routes"][str(node)], "kind": plan["kind"], "window_length": plan["length"],
                "samples_requested": plan["samples"], "batch_size": plan["batch_size"], "workers": plan["workers"],
                "seed": plan["seed"], "cache_files_per_worker": plan["cache_files"], "source_kind": "experiment",
                "split": "train", "devices": sorted(audit.DEVICES)}
    _require(_matches(report, {"format": audit.FORMAT, "node": node, "start_at_unix_s": plan["start_at"]})
             and _matches(report["benchmark"], expected), f"Wrong route, clock or workload for cohort {plan['cohort']}, node {node}")


def measure(args):
    bridge = bounded._absolute(args.bridge)
    contract, launch = _ready(bridge, args.poll_seconds)
    plan = _schedule(bridge, launch, args.cohort, args.poll_seconds)
    source = bounded._absolute(Path(plan["routes"][str(args.node)]))
    _manifest_at(source, _identity(contract))
    work = _work(args.work, bridge, source)
    name = f"node-{args.node}.json"
    output = work / "cohorts" / args.cohort / name
    if mirror._size(output) is None:
        audit.measure(source, output, node=args.node, start_at=plan["start_at"], kind=plan["kind"],
                      length=plan["length"], samples=plan["samples"], batch_size=plan["batch_size"],
                      workers=plan["workers"], seed=plan["seed"], cache_files=plan["cache_files"])
    data = output.read_bytes()
    _check_measurement(json.loads(data), args.node, plan)
    digest = sha256(data).hexdigest()
    _write(_cohort_file(bridge, args.cohort, name), data, shared=True)
    result = {**_binding(launch), "cohort": args.cohort, "node": args.node, "sha256": digest, "bytes": len(data),
              "schedule_sha256": bounded._sha(plan)}
    _put(_cohort_file(bridge, args.cohort, name + ".proof"), result, shared=True)
    return result


def verify(args):
    bridge = bounded._absolute(args.bridge)
    hash_workers = getattr(args, "hash_workers", 1)
    _require(type(hash_workers) is int and hash_workers > 0, "Expected a positive hash worker count")
    contract, launch = _ready(bridge, args.poll_seconds)
    info = launch[args.side]
    stage, formal = bounded._absolute(Path(info["stage"])), bounded._absolute(Path(info["formal"]))
    _manifest_at(stage, _identity(contract))
    work = _work(args.work, bridge, stage, formal)
    _require(len(set(args.cohort)) == len(args.cohort), "Provide distinct cohort attempt names")
    argv = [sys.executable, str(Path(publish.__file__).resolve()), "promote", "--stage", str(stage),
            "--destination", str(formal), "--expected-sha256", contract.digest,
            "--receipt", str(work / f"{args.side}-promotion.json")]
    if hash_workers != 1:
        argv.extend(["--hash-workers", str(hash_workers)])
    cohorts = []
    for name in args.cohort:
        plan = _schedule(bridge, launch, name, args.poll_seconds)
        local = work / "verified-cohorts" / name
        paths = []
        for node in audit.NODES:
            filename = f"node-{node}.json"
            proof = _wait(_cohort_file(bridge, name, filename + ".proof"), args.poll_seconds)
            _require(_matches(proof, {**_binding(launch), "cohort": name, "node": node,
                                      "schedule_sha256": bounded._sha(plan)}) and mirror.HASH.fullmatch(proof["sha256"]),
                     f"Invalid raw receipt proof for {name}, node {node}")
            data = mounted._read_control(_cohort_file(bridge, name, filename), checksum=proof["sha256"])
            _require(len(data) == proof["bytes"], f"Incorrect raw receipt size: {name}, node {node}")
            _check_measurement(json.loads(data), node, plan)
            path = local / filename
            _write(path, data)
            paths.append(path)
        result = audit.verify(stage, paths)
        aggregate = local / "aggregate.json"
        _put(aggregate, result)
        _put(_cohort_file(bridge, name, "aggregate.json"), result, shared=True)
        cohorts.append({"cohort": name, "kind": plan["kind"], "window_length": plan["length"],
                        "schedule_sha256": bounded._sha(plan), "aggregate_sha256": mirror._digest(aggregate),
                        "receipts": [str(path) for path in paths]})
        argv.extend(["--cohort", *(str(path) for path in paths), "--io-audit", str(aggregate)])
    result = {**_binding(launch), "side": args.side, "stage": str(stage), "destination": str(formal), "cohorts": cohorts,
              "status": "promotion_controls_verified", "dry_run_argv": [*argv, "--dry-run"], "promotion_argv": argv}
    stamp = bounded._sha([entry["schedule_sha256"] for entry in cohorts])[:16]
    _put(work / f"{args.side}-promotion-controls-{stamp}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    send = commands.add_parser("primary", help="Wait for the seal, prove primary capacity, and send after target preflight")
    receive = commands.add_parser("target", help="Prove incoming capacity, receive to hidden v1, and prove final capacity")
    scheduling = commands.add_parser("schedule", help="Create a future seven-node read cohort attempt")
    measuring = commands.add_parser("measure", help="Run or resume one node's scheduled cohort")
    checking = commands.add_parser("verify", help="Verify complete cohorts and generate per-mount promotion controls")
    for command in (send, receive, scheduling, measuring, checking):
        command.add_argument("--bridge", type=Path, default=BRIDGE)
        command.add_argument("--poll-seconds", type=float, default=5)
    for command in (send, receive, measuring, checking):
        command.add_argument("--work", type=Path, required=True, help="Durable local evidence directory outside both versions")
    for command in (send, receive):
        command.add_argument("--workers", type=int, default=4)
    send.add_argument("--seal", type=Path, default=PRIMARY / RUNTIME / "sealed-stage-acceptance-v1/staged-seal.json")
    send.add_argument("--anchor", type=Path, default=PRIMARY)
    send.add_argument("--formal", type=Path, default=PRIMARY / FORMAL)
    send.add_argument("--target-anchor", type=Path, default=SECONDARY)
    send.add_argument("--target-stage", type=Path, default=SECONDARY / STAGE)
    send.add_argument("--target-formal", type=Path, default=SECONDARY / FORMAL)
    send.add_argument("--route", nargs=2, metavar=("NODE", "STAGE"), action="append", default=[])
    send.add_argument("--expected-shots", type=int, default=48463)
    send.add_argument("--expected-simulations", type=int, default=3)
    send.add_argument("--batch-mib", type=float, default=1024)
    send.add_argument("--resident-mib", type=float, default=8192)
    send.add_argument("--wire-codec", choices=("gzip-1",), help="Enable lossless compression for bridge archives")
    receive.add_argument("--anchor", type=Path, default=SECONDARY)
    receive.add_argument("--stage", type=Path, default=SECONDARY / STAGE)
    receive.add_argument("--formal", type=Path, default=SECONDARY / FORMAL)
    receive.add_argument("--hash-workers", type=int, default=1, help="Concurrent stage and placement checksum checks")
    for command in (scheduling, measuring):
        command.add_argument("--cohort", required=True)
    scheduling.add_argument("--start-at", type=float, required=True, help="Future Unix timestamp shared by all seven nodes")
    scheduling.add_argument("--kind", choices=tuple(audit.KINDS), required=True)
    scheduling.add_argument("--length", type=int, choices=audit.WINDOW_LENGTHS, default=10)
    scheduling.add_argument("--samples", type=int, default=2048)
    scheduling.add_argument("--batch-size", type=int, default=64)
    scheduling.add_argument("--workers", type=int, default=2)
    scheduling.add_argument("--seed", type=int, default=20261112)
    scheduling.add_argument("--cache-files", type=int, default=32)
    measuring.add_argument("--node", type=int, choices=audit.NODES, required=True)
    checking.add_argument("--cohort", action="append", required=True)
    checking.add_argument("--side", choices=("primary", "target"), required=True)
    checking.add_argument("--hash-workers", type=int, default=1, help="Concurrent checksum checks in promotion commands")
    args = parser.parse_args()
    try:
        _require(math.isfinite(args.poll_seconds) and args.poll_seconds > 0, "Poll interval must be positive")
        result = {"primary": primary, "target": target, "schedule": schedule, "measure": measure, "verify": verify}[args.command](args)
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
