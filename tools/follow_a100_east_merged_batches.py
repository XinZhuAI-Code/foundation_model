"""跟踪 EAST 径向主档和配对补充档，原子发布经过核验的合并批次。"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from errno import EACCES, EAGAIN
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
from threading import Lock
from time import monotonic, sleep

import merge_a100_east_supplement_view as merger
from mirror_a100_train_view import HASH, _file, _locked, _safe_name
from prepare_a100_data import _hash_file
from prepare_a100_east_supplements import SOURCE_SCOPE
from radialize_a100_corpus_batches import BATCH, _atomic_json, _campaign_lock, _clear_work, _digest_json, _json
from verify_a100_radial_view import _files, _manifest, _require, _shot_key


READY = "EAST_MERGE_READY.json"
PLAN = "east-merge-plan.json"
RADIAL_READY = "RADIALIZATION_READY.json"
SUPPLEMENT_READY = "SUPPLEMENTS_READY.json"
PARTITION = ("device", "shots", "batch_size", "shot_list_sha256", "grid_manifest_sha256")
CONTROL_FILES = {"manifest.json", "PILOT_READY.json"}
LOCAL_PLAN_LOCK = Lock()
REPLACEMENT_FIELDS = {"created_utc", "shots", "files", "radial_counts", "mast_q_psi_norm_shots", "shot_replacements"}
DEFAULT_SCRATCH_MAX_MIB = 2048


@dataclass(frozen=True)
class MergeTask:
    paths: tuple
    logical_paths: tuple
    keys: list
    baseline_digests: tuple
    effective_digests: tuple
    repairs: list


@dataclass(frozen=True)
class Inheritance:
    root: Path
    plan: dict

    @property
    def batches(self):
        return self.plan["batches"]


@dataclass(frozen=True)
class CampaignPaths:
    logical_root: Path | None = None
    local_root: Path | None = None

    @classmethod
    def from_alias(cls, alias):
        if alias is None:
            return cls()
        logical, local = alias
        _require(logical.is_absolute() and local.is_absolute() and ".." not in logical.parts
                 and local.resolve(strict=True) == local and local.is_dir()
                 and not (logical.is_relative_to(local) or local.is_relative_to(logical)),
                 "Supply distinct absolute GPFS roots and an existing local mount")
        return cls(logical, local)

    def canonical(self, path):
        if self.logical_root is not None:
            _require(not path.is_relative_to(self.local_root), f"Supply the frozen logical GPFS path: {path}")
            if path.is_relative_to(self.logical_root):
                _require(".." not in path.parts, f"Invalid logical GPFS path: {path}")
                return path
        return path.resolve()

    def physical(self, path):
        if self.logical_root is not None and path.is_relative_to(self.logical_root):
            return _file(self.local_root, path.relative_to(self.logical_root).as_posix())
        return path

    def logical(self, path):
        if self.local_root is not None and path.is_relative_to(self.local_root):
            return self.logical_root / path.relative_to(self.local_root)
        return path


def _take_lock(stack, lock):
    try:
        stack.enter_context(lock)
    except OSError as exc:
        if exc.filename is not None or exc.errno not in (EACCES, EAGAIN):
            raise
        return False
    return True


@contextmanager
def _control_lock(output):
    # 仅在冻结计划和提交全局标记时持有共享锁。
    deadline = monotonic() + 30
    while True:
        with LOCAL_PLAN_LOCK, ExitStack() as stack:
            if _take_lock(stack, _campaign_lock(output)):
                yield
                return
        if monotonic() >= deadline:
            raise TimeoutError(f"EAST merge campaign control is locked: {output}")
        sleep(.1)


def _freeze_plan(output, plan, names):
    path = output / PLAN
    if not path.exists():
        with _control_lock(output):
            if not path.exists():
                _require(not _available(output, names) and not (output / READY).exists(),
                         f"Existing EAST merged outputs lack a frozen plan: {output}")
                _atomic_json(path, plan)
    _require(_json(path) == plan, f"Frozen EAST merge scope differs: {path}")


def _inheritance(logical_root, paths, output, plan, names, plan_sha, merger_sha):
    root = paths.physical(logical_root)
    source = _file(root, PLAN)
    data = source.read_bytes()
    _require(sha256(data).hexdigest() == plan_sha, f"Prior EAST merge plan checksum differs: {source}")
    prior = json.loads(data)
    merge_module = Path(merger.__file__).name
    prior_code = {**plan["code_sha256"], merge_module: merger_sha}
    _require(prior == {**plan, "code_sha256": prior_code}, f"Prior EAST merge plan scope or code differs: {source}")
    prior_digest = _digest_json(prior)
    present = _available(root, names)
    frozen = _file(output, PLAN)
    if frozen.exists():
        batches = _json(frozen)["inheritance"]["batches"]
        _require(batches.keys() == present and all(
            set(evidence) == {"manifest_sha256", "ready_sha256"}
            and all(isinstance(digest, str) and HASH.fullmatch(digest) for digest in evidence.values())
            for evidence in batches.values()), f"Prior campaign commits changed after inheritance was frozen: {root}")
    else:
        batches = {}
        for name in sorted(present):
            batch = _file(root, name)
            _, digest = _manifest(batch)
            batches[name] = {"manifest_sha256": digest, "ready_sha256": _hash_file(_file(batch, "PILOT_READY.json"))}
    upstream = _final_batches(root, READY, prior_digest, names.keys())
    _require(upstream is None or upstream == {name: item["manifest_sha256"] for name, item in batches.items()},
             f"Prior campaign completion differs from the inherited snapshot: {root}")
    return Inheritance(root, {"root": str(logical_root), "plan_file_sha256": plan_sha, "plan_sha256": prior_digest,
                              "merger_sha256": merger_sha, "batches": batches})


def _inputs(primary, supplement, raw_source=None, paths=CampaignPaths()):
    radial_path = paths.physical(primary / "radialization-plan.json")
    supplement_path = paths.physical(supplement / "conversion-plan.json")
    radial = _json(radial_path)
    paired = _json(supplement_path)
    logical_raw = Path(radial["source"])
    _require(logical_raw.is_absolute(), f"Radial campaign must identify its logical raw source: {radial_path}")
    if raw_source is None:
        raw = paths.physical(logical_raw).resolve()
    else:
        raw = paths.physical(raw_source).resolve()
    raw_path = raw / "conversion-plan.json"
    raw_plan = raw_path.read_bytes()
    _require(sha256(raw_plan).hexdigest() == radial["conversion_plan_sha256"],
             f"Raw conversion plan differs from the radial lineage: {raw_path}")
    frozen = json.loads(raw_plan)
    _require(radial["device"] == frozen["device"] == paired["device"] == "EAST"
             and paired["source_scope"] == SOURCE_SCOPE and radial["points"] == 65,
             "Expected a fixed 65-point EAST radial campaign and canonical EAST supplements")
    _require(all(frozen[key] == paired[key] for key in PARTITION)
             and radial["grid_manifest_sha256"] == frozen["grid_manifest_sha256"],
             "The campaigns must use the same frozen shot list, batch size, and grid manifest")
    shots, batch_size = frozen["shots"], frozen["batch_size"]
    _require(type(shots) is int and shots > 0 and type(batch_size) is int and batch_size > 0,
             "Invalid EAST partition dimensions")
    _require((shots + batch_size - 1) // batch_size <= 100_000, "Invalid EAST batch count")
    dependencies = (Path(merger.__file__), *(Path(__file__).with_name(name) for name in (
        "a100_psi_codec.py", "pack_a100_train_view.py", "prepare_a100_data.py",
    )))
    plan = {"schema": 1, **{key: frozen[key] for key in PARTITION},
            "primary": str(primary), "primary_plan_sha256": _hash_file(radial_path),
            "supplement": str(supplement), "supplement_plan_sha256": _hash_file(supplement_path),
            "code_sha256": {path.name: _hash_file(path) for path in dependencies}}
    return plan, raw, radial, paired


def _batch_list(batch_list, names):
    content = batch_list.read_bytes()
    batches = set()
    for number, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
        name = line.strip()
        if not name:
            continue
        if name.isascii() and name.isdecimal() and len(name) <= 5:
            name = f"batch-{int(name):05d}"
        _require(name in names and name not in batches, f"Invalid or duplicate batch ID at {batch_list}:{number}")
        batches.add(name)
    return batches, {"batch_list": str(batch_list), "batch_list_sha256": sha256(content).hexdigest()}


def _additional_scope(root, batch_list, partition, names, paths=CampaignPaths()):
    path = paths.physical(root / "conversion-plan.json")
    plan = _json(path)
    _require(plan.get("schema") == 1 and plan.get("source_scope") == SOURCE_SCOPE
             and all(plan.get(key) == partition[key] for key in PARTITION),
             f"Additional EAST supplement must match the frozen primary partition: {path}")
    batches, list_meta = _batch_list(paths.physical(batch_list), names)
    metadata = {"root": str(root), "conversion_plan_sha256": _hash_file(path), **list_meta,
                "batch_list": str(batch_list), "batches": sorted(batches)}
    return metadata, _digest_json(plan), batches


def _repair_scopes(sources, batch_lists, coverage, paths=CampaignPaths()):
    roots, lists = {}, {}
    for base, root in sources:
        base, root = paths.canonical(base), paths.canonical(root)
        _require(base in coverage and base not in roots, f"Invalid or duplicate repair base: {base}")
        roots[base] = root
    for base, path in batch_lists:
        base, path = paths.canonical(base), paths.canonical(path)
        _require(base in roots and base not in lists, f"Missing repair source or duplicate repair batch list: {base}")
        lists[base] = path
    scopes, metadata = {}, []
    for base, root in sorted(roots.items()):
        batches, list_meta = coverage[base], {}
        if base in lists:
            batches, list_meta = _batch_list(paths.physical(lists[base]), coverage[base])
            list_meta["batch_list"] = str(lists[base])
        scopes[base] = (root, batches)
        metadata.append({"base": str(base), "repair_root": str(root), "batches": sorted(batches), **list_meta})
    return scopes, metadata


def _receipt_path(root, name):
    return _file(root, f"receipts/{name}.json")


def _apply_repair(path, manifest, digest, keys, scopes):
    if path.parent not in scopes:
        return path, digest, None
    root, batches = scopes[path.parent]
    if path.name not in batches:
        return path, digest, None
    receipt_path = _receipt_path(root, path.name)
    data = receipt_path.read_bytes()
    receipt = json.loads(data)
    status = receipt.get("status")
    _require(receipt.get("schema") == 1 and receipt.get("batch") == path.name
             and receipt.get("baseline_manifest_sha256") == digest and status in {"unchanged", "replaced"},
             f"Repair receipt does not bind the original batch: {receipt_path}")
    effective, effective_digest = path, digest
    if status == "replaced":
        effective = _file(root, path.name)
        for control in CONTROL_FILES:
            _file(effective, control)
        updated, effective_digest = _manifest(effective)
        _require(receipt.get("replacement_manifest_sha256") == effective_digest and effective_digest != digest
                 and all(manifest.get(key) == updated.get(key) for key in
                         (manifest.keys() | updated.keys()) - REPLACEMENT_FIELDS)
                 and [_shot_key(record) for record in updated["shots"]] == keys,
                 f"Replacement changed the frozen batch scope or digest: {effective}")
        history = updated.get("shot_replacements", [])
        _require(history and history[:-1] == manifest.get("shot_replacements", []),
                 f"Missing append-only replacement history: {effective}")
        lineage = history[-1]
        baseline = lineage.get("baseline", {})
        replaced = [_shot_key(record) for record in lineage.get("shots", [])]
        _require(baseline.get("dataset_id") == path.name and baseline.get("manifest_sha256") == digest
                 and replaced and len(replaced) == len(set(replaced)) and set(replaced) <= set(keys),
                 f"Replacement lineage does not bind its baseline and shot scope: {effective}")
        unchanged = set(keys) - set(replaced)
        _require(all(key not in unchanged or old == new for key, old, new in
                     zip(keys, manifest["shots"], updated["shots"], strict=True)),
                 f"Replacement changed an undeclared shot: {effective}")
        _require(all(HASH.fullmatch(shot["replacement"]["manifest_sha256"]) for shot in lineage["shots"]),
                 f"Invalid shot-level replacement digest: {effective}")
    else:
        _require("replacement_manifest_sha256" not in receipt, f"Unchanged receipt declares a replacement: {receipt_path}")
    evidence = {"base": str(path.parent), "receipt": str(receipt_path), "receipt_sha256": sha256(data).hexdigest(),
                "status": status, "baseline_manifest_sha256": digest, "effective_batch": str(effective),
                "effective_manifest_sha256": effective_digest}
    return effective, effective_digest, evidence


def _final_batches(root, ready_name, digest, names):
    path = root / ready_name
    if not path.exists():
        return None
    ready = _json(path)
    _require(ready["device"] == "EAST" and ready["plan_sha256"] == digest
             and ready["complete_batches"] == ready["planned_batches"] == len(names)
             and ready["batches"].keys() == names, f"Inconsistent completed campaign: {path}")
    return ready["batches"]


def _available(root, names, selected=None):
    found = set()
    for path in root.iterdir():
        if BATCH.fullmatch(path.name) and (selected is None or path.name in selected):
            _require(path.name in names and not path.is_symlink() and (path / "PILOT_READY.json").is_file(),
                     f"Unexpected or incomplete committed batch: {path}")
            found.add(path.name)
    return found


def _pair(left, supplements, raw, radial, expected, repair_scopes, paths=CampaignPaths()):
    primary, primary_digest = _manifest(left)
    raw_manifest, raw_digest = _manifest(raw)
    radial_scope = primary["radial_batch_input"]
    _require(radial_scope["plan_sha256"] == _digest_json(radial)
             and radial_scope["raw_manifest_sha256"] == raw_digest
             and primary["source_manifests"] == {str(Path(radial["source"]) / raw.name): raw_digest}
             and radial_scope["radial_code_sha256"] == radial["code_sha256"]["unify_a100_profiles.py"]
             and primary["radial_grid_reference"] == radial["grid_reference"],
             f"Incorrect radial batch lineage: {left}")
    keys = [_shot_key(record) for record in primary["shots"]]
    _require(len(keys) == len(set(keys)) == expected and all(device == "EAST" for device, _ in keys)
             and keys == [_shot_key(record) for record in raw_manifest["shots"]],
             f"The ordered EAST shot membership differs in {left.name}")
    sources = [(left, primary, primary_digest)]
    for right, plan_digest in supplements:
        supplement, digest = _manifest(right)
        _require(supplement["source_scope"] == SOURCE_SCOPE
                 and supplement["supplement_batch_input"]["plan_sha256"] == plan_digest,
                 f"Incorrect supplement batch lineage: {right}")
        _require(keys == [_shot_key(record) for record in supplement["shots"]],
                 f"The ordered EAST shot membership differs in {right}")
        sources.append((right, supplement, digest))
    effective = [_apply_repair(path, manifest, digest, keys, repair_scopes) for path, manifest, digest in sources]
    repairs = [item[2] for item in effective if item[2] is not None]
    for evidence in repairs:
        for key in ("base", "receipt", "effective_batch"):
            evidence[key] = str(paths.logical(Path(evidence[key])))
    physical_paths = tuple(item[0] for item in effective)
    return MergeTask(physical_paths, tuple(paths.logical(path) for path in physical_paths), keys,
                     tuple(item[2] for item in sources), tuple(item[1] for item in effective), repairs)


def _verify(target, task, merge_code, full_hash):
    manifest, digest = _manifest(target)
    left, *supplements = task.logical_paths
    primary_digest, *supplement_digests = task.effective_digests
    coverage = [{"path": str(path), "manifest_sha256": sha, "matched_shots": len(task.keys), "unused_shot_ids": []}
                for path, sha in zip(supplements, supplement_digests, strict=True)]
    provenance = manifest["supplement_merge"]
    _require(provenance["primary"] == str(left) and provenance["primary_manifest_sha256"] == primary_digest
             and provenance["code_sha256"] == merge_code
             and provenance["supplements"] == coverage
             and provenance.get("clock_repairs", []) == task.repairs
             and [_shot_key(record) for record in manifest["shots"]] == task.keys,
             f"Merged batch lineage or coverage differs: {target}")
    entries = _files(manifest)
    allowed = entries.keys() | CONTROL_FILES
    remaining = len(allowed)
    pending = [target]
    while pending:
        with os.scandir(pending.pop()) as directory:
            for item in directory:
                path = Path(item.path)
                _require(not item.is_symlink(), f"Unexpected symlink in merged batch: {path}")
                if item.is_dir(follow_symlinks=False):
                    pending.append(path)
                    continue
                name = path.relative_to(target).as_posix()
                info = item.stat(follow_symlinks=False)
                _require(stat.S_ISREG(info.st_mode) and name in allowed, f"Merged batch inventory differs: {path}")
                if name in entries:
                    entry = entries[name]
                    _require(info.st_size == entry["bytes"] and (not full_hash or _hash_file(path) == entry["sha256"]),
                             f"Merged batch payload differs: {path}")
                remaining -= 1
    _require(remaining == 0, f"Merged batch inventory differs: {target}")
    return digest


def _stamp_repairs(staged, repairs):
    if not repairs:
        return
    manifest, _ = _manifest(staged)
    provenance = manifest["supplement_merge"]
    if "clock_repairs" in provenance:
        _require(provenance["clock_repairs"] == repairs, f"Staged batch has different repair receipts: {staged}")
        return
    provenance["clock_repairs"] = repairs
    path = staged / "manifest.json"
    ready = _json(staged / "PILOT_READY.json")
    _atomic_json(path, manifest)
    ready["manifest_sha256"] = _hash_file(path)
    _atomic_json(staged / "PILOT_READY.json", ready)


def _canonicalize_lineage(lineage, sources):
    _require(len(lineage) == len(sources), "Merged shot does not contain every scoped input")
    for entry, (actual, logical, digest) in zip(lineage, sources, strict=True):
        _require(entry["batch"] == actual and entry["manifest_sha256"] == digest,
                 f"Merged shot has incorrect input lineage: {actual}")
        entry["batch"] = logical


def _stamp_logical_paths(staged, task):
    sources = [(str(actual), str(logical), digest) for actual, logical, digest in
               zip(task.paths, task.logical_paths, task.effective_digests, strict=True)]
    mapping = {actual: logical for actual, logical, _ in sources}
    _require(len(mapping) == len(sources), "Multiple logical EAST merge inputs map to one batch")
    manifest, _ = _manifest(staged)
    provenance = manifest["supplement_merge"]
    primary, *supplements = sources
    _require(provenance["primary"] == primary[0] and provenance["primary_manifest_sha256"] == primary[2]
             and [(entry["path"], entry["manifest_sha256"]) for entry in provenance["supplements"]]
             == [(actual, digest) for actual, _, digest in supplements],
             f"Unexpected original aliased merge lineage: {staged}")
    provenance["primary"] = primary[1]
    for entry, (_, logical, _) in zip(provenance["supplements"], supplements, strict=True):
        entry["path"] = logical

    entries = _files(manifest)
    for record in manifest["shots"]:
        if "directory" not in record:
            _canonicalize_lineage(record["supplement_merge"], sources)
            continue
        name = f"{record['directory']}/shot.json"
        _safe_name(name)
        path = _file(staged, name)
        entry = entries[name]
        data = path.read_bytes()
        _require(entry["bytes"] == len(data) and entry["sha256"] == sha256(data).hexdigest(),
                 f"Original merged shot metadata differs from its manifest: {path}")
        metadata = json.loads(data)
        _canonicalize_lineage(metadata["source"]["merge_inputs"], sources)
        for duplicate in metadata["source"]["merge_deduplicated_fields"]:
            duplicate["source_batch"] = mapping[duplicate["source_batch"]]
        # 原子替换元数据，避免改写潜在的硬链接输入文件。
        _atomic_json(path, metadata)
        entry.update(bytes=path.stat().st_size, sha256=_hash_file(path))

    manifest_path = staged / "manifest.json"
    ready_path = staged / "PILOT_READY.json"
    ready = _json(ready_path)
    _atomic_json(manifest_path, manifest)
    ready["manifest_sha256"] = _hash_file(manifest_path)
    _atomic_json(ready_path, ready)


def _inherited_receipt(output, name, inheritance):
    snapshot = inheritance.batches[name]
    plan = inheritance.plan
    evidence = {"schema": 1, "batch": name, "source": str(Path(plan["root"]) / name),
                "source_plan_file_sha256": plan["plan_file_sha256"], "source_plan_sha256": plan["plan_sha256"],
                "source_merger_sha256": plan["merger_sha256"], **snapshot}
    return _file(output, f"inherited/{name}.json"), evidence


def _verify_inherited_shots(root, manifest, task):
    sources = [(str(path), str(path), digest) for path, digest in zip(task.logical_paths, task.effective_digests, strict=True)]
    for record in manifest["shots"]:
        if "directory" in record:
            name = f"{record['directory']}/shot.json"
            _safe_name(name)
            metadata = _json(_file(root, name))
            _require(_shot_key(metadata) == _shot_key(record) and metadata["status"] == record["status"],
                     f"Prior merged shot metadata differs from its record: {root}/{name}")
            lineage = metadata["source"]["merge_inputs"]
        else:
            lineage = record["supplement_merge"]
        _canonicalize_lineage(lineage, sources)


def _inherited_batch(task, output, work_root, inheritance, full_hash, seal_only):
    name = task.paths[0].name
    target = _file(output, name)
    receipt, evidence = _inherited_receipt(output, name, inheritance)
    code = evidence["source_merger_sha256"]
    expected = evidence["manifest_sha256"]
    if target.exists() or seal_only:
        _require(_json(receipt) == evidence and _verify(target, task, code, full_hash) == expected
                 and _hash_file(_file(target, "PILOT_READY.json")) == evidence["ready_sha256"],
                 f"Inherited batch receipt or immutable publication differs: {target}")
        work = work_root / name
        if not seal_only and work.exists():
            _clear_work(work, work_root)
        return name, expected, "verified"
    _require(not receipt.exists() or _json(receipt) == evidence, f"Existing inherited batch receipt differs: {receipt}")
    original = _file(inheritance.root, name)
    manifest, digest = _manifest(original)
    _require(digest == expected and _hash_file(_file(original, "PILOT_READY.json")) == evidence["ready_sha256"],
             f"Prior batch controls differ from the frozen inheritance snapshot: {original}")
    _require(_verify(original, task, code, True) == expected, f"Prior batch manifest changed: {original}")
    _verify_inherited_shots(original, manifest, task)

    work = work_root / name
    staged = work / name
    if work.exists():
        _clear_work(work, work_root)
    staged.mkdir(parents=True)
    for relative in (*_files(manifest), *sorted(CONTROL_FILES)):
        _safe_name(relative)
        source, destination = _file(original, relative), _file(staged, relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, destination)
        _require(source.samefile(destination), f"Inherited payload does not share its verified source inode: {destination}")
    _require(_verify(staged, task, code, False) == expected
             and _hash_file(_file(staged, "PILOT_READY.json")) == evidence["ready_sha256"],
             f"Inherited staging differs from its verified source: {staged}")
    if not receipt.exists():
        receipt.parent.mkdir(parents=True, exist_ok=True)
        _atomic_json(receipt, evidence)
    staged.rename(target)
    work.rmdir()
    return name, expected, "inherited"


def _merge_batch(task, output, work_root, merge_code, full_hash, scratch_dir=None, scratch_max_mib=DEFAULT_SCRATCH_MAX_MIB):
    left, *supplements = task.paths
    target = output / left.name
    work = work_root / left.name
    if target.exists():
        digest = _verify(target, task, merge_code, full_hash)
        action = "verified"
    else:
        staged = work / left.name
        aliased = task.paths != task.logical_paths
        digest = None
        if work.exists():
            _require(not work.is_symlink() and work.resolve().parent == work_root,
                     f"Unsafe EAST merge transaction directory: {work}")
            if not (staged / "PILOT_READY.json").is_file():
                _clear_work(work, work_root)
            elif aliased:
                # 只有已完成路径、修复证据和校验提交的私有批次可以直接续跑。
                try:
                    digest = _verify(staged, task, merge_code, True)
                except (OSError, KeyError, ValueError):
                    _clear_work(work, work_root)
            else:
                # 只有完整且可验证的私有批次可续接，其他未发布事务重新生成。
                try:
                    _stamp_repairs(staged, task.repairs)
                    digest = _verify(staged, task, merge_code, full_hash)
                except (OSError, KeyError, ValueError):
                    _clear_work(work, work_root)
        if not staged.exists():
            work.mkdir()
            scratch = {"scratch_dir": scratch_dir, "scratch_max_mib": scratch_max_mib} if scratch_dir is not None else {}
            merger.run(left, supplements, staged, **scratch)
            if aliased:
                _stamp_logical_paths(staged, task)
        _require(not staged.is_symlink(), f"Unsafe staged EAST batch: {staged}")
        if digest is None:
            _stamp_repairs(staged, task.repairs)
            digest = _verify(staged, task, merge_code, full_hash or aliased)
        staged.rename(target)
        action = "merged"
    if work.exists():
        _clear_work(work, work_root)
    return target.name, digest, action


def _run_batch(task, output, work_root, merge_code, full_hash, seal_only, inheritance=None,
               scratch_dir=None, scratch_max_mib=DEFAULT_SCRATCH_MAX_MIB):
    name = task.paths[0].name
    inherited = inheritance is not None and name in inheritance.batches
    if seal_only:
        if inherited:
            return _inherited_batch(task, output, work_root, inheritance, full_hash, True)
        digest = _verify(output / name, task, merge_code, full_hash)
        return name, digest, "verified"
    with ExitStack() as lock:
        if not _take_lock(lock, _locked(output / ".claims" / name)):
            return name, None, "busy"
        if inherited:
            return _inherited_batch(task, output, work_root, inheritance, full_hash, False)
        return _merge_batch(task, output, work_root, merge_code, full_hash, scratch_dir, scratch_max_mib)


def run(primary, supplement, output, *, additional=(), follow=False, poll_seconds=15, workers=2, max_batches=None,
        full_hash=False, first=None, last=None, seal_only=False, raw_source=None, repair_sources=(),
        repair_batch_lists=(), gpfs_alias=None, inherit_verified_campaign=None, inherit_plan_sha256=None,
        inherit_merger_sha256=None, scratch_dir=None, scratch_max_mib=DEFAULT_SCRATCH_MAX_MIB):
    _require(workers > 0 and math.isfinite(poll_seconds) and poll_seconds > 0
             and (max_batches is None or max_batches > 0),
             "Workers, polling interval and optional batch limit must be positive")
    ranged = first is not None or last is not None
    _require((first is None) == (last is None) and not (seal_only and (ranged or max_batches is not None)),
             "Supply both range endpoints. Seal-only requires the complete range and no batch limit.")
    if inherit_verified_campaign is not None:
        _require(all(isinstance(digest, str) and HASH.fullmatch(digest)
                     for digest in (inherit_plan_sha256, inherit_merger_sha256))
                 and type(scratch_max_mib) is int and scratch_max_mib > 0
                 and (seal_only or (ranged and scratch_dir is not None)),
                 "Inheritance requires both prior SHA-256 pins and a positive scratch limit. Workers require an explicit range and scratch directory.")
    else:
        _require(inherit_plan_sha256 is None and inherit_merger_sha256 is None and scratch_dir is None
                 and scratch_max_mib == DEFAULT_SCRATCH_MAX_MIB,
                 "Prior SHA-256 pins and scratch options require an inherited campaign")
    if scratch_dir is not None:
        scratch_dir = scratch_dir.resolve(strict=True)
        _require(scratch_dir.is_dir(), f"Expected an existing local scratch directory: {scratch_dir}")
    paths = CampaignPaths.from_alias(gpfs_alias)
    primary, supplement, output = (paths.canonical(path) for path in (primary, supplement, output))
    inherit_root = paths.canonical(inherit_verified_campaign) if inherit_verified_campaign is not None else None
    additional = [(paths.canonical(root), paths.canonical(batch_list)) for root, batch_list in additional]
    if gpfs_alias is not None:
        _require(all(path.is_relative_to(paths.logical_root) for path in (primary, supplement, output)),
                 "The primary, supplement and output must use the frozen logical GPFS root")
    plan, raw, radial, paired = _inputs(primary, supplement, raw_source, paths)
    size = plan["batch_size"]
    names = {f"batch-{index:05d}": min(size, plan["shots"] - start)
             for index, start in enumerate(range(0, plan["shots"], size))}
    if ranged:
        _require(0 <= first <= last < len(names), "Invalid inclusive EAST merge batch range")
        selected_names = {f"batch-{index:05d}" for index in range(first, last + 1)}
    else:
        selected_names = names.keys()
    scopes = [_additional_scope(root, batch_list, plan, names, paths) for root, batch_list in additional]
    coverage = {primary: set(names), supplement: set(names),
                **{Path(meta["root"]): selected for meta, _, selected in scopes}}
    repair_scopes, repair_metadata = _repair_scopes(repair_sources, repair_batch_lists, coverage, paths)
    repair_scopes = {paths.physical(base): (paths.physical(root), batches)
                     for base, (root, batches) in repair_scopes.items()}
    primary, supplement, output = (paths.physical(path) for path in (primary, supplement, output))
    roots = (primary, supplement, output, raw, *(paths.physical(root) for root, _ in additional),
             *(root for root, _ in repair_scopes.values()))
    if inherit_root is not None:
        roots = (*roots, paths.physical(inherit_root))
    _require(not any(a.is_relative_to(b) for i, a in enumerate(roots) for j, b in enumerate(roots) if i != j),
             "Raw, radial, supplementary, repair and merged campaigns require distinct directories")
    extra_by_batch = {name: [(paths.physical(Path(meta["root"])), digest) for meta, digest, selected in scopes if name in selected]
                      for name in names}
    if scopes:
        plan["additional_supplements"] = [meta for meta, _, _ in scopes]
    if repair_metadata:
        plan["clock_repairs"] = repair_metadata
    inheritance = None
    if inherit_root is not None:
        inheritance = _inheritance(inherit_root, paths, output, plan, names, inherit_plan_sha256, inherit_merger_sha256)
        plan.update(schema=2, inheritance=inheritance.plan,
                    scratch={"backend": "per_shot_generated_arrays", "max_mib": scratch_max_mib})
    plan_digest = _digest_json(plan)
    radial_digest, paired_digest = _digest_json(radial), _digest_json(paired)
    merge_code = plan["code_sha256"][Path(merger.__file__).name]
    if gpfs_alias is not None:
        _require(_file(output, PLAN).is_file(), f"GPFS alias must expose the existing frozen merge plan: {output}")
    else:
        output.mkdir(parents=True, exist_ok=True)
    _freeze_plan(output, plan, names)
    work_root = output / (".working-gpfs-alias" if gpfs_alias is not None else ".working")
    if not seal_only:
        work_root.mkdir(exist_ok=True)
        _require(not work_root.is_symlink() and work_root.resolve().parent == output,
                 f"Unsafe EAST merge transaction root: {work_root}")
    processed, primary_batches, supplement_batches, seen = {}, {}, {}, set()
    additional_batches = {meta["root"]: {} for meta, _, _ in scopes}
    repair_batches = {meta["base"]: {} for meta in repair_metadata}
    inherited_batches = {}
    new = 0
    ready_path = output / READY
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            # 先读取发布状态再查输入，避免其他节点在两次扫描之间提交新批次。
            published = _json(ready_path) if ready_path.exists() else None
            existing = _available(output, names)
            final_primary = _final_batches(primary, RADIAL_READY, radial_digest, names.keys())
            final_supplement = _final_batches(supplement, SUPPLEMENT_READY, paired_digest, names.keys())
            available_primary, available_supplement = _available(primary, names), _available(supplement, names)
            _require((final_primary is None or available_primary == names.keys())
                     and (final_supplement is None or available_supplement == names.keys()),
                     "A completed input campaign is missing batch directories")
            available = available_primary & available_supplement
            for meta, _, selected in scopes:
                present = _available(paths.physical(Path(meta["root"])), names, selected)
                available.difference_update(selected - present)
            for root, required in repair_scopes.values():
                for name in available.intersection(required):
                    receipt_path = _receipt_path(root, name)
                    if not receipt_path.is_file():
                        _require(not receipt_path.exists(), f"Expected a regular repair receipt: {receipt_path}")
                        available.remove(name)
            _require(processed.keys() <= existing <= available,
                     "A committed EAST merged batch or one of its ready inputs is missing")
            if published is not None:
                _require(published["status"] == "ready" and published["plan_sha256"] == plan_digest
                         and published["batches"].keys() == existing == names.keys()
                         and final_primary is not None and final_supplement is not None,
                         "The completed EAST merge campaign differs from its plan or upstream commits")
            candidates = available & selected_names
            if seal_only:
                candidates &= existing
            waiting = iter(sorted(candidates - processed.keys()))
            pending, reserved, pending_new = {}, set(), 0
            while True:
                for name in waiting:
                    is_new = name not in existing
                    if is_new and max_batches is not None and new + pending_new >= max_batches:
                        continue
                    left = primary / name
                    supplements = [(supplement / name, paired_digest),
                                   *((root / name, digest) for root, digest in extra_by_batch[name])]
                    task = _pair(left, supplements, raw / name, radial, names[name], repair_scopes, paths)
                    left_sha, right_sha = task.baseline_digests[:2]
                    _require((final_primary is None or final_primary[name] == left_sha)
                             and (final_supplement is None or final_supplement[name] == right_sha),
                             f"Batch {name} digest differs from its upstream completion marker")
                    _require(not (seen.intersection(task.keys) or reserved.intersection(task.keys)),
                             f"EAST shot repeated across batch indices: {name}")
                    reserved.update(task.keys)
                    future = pool.submit(_run_batch, task, output, work_root, merge_code, full_hash, seal_only,
                                         inheritance, scratch_dir, scratch_max_mib)
                    pending[future] = (task, is_new)
                    pending_new += is_new
                    if len(pending) == workers:
                        break
                if not pending:
                    break
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    task, is_new = pending.pop(future)
                    reserved.difference_update(task.keys)
                    pending_new -= is_new
                    name, digest, action = future.result()
                    if action != "busy":
                        new += action in {"merged", "inherited"}
                        seen.update(task.keys)
                        processed[name] = digest
                        primary_batches[name], supplement_batches[name], *extra_digests = task.baseline_digests
                        for (root, _), extra_sha in zip(extra_by_batch[name], extra_digests, strict=True):
                            additional_batches[str(paths.logical(root))][name] = extra_sha
                        for evidence in task.repairs:
                            repair_batches[evidence["base"]][name] = evidence
                        if inheritance is not None and name in inheritance.batches:
                            path, _ = _inherited_receipt(output, name, inheritance)
                            inherited_batches[name] = {"manifest_sha256": digest, "receipt_sha256": _hash_file(path)}
                    print(json.dumps({"batch": name, "action": action, "manifest_sha256": digest}), flush=True)
            _require((final_primary is None or all(final_primary[n] == d for n, d in primary_batches.items()))
                     and (final_supplement is None or all(final_supplement[n] == d for n, d in supplement_batches.items())),
                     "A batch digest differs from its upstream completion marker")
            _require(published is None or all(published["batches"][n] == d for n, d in processed.items()),
                     "A verified merged batch differs from the global completion marker")
            if published is not None and repair_scopes:
                _require(all(published["clock_repair_batches"][base].get(name) == evidence
                             for base, batches in repair_batches.items() for name, evidence in batches.items()),
                         "A verified repair receipt differs from the global completion marker")
            if published is not None and inheritance is not None:
                _require(published["inherited_batches"].keys() == inheritance.batches.keys()
                         and all(published["inherited_batches"][name] == item for name, item in inherited_batches.items()),
                         "A verified inheritance receipt differs from the global completion marker")
            complete = (not ranged and len(processed) == len(names)
                        and final_primary is not None and final_supplement is not None)
            if (complete or (ranged and selected_names <= processed.keys()) or not follow
                    or (max_batches is not None and new >= max_batches)):
                break
            sleep(poll_seconds)

    result = {"device": "EAST", "complete_batches": len(processed), "planned_batches": len(names),
              "covered_shots": len(seen), "planned_shots": plan["shots"], "plan_sha256": plan_digest,
              "status": "ready" if complete else "partial"}
    if complete:
        _require(len(seen) == plan["shots"], "Incomplete EAST merged shot coverage")
        receipt = {**result, "batches": processed}
        if scopes:
            _require(all(additional_batches[meta["root"]].keys() == selected for meta, _, selected in scopes),
                     "Incomplete additional EAST supplement batch coverage")
            receipt["additional_batches"] = additional_batches
        if repair_scopes:
            _require(all(repair_batches[str(paths.logical(base))].keys() == required
                         for base, (_, required) in repair_scopes.items()), "Incomplete EAST clock repair coverage")
            receipt["clock_repair_batches"] = repair_batches
        if inheritance is not None:
            _require(inherited_batches.keys() == inheritance.batches.keys(), "Incomplete inherited EAST batch coverage")
            receipt["inherited_batches"] = inherited_batches
        with _control_lock(output):
            if ready_path.exists():
                _require(_json(ready_path) == receipt, f"EAST merge completion receipt differs: {ready_path}")
            else:
                _atomic_json(ready_path, receipt)
    if ranged:
        result.update(first_batch=first, last_batch=last, range_complete=selected_names <= processed.keys(),
                      new_batches=new)
    if inheritance is not None:
        result["inherited_batch_count"] = len(inherited_batches)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True, help="Radialized EAST campaign")
    parser.add_argument("--supplement", type=Path, required=True, help="EAST supplementary campaign with the same shot list")
    parser.add_argument("--raw-source", type=Path,
                        help="Local mount alias for the raw campaign recorded in the radial plan")
    parser.add_argument("--gpfs-alias", type=Path, nargs=2, metavar=("LOGICAL_ROOT", "LOCAL_ROOT"),
                        help="Access an existing frozen campaign through a local GPFS mount")
    parser.add_argument("--additional-supplement", type=Path, action="append", default=[],
                        help="Additional aligned EAST campaign, paired by order with --additional-batch-list")
    parser.add_argument("--additional-batch-list", type=Path, action="append", default=[],
                        help="Newline-delimited batch IDs required from the corresponding additional campaign")
    parser.add_argument("--repair-source", type=Path, nargs=2, action="append", default=[],
                        metavar=("BASE_ROOT", "REPAIR_ROOT"), help="Route a merge input using published repair receipts")
    parser.add_argument("--repair-batch-list", type=Path, nargs=2, action="append", default=[],
                        metavar=("BASE_ROOT", "BATCH_LIST"), help="Limit the receipt requirement to listed input batches")
    parser.add_argument("--output", type=Path, required=True, help="Versioned EAST merged campaign")
    parser.add_argument("--follow", action="store_true", help="Wait for upstream batch and campaign commits")
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--workers", type=int, default=2, help="Maximum concurrently active batches")
    parser.add_argument("--max-batches", type=int, help="Maximum new batches for this invocation")
    parser.add_argument("--first", type=int, help="First batch number, inclusive. Range workers leave sealing to --seal-only.")
    parser.add_argument("--last", type=int, help="Last batch number, inclusive")
    parser.add_argument("--seal-only", action="store_true", help="Verify all committed batches and publish campaign READY")
    parser.add_argument("--full-hash", action="store_true", help="Rehash all merged batch payloads")
    parser.add_argument("--inherit-verified-campaign", type=Path, help="Frozen prior campaign whose committed batches are retained")
    parser.add_argument("--inherit-plan-sha256", help="SHA-256 of the prior campaign's exact east-merge-plan.json bytes")
    parser.add_argument("--inherit-merger-sha256", help="Accepted merger SHA-256 recorded in the prior campaign plan")
    parser.add_argument("--scratch-dir", type=Path, help="Existing node-local directory for new generated arrays")
    parser.add_argument("--scratch-max-mib", type=int, default=DEFAULT_SCRATCH_MAX_MIB,
                        help="Maximum generated-array scratch MiB per active shot")
    args = parser.parse_args()
    if len(args.additional_supplement) != len(args.additional_batch_list):
        parser.error("Each --additional-supplement requires a corresponding --additional-batch-list")
    additional = zip(args.additional_supplement, args.additional_batch_list, strict=True)
    run(args.primary, args.supplement, args.output, additional=additional, follow=args.follow, poll_seconds=args.poll_seconds,
        workers=args.workers, max_batches=args.max_batches, full_hash=args.full_hash, first=args.first, last=args.last,
        seal_only=args.seal_only, raw_source=args.raw_source, repair_sources=args.repair_source,
        repair_batch_lists=args.repair_batch_list, gpfs_alias=args.gpfs_alias,
        inherit_verified_campaign=args.inherit_verified_campaign, inherit_plan_sha256=args.inherit_plan_sha256,
        inherit_merger_sha256=args.inherit_merger_sha256, scratch_dir=args.scratch_dir, scratch_max_mib=args.scratch_max_mib)


if __name__ == "__main__":
    main()
