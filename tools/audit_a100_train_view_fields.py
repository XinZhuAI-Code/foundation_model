"""审核已打包训练视图的字段、来源及覆盖，生成绑定输入哈希的登记表。"""

import argparse
from collections import Counter
from contextlib import closing
from gzip import GzipFile
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

import numpy as np

from a100_psi_codec import LINEAR_PSI_CODEC
from mirror_a100_train_view import HASH, MANIFEST, READY, _digest, _file, _safe_name, _size


AUDIT_MANIFEST = "manifest.json"
AUDIT_FORMAT = "a100_train_view_field_audit_v1"
PAYLOADS = {"field_registry.jsonl", "field_occurrences.jsonl.gz", "field_coverage.jsonl",
            "diagnostics.jsonl", "reason_counts.jsonl", "coverage_summary.json"}
CHUNK = 256 * 1024
GROUP = ("device", "source_kind", "split")
GEOMETRY_COORDS = {"R", "Z", "phi", "phi_1", "phi_2", "n_R", "n_Z", "origin_R", "origin_Z", "endpoint_R", "endpoint_Z"}
VERIFIED_MAPPING = {"verified", "verified_mapping", "confirmed", "validated"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _line(stream, value):
    stream.write(_bytes(value) + b"\n")


def _id(kind, value):
    return f"{kind}:{sha256(_bytes(value)).hexdigest()}"


class ManifestReader:
    """按顶层成员读取 manifest，把大数组逐项交给调用者。"""

    def __init__(self, stream):
        self.stream = stream
        self.buffer = ""
        self.offset = 0
        self.eof = False
        self.decoder = json.JSONDecoder()

    def _fill(self):
        content = self.stream.read(CHUNK)
        self.eof = not content
        self.buffer = self.buffer[self.offset:] + content
        self.offset = 0

    def peek(self):
        while True:
            while self.offset < len(self.buffer):
                char = self.buffer[self.offset]
                if char not in " \t\r\n":
                    return char
                self.offset += 1
            if self.eof:
                return ""
            self._fill()

    def take(self, token):
        _require(self.peek() == token, f"Expected {token!r} in packed manifest")
        self.offset += 1

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.offset)
            except json.JSONDecodeError:
                if self.eof:
                    raise
                self._fill()
                continue
            if not self.eof and (end == len(self.buffer) or self.buffer[end] not in " \t\r\n,:}]"):
                self._fill()
                continue
            self.offset = end
            return value

    def members(self):
        self.take("{")
        while self.peek() != "}":
            key = self.value()
            _require(isinstance(key, str), "Expected a manifest key")
            self.take(":")
            if key in {"files", "shards", "sources"}:
                self.take("[")
                while self.peek() != "]":
                    yield key, self.value()
                    if self.peek() == "]":
                        break
                    self.take(",")
                self.take("]")
            else:
                yield key, self.value()
            if self.peek() == "}":
                break
            self.take(",")
        self.take("}")
        _require(not self.peek(), "Unexpected content after packed manifest")


def _schema(db):
    db.executescript("""
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA temp_store=FILE;
        CREATE TABLE files(path TEXT PRIMARY KEY, bytes INTEGER, sha256 TEXT) WITHOUT ROWID;
        CREATE TABLE shards(path TEXT PRIMARY KEY, payload BLOB) WITHOUT ROWID;
        CREATE TABLE sources(id TEXT, sha256 TEXT, PRIMARY KEY(id, sha256)) WITHOUT ROWID;
        CREATE TABLE census(device TEXT, shot TEXT, source_kind TEXT, PRIMARY KEY(device, shot)) WITHOUT ROWID;
        CREATE TABLE frozen(device TEXT, shot TEXT, split TEXT, PRIMARY KEY(device, shot)) WITHOUT ROWID;
        CREATE TABLE scope(device TEXT, shot TEXT, PRIMARY KEY(device, shot)) WITHOUT ROWID;
        CREATE TABLE registry(id TEXT PRIMARY KEY, payload BLOB) WITHOUT ROWID;
        CREATE TABLE counts(device TEXT, source_kind TEXT, split TEXT, field_path TEXT,
                            present INTEGER, native INTEGER, valid INTEGER, verified INTEGER, compact INTEGER,
                            PRIMARY KEY(device, source_kind, split, field_path)) WITHOUT ROWID;
        CREATE TABLE reasons(device TEXT, source_kind TEXT, split TEXT, field_path TEXT, reason TEXT, count INTEGER,
                             PRIMARY KEY(device, source_kind, split, field_path, reason)) WITHOUT ROWID;
    """)


def _identity(root):
    ready = _file(root, READY).read_bytes()
    marker = json.loads(ready)
    digest = _digest(_file(root, MANIFEST))
    _require(marker.get("manifest_sha256") == digest and marker.get("status") in {"candidate", "ready"},
             "Packed TRAIN_VIEWS_READY does not bind the manifest")
    return {"dataset_id": marker["dataset_id"], "status": marker["status"], "manifest_sha256": digest,
            "ready_sha256": sha256(ready).hexdigest()}


def _read_manifest(root, identity, db):
    settings = {}
    with _file(root, MANIFEST).open(encoding="utf-8") as stream:
        for key, value in ManifestReader(stream).members():
            if key == "files":
                path, size, digest = value["path"], value["bytes"], value["sha256"]
                _safe_name(path)
                _require(type(size) is int and size >= 0 and isinstance(digest, str) and HASH.fullmatch(digest),
                         f"Invalid packed file entry: {path}")
                db.execute("INSERT INTO files VALUES (?,?,?)", (path, size, digest))
            elif key == "shards":
                _safe_name(value["path"])
                db.execute("INSERT INTO shards VALUES (?,?)", (value["path"], _bytes(value)))
            elif key == "sources":
                db.execute("INSERT INTO sources VALUES (?,?)", (value["dataset_id"], value["manifest_sha256"]))
            elif key in {"format", "dataset_id", "status", "dt_s", "converted", "rejected", "target_semantics",
                         "sealed_from", "source", "split_counts", "split_manifest_sha256", "experiment_coverage"}:
                _require(key not in settings, f"Duplicate packed setting: {key}")
                settings[key] = value
    _require(settings.get("format") == "packed_train_view_v1" and settings.get("dt_s") == .001
             and settings["dataset_id"] == identity["dataset_id"] and settings["status"] == identity["status"],
             "Expected a manifest-bound packed_train_view_v1 at 1 kHz")
    if settings.get("source"):
        source = settings["source"]
        db.execute("INSERT OR IGNORE INTO sources VALUES (?,?)", (source["dataset_id"], source["manifest_sha256"]))
    return settings


def _entry(db, root, name, *, rehash=False):
    _safe_name(name)
    registered = db.execute("SELECT bytes,sha256 FROM files WHERE path=?", (name,)).fetchone()
    _require(registered is not None, f"Missing manifest file entry: {name}")
    size, digest = registered
    path = _file(root, name)
    _require(_size(path) == size and (not rehash or _digest(path) == digest), f"Packed evidence differs: {path}")
    return path, digest


def _jsonl(db, root, name):
    path, digest = _entry(db, root, name)
    check = sha256()
    with path.open("rb") as stream:
        for line in stream:
            check.update(line)
            yield json.loads(line)
    _require(check.hexdigest() == digest, f"Packed shot index checksum differs: {path}")


def _frozen(db, root, settings):
    name = "split_assignments.json"
    if db.execute("SELECT 1 FROM files WHERE path=?", (name,)).fetchone() is None:
        _require(not settings.get("experiment_coverage"), "Formal census requires embedded split assignments")
        return False
    path, digest = _entry(db, root, name, rehash=True)
    _require(digest == settings.get("split_manifest_sha256"), "Frozen split digest differs")
    # 划分表使用独立文件，读取时逐条登记，避免长期持有炮号表。
    with path.open(encoding="utf-8") as stream:
        reader = ManifestReader(stream)
        reader.take("{")
        while reader.peek() != "}":
            key = reader.value()
            reader.take(":")
            if key == "assignments":
                reader.take("[")
                while reader.peek() != "]":
                    item = reader.value()
                    _require(item["split"] in {"train", "val", "test"}, "Invalid frozen split")
                    db.execute("INSERT INTO frozen VALUES (?,?,?)", (item["device"], str(item["shot_id"]), item["split"]))
                    if reader.peek() == "]":
                        break
                    reader.take(",")
                reader.take("]")
            else:
                reader.value()
            if reader.peek() == "}":
                break
            reader.take(",")
        reader.take("}")
    return True


def _source_view(db, row, settings):
    view = {"dataset_id": row.get("source_view_id"), "manifest_sha256": row.get("source_view_manifest_sha256")}
    if not view["manifest_sha256"] and settings.get("source"):
        view = settings["source"]
    if view["manifest_sha256"] is not None:
        _require(bool(db.execute("SELECT 1 FROM sources WHERE id=? AND sha256=?", (view["dataset_id"], view["manifest_sha256"])).fetchone()),
                 f"Packed shot references an unregistered source view: {row['shot_id']}")
    else:
        _require(not settings.get("experiment_coverage"), "Formal packed shot is missing source manifest lineage")
    return view


def _group(db, row, frozen, *, rejected):
    device, shot = row["device"], str(row["shot_id"])
    source_kind = row.get("source_kind", "experiment" if rejected else None)
    _require(source_kind in {"experiment", "simulation"} and (not rejected or source_kind == "experiment"),
             f"Invalid packed source kind: {row}")
    parent = (device, shot) if source_kind == "experiment" else (row["parent_device"], str(row["parent_shot_id"]))
    split = row.get("split", "unassigned")
    if frozen:
        match = db.execute("SELECT split FROM frozen WHERE device=? AND shot=?", parent).fetchone()
        _require(match is not None and (rejected or split == match[0]), f"Packed shot differs from its parent split: {row}")
        split = match[0]
    elif rejected and split not in {"train", "val", "test"}:
        split = "unassigned"
    _require(split in {"train", "val", "test", "unassigned"}, f"Invalid packed split: {split}")
    db.execute("INSERT INTO census VALUES (?,?,?)", (device, shot, source_kind))
    return (device, source_kind, split), parent


def _check_experiment_scope(db, root, coverage):
    if not coverage:
        return
    count = db.execute("SELECT COUNT(*) FROM census WHERE source_kind='experiment'").fetchone()[0]
    _require(count == coverage["shots"], "Packed experimental census count differs")
    if coverage["mode"] == "complete":
        # 每条实验记录已在 _group 中对照划分，数量相同即覆盖全部。
        _require(count == db.execute("SELECT COUNT(*) FROM frozen").fetchone()[0], "Incomplete frozen census")
    else:
        _require(coverage["mode"] == "explicit_subset", "Unknown experimental census mode")
        path, digest = _entry(db, root, "experiment_scope.txt", rehash=True)
        _require(digest == coverage["scope_sha256"], "Explicit experimental census checksum differs")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                device, shot = line.rstrip("\n").split(":", maxsplit=1)
                db.execute("INSERT INTO scope VALUES (?,?)", (device, shot))
        _require(count == db.execute("SELECT COUNT(*) FROM scope").fetchone()[0]
                 and db.execute("""SELECT 1 FROM scope AS s LEFT JOIN census AS c USING (device, shot)
                                  WHERE c.source_kind IS NULL OR c.source_kind!='experiment' LIMIT 1""").fetchone() is None,
                 "Packed experimental census differs from explicit subset")


def _registered_coords(db, root, base, field):
    result = {}
    for axis, spec in field["coordinates"].items():
        if "file" in spec:
            name = base + "/" + spec["file"]
            _, digest = _entry(db, root, name)
            result[axis] = {"sha256": digest, "shape": spec["shape"]}
        else:
            result[axis] = {"values": spec["values"]}
    return result


def _channels(device, source_id, field, metadata, hardware):
    axes = field["axes"]
    labels, basis = [], "source_field_slot"
    if metadata.get("source_channel") is not None:
        labels, basis = [metadata["source_channel"]], "declared_source_channel"
    elif field["kind"] in {"wave", "command"} and len(axes) <= 1:
        if axes:
            spec = field["coordinates"].get(axes[0], {})
            explicit = spec.get("values", [])
            if len(explicit) == field["shape"][1] and all(isinstance(value, str) for value in explicit):
                labels, basis = explicit, "declared_axis_labels"
            else:
                labels, basis = range(field["shape"][1]), "packed_axis_indices"
        else:
            labels = [field["path"]]
    channels = []
    for index, label in enumerate(labels):
        identity = [device, source_id, field["path"], hardware, basis, label]
        if labels.count(label) > 1:
            identity.append(index)
        channels.append({"channel_id": _id("channel", identity), "label": label, "slot_index": index,
                         "identity_basis": basis, "hardware_version": hardware})
    return channels


def _source_paths(field, shot):
    metadata = field["source_metadata"]
    template = metadata.get("source_path_template")
    exact = next((metadata[key] for key in ("source_path", "source_paths", "source_dataset")
                  if metadata.get(key)), template or field["path"])
    if template:
        return template, exact

    def path_template(path):
        prefix, sep, remainder = path.lstrip("/").partition("/")
        if sep and prefix == shot:
            return ("/" if path.startswith("/") else "") + "<shot>/" + remainder
        return path

    scoped = [path_template(path) for path in exact] if isinstance(exact, list) else path_template(exact)
    return scoped, exact


def _field_identity(device, source_kind, source, field, coords, target, source_path):
    metadata = field["source_metadata"]
    path = field["path"]
    namespace = path.split("/", 1)[0] if "/" in path else None
    source_spec = {"device": device, "source_kind": source_kind,
                   "source_scope": metadata.get("source_scope", source.get("source_scope")),
                   "backend": source.get("backend"), "packed_path_namespace": namespace}
    source_id = _id("source", source_spec)
    conversion = field.get("conversion") or {}
    pending = []
    status = metadata.get("mapping_status")
    ids, unit = field.get("ids_path"), field.get("unit") or None
    if not ids:
        pending.append("ids_path_not_registered")
    if not unit:
        pending.append("unit_not_registered")
    if status not in VERIFIED_MAPPING:
        pending.append(status or "mapping_verification_not_recorded")
    if (metadata.get("canonical_conversion") == "pending" or metadata.get("canonical_cocos_confirmed") is False
            or conversion.get("canonical_cocos_confirmed") is False):
        pending.append("canonical_cocos_pending")
    dd = target.get("imas_dd_version")
    if not dd:
        pending.append("imas_dd_version_not_registered")
    role = field["role"]
    verified = not pending
    quantity = (["imas", dd, ids, unit] if verified else
                ["source", source_id, source_path, field.get("source_unit"), unit])
    geometry_id = metadata.get("geometry_id", source.get("geometry_id"))
    hardware = metadata.get("geometry_version", source.get("geometry_version"))
    geometry_coordinates = {axis: coords[axis] for axis in sorted(coords.keys() & GEOMETRY_COORDS)
                            if axis not in field["axes"]}
    if geometry_id is not None:
        geometry = {"geometry_id": geometry_id, "version": hardware, "status": "declared_geometry"}
    elif geometry_coordinates:
        geometry = {"geometry_id": _id("coordinate_geometry", [device, geometry_coordinates]),
                    "version": hardware, "status": "registered_coordinates"}
    else:
        geometry = {"geometry_id": None, "version": hardware, "status": "pending_geometry"}
    calibration = {"calibration_id": None, "scope": None, "digest": None, "status": "pending_calibration"}
    for scope, evidence in (("field", metadata), ("shot_or_solver", source)):
        identifier = evidence.get("calibration_id", evidence.get("source_calibration_id"))
        digest = evidence.get("calibration_digest", evidence.get("source_calibration_digest"))
        if identifier is not None or digest is not None:
            calibration = {"calibration_id": identifier or _id("calibration", [device, digest]),
                           "scope": scope, "status": "declared_calibration", "digest": digest}
            break
    transform_fields = ("polarity", "turns", "gain", "offset", "delay_s")
    transform = {"unit_conversion": field.get("conversion"), "time_method": field["time_method"],
                 "source_scale": metadata.get("scale"), "spatial_resampling": metadata.get("spatial_resampling"),
                 "canonical_conversion": metadata.get("canonical_conversion"), "radial_grid_id": field.get("radial_grid_id"),
                 "declared_calibration_parameters": {key: metadata[key] for key in transform_fields if key in metadata}}
    row = {"device": device, "device_id": _id("device", device), "source_id": source_id, "source": source_spec,
           "field_path": path, "source_path": source_path, "source_unit": field.get("source_unit"), "unit": unit,
           "quantity_id": _id("quantity", quantity), "role": role, "role_id": _id("role", role),
           "kind": field["kind"], "ids_path": ids, "dd_version": dd,
           "candidate_ids_path": metadata.get("candidate_ids_path"),
           "mapping_status": "verified" if verified else "pending_mapping", "mapping_reasons": pending,
           "source_cocos": metadata.get("source_cocos"), "target_cocos": metadata.get("target_cocos"),
           "requested_dataset_cocos": target.get("target_cocos"), "transform_id": _id("transform", transform),
           "transform": transform, "axes": field["axes"], "shape_tail": field["shape"][1:],
           "channels": _channels(device, source_id, field, metadata, hardware),
           "geometry": geometry, "calibration": calibration}
    return {"field_id": _id("field", row), **row}


def _reason(db, stream, group, shot, reasons, status):
    for message in sorted(set(reasons)):
        prefix, separator, detail = message.partition(": ")
        field_path = prefix if separator else ""
        reason = detail if separator else message
        _line(stream, {**dict(zip(GROUP, group)), "shot_id": shot, "status": status,
                       "source_prefix": field_path or None, "reason": reason, "original": message})
        db.execute("""INSERT INTO reasons VALUES (?,?,?,?,?,1) ON CONFLICT DO UPDATE SET count=count+1""",
                   (*group, field_path, reason))


def _audit_shot(db, root, row, group, parent, view, target, occurrences, diagnostics, gaps):
    shard = db.execute("SELECT payload FROM shards WHERE path=?", (row["directory"],)).fetchone()
    _require(shard is not None, f"Missing shard in packed manifest: {row['directory']}")
    shard = json.loads(shard[0])
    _require(tuple(shard[key] for key in GROUP) == group and row["start_row"] >= 0
             and 0 <= row["rows"] <= shard["rows"] - row["start_row"], f"Invalid shard membership: {row}")
    name = row["directory"] + "/" + row["source_metadata"]
    metadata_path, metadata_sha = _entry(db, root, name)
    data = metadata_path.read_bytes()
    _require(sha256(data).hexdigest() == metadata_sha, f"Shot metadata checksum mismatch: {metadata_path}")
    shot = json.loads(data)
    source = shot["source"]
    _require(shot["device"] == group[0] and str(shot["shot_id"]) == str(row.get("source_shot_id", row["shot_id"]))
             and shot["rows"] == row["rows"] and source.get("source_kind", "experiment") == group[1]
             and len(shot["fields"]) == row["field_count"] == len({f["path"] for f in shot["fields"]}),
             f"Packed shot metadata does not match the indexed record: {metadata_path}")
    clocks = {}
    base = name.rsplit("/", 1)[0]
    native_clock = source.get("native_clock")
    if native_clock and "absolute_time_file" in native_clock:
        relative = base + "/" + native_clock["absolute_time_file"]
        _, digest = _entry(db, root, relative, rehash=True)
        _require(digest == native_clock.get("absolute_time_sha256"), f"Absolute source clock differs: {relative}")
        native_clock = {**native_clock, "absolute_time_file": relative}
    for field in shot["fields"]:
        native, valid = field["source_frames"], field["valid_points"]
        _require(field["shape"][0] == row["rows"] and type(native) is int and native > 0 and type(valid) is int
                 and 0 <= valid <= prod(field["shape"]), f"Invalid field census: {metadata_path}: {field['path']}")
        clock = field["source_time_file"]
        if clock not in clocks:
            relative = base + "/" + clock
            file, digest = _entry(db, root, relative)
            times = np.load(file, mmap_mode="r", allow_pickle=False)
            _require(times.ndim == 1 and times.dtype == np.float64 and times.offset + times.nbytes == file.stat().st_size,
                     f"Invalid native clock format: {file}")
            clocks[clock] = {"path": relative, "sha256": digest, "frames": len(times)}
        clock_info = clocks[clock]
        _require(clock_info["frames"] == native, f"Native frame count differs: {metadata_path}: {field['path']}")
        coords = _registered_coords(db, root, base, field)
        source_path, exact_source_path = _source_paths(field, parent[1])
        registry = _field_identity(group[0], group[1], source, field, coords, target, source_path)
        field_id = registry["field_id"]
        db.execute("INSERT OR IGNORE INTO registry VALUES (?,?)", (field_id, _bytes(registry)))
        clock_identity = {**clock_info, "packed_time_unit": "s", "source_time_path": field["time_path"],
                          "source_time_unit": field["source_metadata"].get("source_time_unit")}
        clock_id = _id("clock", [registry["source_id"], field["time_path"], clock_identity["source_time_unit"], clock_info["sha256"]])
        lineage = {"source_view": view, "packed_shot_metadata": {"path": name, "sha256": metadata_sha},
                   "parent_device": parent[0], "parent_shot_id": parent[1], "trajectory_id": row.get("trajectory_id"),
                   "archive_sha256": source.get("archive_sha256"), "source_commit": source.get("source_commit"),
                   "native_clock": native_clock}
        compact = field.get("encoding") == LINEAR_PSI_CODEC
        packed_trace = {"encoding": field.get("encoding"), "storage": field["storage"]}
        if compact:
            for key in ("native_values_file", "provenance_file"):
                relative = base + "/" + field[key]
                _, digest = _entry(db, root, relative)
                packed_trace[key] = {"path": relative, "sha256": digest}
        _line(occurrences, {**dict(zip(GROUP, group)), "shot_id": row["shot_id"], "field_id": field_id,
                            "field_path": field["path"], "source_path": exact_source_path,
                            "clock_id": clock_id, "clock": clock_identity,
                            "lineage_id": _id("lineage", [lineage, field_id, clock_id]), "lineage": lineage,
                            "coordinates": coords, "native_frames": native, "valid_1khz_points": valid,
                            "packed_trace": packed_trace})
        db.execute("""INSERT INTO counts VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET
                      present=present+1,native=native+excluded.native,valid=valid+excluded.valid,
                      verified=verified+excluded.verified,compact=compact+excluded.compact""",
                   (*group, field["path"], 1, native, valid, int(registry["mapping_status"] == "verified"), int(compact)))
        gaps[(group[0], group[1], field["kind"], "compact_psi" if compact else "dense")] += 1
    _reason(db, diagnostics, group, str(row["shot_id"]), shot["skipped"], "field_or_source_skipped")


def _coverage(db, path, groups):
    query = """SELECT field_path,present,native,valid,verified,compact FROM counts
               WHERE device=? AND source_kind=? AND split=? ORDER BY field_path"""
    with path.open("wb") as stream:
        for group, census in sorted(groups.items()):
            universe = db.execute("SELECT DISTINCT field_path FROM counts WHERE device=? AND source_kind=? ORDER BY field_path", group[:2])
            present = iter(db.execute(query, group))
            row = next(present, None)
            for field_path, in universe:
                exists = row is not None and row[0] == field_path
                count, native, valid, verified, compact = row[1:] if exists else (0, 0, 0, 0, 0)
                if exists:
                    row = next(present, None)
                _line(stream, {**dict(zip(GROUP, group)), "field_path": field_path,
                               "registered_shots": census["converted"] + census["rejected"],
                               "converted_shots": census["converted"], "rejected_shots": census["rejected"],
                               "present_shots": count, "absent_from_converted_shots": census["converted"] - count,
                               "native_frames": native, "valid_1khz_points": valid,
                               "verified_mapping_shots": verified, "pending_mapping_shots": count - verified,
                               "compact_psi_shots": compact})


def _write_artifacts(db, root, stage, settings):
    groups, gaps, rejected_status = {}, Counter(), Counter()
    seen = Counter(converted=0, rejected=0)
    split_counts = Counter()
    frozen = _frozen(db, root, settings)
    target = settings.get("target_semantics", {})
    with ((stage / "field_occurrences.jsonl.gz").open("wb") as packed,
          GzipFile(filename="", fileobj=packed, mode="wb", mtime=0, compresslevel=1) as occurrences,
          (stage / "diagnostics.jsonl").open("wb") as diagnostics):
        for filename, rejected in (("shots.jsonl", False), ("rejected_shots.jsonl", True)):
            for row in _jsonl(db, root, filename):
                group, parent = _group(db, row, frozen, rejected=rejected)
                view = _source_view(db, row, settings)
                census = groups.setdefault(group, Counter())
                status = "rejected" if rejected else "converted"
                census[status] += 1
                seen[status] += 1
                if rejected:
                    rejected_status[row["status"]] += 1
                    reasons = [*row.get("skipped", []), *([row["error"]] if row.get("error") else [])]
                    _reason(db, diagnostics, group, str(row["shot_id"]), reasons or [row["status"]], row["status"])
                else:
                    split_counts[f"{group[0]}:{group[2]}"] += 1
                    _audit_shot(db, root, row, group, parent, view, target, occurrences, diagnostics, gaps)
    _require(all(seen[key] == settings[key] for key in ("converted", "rejected")), "Packed shot totals differ from manifest")
    _require(dict(split_counts) == settings.get("split_counts"), "Packed converted split totals differ from manifest")
    _check_experiment_scope(db, root, settings.get("experiment_coverage"))
    _coverage(db, stage / "field_coverage.jsonl", groups)
    with (stage / "field_registry.jsonl").open("wb") as stream:
        for payload, in db.execute("SELECT payload FROM registry ORDER BY id"):
            stream.write(payload + b"\n")
    with (stage / "reason_counts.jsonl").open("wb") as stream:
        for device, kind, split, field, reason, count in db.execute("SELECT * FROM reasons ORDER BY device,source_kind,split,field_path,reason"):
            _line(stream, {"device": device, "source_kind": kind, "split": split,
                           "source_prefix": field or None, "reason": reason, "reports": count})
    result = {"groups": [{**dict(zip(GROUP, group)), "converted": census["converted"], "rejected": census["rejected"]}
                         for group, census in sorted(groups.items())], "rejected_status_counts": dict(rejected_status),
              "representation": [{"device": device, "source_kind": source, "kind": kind, "storage": storage,
                                  "shot_field_occurrences": count} for (device, source, kind, storage), count in sorted(gaps.items())],
              "missing_representation": {"dense_per_tick_source_frames_weights_availability": "not embedded in the dense field storage; check separate provenance artifact if attached",
                                         "raw_calibration_and_hardware_geometry": "only explicitly registered metadata and coordinates are available",
                                         "compact_psi": "retains native frames and per-tick frame indices, weights and earliest availability"},
              "coverage_basis": {"native_frames": "native clock header length, counted per field",
                                 "valid_1khz_points": "hash-verified per-shot metadata scalar-point count; masks are not rescanned",
                                 "clock_and_coordinate_hashes": "registered packed manifest hashes with file-size checks; no full rehash",
                                 "absence": "relative to fields observed for a device and source kind; reasons only where recorded"},
              "registry_fields": db.execute("SELECT COUNT(*) FROM registry").fetchone()[0], **dict(seen)}
    with (stage / "coverage_summary.json").open("wb") as stream:
        _line(stream, result)
    return result


def audit(dataset, output):
    dataset, output = dataset.resolve(strict=True), output.parent.resolve() / output.name
    _require(not output.is_relative_to(dataset) and not dataset.is_relative_to(output), "Use a separate field-audit output")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    identity = _identity(dataset)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.field-audit-", dir=output.parent) as work:
        scratch = Path(work)
        stage = scratch / "payload"
        stage.mkdir()
        with closing(sqlite3.connect(scratch / "index.sqlite")) as db:
            _schema(db)
            settings = _read_manifest(dataset, identity, db)
            report = _write_artifacts(db, dataset, stage, settings)
        _require(_identity(dataset) == identity, "Packed input changed during field audit")
        entries = [{"path": path.name, "bytes": path.stat().st_size, "sha256": _digest(path)} for path in sorted(stage.iterdir())]
        candidate = settings.get("sealed_from") or {key: identity[key] for key in ("dataset_id", "manifest_sha256")}
        manifest = {"schema": 1, "format": AUDIT_FORMAT, **candidate, "dataset": identity,
                    "split_manifest_sha256": settings.get("split_manifest_sha256"),
                    "audit_code_sha256": _digest(Path(__file__)), "files": entries}
        with (stage / AUDIT_MANIFEST).open("wb") as stream:
            _line(stream, manifest)
        digest = _digest(stage / AUDIT_MANIFEST)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return {"output": str(output), "audit_manifest_sha256": digest, "dataset": identity,
            "registry_fields": report["registry_fields"], "converted": report.get("converted", 0), "rejected": report.get("rejected", 0)}


def verify(dataset, output):
    dataset, output = dataset.resolve(strict=True), output.resolve(strict=True)
    identity = _identity(dataset)
    data = _file(output, AUDIT_MANIFEST).read_bytes()
    digest = sha256(data).hexdigest()
    manifest = json.loads(data)
    _require(manifest["schema"] == 1 and manifest["format"] == AUDIT_FORMAT and manifest["dataset"] == identity,
             "Field audit does not bind this packed version")
    if identity["status"] == "candidate":
        candidate = identity
    else:
        with _file(dataset, MANIFEST).open(encoding="utf-8") as stream:
            candidate = next((value for key, value in ManifestReader(stream).members() if key == "sealed_from"), identity)
    _require(all(manifest[key] == candidate[key] for key in ("dataset_id", "manifest_sha256")),
             "Field audit candidate binding differs")
    names = {AUDIT_MANIFEST}
    for entry in manifest["files"]:
        name = entry["path"]
        _require(_safe_name(name).name == name and name not in names, f"Invalid field audit payload name: {name}")
        names.add(name)
        path = _file(output, name)
        _require(_size(path) == entry["bytes"] and _digest(path) == entry["sha256"], f"Field audit payload differs: {path}")
    _require({path.name for path in output.iterdir()} == names == PAYLOADS | {AUDIT_MANIFEST},
             "Unexpected or incomplete field audit payload")
    return {"audit_manifest_sha256": digest, "dataset": identity, "verified_files": len(manifest["files"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("audit", "verify"):
        sub = commands.add_parser(action)
        sub.add_argument("--dataset", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True, help="Field audit directory")
    args = parser.parse_args()
    try:
        result = (audit if args.command == "audit" else verify)(args.dataset, args.output)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.DatabaseError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
