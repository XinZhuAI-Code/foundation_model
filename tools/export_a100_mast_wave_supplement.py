"""从本地或官方 FAIR-MAST Level 1 按炮导出原生波形及独立时钟。"""

import argparse
from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException
import json
from math import prod
from pathlib import Path
import re
from struct import unpack_from
from tempfile import TemporaryDirectory
from threading import local
from urllib.parse import urlencode
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile
from zlib import compress, decompressobj, error as ZlibError

import numpy as np

from a100_data_types import Signal
from a100_mast_level1_wave_reader import (EXTENDED_WAVE_FIELDS, EXTENDED_WAVE_SOURCE_PATHS, WAVE_FIELDS,
                                        WAVE_SOURCE_PATHS, read_mast_level1_waves)
from export_a100_mast_efm_supplement import _shot_list
from export_a100_mast_q_from_s3 import (FetchError, HTTPS_ROOT, MAX_ARRAY_BYTES, MAX_CHUNKS,
                                      MAX_METADATA_BYTES, MAX_OBJECT_BYTES, ObjectPath, OfficialS3)
from mirror_a100_train_view import _file, _size
from prepare_a100_data import _hash_file, write_json
from radialize_a100_corpus_batches import _atomic_json, _campaign_lock, _digest_json


FORMAT = "mast_level1_wave_supplement_v1"
EXTENDED_FORMAT = "mast_level1_wave_supplement_v2"
READY = "WAVE_SUPPLEMENT_READY.json"
_GROUPS = tuple(sorted({path.split("/")[0] for path in WAVE_SOURCE_PATHS}))
_GROUP_METADATA_BYTES = 2 * 1024 * 1024
_CODECS = {"blosc"}
_LIST_MAX_KEYS = 1000
_LIST_MAX_BYTES = 1024 * 1024
_LIST_NAMESPACE = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_LIST_PREFIX = "level1/shots/"
_PREDECESSOR_EXPORTER_SHA256 = "f892bd6599403ce1d3e7094e7628e08fb6e8200b68a655cfe821d5046b380941"
_PREDECESSOR_WAVE_READER_SHA256 = "403e9b09fc44f081730c2fe63601211b507ff62f821d2b9657c3799378a38033"


@dataclass(frozen=True)
class _GroupInventory:
    prefix: str
    sizes: dict
    member_prefixes: frozenset
    response: bytes


def _list_text(element, name):
    nodes = element.findall(_LIST_NAMESPACE + name)
    if len(nodes) != 1 or len(nodes[0]) or nodes[0].text is None:
        raise ValueError(f"Invalid ListObjectsV2 {name}")
    return nodes[0].text


def _complete_group_inventory(raw, prefix):
    if not 0 < len(raw) <= _LIST_MAX_BYTES or b"\x00" in raw or b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("Untrusted or oversized ListObjectsV2 XML")
    try:
        root = ElementTree.fromstring(raw.decode("utf-8"))
    except (ElementTree.ParseError, UnicodeDecodeError) as error:
        raise ValueError("Malformed ListObjectsV2 XML") from error
    allowed = {_LIST_NAMESPACE + name for name in ("Name", "Prefix", "KeyCount", "MaxKeys", "IsTruncated", "Contents")}
    if (root.tag != _LIST_NAMESPACE + "ListBucketResult" or any(node.tag not in allowed for node in root)
            or _list_text(root, "Name") != "mast" or _list_text(root, "Prefix") != prefix
            or _list_text(root, "MaxKeys") != str(_LIST_MAX_KEYS) or _list_text(root, "IsTruncated") != "false"):
        raise ValueError("ListObjectsV2 result is truncated or does not match the exact unpaginated request")
    entries = root.findall(_LIST_NAMESPACE + "Contents")
    if len(entries) > _LIST_MAX_KEYS or _list_text(root, "KeyCount") != str(len(entries)):
        raise ValueError("ListObjectsV2 key count does not match its contents")
    sizes, member_prefixes = {}, set()
    previous = ""
    for entry in entries:
        key, size = _list_text(entry, "Key"), _list_text(entry, "Size")
        if (not key.startswith(prefix) or key <= previous or len(key) <= len(prefix)
                or any(part in {"", ".", ".."} for part in key.split("/"))
                or any(ord(char) < 32 for char in key) or not re.fullmatch(r"[0-9]{1,19}", size) or int(size) > 2**63 - 1):
            raise ValueError("ListObjectsV2 contains a duplicate, malformed or out-of-prefix object")
        sizes[key[len(_LIST_PREFIX):]] = int(size)
        member_prefixes.add(key[len(prefix):].split("/", 1)[0])
        previous = key
    return _GroupInventory(prefix, sizes, frozenset(member_prefixes), raw)


class _InventoryS3(OfficialS3):
    def list_group(self, shot, group):
        if not shot.isascii() or not shot.isdecimal() or group not in _GROUPS:
            raise ValueError("Unregistered FAIR-MAST ListObjectsV2 scope")
        prefix = f"{_LIST_PREFIX}{shot}.zarr/{group}/"
        query = urlencode({"list-type": 2, "prefix": prefix, "max-keys": _LIST_MAX_KEYS})
        try:
            raw = self._once(f"/mast?{query}", _LIST_MAX_BYTES)
        except (OSError, HTTPException, FetchError):
            self.close()
            raise
        return _complete_group_inventory(raw, prefix)


def _verify_inventory_proof(receipt):
    if "source_inventory_absent_objects" not in receipt:
        return
    absent = receipt["source_inventory_absent_objects"]
    if (not isinstance(absent, list) or not all(isinstance(key, str) for key in absent) or absent != sorted(set(absent))
            or set(absent) & (set(receipt["source_missing_objects"]) | receipt["source_objects"].keys())):
        raise ValueError("LIST absences conflict with direct source evidence")
    shot = receipt["shot_id"]
    proven = set()
    for group, record in receipt["source_metadata_provenance"].items():
        evidence = record.get("inventory", {})
        inferred = evidence.get("inferred_absent_objects", [])
        if not inferred:
            continue
        prefix = f"{_LIST_PREFIX}{shot}.zarr/{group}/"
        encoded = evidence["response_zlib_base64"]
        if (group not in _GROUPS or evidence["status"] != "complete" or evidence["prefix"] != prefix
                or not isinstance(encoded, str) or len(encoded) > 2 * _LIST_MAX_BYTES):
            raise ValueError("Invalid stored LIST scope or compressed evidence size")
        try:
            decoder = decompressobj()
            raw = decoder.decompress(b64decode(encoded, validate=True), _LIST_MAX_BYTES + 1)
        except (ZlibError, Base64Error) as error:
            raise ValueError("Invalid compressed LIST evidence") from error
        if (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail
                or len(raw) != evidence["response_bytes"] or sha256(raw).hexdigest() != evidence["response_sha256"]):
            raise ValueError("Stored LIST XML does not match its exact checksum or length")
        inventory = _complete_group_inventory(raw, prefix)
        direct_prefix = f"{shot}.zarr/{group}/"
        clock = direct_prefix + "time/.zarray"
        if (len(inventory.sizes) != evidence["objects"] or clock not in receipt["source_objects"]
                or any(inventory.sizes.get(key) != item["bytes"] for key, item in receipt["source_objects"].items()
                       if key.startswith(direct_prefix))):
            raise ValueError("Stored LIST disagrees with exact direct object evidence")
        allowed = {f"{shot}.zarr/{path}/.zarray" for path, field in receipt["audit"]["fields"].items()
                   if path.startswith(group + "/") and path in EXTENDED_WAVE_FIELDS and field["status"] == "source_absent"
                   and path.split("/", 1)[1] not in inventory.member_prefixes}
        if (not isinstance(inferred, list) or not all(isinstance(key, str) for key in inferred)
                or inferred != sorted(set(inferred)) or not set(inferred) <= allowed or proven.intersection(inferred)):
            raise ValueError("Stored LIST cannot prove the declared field absences")
        proven.update(inferred)
    if proven != set(absent):
        raise ValueError("Missing exact LIST absence proof")


def _bound_descriptor(content, key):
    spec = json.loads(content)
    shape, chunks = spec["shape"], spec["chunks"]
    dtype_name = spec["dtype"]
    if not isinstance(dtype_name, str) or len(dtype_name) > 12:
        raise ValueError(f"Unregistered Zarr dtype: {key}")
    dtype = np.dtype(dtype_name)
    if (spec["zarr_format"] != 2 or not 1 <= len(shape) == len(chunks) <= 2
            or any(type(n) is not int or n <= 0 for n in (*shape, *chunks))
            or dtype.kind not in "fiuSU" or not 0 < dtype.itemsize <= 1024 or spec.get("filters")
            or spec.get("order") not in {"C", "F"} or spec.get("dimension_separator", ".") not in {".", "/"}
            or prod(shape) * dtype.itemsize > MAX_ARRAY_BYTES or prod(chunks) * dtype.itemsize > MAX_OBJECT_BYTES
            or prod((n + c - 1) // c for n, c in zip(shape, chunks, strict=True)) > MAX_CHUNKS):
        raise ValueError(f"Unsupported or oversized FAIR-MAST wave array: {key}")
    if dtype.kind in "SU" and (len(shape) != 1 or shape != chunks or not key.split("/")[2].endswith("_channel")):
        raise ValueError(f"Fixed string array is not a registered native channel coordinate: {key}")
    compressor = spec.get("compressor")
    if compressor is not None and (not isinstance(compressor, dict) or compressor.get("id") not in _CODECS
                                   or compressor.get("cname") not in {"lz4", "lz4hc", "zstd", "zlib", "blosclz", "snappy"}
                                   or compressor.get("blocksize", 0) not in {0, None}):
        raise ValueError(f"Unregistered FAIR-MAST wave codec: {key}")
    return (tuple((n + c - 1) // c for n, c in zip(shape, chunks, strict=True)), spec.get("dimension_separator", "."),
            prod(chunks) * dtype.itemsize, compressor is not None)


def _check_chunk(content, size, compressed, key):
    if not compressed:
        if len(content) != size:
            raise ValueError(f"Uncompressed chunk length differs from descriptor: {key}")
        return
    if len(content) < 16:
        raise ValueError(f"Truncated Blosc header: {key}")
    _, _, _, type_size, decoded, block, encoded = unpack_from("<BBBBIII", content)
    if decoded != size or encoded != len(content) or not 0 < block <= decoded or not type_size:
        raise ValueError(f"Blosc header exceeds or disagrees with the declared chunk shape: {key}")


class WaveObjects:
    """校验每个原生对象路径与块大小，保留本地读取或 HTTP 传输凭证。"""

    def __init__(self, shot, local_root, client, *, include_early_fields=False):
        self.shot = shot
        self.local_root = local_root
        self.client = client
        self.fields = EXTENDED_WAVE_FIELDS if include_early_fields else WAVE_FIELDS
        self.source_paths = EXTENDED_WAVE_SOURCE_PATHS if include_early_fields else WAVE_SOURCE_PATHS
        self.source_scope = frozenset(self.source_paths)
        self.metadata, self.objects, self.descriptors = {}, {}, {}
        self.missing = set()
        self.bytes_read = Counter()
        self.consolidated = {}
        self.consolidated_used = {group: set() for group in _GROUPS}
        self.metadata_provenance = {}
        self.clock_absent = set()
        self.active_groups = set(_GROUPS)
        self.inventories, self.inventory_conflicts = {}, {}
        self.inventory_absent = {group: set() for group in _GROUPS}
        self.consolidation_failed = set()

    def _inventory_conflict(self, group, reason):
        self.inventories.pop(group)
        self.inventory_conflicts[group] = reason
        evidence = self.metadata_provenance[group]["inventory"]
        evidence.update(status="fallback_direct", reason=reason, discarded_absence_claims=len(self.inventory_absent[group]))

    def _read_object(self, parts, limit):
        key = "/".join(parts)
        if key in self.missing:
            raise FileNotFoundError(key)
        if key in self.metadata:
            return self.metadata[key]
        group = parts[1]
        inventory = self.inventories.get(group)
        if (inventory is not None and len(parts) == 4 and parts[-1] == ".zarray"
                and "/".join(parts[1:3]) in self.fields and key not in inventory.sizes
                and parts[2] not in inventory.member_prefixes):
            self.inventory_absent[group].add(key)
            raise FileNotFoundError(f"Absent from complete registered S3 group inventory: {key}")
        try:
            if self.client is None:
                path = self.local_root.joinpath(*parts)
                if not path.resolve().is_relative_to(self.local_root):
                    raise ValueError(f"Local wave object escapes its registered source root: {path}")
                with path.open("rb") as stream:
                    content = stream.read(limit + 1)
                if len(content) > limit:
                    raise ValueError(f"Local wave object exceeds its byte limit: {key}")
            else:
                content = self.client.get(key, limit)
        except FileNotFoundError:
            self.missing.add(key)
            if inventory is not None and key in inventory.sizes:
                self._inventory_conflict(group, f"Listed object returned GET 404: {key}")
            raise
        except FetchError as error:
            if error.classification == "invalid_source":
                raise ValueError(str(error)) from error
            raise
        self.bytes_read[parts[1]] += len(content)
        self.objects[key] = {"bytes": len(content), "sha256": sha256(content).hexdigest()}
        if inventory is not None and inventory.sizes.get(key) != len(content):
            self._inventory_conflict(group, f"Direct object presence or length disagrees with LIST: {key}")
        return content

    def read(self, parts):
        key = "/".join(parts)
        if (len(parts) < 4 or parts[0] != f"{self.shot}.zarr" or "/".join(parts[1:3]) not in self.source_scope):
            raise ValueError(f"Unregistered FAIR-MAST wave object: {key}")
        group, name = parts[1:3]
        if group not in self.active_groups or (group in self.clock_absent and name != "time"):
            raise FileNotFoundError(f"Source group has no registered native clock or is outside this read: {key}")
        member = "/".join(parts[3:])
        metadata = member in {".zarray", ".zattrs"}
        layout = None
        if not metadata:
            layout = self.descriptors.get(parts[1:3])
            if layout is None or not re.fullmatch(r"[0-9]+(?:[./][0-9]+)?", member):
                raise ValueError(f"Invalid FAIR-MAST wave chunk path: {key}")
            counts, separator, _, _ = layout
            index = member.split(separator)
            if len(index) != len(counts) or any(int(i) >= n or i != str(int(i)) for i, n in zip(index, counts)):
                raise ValueError(f"FAIR-MAST chunk path outside native layout: {key}")
        if key in self.consolidated:
            content = self.consolidated[key]
            self.consolidated_used[group].add(f"{name}/{member}")
        else:
            content = self._read_object(parts, MAX_METADATA_BYTES if metadata else MAX_OBJECT_BYTES)
            if metadata:
                self.metadata[key] = content
        if member == ".zarray":
            self.descriptors[parts[1:3]] = _bound_descriptor(content, key)
        if not metadata:
            _check_chunk(content, layout[2], layout[3], key)
        return content

    def _prime_inventory(self, group, consolidated_entries=None, min_absences=0):
        if min_absences:
            if consolidated_entries is None:
                self.metadata_provenance[group]["inventory"] = {"status": "skipped_no_verified_candidate_index"}
                return
            candidates = sum(f"{path.split('/')[1]}/.zarray" not in consolidated_entries for path in self.fields
                             if path.startswith(group + "/"))
            if candidates < min_absences:
                self.metadata_provenance[group]["inventory"] = {"status": "skipped_low_candidate_count", "candidates": candidates}
                return
        try:
            inventory = self.client.list_group(self.shot, group)
            evidence = {"status": "complete", "prefix": inventory.prefix, "objects": len(inventory.sizes),
                        "response_bytes": len(inventory.response), "response_sha256": sha256(inventory.response).hexdigest()}
            prefix = f"{self.shot}.zarr/{group}/"
            mismatch = next((key for key, row in self.objects.items()
                             if key.startswith(prefix) and inventory.sizes.get(key) != row["bytes"]), None)
            missing_metadata = next((path for path in self.source_paths if path.startswith(group + "/")
                                     for member in (".zarray", ".zattrs")
                                     if f"{path.split('/')[1]}/{member}" in (consolidated_entries or ())
                                     and f"{self.shot}.zarr/{path}/{member}" not in inventory.sizes), None)
            if mismatch or missing_metadata:
                reason = f"LIST disagrees with directly read object {mismatch}" if mismatch else (
                    f"LIST omits a member of the verified consolidated index: {missing_metadata}")
                evidence.update(status="fallback_direct", reason=reason)
            else:
                self.inventories[group] = inventory
        except (OSError, HTTPException, ValueError, FetchError) as error:
            evidence = {"status": "fallback_direct", "reason": str(error)}
        self.metadata_provenance[group]["inventory"] = evidence

    def prime(self, consolidated_metadata, group_inventory=False, inventory_groups=None, inventory_min_absences=0):
        shot = f"{self.shot}.zarr"
        inventory_groups = set(_GROUPS if inventory_groups is None else inventory_groups) if group_inventory else set()
        for group in _GROUPS:
            clock = (shot, group, "time", ".zarray")
            provenance = {"strategy": "direct", "clock_descriptor": "/".join(clock)}
            self.metadata_provenance[group] = provenance
            try:
                clock_descriptor = self.read(clock)
            except FileNotFoundError:
                self.clock_absent.add(group)
                provenance["strategy"] = "clock_absent"
                continue
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                provenance["clock_probe_error"] = str(error)
                continue
            if not consolidated_metadata:
                if group in inventory_groups:
                    self._prime_inventory(group, min_absences=inventory_min_absences)
                continue
            index = (shot, group, ".zmetadata")
            try:
                raw = self._read_object(index, _GROUP_METADATA_BYTES)
                index_key = "/".join(index)
                provenance["consolidated_object"] = {"path": index_key, **self.objects[index_key]}
                document = json.loads(raw)
                entries = document["metadata"]
                if document.get("zarr_consolidated_format") != 1 or not isinstance(entries, dict):
                    raise ValueError("Unrecognized group consolidated metadata")
                clock_attrs = self.read((shot, group, "time", ".zattrs"))
                if (entries.get("time/.zarray") != json.loads(clock_descriptor)
                        or entries.get("time/.zattrs") != json.loads(clock_attrs)):
                    raise ValueError("Consolidated clock differs from the direct descriptor or attributes")
                staged = self._consolidate_group(group, entries)
                if not staged:
                    raise ValueError("Consolidated index contains no compatible registered members")
            except (OSError, ValueError, TypeError, KeyError, OverflowError, FetchError) as error:
                provenance.update(strategy="fallback_direct", fallback_reason=str(error))
                if group in inventory_groups:
                    self._prime_inventory(group, min_absences=inventory_min_absences)
                continue
            self.consolidated.update(staged)
            provenance["strategy"] = "consolidated"
            if group in inventory_groups:
                self._prime_inventory(group, entries, inventory_min_absences)

    def _consolidate_group(self, group, entries):
        staged = {}
        shot = f"{self.shot}.zarr"
        for path in self.source_paths:
            archive, name = path.split("/")
            if archive != group or name == "time":
                continue
            spec, attrs = entries.get(f"{name}/.zarray"), entries.get(f"{name}/.zattrs")
            if not isinstance(spec, dict) or not isinstance(attrs, dict):
                continue
            identity = self.fields.get(path)
            if identity is not None and (attrs.get("uda_name") != identity.uda_name or str(attrs.get("shot_id")) != self.shot):
                continue
            descriptor = json.dumps(spec, separators=(",", ":"), sort_keys=True).encode()
            prefix = f"{shot}/{path}"
            try:
                _bound_descriptor(descriptor, f"{prefix}/.zarray")
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
            staged[f"{prefix}/.zarray"] = descriptor
            staged[f"{prefix}/.zattrs"] = json.dumps(attrs, separators=(",", ":"), sort_keys=True).encode()
        return staged

    def fallback_groups(self, audit):
        fallback = {group for group in self.inventory_conflicts if self.inventory_absent[group]}
        for path, field in audit["fields"].items():
            group, name = path.split("/")
            prefix = f"{self.shot}.zarr/{group}"
            if field["status"] == "source_absent" and group in self.clock_absent:
                field.update(status="source_clock_absent", source_time_path=f"{group}/time")
            invalid_array = (field["status"] == "source_invalid" and f"{prefix}/{name}/.zarray" in self.consolidated
                             and field.get("reason") != "No finite values on the native clock")
            invalid_coords = any(f"{prefix}/{key}/.zarray" in self.consolidated for key in field.get("coordinate_issues", {}))
            if invalid_array or invalid_coords:
                fallback.add(group)
                self.consolidation_failed.add(group)
        return fallback

    def use_direct(self, groups):
        for group in groups:
            if group in self.consolidation_failed:
                reason = "consolidated member failed native payload validation"
                self.metadata_provenance[group].update(strategy="fallback_direct", fallback_reason=reason)
                if group in self.inventories:
                    self._inventory_conflict(group, reason)
            self.inventory_absent[group].clear()
        self.active_groups = groups
        self.consolidated = {key: value for key, value in self.consolidated.items()
                             if key.split("/")[1] not in self.consolidation_failed}

    def provenance(self):
        records = {group: {**row, "consolidated_members_read": sorted(self.consolidated_used[group])}
                   for group, row in self.metadata_provenance.items()}
        for group, inventory in self.inventories.items():
            absent = self.inventory_absent[group]
            if absent:
                records[group]["inventory"] = {**records[group]["inventory"], "inferred_absent_objects": sorted(absent),
                                                  "response_zlib_base64": b64encode(compress(inventory.response, 1)).decode("ascii")}
        return records


class WavePath(ObjectPath):
    def __truediv__(self, child):
        return type(self)(self.store, self.parts + tuple(child.split("/")))

    @property
    def parent(self):
        return type(self)(self.store, self.parts[:-1])

    def __str__(self):
        if self.store.local_root is not None:
            return str(self.store.local_root.joinpath(*self.parts))
        return super().__str__()

    def is_file(self):
        if "/".join(self.parts) in self.store.objects and self.parts[-1] not in {".zarray", ".zattrs"}:
            return True
        return super().is_file()


def _members(signals, shot):
    arrays, fields, clocks = {}, [], {}
    for index, signal in enumerate(sorted(signals, key=lambda item: item.path)):
        values, time = np.asarray(signal.values), np.asarray(signal.time)
        if (signal.path not in EXTENDED_WAVE_FIELDS or signal.kind != "wave" or values.dtype.kind not in "fiu"
                or time.dtype.kind not in "fiu" or time.ndim != 1 or values.ndim != len(signal.axes) + 1
                or values.shape[0] != len(time) or not np.isfinite(values).any()):
            raise ValueError(f"Invalid wave signal on its native axes: {shot} {signal.path}")
        prefix = f"field_{index}"
        values_key = f"{prefix}_values"
        arrays[values_key] = values
        if signal.time_path in clocks:
            time_key = clocks[signal.time_path]
            if time.dtype != arrays[time_key].dtype or not np.array_equal(time, arrays[time_key], equal_nan=True):
                raise ValueError(f"Multiple clock payloads share {signal.time_path}: {shot}")
        else:
            time_key = f"clock_{len(clocks)}"
            clocks[signal.time_path] = time_key
            arrays[time_key] = time
        coordinates = {}
        for number, (name, array) in enumerate(sorted(signal.coords.items())):
            if array.dtype.kind not in "fiuSU" or array.shape != values.shape[1:]:
                raise ValueError(f"Invalid wave coordinate: {shot} {signal.path} {name}")
            key = f"{prefix}_coord_{number}"
            arrays[key] = array
            coordinates[name] = key
        fields.append({"key": prefix, "path": signal.path, "role": signal.role, "kind": signal.kind,
                       "unit": signal.unit, "ids_path": signal.ids_path, "time_path": signal.time_path, "axes": signal.axes,
                       "shape": list(values.shape), "values_key": values_key, "time_key": time_key,
                       "coordinate_keys": coordinates, "metadata": signal.metadata})
    return arrays, fields


def _record(local_root, directory, unresolved, shot, digest, client, consolidated_metadata, include_early_fields,
            group_inventory=False, runtime_sha256=None, inventory_groups=None, inventory_min_absences=0):
    objects = WaveObjects(shot, local_root, client, include_early_fields=include_early_fields)
    before = client.requests if client is not None else 0
    pending = _file(unresolved, f"{shot}.json")
    try:
        objects.prime(consolidated_metadata, group_inventory, inventory_groups, inventory_min_absences)
        signals, audit = read_mast_level1_waves(WavePath(objects), shot, source_native=True,
                                               include_early_fields=include_early_fields)
        fallback = objects.fallback_groups(audit)
        if fallback:
            objects.use_direct(fallback)
            retried, retry_audit = read_mast_level1_waves(WavePath(objects), shot, source_native=True,
                                                       include_early_fields=include_early_fields)
            signals = [signal for signal in signals if signal.path.split("/")[0] not in fallback] + retried
            audit["fields"].update({path: field for path, field in retry_audit["fields"].items()
                                    if path.split("/")[0] in fallback})
    except FetchError as error:
        if error.classification not in {"temporary_network", "access_error"}:
            raise
        _atomic_json(pending, {"shot_id": shot, "plan_sha256": digest, "status": error.classification,
                               "reason": str(error), "http_requests": client.requests - before,
                               "source_bytes_by_group": dict(objects.bytes_read)})
        return error.classification
    arrays, fields = _members(signals, shot)
    outcome = "exported" if fields else "no_usable_fields"
    with TemporaryDirectory(prefix=f".{shot}.partial-", dir=directory) as temporary:
        staging = Path(temporary) / shot
        staging.mkdir()
        archive = None
        if arrays:
            path = staging / "native.npz"
            with ZipFile(path, mode="x", compression=ZIP_DEFLATED, compresslevel=1) as bundle:
                for key, array in arrays.items():
                    with bundle.open(f"{key}.npy", "w", force_zip64=True) as stream:
                        np.lib.format.write_array(stream, array, allow_pickle=False)
            archive = {"name": path.name, "bytes": path.stat().st_size, "sha256": _hash_file(path)}
        report = {"shot_id": shot, "plan_sha256": digest, "status": outcome, "archive": archive,
                  "fields": fields, "audit": audit, "source_objects": objects.objects,
                  "source_metadata_provenance": objects.provenance(),
                  "source_missing_objects": sorted(objects.missing), "source_bytes_by_group": dict(objects.bytes_read),
                  "source_read_bytes": sum(objects.bytes_read.values()),
                  "source_read_method": "local" if client is None else "official_s3_https"}
        if client is not None:
            report["http_requests"] = client.requests - before
        if group_inventory:
            report["source_inventory_absent_objects"] = sorted(key for keys in objects.inventory_absent.values() for key in keys)
            report["runtime_code_sha256"] = runtime_sha256 or _hash_file(Path(__file__))
            report["inventory_runtime_options"] = {"groups": list(_GROUPS if inventory_groups is None else inventory_groups),
                                                   "minimum_candidate_absences": inventory_min_absences}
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
        raise ValueError(f"Wave receipt does not match its frozen scope: {path}")
    if "runtime_code_sha256" in receipt:
        runtime = receipt["runtime_code_sha256"]
        if not isinstance(runtime, str) or not re.fullmatch(r"[a-f0-9]{64}", runtime):
            raise ValueError(f"Wave receipt has an invalid runtime code checksum: {path}")
    _verify_inventory_proof(receipt)
    archive = receipt["archive"]
    expected = {"receipt.json"}
    if receipt["status"] == "exported":
        if not receipt["fields"] or archive["name"] != "native.npz":
            raise ValueError(f"Exported wave receipt is incomplete: {path}")
        native = _file(root, archive["name"])
        if _size(native) != archive["bytes"] or (verify_payload and _hash_file(native) != archive["sha256"]):
            raise ValueError(f"Wave payload differs from its receipt: {native}")
        expected.add(archive["name"])
    elif archive is not None or receipt["fields"]:
        raise ValueError(f"Empty wave receipt declares data: {path}")
    if {item.name for item in root.iterdir()} != expected:
        raise ValueError(f"Unexpected wave shot directory inventory: {root}")
    return receipt, sha256(raw).hexdigest()


def load_wave_signals(directory, shot, digest, *, existing_uda_names=(), verify_payload=True):
    """验证归档并恢复用于 1 kHz 对齐的标准单位 Signal。"""
    receipt, _ = read_receipt(directory, shot, digest, verify_payload=verify_payload)
    if not receipt["fields"]:
        return [], receipt
    existing = set(existing_uda_names)
    output, expected, seen = [], set(), set()
    with np.load(_file(_file(directory, shot), "native.npz"), allow_pickle=False) as native:
        for field in receipt["fields"]:
            name = field["path"]
            if name not in EXTENDED_WAVE_FIELDS or name in seen:
                raise ValueError(f"Unregistered or repeated wave field: {shot} {name}")
            seen.add(name)
            metadata, spec = field["metadata"], EXTENDED_WAVE_FIELDS[name]
            keys = {field["values_key"], field["time_key"], *field["coordinate_keys"].values()}
            expected.update(keys)
            if not keys <= set(native.files):
                raise ValueError(f"Wave NPZ lacks registered members: {shot} {name}")
            if spec.uda_name is not None and spec.uda_name in existing:
                continue
            time = native[field["time_key"]]
            values = native[field["values_key"]]
            coords = {axis: native[key] for axis, key in field["coordinate_keys"].items()}
            if (list(values.shape) != field["shape"] or time.shape != values.shape[:1] or time.dtype.kind not in "fiu"
                    or values.dtype.kind not in "fiu" or len(field["axes"]) != values.ndim - 1
                    or metadata["source_uda_name"] != spec.uda_name or metadata["source_shot_id"] != shot
                    or metadata["source_unit_conversion"]["scale"] != spec.scale or field["role"] != spec.role
                    or any(array.dtype.kind not in "fiuSU" or array.shape != values.shape[1:] for array in coords.values())):
                raise ValueError(f"Wave payload differs from its declared field identity: {shot} {name}")
            if spec.scale != 1:
                values = values * spec.scale
            time = np.asarray(time, dtype=np.float64) * metadata["source_time_to_seconds"]
            output.append(Signal(path=name, time=time, values=values, time_path=field["time_path"], unit=spec.unit,
                                 role=spec.role, kind="wave", axes=tuple(field["axes"]), coords=coords,
                                 ids_path=field["ids_path"], metadata=metadata))
        if set(native.files) != expected or len(native.files) != len(expected):
            raise ValueError(f"Unexpected wave NPZ payload inventory: {shot}")
    return output, receipt


def _predecessor_plan(plan, frozen):
    codes = plan["code_sha256"]
    if (plan["format"] != EXTENDED_FORMAT or plan["source"] != HTTPS_ROOT or "group_inventory" not in plan
            or codes["a100_mast_level1_wave_reader.py"] != _PREDECESSOR_WAVE_READER_SHA256):
        raise ValueError("Predecessor resume requires the pinned official extended wave reader and group inventory mode")
    expected = {key: value for key, value in plan.items() if key != "group_inventory"}
    expected["code_sha256"] = {**codes, Path(__file__).name: _PREDECESSOR_EXPORTER_SHA256}
    if frozen != expected:
        raise ValueError("Predecessor frozen plan differs outside the registered exporter implementation")
    return frozen


def _validate_predecessor_receipts(output, directory, selected, digest):
    committed = {path.name for path in directory.iterdir() if path.name.isascii() and path.name.isdecimal()}
    if committed - set(selected):
        raise ValueError(f"Unexpected committed predecessor shots: {sorted(committed - set(selected))[:5]}")
    verified = {shot: read_receipt(directory, shot, digest, verify_payload=True)[1] for shot in selected if shot in committed}
    marker = _file(output, READY)
    if _size(marker) is not None:
        ready = json.loads(marker.read_bytes())
        if (ready.get("format") != EXTENDED_FORMAT or ready.get("plan_sha256") != digest or ready.get("pending") != 0
                or ready.get("requested") != len(selected) or len(verified) != len(selected) or ready.get("receipts") != verified):
            raise ValueError(f"Committed predecessor marker does not match its immutable receipt inventory: {marker}")
    return len(verified)


def run(shot_list, output, *, local_root=None, offset=0, limit=None, workers=8, timeout=30, retries=3, max_new=None,
        consolidated_metadata=False, include_early_fields=False, group_inventory=False, resume_predecessor=False,
        inventory_group=(), inventory_min_absences=0):
    if workers < 1 or timeout <= 0 or retries < 0 or (max_new is not None and max_new < 1):
        raise ValueError("Expected positive concurrency, timeout and optional attempt limit")
    if (not set(inventory_group) <= set(_GROUPS) or type(inventory_min_absences) is not int or inventory_min_absences < 0
            or (not group_inventory and (inventory_group or inventory_min_absences))):
        raise ValueError("Inventory group filters require group inventory and a nonnegative candidate threshold")
    inventory_groups = tuple(sorted(set(inventory_group or _GROUPS)))
    output = output.resolve()
    if local_root is not None:
        if group_inventory:
            raise ValueError("Group inventory applies to the official public S3 source")
        local_root = local_root.resolve()
        if not local_root.is_dir() or output.is_relative_to(local_root):
            raise ValueError("Output must be separate from the source Level 1 archive")
    source_digest, selected = _shot_list(shot_list, offset, limit)
    tools = Path(__file__).parent
    files = (Path(__file__).name, "a100_mast_level1_wave_reader.py", "a100_mast_level1_profiles.py",
             "a100_mast_level1_extra_reader.py", "export_a100_mast_q_from_s3.py")
    archive_format = EXTENDED_FORMAT if include_early_fields else FORMAT
    source_paths = EXTENDED_WAVE_SOURCE_PATHS if include_early_fields else WAVE_SOURCE_PATHS
    plan = {"format": archive_format, "source": str(local_root) if local_root is not None else HTTPS_ROOT,
            "shot_list_sha256": source_digest, "requested_shots": selected, "offset": offset,
            "source_arrays": list(source_paths), "consolidated_metadata": consolidated_metadata,
            "code_sha256": {name: _hash_file(tools / name) for name in files}}
    if group_inventory:
        plan["group_inventory"] = {"format": "complete_strict_list_objects_v2_v1", "max_keys": _LIST_MAX_KEYS,
                                   "max_response_bytes": _LIST_MAX_BYTES, "groups": list(inventory_groups),
                                   "minimum_candidate_absences": inventory_min_absences}
    runtime = plan["code_sha256"][Path(__file__).name]
    if resume_predecessor and (not include_early_fields or not group_inventory or local_root is not None):
        raise ValueError("Predecessor resume requires --include-early-fields and --group-inventory with official S3")
    output.mkdir(parents=True, exist_ok=True)
    with _campaign_lock(output):
        plan_path = _file(output, "plan.json")
        if _size(plan_path) is None:
            if resume_predecessor:
                raise ValueError(f"Predecessor resume requires an existing pinned wave plan: {plan_path}")
            _atomic_json(plan_path, plan)
        else:
            frozen = json.loads(plan_path.read_bytes())
            if resume_predecessor:
                plan = _predecessor_plan(plan, frozen)
            elif frozen != plan:
                raise ValueError(f"Existing wave supplement uses another frozen scope: {output}")
        digest = _digest_json(plan)
        directory, unresolved = (_file(output, name) for name in ("shots", "unresolved"))
        directory.mkdir(exist_ok=True)
        unresolved.mkdir(exist_ok=True)
        if resume_predecessor:
            preserved = _validate_predecessor_receipts(output, directory, selected, digest)
            print(json.dumps({"phase": "wave_predecessor_resume", "plan_sha256": digest, "preserved_receipts": preserved,
                              "runtime_code_sha256": runtime}), flush=True)
        remaining = [shot for shot in selected if not _file(directory, shot).exists()]
        active = remaining if max_new is None else remaining[:max_new]
        thread, clients = local(), []

        def extract(shot):
            if local_root is None and not hasattr(thread, "client"):
                thread.client = (_InventoryS3 if group_inventory else OfficialS3)(timeout, retries)
                clients.append(thread.client)
            return _record(local_root, directory, unresolved, shot, digest, getattr(thread, "client", None),
                           consolidated_metadata, include_early_fields, group_inventory, runtime,
                           inventory_groups, inventory_min_absences)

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
        summary = {"format": archive_format, "plan_sha256": digest, "requested": len(selected), "pending": pending}
        if not pending:
            counts, receipts, source_bytes = Counter(), {}, Counter()
            archive_bytes = 0
            for shot in selected:
                receipt, receipt_sha = read_receipt(directory, shot, digest, verify_payload=True)
                receipts[shot] = receipt_sha
                counts.update(field["path"] for field in receipt["fields"])
                source_bytes.update(receipt["source_bytes_by_group"])
                if receipt["archive"] is not None:
                    archive_bytes += receipt["archive"]["bytes"]
            summary.update(receipts=receipts, field_shots=dict(counts), source_bytes_by_group=dict(source_bytes),
                           source_read_bytes=sum(source_bytes.values()), archive_bytes=archive_bytes)
            marker = _file(output, READY)
            if _size(marker) is None:
                _atomic_json(marker, summary)
            elif json.loads(marker.read_bytes()) != summary:
                raise ValueError(f"Wave campaign marker differs from verified shot receipts: {marker}")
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
    parser.add_argument("--consolidated-metadata", action="store_true", help="Use verified per-group Zarr metadata to reduce object GETs")
    parser.add_argument("--include-early-fields", action="store_true", help="Use the v2 early AMM, ABM and ANB field scope")
    parser.add_argument("--group-inventory", action="store_true", help="Skip absent descriptors only from validated complete S3 group listings")
    parser.add_argument("--inventory-group", choices=_GROUPS, action="append", default=[], help="Limit inventory to selected source groups")
    parser.add_argument("--inventory-min-absences", type=int, default=0,
                        help="List only when a verified consolidated index omits at least this many registered descriptors")
    parser.add_argument("--resume-predecessor", action="store_true", help="Resume the exact pinned v2 plan without rewriting existing receipts")
    args = parser.parse_args()
    result = run(**vars(args))
    print(json.dumps(result), flush=True)
    raise SystemExit(int(bool(set(result["outcomes"]) & {"temporary_network", "access_error"})))


if __name__ == "__main__":
    main()
