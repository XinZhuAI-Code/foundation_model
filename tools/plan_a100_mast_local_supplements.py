"""盘点冻结 MAST 炮号的本地 Level 1 目录并定位待核补源。"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from os import name as os_name, scandir
from pathlib import Path, PurePosixPath, PureWindowsPath
from time import monotonic

from a100_mast_level1_diagnostic_reader import DIAGNOSTIC_FIELDS, _RADIAL
from a100_mast_level1_extra_reader import EFM_EXTRA_FIELDS, EFM_ROTATION_CANDIDATES, EFM_SCALAR_FIELDS, TIME_SCALES
from a100_mast_level1_wave_reader import EXTENDED_WAVE_FIELDS
from export_a100_mast_efm_supplement import _shot_list
from export_a100_mast_q_from_s3 import HTTPS_ROOT
from radialize_a100_corpus_batches import _atomic_json, _digest_json


INVENTORY_FORMAT = "mast_level1_local_directory_inventory_v1"
PLAN_FORMAT = "mast_level1_local_verification_plan_v1"
REQUEST_FORMAT = "mast_level1_local_metadata_probe_request_v1"
RESPONSE_FORMAT = "mast_level1_local_metadata_probe_response_v1"
_GROUPS = ("amc", "amm", "abm", "anb")
_MAX_INDEX_BYTES = 2 * 1024 * 1024
_MAX_CONTROL_BYTES = 32 * 1024 * 1024
_FORMATS = {
    "mast_level1_wave_supplement_v1": ("wave", "WAVE_SUPPLEMENT_READY.json"),
    "mast_level1_wave_supplement_v2": ("wave", "WAVE_SUPPLEMENT_READY.json"),
    "mast_level1_diagnostic_supplement_v1": ("diagnostic", "DIAGNOSTIC_SUPPLEMENT_READY.json"),
    "mast_level1_efm_supplement_v1": ("efm", "EFM_SUPPLEMENT_READY.json"),
}
_REGISTRY = {
    "wave": {path: (spec.uda_name, path) for path, spec in EXTENDED_WAVE_FIELDS.items()},
    "diagnostic": {path: (spec.uda_name, spec.path) for path, spec in DIAGNOSTIC_FIELDS.items()},
    "efm": {**{f"efm/{name}": (spec.uda_name, f"equilibrium/{spec.quantity}")
              for name, spec in {**EFM_EXTRA_FIELDS, **EFM_ROTATION_CANDIDATES}.items()},
            **{f"efm/{name}": (spec[0], f"equilibrium/{spec[1]}") for name, spec in EFM_SCALAR_FIELDS.items()}},
}
_GAP_STATES = {"source_absent", "source_clock_absent", "source_invalid"}


def _json(path, limit=_MAX_INDEX_BYTES):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Metadata exceeds the permitted size: {path}")
    return json.loads(data)


def _source_path(value):
    windows = PureWindowsPath(value)
    return windows if windows.is_absolute() else PurePosixPath(value)


def _group_metadata(store, group):
    base = store / group
    clock = base / "time"
    descriptor = clock / ".zarray"
    result = {"clock_descriptor": str(descriptor), "source_group": str(base), "fields": {}}
    try:
        shape = _json(descriptor)
        attrs = _json(clock / ".zattrs")
    except FileNotFoundError:
        return {**result, "status": "native_clock_metadata_absent"}
    except (OSError, ValueError, TypeError) as error:
        return {**result, "status": "native_clock_metadata_invalid", "reason": str(error)}
    if (not isinstance(shape, dict) or not isinstance(attrs, dict) or shape.get("zarr_format") != 2
            or not isinstance(shape.get("shape"), list) or len(shape["shape"]) != 1
            or type(shape["shape"][0]) is not int or shape["shape"][0] <= 0 or attrs.get("_ARRAY_DIMENSIONS") != ["time"]
            or str(attrs.get("units") or "").strip().casefold() not in TIME_SCALES):
        return {**result, "status": "native_clock_metadata_invalid", "reason": "Unexpected registered time layout"}
    result.update(clock_shape=shape["shape"], clock_unit=attrs.get("units"))
    registered = {path.split("/")[1]: spec for path, spec in EXTENDED_WAVE_FIELDS.items() if path.startswith(f"{group}/")}
    index_path = base / ".zmetadata"
    try:
        index = _json(index_path)
        entries = index["metadata"]
        if (index.get("zarr_consolidated_format") != 1 or not isinstance(entries, dict) or entries.get("time/.zarray") != shape
                or entries.get("time/.zattrs") != attrs):
            raise ValueError("Indexed clock differs from direct metadata")
    except (OSError, ValueError, TypeError, KeyError) as error:
        result.update(status="clock_verified_group_index_unavailable", reason=str(error))
        try:
            with scandir(base) as members:
                result["registered_field_directories"] = sorted(entry.name for entry in members
                                                                  if entry.name in registered and entry.is_dir(follow_symlinks=False))
        except OSError as dir_error:
            result["directory_scan_error"] = str(dir_error)
        return result
    result.update(status="clock_verified_group_index", group_index=str(index_path))
    for name, spec in registered.items():
        metadata = entries.get(f"{name}/.zattrs")
        array = entries.get(f"{name}/.zarray")
        if not isinstance(metadata, dict) or not isinstance(array, dict):
            continue
        if (metadata.get("uda_name") != spec.uda_name or str(metadata.get("shot_id")) != store.stem
                or "time" not in (metadata.get("_ARRAY_DIMENSIONS") or ())):
            continue
        result["fields"][name] = {"shape": array.get("shape"), "axes": metadata.get("_ARRAY_DIMENSIONS"),
                                  "unit": metadata.get("units"), "source_uda_name": spec.uda_name}
    return result


def _sample(store_paths):
    return [{"store": path, "groups": {group: _group_metadata(Path(path), group) for group in _GROUPS}} for path in store_paths]


def inventory(shot_list, source_roots, *, metadata_sample=0, workers=8):
    if metadata_sample < 0 or workers < 1:
        raise ValueError("Expected a nonnegative sample size and positive concurrency")
    shot_list = Path(shot_list).resolve()
    scope_sha, shots = _shot_list(shot_list, 0, None)
    registered = set(shots)
    roots, stores = [], defaultdict(list)
    visited = set()
    started = monotonic()
    for candidate in source_roots:
        root = Path(candidate).resolve()
        if root in visited or not root.is_dir():
            raise ValueError(f"Repeated or missing Level 1 source root: {root}")
        visited.add(root)
        start = monotonic()
        present = set()
        with scandir(root) as children:
            for child in children:
                name = child.name
                shot = name.removesuffix(".zarr")
                if shot == name or not shot.isascii() or not shot.isdecimal() or not child.is_dir(follow_symlinks=False):
                    continue
                present.add(shot)
                if shot in registered:
                    stores[shot].append(str(root / name))
        roots.append({"path": str(root), "numeric_shot_directories": len(present), "frozen_intersection": len(present & registered),
                      "elapsed_s": round(monotonic() - start, 3)})
    ordered = [shot for shot in shots if shot in stores]
    report = {"format": INVENTORY_FORMAT, "shot_list": str(shot_list), "shot_list_sha256": scope_sha,
              "requested_shots": len(shots), "roots": roots, "directory_scan_elapsed_s": round(monotonic() - started, 3),
              "local_shots": len(ordered), "multiple_source_shots": sum(len(paths) > 1 for paths in stores.values()),
              "directories": {shot: stores[shot] for shot in ordered},
              "missing_shots": [shot for shot in shots if shot not in stores]}
    if metadata_sample and ordered:
        count = min(metadata_sample, len(ordered))
        selected = [ordered[i * len(ordered) // count] for i in range(count)]
        start = monotonic()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            samples = dict(zip(selected, pool.map(_sample, (stores[shot] for shot in selected)), strict=True))
        group_counts, field_counts = Counter(), Counter()
        for results in samples.values():
            for entry in results:
                for group, row in entry["groups"].items():
                    group_counts[f"{group}:{row['status']}"] += 1
                    field_counts.update(f"{group}/{name}" for name in row["fields"])
        seconds = monotonic() - start
        report["metadata_sample"] = {"shots": samples, "workers": workers, "elapsed_s": round(seconds, 3),
                                     "estimated_full_scan_s": round(seconds * len(ordered) / count, 1),
                                     "group_status_counts": dict(group_counts), "indexed_field_counts": dict(field_counts)}
    return report


@dataclass(frozen=True)
class Campaign:
    root: Path
    family: str
    digest: str
    shots: frozenset[str]
    marker: dict | None
    marker_sha: str | None
    source: str
    fields: frozenset[str]
    plan_file_sha: str

    def receipt(self, shot):
        path = self.root / "shots" / shot / "receipt.json"
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            if self.marker is not None:
                raise ValueError(f"Completed public campaign has no shot receipt: {path}") from None
            pending = self.root / "unresolved" / f"{shot}.json"
            if pending.is_file():
                row = _json(pending)
                if (row.get("shot_id") != shot or row.get("plan_sha256") != self.digest
                        or row.get("status") not in {"temporary_network", "access_error"}):
                    raise ValueError(f"Invalid unresolved public receipt: {pending}")
                return None, str(pending), row["status"], None
            return None, str(path), "receipt_pending", None
        if len(raw) > _MAX_INDEX_BYTES:
            raise ValueError(f"Oversized public receipt: {path}")
        receipt_sha = sha256(raw).hexdigest()
        if self.marker is not None and receipt_sha != self.marker["receipts"][shot]:
            raise ValueError(f"Public receipt digest differs from its READY marker: {path}")
        row = json.loads(raw)
        fields = row.get("fields")
        archive = row.get("archive")
        if (row.get("shot_id") != shot or row.get("plan_sha256") != self.digest or not isinstance(fields, list)
                or row.get("status") not in {"exported", "no_usable_fields"}
                or (row["status"] == "exported" and (not fields or not isinstance(archive, dict)
                    or archive.get("name") != "native.npz" or not isinstance(archive.get("bytes"), int)
                    or archive["bytes"] <= 0 or not _is_digest(archive.get("sha256"))))
                or (row["status"] == "no_usable_fields" and (fields or archive is not None))):
            raise ValueError(f"Invalid public shot receipt: {path}")
        if not isinstance(row.get("audit", {}).get("fields"), dict):
            raise ValueError(f"Public receipt lacks field audit: {path}")
        return row, str(path), row["status"], receipt_sha


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _campaigns(roots, frozen, frozen_sha, *, local_sources=None):
    result = defaultdict(list)
    seen = set()
    frozen_set = set(frozen)
    for candidate in roots:
        root = Path(candidate).resolve()
        if root in seen:
            raise ValueError(f"Repeated public campaign: {root}")
        seen.add(root)
        raw_plan = (root / "plan.json").read_bytes()
        if len(raw_plan) > _MAX_CONTROL_BYTES:
            raise ValueError(f"Oversized campaign plan: {root}")
        plan = json.loads(raw_plan)
        scope = plan.get("requested_shots")
        source = plan.get("source")
        valid_source = (source == HTTPS_ROOT if local_sources is None else isinstance(source, str)
                        and _source_path(source) in local_sources)
        if (not valid_source or plan.get("format") not in _FORMATS or not isinstance(scope, list)
                or not scope or any(not isinstance(shot, str) or shot not in frozen_set for shot in scope)
                or len(scope) != len(set(scope))):
            raise ValueError(f"Invalid public campaign source, format or shot scope: {root}")
        family, ready_name = _FORMATS[plan["format"]]
        digest = _digest_json(plan)
        marker_path = root / ready_name
        raw_marker = marker_path.read_bytes() if marker_path.is_file() else None
        if raw_marker is not None and len(raw_marker) > _MAX_CONTROL_BYTES:
            raise ValueError(f"Oversized campaign READY marker: {marker_path}")
        marker = json.loads(raw_marker) if raw_marker is not None else None
        if marker is not None and (marker.get("format") != plan["format"] or marker.get("plan_sha256") != digest
                                   or marker.get("requested") != len(scope) or marker.get("pending") != 0
                                   or set(marker.get("receipts", {})) != set(scope)
                                   or any(not _is_digest(value) for value in marker["receipts"].values())):
            raise ValueError(f"Invalid public campaign READY marker: {marker_path}")
        if plan.get("shot_list_sha256") == frozen_sha:
            offset = plan.get("offset")
            if type(offset) is not int or offset < 0 or frozen[offset:offset + len(scope)] != scope:
                raise ValueError(f"Public campaign partition does not match frozen shot order: {root}")
        fields = frozenset(_REGISTRY[family]).intersection(plan.get("source_arrays", _REGISTRY[family]))
        result[family].append(Campaign(root, family, digest, frozenset(scope), marker,
                                       sha256(raw_marker).hexdigest() if raw_marker is not None else None, source, fields,
                                       sha256(raw_plan).hexdigest()))
    return result


def _public_field_outcomes(receipt, registry):
    available, observed = set(), {}
    for field in receipt["fields"]:
        metadata = field.get("metadata", {})
        path = metadata.get("source_path")
        if path in registry:
            uda, _ = registry[path]
            if metadata.get("source_uda_name") != uda:
                raise ValueError(f"Public field source identity differs from the registered UDA: {path}")
            available.add(path)
    for path, audit in receipt["audit"]["fields"].items():
        if path not in registry:
            continue
        if audit.get("source_uda_name") != registry[path][0]:
            raise ValueError(f"Public field audit has conflicting UDA identity: {path}")
        observed[path] = audit.get("status"), audit.get("reason")
    return available, observed


def _ledger(campaigns, shot, registry):
    available, observed, pending_fields, rows = defaultdict(list), defaultdict(list), defaultdict(list), []
    for campaign in campaigns:
        if shot not in campaign.shots:
            continue
        receipt, path, state, digest = campaign.receipt(shot)
        index = len(rows)
        rows.append({"path": path, "status": state, "plan_sha256": campaign.digest, "receipt_sha256": digest,
                     "source": campaign.source})
        if receipt is None:
            for field in campaign.fields:
                pending_fields[field].append(index)
            continue
        if receipt["archive"] is not None:
            rows[-1]["archive_sha256"] = receipt["archive"]["sha256"]
        fields, audit = _public_field_outcomes(receipt, registry)
        for field in fields:
            available[field].append(index)
        for field, (status, reason) in audit.items():
            observed[field].append({"receipt_index": index, "status": status, **({"reason": reason} if reason else {})})
    return available, observed, pending_fields, rows


def _evidence(shot, stores, field, family, samples):
    by_store = {entry["store"]: entry["groups"] for entry in samples.get(shot, [])}
    group, name = field.split("/")
    result = []
    for index, store in enumerate(stores):
        sample = by_store.get(store, {}).get(group, {}) if family == "wave" else {}
        if sample.get("status") == "native_clock_metadata_absent":
            continue
        mode = "group_index_candidate" if name in sample.get("fields", {}) else "directory_candidate"
        result.append({"store_index": index, "status": mode})
    return result


def _direct_descriptor(path, cache):
    if path not in cache:
        data, attrs = _json(path / ".zarray"), _json(path / ".zattrs")
        if not isinstance(data, dict) or not isinstance(attrs, dict):
            raise ValueError(f"Invalid native descriptor object: {path}")
        dims, shape = attrs.get("_ARRAY_DIMENSIONS"), data.get("shape")
        if (data.get("zarr_format") != 2 or not isinstance(shape, list) or not isinstance(dims, list)
                or len(shape) != len(dims) or any(type(size) is not int or size <= 0 for size in shape)):
            raise ValueError(f"Invalid native descriptor or dimensions: {path}")
        cache[path] = data, attrs
    return cache[path]


def _probe_field(store, field, uda, family, shot, cache):
    base = Path(store)
    group, name = field.split("/")
    path = base / group / name
    descriptor = str(path / ".zarray")
    try:
        data, attrs = _direct_descriptor(path, cache)
        if attrs.get("uda_name") != uda or str(attrs.get("shot_id")) != shot:
            raise ValueError(f"Source identity does not match registered UDA and shot: {path}")
        dims, shape = attrs["_ARRAY_DIMENSIONS"], data["shape"]
        clocks = [dim for dim in dims if isinstance(dim, str) and (dim == "time" or (family == "efm" and dim.startswith("time_")))]
        if len(clocks) != 1 or not all(isinstance(dim, str) and dim.isidentifier() for dim in clocks):
            raise ValueError(f"Unregistered or ambiguous native clock: {path}")
        clock = base / group / clocks[0]
        time, time_attrs = _direct_descriptor(clock, cache)
        if (time_attrs["_ARRAY_DIMENSIONS"] != clocks or time["shape"] != [shape[dims.index(clocks[0])]]
                or str(time_attrs.get("units") or "").strip().casefold() not in TIME_SCALES):
            raise ValueError(f"Clock descriptor does not match field shape or time units: {clock}")
        unit = "".join(str(attrs.get("units") or "").casefold().split())
        if family == "wave":
            spec = EXTENDED_WAVE_FIELDS[field]
            spatial = [dim for dim in dims if dim != clocks[0]]
            expected = [spec.channel_axis] if spec.channel_axis is not None else []
            if spatial != expected or unit != spec.source_unit:
                raise ValueError(f"Wave field does not match its registered channel axis or units: {path}")
        coordinate = None
        if family == "diagnostic":
            radial_name, radial_axis, radial_uda = _RADIAL[group]
            if dims != ["time", radial_axis] or unit not in DIAGNOSTIC_FIELDS[field].units:
                raise ValueError(f"Diagnostic field does not match its registered source axes or units: {path}")
            coordinate = base / group / radial_name
            radial, rad_attrs = _direct_descriptor(coordinate, cache)
            expected_shape = shape if radial_uda is not None else [shape[dims.index(radial_axis)]]
            expected_axes = ["time", radial_axis] if radial_uda is not None else [radial_axis]
            if (radial["shape"] != expected_shape or rad_attrs["_ARRAY_DIMENSIONS"] != expected_axes
                    or rad_attrs.get("uda_name") != radial_uda or str(rad_attrs.get("units") or "").strip() != "m"
                    or (radial_uda is not None and str(rad_attrs.get("shot_id")) != shot)):
                raise ValueError(f"Radius descriptor does not match measured values: {coordinate}")
        elif family == "efm" and name in EFM_SCALAR_FIELDS:
            if len(dims) != 1 or unit not in EFM_SCALAR_FIELDS[name][2]:
                raise ValueError(f"EFM scalar does not match its registered source axes or units: {path}")
        elif family == "efm":
            spec = EFM_EXTRA_FIELDS.get(name) or EFM_ROTATION_CANDIDATES[name]
            axes = [axis for axis in dims if axis in {"psi_norm", "normalizedpsi"}]
            if len(dims) != 2 or len(axes) != 1 or unit not in spec.source_units:
                raise ValueError(f"Unregistered EFM radial coordinate: {path}")
            coordinate = base / group / axes[0]
            radial, rad_attrs = _direct_descriptor(coordinate, cache)
            if radial["shape"] != [shape[dims.index(axes[0])]] or rad_attrs["_ARRAY_DIMENSIONS"] != axes:
                raise ValueError(f"Normalized flux descriptor differs from profile shape: {coordinate}")
    except FileNotFoundError as error:
        return {"status": "local_metadata_absent", "descriptor": descriptor, "reason": str(error)}
    except (OSError, ValueError, TypeError, KeyError) as error:
        return {"status": "local_metadata_invalid", "descriptor": descriptor, "reason": str(error)}
    result = {"status": "local_metadata_verified", "descriptor": descriptor, "clock_descriptor": str(clock / ".zarray"),
              "shape": shape, "axes": dims, "source_unit": attrs.get("units")}
    if coordinate is not None:
        result["radial_descriptor"] = str(coordinate / ".zarray")
    return result


def verification_plan(inventory_path, public_roots, *, shot_list=None, local_campaign_roots=(), baseline_uda=None,
                      probe_limit=0, workers=8):
    if probe_limit < 0 or workers < 1:
        raise ValueError("Expected nonnegative probe limit and positive concurrency")
    inventory_path = Path(inventory_path).resolve()
    local = _json(inventory_path, _MAX_CONTROL_BYTES)
    if local.get("format") != INVENTORY_FORMAT:
        raise ValueError(f"Unexpected local directory inventory: {inventory_path}")
    frozen_sha, frozen = _shot_list(Path(shot_list if shot_list is not None else local["shot_list"]), 0, None)
    directories = local["directories"]
    if (local["shot_list_sha256"] != frozen_sha or set(directories).intersection(local["missing_shots"])
            or set(directories).union(local["missing_shots"]) != set(frozen)):
        raise ValueError(f"Local inventory no longer matches its frozen shot list: {inventory_path}")
    origins = _campaigns(public_roots, frozen, frozen_sha)
    local_sources = {_source_path(root["path"]) for root in local["roots"]}
    local_origins = _campaigns(local_campaign_roots, frozen, frozen_sha, local_sources=local_sources)
    baseline = baseline_uda or {}
    sampled = local.get("metadata_sample", {}).get("shots", {})
    families, counts, reconciliation, probe_order = {}, {}, {}, []
    for family, registry in _REGISTRY.items():
        planned, full, summary = {}, {}, Counter()
        for shot in frozen:
            stores = directories.get(shot, [])
            lexical = [_source_path(store) for store in stores]
            if (len(stores) != len(set(stores))
                    or any(not store.is_absolute() or store.name != f"{shot}.zarr"
                           or store.parent not in local_sources for store in lexical)):
                raise ValueError(f"Invalid local source store for MAST:{shot}")
            available, seen, pending, receipts = _ledger(origins[family], shot, registry)
            local_available, local_seen, local_pending, local_receipts = _ledger(local_origins[family], shot, registry)
            states = {row["status"] for row in receipts}
            public_state = ("no_scope" if not receipts else "pending" if any(row["receipt_sha256"] is None for row in receipts)
                            else "closed")
            summary[f"public_{public_state}_shots"] += 1
            for status in sorted(states.intersection({"temporary_network", "access_error", "receipt_pending"})):
                summary[status] += 1
            row = {"local_directory_count": len(stores), "public_state": public_state,
                   "public_delivered_fields": len(available), "local_delivered_fields": len(local_available)}
            if receipts:
                row["public_receipts"] = receipts
            if local_receipts:
                row["local_receipts"] = local_receipts
            full[shot] = row
            fields = {}
            baseline_names = set(baseline.get(shot, ())) if family != "efm" else set()
            known_duplicate = set()
            for field in sorted(set(seen).union(local_available)):
                observations = seen.get(field, [])
                uda, target = registry[field]
                states = {row["status"] for row in observations}
                if field in available:
                    summary["already_public_fields"] += 1
                    continue
                if (uda is not None and uda in baseline_names) or "existing_source_lineage" in states:
                    summary["same_source_fields"] += 1
                    known_duplicate.add(field)
                    continue
                if field in local_available:
                    disposition = ("local_verified_public_pending" if field in pending or not receipts else
                                   "local_verified_public_gap" if observations else "local_verified_public_scope_omitted")
                    row.setdefault("local_only_fields", {})[field] = {
                        "disposition": disposition, "local_receipt_indexes": local_available[field], "source_uda_name": uda,
                        "public_outcomes": observations,
                    }
                    summary[disposition] += 1
                    continue
                if field in pending:
                    summary["deferred_public_campaign_fields"] += 1
                    continue
                if not states.intersection(_GAP_STATES) or "all_zero" in states:
                    summary["other_terminal_or_unregistered_fields"] += 1
                    continue
                if not stores:
                    row.setdefault("public_gap_no_local_directory", []).append(field)
                    summary["public_gap_no_local_directory_fields"] += 1
                    continue
                evidence = _evidence(shot, stores, field, family, sampled)
                tried_stores = {_source_path(local_receipts[observation["receipt_index"]]["source"]) / f"{shot}.zarr"
                                for observation in local_seen.get(field, [])
                                if observation["status"] in _GAP_STATES.union({"all_zero", "existing_source_lineage"})}
                active_stores = {_source_path(local_receipts[index]["source"]) / f"{shot}.zarr"
                                 for index in local_pending.get(field, [])}
                evidence = [source for source in evidence if lexical[source["store_index"]] not in tried_stores | active_stores]
                if not evidence:
                    reason = ("local_receipt_pending" if active_stores else "local_receipt_already_checked" if tried_stores
                              else "sampled_local_clock_absent")
                    row.setdefault(reason, []).append(field)
                    summary[f"{reason}_fields"] += 1
                    continue
                fields[field] = {"source_uda_name": uda, "target_path": target, "public_outcomes": observations,
                                 "local_evidence": evidence}
            if known_duplicate:
                row["same_source_fields"] = sorted(known_duplicate)
            if fields:
                planned[shot] = {"local_stores": stores, "public_receipts": receipts, "fields": fields}
                probe_order.append(shot)
        families[family] = planned
        counts[family] = summary
        reconciliation[family] = full
    probe_shots = list(dict.fromkeys(probe_order))[:probe_limit]
    if os_name != "nt" and any(isinstance(_source_path(store), PureWindowsPath) for shot in probe_shots for store in directories[shot]):
        raise ValueError("Run Windows source metadata probes on Windows using the compact request")

    def probe(shot):
        cache = {}
        for family, planned in families.items():
            if shot not in planned:
                continue
            row = planned[shot]
            for field, candidate in row["fields"].items():
                for evidence in candidate["local_evidence"]:
                    store = row["local_stores"][evidence["store_index"]]
                    evidence.update(_probe_field(store, field, candidate["source_uda_name"], family, shot, cache))

    started = monotonic()
    if probe_shots:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(probe, probe_shots))
    result = {}
    for family, planned in families.items():
        summary = counts[family]
        for shot in list(planned):
            fields = planned[shot]["fields"]
            for field in list(fields):
                states = {evidence["status"] for evidence in fields[field]["local_evidence"]}
                if states <= {"local_metadata_absent", "local_metadata_invalid"}:
                    summary["local_probe_excluded_fields"] += 1
                    reconciliation[family][shot].setdefault("local_probe_excluded", {})[field] = fields[field]["local_evidence"]
                    del fields[field]
                elif "local_metadata_verified" in states:
                    summary["local_metadata_verified_fields"] += 1
            if fields:
                reconciliation[family][shot]["needs_local_field_verification"] = sorted(fields)
            if not fields:
                del planned[shot]
        result[family] = {"shot_ids": list(planned), "shots": planned, "summary": dict(summary),
                          "candidate_fields": sum(len(row["fields"]) for row in planned.values())}
    def campaign_evidence(by_family):
        return [{"path": str(campaign.root), "family": family, "source": campaign.source, "plan_sha256": campaign.digest,
                 "plan_file_sha256": campaign.plan_file_sha, "ready_sha256": campaign.marker_sha,
                 "planned_shots": len(campaign.shots)}
                for family, campaigns in by_family.items() for campaign in campaigns]

    identity = {"frozen_shot_list_sha256": frozen_sha,
                "local_inventory_sha256": sha256(inventory_path.read_bytes()).hexdigest(),
                "baseline_uda_sha256": _digest_json(baseline) if baseline else None,
                "public_campaigns": campaign_evidence(origins), "local_campaigns": campaign_evidence(local_origins)}
    snapshot = sha256(_digest_json(identity).encode())
    for family, rows in reconciliation.items():
        for shot, row in rows.items():
            if row.get("public_receipts") or row.get("local_receipts"):
                evidence = [family, shot, row.get("public_receipts", []), row.get("local_receipts", [])]
                snapshot.update(_digest_json(evidence).encode())
    return {"format": PLAN_FORMAT, **identity, "source_snapshot_sha256": snapshot.hexdigest(),
            "frozen_shots": len(frozen), "local_inventory": str(inventory_path),
            "local_metadata_probe": {"shots": probe_shots, "elapsed_s": round(monotonic() - started, 3)},
            "families": result, "reconciliation": reconciliation}


def build_probe_request(report, report_sha, *, limit=None):
    if not _is_digest(report_sha) or (limit is not None and limit < 1):
        raise ValueError("Expected the immutable report SHA and an optional positive shot limit")
    shots = {}
    for family, data in report["families"].items():
        for shot, row in data["shots"].items():
            target = shots.setdefault(shot, {"local_stores": row["local_stores"], "families": {}})
            if target["local_stores"] != row["local_stores"]:
                raise ValueError(f"Local store order differs across families: MAST:{shot}")
            target["families"][family] = {field: [evidence["store_index"] for evidence in candidate["local_evidence"]]
                                          for field, candidate in row["fields"].items()}
    selected = sorted(shots, key=int)[:limit]
    return {"format": REQUEST_FORMAT, "frozen_shot_list_sha256": report["frozen_shot_list_sha256"],
            "local_inventory_sha256": report["local_inventory_sha256"], "report_sha256": report_sha,
            "source_snapshot_sha256": report["source_snapshot_sha256"], "registry_sha256": _digest_json(_REGISTRY),
            "candidate_shots": len(shots), "requested_shots": selected, "shots": {shot: shots[shot] for shot in selected}}


def _probe_store(shot, store, requests, cached):
    cache, groups, result = {}, {}, {}
    wave_group_counts = Counter(field.split("/")[0] for field in requests.get("wave", []))
    for family, fields in requests.items():
        result[family] = family_fields = {}
        for field in fields:
            group, name = field.split("/")
            if family == "wave" and (group in cached or wave_group_counts[group] > 1):
                if group not in groups:
                    groups[group] = cached.get(group) or _group_metadata(Path(store), group)
                evidence = groups[group]
                if evidence["status"] == "native_clock_metadata_absent":
                    family_fields[field] = {"status": "local_clock_metadata_absent",
                                            "clock_descriptor": evidence["clock_descriptor"]}
                    continue
                if name in evidence["fields"]:
                    family_fields[field] = {"status": "local_group_index_candidate", "inventory_sample": group in cached,
                                            "group_index": evidence["group_index"],
                                            "clock_descriptor": evidence["clock_descriptor"], **evidence["fields"][name]}
                    continue
            family_fields[field] = _probe_field(store, field, _REGISTRY[family][field][0], family, shot, cache)
    return result


def offline_probe(inventory_path, request_path, *, offset=0, limit=None, workers=8):
    if offset < 0 or workers < 1 or (limit is not None and limit < 1):
        raise ValueError("Expected nonnegative offset, positive concurrency and optional positive limit")
    inventory_path, request_path = Path(inventory_path), Path(request_path)
    inventory_raw, request_raw = inventory_path.read_bytes(), request_path.read_bytes()
    local, request = json.loads(inventory_raw), json.loads(request_raw)
    inventory_sha = sha256(inventory_raw).hexdigest()
    if (local.get("format") != INVENTORY_FORMAT or request.get("format") != REQUEST_FORMAT
            or request.get("local_inventory_sha256") != inventory_sha
            or request.get("frozen_shot_list_sha256") != local.get("shot_list_sha256")
            or request.get("registry_sha256") != _digest_json(_REGISTRY)
            or not _is_digest(request.get("report_sha256")) or not _is_digest(request.get("source_snapshot_sha256"))):
        raise ValueError("Probe request does not match the frozen local inventory and field registry")
    scope, rows = request["requested_shots"], request["shots"]
    if len(scope) != len(set(scope)) or set(scope) != set(rows) or offset > len(scope):
        raise ValueError("Invalid compact metadata probe shot scope")
    root_set = {_source_path(root["path"]) for root in local["roots"]}
    sampled = local.get("metadata_sample", {}).get("shots", {})
    selected = scope[offset:None if limit is None else offset + limit]
    inputs = []
    for shot in selected:
        entry = rows[shot]
        stores = entry["local_stores"]
        if (not isinstance(shot, str) or not shot.isascii() or not shot.isdecimal()
                or stores != local["directories"].get(shot) or not entry["families"]):
            raise ValueError(f"Probe request uses a different local store or invalid shot: {shot}")
        scopes = defaultdict(lambda: defaultdict(list))
        for family, fields in entry["families"].items():
            if family not in _REGISTRY or not isinstance(fields, dict) or not fields:
                raise ValueError(f"Unexpected probe family or fields: {shot} {family}")
            for field, indexes in fields.items():
                if (field not in _REGISTRY[family] or not isinstance(indexes, list) or not indexes
                        or any(type(index) is not int or not 0 <= index < len(stores) for index in indexes)
                        or len(indexes) != len(set(indexes))):
                    raise ValueError(f"Unexpected probe field or source indexes: {shot} {field}")
                for index in indexes:
                    scopes[index][family].append(field)
        cached = {row["store"]: row["groups"] for row in sampled.get(shot, [])}
        for index, requests in scopes.items():
            store = stores[index]
            path = _source_path(store)
            if (not path.is_absolute() or path.parent not in root_set or path.name != f"{shot}.zarr"
                    or (isinstance(path, PureWindowsPath) and os_name != "nt")):
                raise ValueError(f"Run metadata probes on the host with the registered source store: {store}")
            inputs.append((shot, store, requests, cached.get(store, {})))

    def probe(item):
        shot, store, requests, cached = item
        return shot, store, _probe_store(shot, store, requests, cached)

    roots = {}
    started = monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for shot, store, result in pool.map(probe, inputs):
            root = str(_source_path(store).parent)
            rows_for_root = roots.setdefault(root, {"shots": {}, "counts": Counter(), "candidate_shots": []})
            rows_for_root["shots"][shot] = {"store": store, "families": result}
            statuses = [value["status"] for family in result.values() for value in family.values()]
            rows_for_root["counts"].update(statuses)
            if {"local_metadata_verified", "local_group_index_candidate"}.intersection(statuses):
                rows_for_root["candidate_shots"].append(shot)
    return {"format": RESPONSE_FORMAT, "request_sha256": sha256(request_raw).hexdigest(),
            **{key: request[key] for key in ("frozen_shot_list_sha256", "local_inventory_sha256", "report_sha256",
                                             "source_snapshot_sha256", "registry_sha256")},
            "requested_shots": len(scope), "probed_shots": selected, "offset": offset,
            "elapsed_s": round(monotonic() - started, 3), "source_roots": roots}


def verify_probe_response(report_path, request_path, response_path):
    """在 GPFS 校验回传元数据响应的来源绑定和精确请求范围。"""
    report_raw, request_raw, response_raw = (Path(path).read_bytes() for path in (report_path, request_path, response_path))
    report, request, response = map(json.loads, (report_raw, request_raw, response_raw))
    report_sha, request_sha = sha256(report_raw).hexdigest(), sha256(request_raw).hexdigest()
    expected_request = build_probe_request(report, report_sha, limit=len(request["requested_shots"]) or None)
    if report.get("format") != PLAN_FORMAT or request != expected_request or response.get("format") != RESPONSE_FORMAT:
        raise ValueError("Probe request or response does not match the immutable reconciliation report")
    keys = ("frozen_shot_list_sha256", "local_inventory_sha256", "report_sha256", "source_snapshot_sha256", "registry_sha256")
    if response.get("request_sha256") != request_sha or any(response.get(key) != request[key] for key in keys):
        raise ValueError("Probe response SHA binding differs from its request")
    scope, selected = request["requested_shots"], response["probed_shots"]
    offset = response["offset"]
    if (type(offset) is not int or not 0 <= offset <= len(scope) or response["requested_shots"] != len(scope)
            or selected != scope[offset:offset + len(selected)]):
        raise ValueError("Probe response has a different selected shot scope")
    expected = set()
    for shot in selected:
        entry = request["shots"][shot]
        for family, fields in entry["families"].items():
            for field, indexes in fields.items():
                expected.update((entry["local_stores"][index], shot, family, field) for index in indexes)
    actual, positive = set(), {"local_metadata_verified", "local_group_index_candidate"}
    statuses = positive | {"local_metadata_absent", "local_metadata_invalid", "local_clock_metadata_absent"}
    for root, group in response["source_roots"].items():
        counts, candidate_shots = Counter(), []
        for shot, row in group["shots"].items():
            store = _source_path(row["store"])
            if store.parent != _source_path(root) or store.name != f"{shot}.zarr":
                raise ValueError(f"Probe response returned an unrelated local store: {store}")
            found = set()
            for family, fields in row["families"].items():
                for field, evidence in fields.items():
                    record = row["store"], shot, family, field
                    state = evidence.get("status")
                    if record not in expected or record in actual or state not in statuses:
                        raise ValueError(f"Probe response returned an unexpected candidate or state: {record}")
                    actual.add(record)
                    found.add(state)
                    counts[state] += 1
            if positive.intersection(found):
                candidate_shots.append(shot)
        if group["counts"] != dict(counts) or group["candidate_shots"] != candidate_shots:
            raise ValueError(f"Probe response summary differs from its field evidence: {root}")
    if actual != expected:
        raise ValueError("Probe response omitted requested local source fields")
    return {"response_sha256": sha256(response_raw).hexdigest(), "source_snapshot_sha256": request["source_snapshot_sha256"],
            "probed_shots": len(selected), "field_store_checks": len(actual)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    census = subparsers.add_parser("inventory")
    census.add_argument("--shot-list", type=Path, required=True)
    census.add_argument("--source-root", type=Path, action="append", required=True)
    census.add_argument("--metadata-sample", type=int, default=0)
    census.add_argument("--workers", type=int, default=8)
    census.add_argument("--output", type=Path, required=True)
    plan = subparsers.add_parser("plan")
    plan.add_argument("--inventory", type=Path, required=True)
    plan.add_argument("--shot-list", type=Path, help="Mounted copy of the frozen list with the same SHA-256")
    plan.add_argument("--public-campaign", type=Path, action="append", required=True)
    plan.add_argument("--local-campaign", type=Path, action="append", default=[])
    plan.add_argument("--baseline-uda", type=Path, help="Optional shot ID to usable TokaMark source UDA names JSON")
    plan.add_argument("--probe-limit", type=int, default=0, help="Maximum candidate shots to probe for direct metadata, no arrays")
    plan.add_argument("--workers", type=int, default=8)
    plan.add_argument("--shot-lists-dir", type=Path, help="New directory for wave/diagnostic/EFM candidate shot lists")
    plan.add_argument("--probe-request", type=Path, help="New compact request for offline local metadata verification")
    plan.add_argument("--request-limit", type=int, help="Optional maximum number of candidate shots in the request")
    plan.add_argument("--output", type=Path, required=True)
    probe = subparsers.add_parser("probe")
    probe.add_argument("--inventory", type=Path, required=True)
    probe.add_argument("--request", type=Path, required=True)
    probe.add_argument("--offset", type=int, default=0)
    probe.add_argument("--limit", type=int)
    probe.add_argument("--workers", type=int, default=8)
    probe.add_argument("--output", type=Path, required=True)
    verify = subparsers.add_parser("verify-probe")
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--request", type=Path, required=True)
    verify.add_argument("--response", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "verify-probe":
        print(json.dumps(verify_probe_response(args.report, args.request, args.response), sort_keys=True), flush=True)
        return
    if args.output.exists():
        raise FileExistsError(f"Use a new output path: {args.output}")
    if args.action == "inventory":
        report = inventory(args.shot_list, args.source_root, metadata_sample=args.metadata_sample, workers=args.workers)
        summary = {key: value for key, value in report.items() if key not in {"directories", "missing_shots", "metadata_sample"}}
        if "metadata_sample" in report:
            summary["metadata_sample"] = {key: value for key, value in report["metadata_sample"].items()
                                          if key not in {"shots", "indexed_field_counts"}}
    elif args.action == "plan":
        if args.shot_lists_dir is not None and args.shot_lists_dir.exists():
            raise FileExistsError(f"Use a new shot-list directory: {args.shot_lists_dir}")
        if args.probe_request is not None and (args.probe_request.exists() or args.probe_request.resolve() == args.output.resolve()):
            raise FileExistsError(f"Use a separate new request path: {args.probe_request}")
        if args.request_limit is not None and (args.probe_request is None or args.request_limit < 1):
            raise ValueError("A positive --request-limit applies to an explicit --probe-request")
        baseline = _json(args.baseline_uda, _MAX_CONTROL_BYTES) if args.baseline_uda is not None else None
        if baseline is not None and (not isinstance(baseline, dict) or any(
            not shot.isascii() or not shot.isdecimal() or not isinstance(udas, list)
            or any(not isinstance(uda, str) or not uda for uda in udas) for shot, udas in baseline.items()
        )):
            raise ValueError("Baseline UDA evidence must map numeric shot IDs to lists of source names")
        report = verification_plan(args.inventory, args.public_campaign, shot_list=args.shot_list,
                                   local_campaign_roots=args.local_campaign,
                                   baseline_uda=baseline, probe_limit=args.probe_limit, workers=args.workers)
        summary = {"format": report["format"], "frozen_shots": report["frozen_shots"],
                   "local_metadata_probe": report["local_metadata_probe"],
                   "families": {family: {"candidate_shots": len(data["shot_ids"]), "candidate_fields": data["candidate_fields"],
                                          **data["summary"]} for family, data in report["families"].items()}}
    else:
        report = offline_probe(args.inventory, args.request, offset=args.offset, limit=args.limit, workers=args.workers)
        summary = {"format": report["format"], "request_sha256": report["request_sha256"],
                   "probed_shots": len(report["probed_shots"]), "elapsed_s": report["elapsed_s"],
                   "source_roots": {root: {"candidate_shots": len(data["candidate_shots"]), "counts": data["counts"]}
                                    for root, data in report["source_roots"].items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(args.output, report)
    if args.action == "plan" and args.probe_request is not None:
        request = build_probe_request(report, sha256(args.output.read_bytes()).hexdigest(), limit=args.request_limit)
        args.probe_request.parent.mkdir(parents=True, exist_ok=True)
        _atomic_json(args.probe_request, request)
        summary["probe_request"] = {"path": str(args.probe_request.resolve()), "shots": len(request["requested_shots"]),
                                    "source_snapshot_sha256": request["source_snapshot_sha256"]}
    if args.action == "plan" and args.shot_lists_dir is not None:
        args.shot_lists_dir.mkdir(parents=True)
        for family, data in report["families"].items():
            (args.shot_lists_dir / f"{family}.shots.txt").write_text("".join(f"MAST:{shot}\n" for shot in data["shot_ids"]),
                                                                    encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
