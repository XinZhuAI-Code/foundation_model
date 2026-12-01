"""从已核对的本地元数据回传冻结 MAST Level 1 补源导出范围。"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from a100_mast_level1_extra_reader import TIME_SCALES
import export_a100_mast_diagnostic_supplement as diagnostic
import export_a100_mast_efm_supplement as efm
import export_a100_mast_wave_supplement as wave
from mirror_a100_train_view import _file, _safe_name
from plan_a100_mast_local_supplements import (_FORMATS, _REGISTRY, _direct_descriptor, _probe_field, _source_path,
                                             verify_probe_response)
from prepare_a100_data import write_json
from radialize_a100_corpus_batches import _digest_json


FORMAT = "mast_level1_local_raw_export_plan_v1"
READY = "LOCAL_RAW_EXPORT_PLAN_READY.json"
COVERAGE_FORMAT = "mast_level1_source_coverage_v1"
COVERAGE_READY = "MAST_LEVEL1_SOURCES_READY.json"
_FAMILIES = {
    "wave": ("tools/export_a100_mast_wave_supplement.py", wave.EXTENDED_FORMAT, wave.READY, wave.read_receipt,
             ("--consolidated-metadata", "--include-early-fields")),
    "diagnostic": ("tools/export_a100_mast_diagnostic_supplement.py", diagnostic.FORMAT, diagnostic.READY,
                   diagnostic.read_receipt, ()),
    "efm": ("tools/export_a100_mast_efm_supplement.py", efm.FORMAT, efm.READY, efm.read_receipt, ()),
}
_BINDING = ("frozen_shot_list_sha256", "local_inventory_sha256", "report_sha256", "source_snapshot_sha256", "registry_sha256")
_METADATA_ABSENT = {"local_metadata_absent", "local_metadata_invalid", "local_clock_metadata_absent"}
_RAW_ABSENT = {"source_absent", "source_clock_absent", "source_invalid", "all_zero"}
_LEGACY_FFPRIME = {"source_path": "efm/ffprime", "uda_name": "EFM_FFPRIME", "source_unit": "m^2-T^2-rad/",
                   "axes": ["time", "normalizedpsi"],
                   "witnesses": {"fpsi_c": "EFM_F(PSI)_(C)", "psi_axis": "EFM_PSI_AXIS", "psi_boundary": "EFM_PSI_BOUNDARY"},
                   "payload_validation": "same-shot signed derivative closure on the original EFM time and flux axes"}
_LEGACY_FFPRIME_SHA = _digest_json(_LEGACY_FFPRIME)


def _response_entries(response):
    for root in response["source_roots"].values():
        for shot, row in root["shots"].items():
            for family, fields in row["families"].items():
                for field, evidence in fields.items():
                    yield (shot, family, field, row["store"]), evidence


def _validated_probe_evidence(report_path, request_path, responses, request_sha):
    evidence, receipts = {}, []
    for source in responses:
        path = Path(source).resolve()
        verified = verify_probe_response(report_path, request_path, path)
        raw = path.read_bytes()
        response = json.loads(raw)
        if sha256(raw).hexdigest() != verified["response_sha256"] or response["request_sha256"] != request_sha:
            raise ValueError(f"Metadata probe response changed during verification: {path}")
        receipt_index = len(receipts)
        receipts.append({"path": str(path), **verified})
        for key, row in _response_entries(response):
            if key in evidence:
                previous = evidence[key]["metadata"]
                if previous == row:
                    continue
                if row["status"] == "local_group_index_candidate" and previous["status"] != "local_group_index_candidate":
                    continue
                legacy_upgrade = (previous["status"] == "local_metadata_invalid" and row["status"] == "local_metadata_verified"
                                  and _ambiguous_ffprime(key[2], previous.get("reason"))
                                  and row.get("validation_registry_sha256") == _LEGACY_FFPRIME_SHA)
                access_retry = (_metadata_access_error(previous)
                                and response.get("direct_probe_base_response_sha256")
                                == receipts[evidence[key]["response_index"]]["response_sha256"])
                old_after_upgrade = (row["status"] == "local_metadata_invalid" and previous["status"] == "local_metadata_verified"
                                     and _ambiguous_ffprime(key[2], row.get("reason"))
                                     and previous.get("validation_registry_sha256") == _LEGACY_FFPRIME_SHA)
                if old_after_upgrade:
                    continue
                if not (legacy_upgrade or access_retry) and (previous["status"] != "local_group_index_candidate" or row["status"] == "local_group_index_candidate"):
                    raise ValueError(f"Conflicting local metadata probe responses: {key}")
            evidence[key] = {"response_index": receipt_index, "metadata": row}
    return evidence, receipts


def _check_direct_evidence(store, family, field, evidence):
    path = _source_path(store)
    group, name = field.split("/")
    descriptor = _source_path(evidence["descriptor"])
    clock = _source_path(evidence["clock_descriptor"])
    if (descriptor != path / group / name / ".zarray" or clock.parent.parent != path / group or clock.name != ".zarray"
            or not (clock.parent.name == "time" or family == "efm" and clock.parent.name.startswith("time_"))):
        raise ValueError(f"Direct metadata evidence points outside its registered field and clock: {store}/{field}")
    if "radial_descriptor" in evidence:
        radial = _source_path(evidence["radial_descriptor"])
        if radial.parent.parent != path / group or radial.name != ".zarray":
            raise ValueError(f"Direct metadata evidence points outside its registered radial coordinates: {store}/{field}")


def _ambiguous_ffprime(field, reason):
    message = (reason or "").casefold()
    return field == "efm/ffprime" and ("unregistered efm radial coordinate" in message or "unexpected native units" in message
                                       or "source units" in message)


def _access_error(reason):
    message = (reason or "").casefold()
    if message.startswith(("[errno 2]", "[errno 20]", "[winerror 2]", "[winerror 3]")):
        return False
    return message.startswith(("[errno ", "[winerror ")) or "access is denied" in message or "permission denied" in message


def _metadata_access_error(evidence):
    return evidence["status"] == "local_metadata_invalid" and _access_error(evidence.get("reason"))


def _metadata_status(field, evidence):
    if evidence["status"] == "local_metadata_invalid" and _ambiguous_ffprime(field, evidence.get("reason")):
        return "local_unit_ambiguous"
    if _metadata_access_error(evidence):
        return "local_metadata_access_unresolved"
    return evidence["status"]


def _legacy_ffprime_metadata(shot, store, reader_sha):
    group = Path(store) / "efm"
    cache = {}
    path = group / "ffprime"
    data, attrs = _direct_descriptor(path, cache)
    shape = data["shape"]
    if (attrs.get("uda_name") != _LEGACY_FFPRIME["uda_name"] or str(attrs.get("shot_id")) != shot
            or attrs.get("units") != _LEGACY_FFPRIME["source_unit"] or attrs.get("_ARRAY_DIMENSIONS") != _LEGACY_FFPRIME["axes"]):
        raise ValueError("Local field does not have the exact registered legacy FFprime unit, shot and axes")
    time, time_attrs = _direct_descriptor(group / "time", cache)
    radius, radius_attrs = _direct_descriptor(group / "normalizedpsi", cache)
    if (time["shape"] != [shape[0]] or time_attrs.get("_ARRAY_DIMENSIONS") != ["time"]
            or str(time_attrs.get("units") or "").strip().casefold() not in TIME_SCALES
            or radius["shape"] != [shape[1]] or radius_attrs.get("_ARRAY_DIMENSIONS") != ["normalizedpsi"]
            or str(radius_attrs.get("units") or "").strip() not in {"", "1"}):
        raise ValueError("Legacy FFprime clock or normalized flux descriptor differs from its array")
    witnesses = {}
    for name, uda in _LEGACY_FFPRIME["witnesses"].items():
        witness = group / name
        spec, info = _direct_descriptor(witness, cache)
        profile = name == "fpsi_c"
        unit = "".join(str(info.get("units") or "").casefold().split())
        if (info.get("uda_name") != uda or str(info.get("shot_id")) != shot
                or spec["shape"] != (shape if profile else [shape[0]])
                or info.get("_ARRAY_DIMENSIONS") != (_LEGACY_FFPRIME["axes"] if profile else ["time"])
                or unit not in ({"t-m", "t*m", "t·m", "tm"} if profile else {"wb/rad", "wb/radian"})):
            raise ValueError(f"Legacy FFprime native witness differs in source identity, shape, axes or units: {witness}")
        witnesses[name] = str(witness / ".zarray")
    return {"status": "local_metadata_verified", "descriptor": str(path / ".zarray"),
            "clock_descriptor": str(group / "time" / ".zarray"), "radial_descriptor": str(group / "normalizedpsi" / ".zarray"),
            "shape": shape, "axes": _LEGACY_FFPRIME["axes"], "source_unit": attrs["units"],
            "legacy_witness_descriptors": witnesses, "legacy_reader_sha256": reader_sha,
            "validation_registry_sha256": _LEGACY_FFPRIME_SHA, "requires_native_payload_closure": True}


def _read_probe_revision(inventory_path, request_path, response_path, output, workers):
    if workers < 1:
        raise ValueError("Expected positive metadata probe concurrency")
    inventory_raw, request_raw, response_raw = (Path(path).read_bytes() for path in (inventory_path, request_path, response_path))
    inventory, request, response = map(json.loads, (inventory_raw, request_raw, response_raw))
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new local metadata probe response: {output}")
    if (request["local_inventory_sha256"] != sha256(inventory_raw).hexdigest()
            or response["request_sha256"] != sha256(request_raw).hexdigest()
            or any(response[key] != request[key] for key in _BINDING)):
        raise ValueError("Local probe input does not match the original inventory and request")
    return inventory, request, response, response_raw, output


def _write_revised_response(response, output):
    for root in response["source_roots"].values():
        counts, candidates = Counter(), []
        for shot, row in root["shots"].items():
            statuses = [item["status"] for fields in row["families"].values() for item in fields.values()]
            counts.update(statuses)
            if {"local_metadata_verified", "local_group_index_candidate"}.intersection(statuses):
                candidates.append(shot)
        root["counts"], root["candidate_shots"] = dict(counts), candidates
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as work:
        temp = Path(work) / output.name
        write_json(temp, response)
        temp.rename(output)
    return sha256(output.read_bytes()).hexdigest()


def _check_revision_entry(inventory, request, shot, store, family, field):
    row = request["shots"][shot]
    stores = row["local_stores"]
    if (stores != inventory["directories"].get(shot) or store not in stores
            or stores.index(store) not in row["families"][family][field]):
        raise ValueError(f"Probe revision field is outside the frozen local request: MAST:{shot} {field}")


def probe_direct(inventory_path, request_path, response_path, output, *, workers=8):
    inventory, request, response, raw, output = _read_probe_revision(inventory_path, request_path, response_path, output, workers)
    by_store = defaultdict(list)
    for (shot, family, field, store), evidence in _response_entries(response):
        if evidence["status"] == "local_group_index_candidate" or _metadata_access_error(evidence):
            _check_revision_entry(inventory, request, shot, store, family, field)
            by_store[(shot, store)].append((family, field, evidence))

    def inspect(item):
        (shot, store), fields = item
        cache = {}
        return [(old, _probe_field(store, field, _REGISTRY[family][field][0], family, shot, cache))
                for family, field, old in fields]

    counts = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for replacements in pool.map(inspect, by_store.items()):
            for old, new in replacements:
                old.clear()
                old.update(new)
                counts["local_metadata_access_unresolved" if _metadata_access_error(new) else new["status"]] += 1
    response["direct_probe_base_response_sha256"] = sha256(raw).hexdigest()
    return {"output": str(output), "response_sha256": _write_revised_response(response, output), "direct_checks": dict(counts)}


def probe_legacy_ffprime(inventory_path, request_path, response_path, output, *, workers=8):
    inventory, request, response, response_raw, output = _read_probe_revision(inventory_path, request_path, response_path, output, workers)
    reader = Path(efm.__file__).with_name("a100_mast_level1_extra_reader.py")
    reader_raw = reader.read_bytes()
    if _LEGACY_FFPRIME["source_unit"].encode() not in reader_raw:
        raise ValueError("Install the legacy FFprime closure-enabled reader before preparing its raw scope")
    reader_sha = sha256(reader_raw).hexdigest()
    tasks = []
    for root in response["source_roots"].values():
        for shot, row in root["shots"].items():
            field = row["families"].get("efm", {}).get("efm/ffprime")
            if not field or field["status"] != "local_metadata_invalid" or not _ambiguous_ffprime("efm/ffprime", field.get("reason")):
                continue
            _check_revision_entry(inventory, request, shot, row["store"], "efm", "efm/ffprime")
            tasks.append((shot, row["store"], field))

    def inspect(item):
        shot, store, field = item
        try:
            return field, _legacy_ffprime_metadata(shot, store, reader_sha)
        except (OSError, ValueError, TypeError, KeyError) as error:
            return field, {**field, "legacy_ffprime_probe_reason": str(error), "validation_registry_sha256": _LEGACY_FFPRIME_SHA}

    verified = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for old, new in pool.map(inspect, tasks):
            old.clear()
            old.update(new)
            verified += new["status"] == "local_metadata_verified"
    response.update(base_response_sha256=sha256(response_raw).hexdigest(), validation_registry_sha256=_LEGACY_FFPRIME_SHA,
                    legacy_reader_sha256=reader_sha)
    return {"output": str(output), "metadata_verified": verified, "still_ambiguous": len(tasks) - verified,
            "validation_registry_sha256": _LEGACY_FFPRIME_SHA, "legacy_reader_sha256": reader_sha,
            "response_sha256": _write_revised_response(response, output)}


def _target_states(request, evidence):
    groups, deferred = defaultdict(lambda: defaultdict(list)), []
    pending_states = {"local_unit_ambiguous": "unit_review_required", "not_probed": "not_probed",
                      "local_group_index_candidate": "direct_probe_required", "local_metadata_access_unresolved": "local_access_review_required"}
    for shot in request["requested_shots"]:
        entry = request["shots"][shot]
        stores = entry["local_stores"]
        for family, fields in sorted(entry["families"].items()):
            remaining = {}
            for field, indexes in sorted(fields.items()):
                options = []
                for index in indexes:
                    store = stores[index]
                    proof = evidence.get((shot, family, field, store))
                    status = _metadata_status(field, proof["metadata"]) if proof is not None else "not_probed"
                    if status == "local_metadata_verified":
                        _check_direct_evidence(store, family, field, proof["metadata"])
                    options.append({"store": store, "store_index": index, "status": status,
                                    **({"probe": proof} if proof is not None else {})})
                verified = [option for option in options if option["status"] == "local_metadata_verified"]
                uda, target = _REGISTRY[family][field]
                record = {"source_path": field, "source_uda_name": uda, "target_path": target, "local_options": options}
                if verified:
                    remaining[field] = (record, verified)
                    continue
                statuses = {option["status"] for option in options}
                state = next((pending_states[status] for status in pending_states if status in statuses), "local_metadata_unavailable")
                deferred.append({"shot_id": shot, "family": family, "state": state, **record})
            while remaining:
                count = Counter(option["store_index"] for _, options in remaining.values() for option in options)
                selected = min(count, key=lambda index: (-count[index], index))
                store = stores[selected]
                group = str(_source_path(store).parent), family
                covered = [field for field, (_, options) in remaining.items()
                           if any(option["store_index"] == selected for option in options)]
                for field in covered:
                    record, _ = remaining.pop(field)
                    groups[group][shot].append({**record, "selected_store": store})
    return groups, deferred


def prepare(report_path, request_path, responses, output):
    report_path, request_path, output = (Path(path).resolve() for path in (report_path, request_path, output))
    if output.exists():
        raise FileExistsError(f"Use a new raw export plan directory: {output}")
    request_raw = request_path.read_bytes()
    request = json.loads(request_raw)
    request_sha = sha256(request_raw).hexdigest()
    if request["report_sha256"] != sha256(report_path.read_bytes()).hexdigest() or not responses:
        raise ValueError("Expected the original reconciliation report and at least one metadata probe response")
    evidence, receipts = _validated_probe_evidence(report_path, request_path, responses, request_sha)
    groups, deferred = _target_states(request, evidence)
    identity = {key: request[key] for key in _BINDING}
    plan = {"format": FORMAT, **identity, "request_sha256": request_sha, "report_path": str(report_path),
            "request_path": str(request_path), "probe_responses": receipts, "groups": {}, "unscheduled_fields": deferred,
            "candidate_shots": request["candidate_shots"], "request_shots": len(request["requested_shots"]),
            "scheduled_fields": sum(len(fields) for shots in groups.values() for fields in shots.values())}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary) / "plan"
        (stage / "lists").mkdir(parents=True)
        for (source_root, family), rows in sorted(groups.items()):
            script, raw_format, ready_name, _, flags = _FAMILIES[family]
            group_id = f"{family}-{sha256(source_root.encode()).hexdigest()[:12]}"
            list_name = f"lists/{group_id}.shots.txt"
            export_dir = f"exports/{group_id}"
            ids = sorted(rows, key=int)
            raw = "".join(f"MAST:{shot}\n" for shot in ids).encode()
            (stage / list_name).write_bytes(raw)
            plan["groups"][group_id] = {"family": family, "source_root": source_root, "format": raw_format,
                                         "ready_marker": ready_name, "shot_list": list_name, "shot_list_sha256": sha256(raw).hexdigest(),
                                         "requested_shots": ids, "fields_by_shot": {shot: rows[shot] for shot in ids},
                                         "exporter": script, "export_dir": export_dir,
                                         "arguments": ["--shot-list", list_name, "--output", export_dir, "--local-root", source_root, *flags]}
        write_json(stage / "plan.json", plan)
        marker = {"format": FORMAT, "plan_sha256": sha256((stage / "plan.json").read_bytes()).hexdigest(),
                  "request_sha256": request_sha, "source_snapshot_sha256": request["source_snapshot_sha256"],
                  "groups": len(groups), "scheduled_fields": plan["scheduled_fields"],
                  "unscheduled_fields": len(deferred)}
        write_json(stage / READY, marker)
        stage.rename(output)
    return {**marker, "output": str(output), "unscheduled_states": dict(Counter(row["state"] for row in deferred))}


def _read_gate(root):
    raw = _file(root, "plan.json").read_bytes()
    plan = json.loads(raw)
    marker = json.loads(_file(root, READY).read_bytes())
    if (plan.get("format") != FORMAT or marker.get("format") != FORMAT or marker.get("plan_sha256") != sha256(raw).hexdigest()
            or any(marker.get(key) != plan.get(key) for key in ("request_sha256", "source_snapshot_sha256", "scheduled_fields"))
            or marker["groups"] != len(plan["groups"]) or marker["unscheduled_fields"] != len(plan["unscheduled_fields"])):
        raise ValueError(f"Unverified raw export launch plan: {root}")
    return plan, marker


def _efm_payload_proof(receipt, directory):
    if receipt["archive"] is None:
        return {}
    shot = receipt["shot_id"]
    archive = directory / shot / receipt["archive"]["name"]
    proofs, members = {}, set()
    with np.load(archive, allow_pickle=False) as native:
        for field in receipt["fields"]:
            key = field["key"]
            axes = tuple(field["axes"])
            names = [f"{key}_values", f"{key}_time"]
            if axes == ("psi_norm",):
                names.append(f"{key}_psi_norm")
            members.update(names)
            arrays = [native[name] for name in names]
            values, time = arrays[:2]
            if (values.dtype.kind not in "fiu" or list(values.shape) != field["shape"] or time.shape != values.shape[:1]
                    or not np.isfinite(values).any() or not np.isfinite(time).all() or np.any(np.diff(time) <= 0)
                    or (len(arrays) == 3 and (arrays[2].shape != values.shape[1:] or not np.isfinite(arrays[2]).all()
                                            or np.any(np.diff(arrays[2]) <= 0)))
                    or (len(arrays) == 2 and (axes or values.ndim != 1))):
                raise ValueError(f"Invalid original EFM field arrays: MAST:{shot} {field['path']}")
            metadata = field["metadata"]
            source = metadata["source_path"]
            if source == "efm/ffprime" and metadata.get("source_unit") == _LEGACY_FFPRIME["source_unit"]:
                evidence = metadata.get("native_unit_evidence", {})
                scale = evidence.get("signed_scale_range") or []
                if (evidence.get("method") != "same_shot_signed_flux_f_squared_interval_closure_v1"
                        or evidence.get("source_unit") != _LEGACY_FFPRIME["source_unit"]
                        or evidence.get("resolved_native_unit") != "T-rad" or field["unit"] != "T-rad"
                        or evidence.get("numeric_scale") != 1 or evidence.get("checked_frames", 0) < 3
                        or set(evidence.get("source_paths", ())) != {f"efm/{name}" for name in _LEGACY_FFPRIME["witnesses"]}
                        or not 0 <= evidence.get("max_relative_l2_error", np.inf) <= 0.01
                        or len(scale) != 2 or not 0.99 <= scale[0] <= scale[1] <= 1.01):
                    raise ValueError(f"Legacy FFprime has no admitted signed closure evidence: MAST:{shot}")
            digest = sha256()
            for array in arrays:
                digest.update(_digest_json([array.dtype.str, list(array.shape)]).encode())
                digest.update(array.tobytes(order="C"))
            proofs[source] = digest.hexdigest()
        if set(native.files) != members or len(native.files) != len(members):
            raise ValueError(f"Unexpected EFM archive members: {archive}")
    return proofs


def _receipt_evidence(family, receipt, actual_sha, directory):
    native_hashes = _efm_payload_proof(receipt, directory) if family == "efm" else {}
    found = {}
    for field in receipt["fields"]:
        metadata = field["metadata"]
        source = metadata.get("source_path")
        spec = _REGISTRY[family].get(source)
        if source in found or spec is None or metadata.get("source_uda_name") != spec[0] or str(metadata.get("source_shot_id")) != receipt["shot_id"]:
            raise ValueError(f"Invalid or duplicate native source field on MAST:{receipt['shot_id']}: {source}")
        found[source] = {"source_uda_name": spec[0], "source_shot_id": receipt["shot_id"],
                         **({"native_array_sha256": native_hashes[source]} if source in native_hashes else {})}
    return {"receipt_sha256": actual_sha, "archive_sha256": receipt["archive"]["sha256"] if receipt["archive"] else None,
            "delivered": found, "audit": receipt["audit"]["fields"]}


def _verify_group(plan_root, group, export_root, *, include_evidence=False):
    family = group["family"]
    _, expected_format, ready_name, read_receipt, _ = _FAMILIES[family]
    shot_list = _file(plan_root, str(_safe_name(group["shot_list"])))
    expected = group["requested_shots"]
    shot_bytes = shot_list.read_bytes()
    if (sha256(shot_bytes).hexdigest() != group["shot_list_sha256"] or not expected
            or shot_bytes != "".join(f"MAST:{shot}\n" for shot in expected).encode()
            or group["ready_marker"] != ready_name or group["format"] != expected_format
            or set(group["fields_by_shot"]) != set(expected)):
        raise ValueError(f"Unverified raw shot list or group scope: {shot_list}")
    plan_path = export_root / "plan.json"
    if not plan_path.is_file():
        return {"state": "not_started", "export_root": str(export_root)}
    raw_plan = plan_path.read_bytes()
    plan = json.loads(raw_plan)
    if (plan.get("format") != expected_format or _source_path(plan.get("source", "")) != _source_path(group["source_root"])
            or plan.get("requested_shots") != expected or plan.get("shot_list_sha256") != group["shot_list_sha256"]
            or plan.get("offset") != 0):
        raise ValueError(f"Exporter plan differs from the frozen local scope: {plan_path}")
    reader_checks = {option["probe"]["metadata"]["legacy_reader_sha256"] for targets in group["fields_by_shot"].values()
                     for target in targets for option in target["local_options"]
                     if option["store"] == target["selected_store"] and "legacy_reader_sha256" in option.get("probe", {}).get("metadata", {})}
    if reader_checks and reader_checks != {plan.get("code_sha256", {}).get("a100_mast_level1_extra_reader.py")}:
        raise ValueError(f"Exporter plan does not use the bound legacy FFprime closure reader: {plan_path}")
    digest = _digest_json(plan)
    ready_path = export_root / ready_name
    if not ready_path.is_file():
        return {"state": "running_or_unresolved", "export_root": str(export_root), "plan_sha256": digest}
    raw_ready = ready_path.read_bytes()
    ready = json.loads(raw_ready)
    if (ready.get("format") != expected_format or ready.get("plan_sha256") != digest or ready.get("pending") != 0
            or ready.get("requested") != len(expected) or set(ready.get("receipts", {})) != set(expected)):
        raise ValueError(f"Exporter READY does not cover the exact frozen local scope: {ready_path}")
    missing, delivered, by_shot = [], 0, {}
    for shot in expected:
        receipt, actual_sha = read_receipt(export_root / "shots", shot, digest, verify_payload=True)
        if ready["receipts"][shot] != actual_sha:
            raise ValueError(f"Exporter READY receipt hash differs for MAST:{shot}")
        evidence = _receipt_evidence(family, receipt, actual_sha, export_root / "shots")
        found = evidence["delivered"]
        if include_evidence:
            by_shot[shot] = evidence
        for target in group["fields_by_shot"][shot]:
            source, uda = target["source_path"], target["source_uda_name"]
            metadata = found.get(source)
            if metadata is not None:
                if metadata.get("source_uda_name") != uda or str(metadata.get("source_shot_id")) != shot:
                    raise ValueError(f"Exporter delivered a different source identity on MAST:{shot}: {source}")
                delivered += 1
            else:
                audit = receipt["audit"]["fields"].get(source, {})
                missing.append({"shot_id": shot, "source_path": source, "source_uda_name": uda,
                                "status": audit.get("status", "not_audited"), "reason": audit.get("reason")})
    result = {"state": "published_missing_targets" if missing else "targets_verified", "export_root": str(export_root),
              "plan_sha256": digest, "plan_file_sha256": sha256(raw_plan).hexdigest(),
              "ready_sha256": sha256(raw_ready).hexdigest(), "delivered_fields": delivered,
              "planned_shots": len(expected), "missing_fields": missing}
    if include_evidence:
        result["shot_evidence"] = by_shot
    return result


def _verify_groups(root, plan, export_roots, *, include_evidence=False):
    export_roots = export_roots or {}
    if set(export_roots) - plan["groups"].keys():
        raise ValueError("Unexpected export group override")
    results = {}
    for name, group in plan["groups"].items():
        output = Path(export_roots[name]).resolve() if name in export_roots else _file(root, str(_safe_name(group["export_dir"])))
        results[name] = _verify_group(root, group, output, include_evidence=include_evidence)
    return results


def verify(plan_root, export_roots=None):
    root = Path(plan_root).resolve()
    plan, marker = _read_gate(root)
    results = _verify_groups(root, plan, export_roots)
    scheduled_verified = all(row["state"] == "targets_verified" for row in results.values())
    outside_request = plan["candidate_shots"] - plan["request_shots"]
    return {"plan_sha256": marker["plan_sha256"], "source_snapshot_sha256": plan["source_snapshot_sha256"],
            "groups": results, "all_scheduled_targets_verified": scheduled_verified,
            "all_requested_fields_verified": scheduled_verified and not plan["unscheduled_fields"],
            "unscheduled_fields": len(plan["unscheduled_fields"]), "candidate_shots_outside_request": outside_request}


def _check_campaign(campaign):
    root = Path(campaign["path"])
    if not root.is_absolute() or campaign.get("ready_sha256") is None:
        return False
    raw_plan = (root / "plan.json").read_bytes()
    plan = json.loads(raw_plan)
    family, ready_name = _FORMATS[plan["format"]]
    raw_ready = (root / ready_name).read_bytes()
    ready = json.loads(raw_ready)
    shots = plan["requested_shots"]
    if (family != campaign["family"] or campaign["plan_file_sha256"] != sha256(raw_plan).hexdigest()
            or campaign["ready_sha256"] != sha256(raw_ready).hexdigest() or campaign["plan_sha256"] != _digest_json(plan)
            or ready.get("plan_sha256") != campaign["plan_sha256"] or ready.get("format") != plan["format"]
            or ready.get("pending") != 0 or campaign["planned_shots"] != len(shots)
            or ready.get("requested") != len(shots) or set(ready.get("receipts", {})) != set(shots)):
        raise ValueError(f"Campaign changed after source reconciliation: {root}")
    return True


def _load_local_campaign(root, frozen, allowed_roots):
    root = Path(root).resolve()
    plan_path = root / "plan.json"
    if not plan_path.is_file():
        return None, {}, {"path": str(root), "state": "not_started"}
    raw_plan = plan_path.read_bytes()
    plan = json.loads(raw_plan)
    family, ready_name = _FORMATS[plan["format"]]
    source = _source_path(plan["source"])
    shots = plan["requested_shots"]
    if source not in allowed_roots or not shots or len(shots) != len(set(shots)) or set(shots) - frozen:
        raise ValueError(f"Preemptive local campaign does not use the frozen inventory or shot census: {root}")
    ready_path = root / ready_name
    if not ready_path.is_file():
        return None, {}, {"path": str(root), "family": family, "state": "running_or_unresolved"}
    raw_ready = ready_path.read_bytes()
    ready = json.loads(raw_ready)
    digest = _digest_json(plan)
    campaign = {"family": family, "path": str(root), "plan_sha256": digest,
                "plan_file_sha256": sha256(raw_plan).hexdigest(), "ready_sha256": sha256(raw_ready).hexdigest(),
                "planned_shots": len(shots)}
    _check_campaign(campaign)
    read_receipt = _FAMILIES[family][3]
    proven = {}
    for shot in shots:
        receipt, receipt_sha = read_receipt(root / "shots", shot, digest, verify_payload=True)
        if receipt_sha != ready["receipts"][shot]:
            raise ValueError(f"Local preemptive READY receipt hash differs for MAST:{shot}: {root}")
        proven[(family, source, shot)] = str(root), _receipt_evidence(family, receipt, receipt_sha, root / "shots")
    return campaign, proven, None


def _resolve_field_options(identity, options, published):
    outcomes, delivered = [], []
    family, shot, source = identity["family"], identity["shot_id"], identity["source_path"]
    for option in options:
        store = option["store"]
        published_records = published.get((family, _source_path(store).parent, shot), [])
        outcome = dict(option)
        raw_evidence, payload_hashes = [], set()
        for group_id, raw in published_records:
            proof = {"export_group_or_path": group_id, "receipt_sha256": raw["receipt_sha256"],
                     "archive_sha256": raw["archive_sha256"]}
            if source in raw["delivered"]:
                field = raw["delivered"][source]
                if field["source_uda_name"] != identity["source_uda_name"] or str(field["source_shot_id"]) != shot:
                    raise ValueError(f"Local raw source identity changed: {store}/{source}")
                proof.update(status="delivered", **field)
                if "native_array_sha256" in field:
                    payload_hashes.add(field["native_array_sha256"])
            else:
                audit = raw["audit"].get(source, {"status": "not_audited"})
                reason = audit.get("reason") or ""
                if _ambiguous_ffprime(source, reason) or (source == "efm/ffprime" and "legacy ffprime" in reason.casefold()):
                    state = "raw_unit_ambiguous"
                else:
                    state = "raw_unavailable" if audit["status"] in _RAW_ABSENT and not _access_error(reason) else "raw_unresolved"
                proof.update(status=state, raw_audit=audit)
            raw_evidence.append(proof)
        if len(payload_hashes) > 1:
            raise ValueError(f"Overlapping same-store EFM exports disagree: {store}/{source}")
        if raw_evidence:
            outcome["raw_evidence"] = raw_evidence
            states = {item["status"] for item in raw_evidence}
            if "delivered" in states:
                outcome["status"] = "delivered"
                delivered.append(outcome)
            elif "raw_unit_ambiguous" in states:
                outcome["status"] = "raw_unit_ambiguous"
            elif "raw_unavailable" in states:
                outcome["status"] = "raw_unavailable"
        outcomes.append(outcome)
    if delivered:
        return "delivered", outcomes
    if outcomes and all(item["status"] in _METADATA_ABSENT | {"raw_unavailable"} for item in outcomes):
        return "local_unavailable", outcomes
    if any(item["status"] in {"local_unit_ambiguous", "raw_unit_ambiguous"} for item in outcomes):
        return "unit_review_required", outcomes
    return "local_source_unchecked_or_unresolved", outcomes


def _reconciliation_exclusions(report, inventory):
    sampled = inventory.get("metadata_sample", {}).get("shots", {})
    for family, shots in report["reconciliation"].items():
        for shot, row in shots.items():
            stores = inventory["directories"].get(shot, [])
            for source, entries in row.get("local_probe_excluded", {}).items():
                yield family, shot, source, [
                    {"store": stores[item["store_index"]], "status": _metadata_status(source, item), "reported_metadata": item}
                    for item in entries
                ]
            unavailable = row.get("sampled_local_clock_absent", ())
            raw_checked = row.get("local_receipt_already_checked", ())
            raw_pending = row.get("local_receipt_pending", ())
            if not (unavailable or raw_checked or raw_pending):
                continue
            by_store = {entry["store"]: entry["groups"] for entry in sampled.get(shot, ())} if family == "wave" else {}
            for source in (*unavailable, *raw_checked, *raw_pending):
                group = source.split("/", 1)[0]
                options = []
                for store in stores:
                    evidence = by_store.get(store, {}).get(group, {})
                    if evidence.get("status") == "native_clock_metadata_absent":
                        options.append({"store": store, "status": "local_clock_metadata_absent", "reported_metadata": evidence})
                    else:
                        options.append({"store": store, "status": "not_probed"})
                yield family, shot, source, options


def _source_resolution(plan, report, inventory, groups, *, extra_evidence=()):
    published, campaigns, unresolved_groups = defaultdict(list), [], []
    for rows in extra_evidence:
        for key, item in rows.items():
            published[key].append(item)
    for group_id, result in groups.items():
        group = plan["groups"][group_id]
        family, source_root = group["family"], _source_path(group["source_root"])
        if "shot_evidence" not in result:
            unresolved_groups.append({"group_id": group_id, "family": family, "state": result["state"],
                                      "export_root": result["export_root"]})
            continue
        for shot, evidence in result["shot_evidence"].items():
            key = family, source_root, shot
            published[key].append((group_id, evidence))
        campaigns.append({"family": family, "path": result["export_root"],
                          **{key: result[key] for key in ("plan_sha256", "plan_file_sha256", "ready_sha256", "planned_shots")}})
    targets = {}
    for group in plan["groups"].values():
        for shot, rows in group["fields_by_shot"].items():
            for row in rows:
                key = group["family"], shot, row["source_path"]
                if key in targets:
                    raise ValueError(f"Repeated raw export target: {key}")
                targets[key] = row
    for row in plan["unscheduled_fields"]:
        key = row["family"], row["shot_id"], row["source_path"]
        if key in targets:
            raise ValueError(f"Repeated raw export target: {key}")
        targets[key] = row
    resolved, remaining, expected = [], [], set()
    for family, data in report["families"].items():
        for shot, row in data["shots"].items():
            for source, candidate in row["fields"].items():
                key = family, shot, source
                expected.add(key)
                identity = {"family": family, "shot_id": shot, "source_path": source,
                            "source_uda_name": candidate["source_uda_name"]}
                if key in targets:
                    options = targets[key]["local_options"]
                else:
                    options = [{"store": row["local_stores"][item["store_index"]], "status": "not_probed"}
                               for item in candidate["local_evidence"]]
                state, outcomes = _resolve_field_options(identity, options, published)
                record = {**identity, "state": state, "local_options": outcomes}
                if state in {"delivered", "local_unavailable"}:
                    resolved.append(record)
                else:
                    if key not in targets and state != "unit_review_required":
                        record["state"] = "outside_compact_request"
                    remaining.append(record)
    if targets.keys() - expected:
        raise ValueError("Raw export plan contains targets outside the bound reconciliation")
    for family, shot, source, options in _reconciliation_exclusions(report, inventory):
        if (family, shot, source) in expected:
            raise ValueError(f"Local source field is both eligible and excluded: MAST:{shot} {source}")
        identity = {"family": family, "shot_id": shot, "source_path": source, "source_uda_name": _REGISTRY[family][source][0]}
        state, outcomes = _resolve_field_options(identity, options, published)
        result = {**identity, "state": state, "local_options": outcomes}
        (resolved if state in {"delivered", "local_unavailable"} else remaining).append(result)
    pending_keys = {(row["family"], row["shot_id"], row["source_path"]) for row in remaining}
    unresolved_groups = [row for row in unresolved_groups if any(
        (row["family"], shot, field["source_path"]) in pending_keys
        for shot, fields in plan["groups"][row["group_id"]]["fields_by_shot"].items() for field in fields)]
    return resolved, remaining, campaigns, unresolved_groups


def finalize(plan_root, report_path, output, *, export_roots=None, local_campaign_roots=()):
    root, report_path, output = (Path(path).resolve() for path in (plan_root, report_path, output))
    if output.exists():
        raise FileExistsError(f"Use a new source coverage directory: {output}")
    plan, marker = _read_gate(root)
    report_raw = report_path.read_bytes()
    report = json.loads(report_raw)
    if (sha256(report_raw).hexdigest() != plan["report_sha256"]
            or any(report.get(key) != plan[key] for key in ("frozen_shot_list_sha256", "local_inventory_sha256", "source_snapshot_sha256"))
            or set(report["reconciliation"]) != set(_FAMILIES)):
        raise ValueError("Coverage reconciliation does not match the frozen local raw export plan")
    scopes = [set(rows) for rows in report["reconciliation"].values()]
    frozen = scopes[0]
    if any(scope != frozen or len(scope) != report["frozen_shots"] for scope in scopes):
        raise ValueError("Public reconciliation does not account for the same frozen shots in every family")
    inventory_path = Path(report["local_inventory"])
    inventory_raw = inventory_path.read_bytes()
    if sha256(inventory_raw).hexdigest() != report["local_inventory_sha256"]:
        raise ValueError(f"Local inventory changed after source reconciliation: {inventory_path}")
    inventory = json.loads(inventory_raw)
    allowed_roots = {_source_path(row["path"]) for row in inventory["roots"]}
    extra_campaigns, extra_evidence, pending_local = [], [], []
    audited_roots = {Path(row["path"]).resolve() for row in report["local_campaigns"] if row["ready_sha256"] is not None}
    audited_roots.update(Path(candidate).resolve() for candidate in local_campaign_roots)
    for candidate in sorted(audited_roots):
        campaign, evidence, pending = _load_local_campaign(candidate, frozen, allowed_roots)
        if pending is not None:
            pending_local.append(pending)
            continue
        extra_campaigns.append(campaign)
        extra_evidence.append(evidence)
    groups = _verify_groups(root, plan, export_roots, include_evidence=True)
    resolved, remaining, additions, unresolved_groups = _source_resolution(plan, report, inventory, groups, extra_evidence=extra_evidence)
    public = report["public_campaigns"]
    local = {}
    for campaign in report["local_campaigns"] + additions + extra_campaigns:
        key = campaign["family"], campaign["path"]
        previous = local.setdefault(key, campaign)
        if any(previous[field] != campaign[field] for field in ("plan_sha256", "plan_file_sha256", "ready_sha256", "planned_shots")):
            raise ValueError(f"Conflicting local campaign evidence: {key}")
    local = list(local.values())
    unready = [campaign for campaign in public + local if not _check_campaign(campaign)]
    pending_public = {family: {shot: row["public_state"] for shot, row in rows.items() if row["public_state"] != "closed"}
                      for family, rows in report["reconciliation"].items()}
    resolution = {"format": COVERAGE_FORMAT, "source_snapshot_sha256": plan["source_snapshot_sha256"],
                  "local_raw_export_plan_sha256": marker["plan_sha256"], "resolved": resolved, "remaining": remaining,
                  "unresolved_export_groups": unresolved_groups, "unready_campaigns": unready,
                  "unresolved_local_campaigns": pending_local, "public_pending": pending_public}
    complete = not (remaining or unresolved_groups or unready or pending_local or any(pending_public.values()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary) / "coverage"
        stage.mkdir()
        if not complete:
            write_json(stage / "remaining.json", resolution)
            result = {"status": "pending", "remaining_fields": len(remaining), "unresolved_export_groups": len(unresolved_groups),
                      "unready_campaigns": len(unready), "unresolved_local_campaigns": len(pending_local),
                      "public_pending_shots": {family: len(rows) for family, rows in pending_public.items()}}
        else:
            write_json(stage / "resolution.json", resolution)
            final_report = {**report, "local_campaigns": local, "source_coverage_status": "complete",
                            "source_coverage_resolution_sha256": sha256((stage / "resolution.json").read_bytes()).hexdigest()}
            write_json(stage / "reconciliation.json", final_report)
            result = {"format": COVERAGE_FORMAT, "status": "complete", "frozen_shot_list_sha256": report["frozen_shot_list_sha256"],
                      "frozen_shots": report["frozen_shots"], "reconciliation": str(output / "reconciliation.json"),
                      "reconciliation_sha256": sha256((stage / "reconciliation.json").read_bytes()).hexdigest(),
                      "public_campaigns": public, "local_campaigns": local, "resolution": str(output / "resolution.json"),
                      "resolution_sha256": final_report["source_coverage_resolution_sha256"],
                      "resolution_counts": dict(Counter(row["state"] for row in resolved))}
            write_json(stage / COVERAGE_READY, result)
        stage.rename(output)
    return {**result, "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    create = subparsers.add_parser("prepare")
    create.add_argument("--report", type=Path, required=True)
    create.add_argument("--request", type=Path, required=True)
    create.add_argument("--response", type=Path, action="append", required=True)
    create.add_argument("--output", type=Path, required=True)
    revisions = {"probe-ffprime": probe_legacy_ffprime, "probe-direct": probe_direct}
    for action in revisions:
        revise = subparsers.add_parser(action)
        revise.add_argument("--inventory", type=Path, required=True)
        revise.add_argument("--request", type=Path, required=True)
        revise.add_argument("--response", type=Path, required=True)
        revise.add_argument("--output", type=Path, required=True)
        revise.add_argument("--workers", type=int, default=2)
    check = subparsers.add_parser("verify")
    check.add_argument("--plan-root", type=Path, required=True)
    check.add_argument("--export-root", action="append", default=[], metavar="GROUP=PATH")
    coverage = subparsers.add_parser("finalize")
    coverage.add_argument("--plan-root", type=Path, required=True)
    coverage.add_argument("--report", type=Path, required=True)
    coverage.add_argument("--output", type=Path, required=True)
    coverage.add_argument("--export-root", action="append", default=[], metavar="GROUP=PATH")
    coverage.add_argument("--local-campaign", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.report, args.request, args.response, args.output)
    elif args.action in revisions:
        result = revisions[args.action](args.inventory, args.request, args.response, args.output, workers=args.workers)
    else:
        overrides = {}
        for item in args.export_root:
            name, sep, path = item.partition("=")
            if not sep or not name or not path or name in overrides:
                raise ValueError(f"Expected one GROUP=PATH override per export group: {item}")
            overrides[name] = path
        if args.action == "verify":
            result = verify(args.plan_root, overrides)
        else:
            result = finalize(args.plan_root, args.report, args.output, export_roots=overrides, local_campaign_roots=args.local_campaign)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    if args.action == "verify":
        raise SystemExit(int(not result["all_requested_fields_verified"]))
    if args.action == "finalize":
        raise SystemExit(int(result["status"] != "complete"))


if __name__ == "__main__":
    main()
