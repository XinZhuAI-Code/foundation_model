"""合并 MAST 已对齐主档与逐炮校验的 FAIR-MAST Level 1 补源。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np

from a100_data_types import Shot, Signal
from a100_mast_reader import _IDS_PATHS
from a100_resampling import DT, VALID, resample
import export_a100_mast_efm_supplement as efm
import merge_a100_east_supplement_view as aligned_merge
from mirror_a100_train_view import _file, _locked, _size
from pack_a100_train_view import _open_source
from prepare_a100_data import _hash_file, _write_shot, write_json
from radialize_a100_corpus_batches import _atomic_json, _digest_json
import unify_a100_profiles as radial


J_PHI = "equilibrium/time_slice[]/profiles_2d[]/j_phi"
Q90, Q100, BETA = (f"equilibrium/{name}" for name in ("q90", "q100", "beta_tor"))
PRAD = "ABM_PRAD_POL"
DIAGNOSTIC_READY = "DIAGNOSTIC_SUPPLEMENT_READY.json"
PRESTAGE_EQUIVALENCE_KIND = "mast_early_diagnostic_runtime_equivalence_v1"
DIAGNOSTIC_DEPENDENCIES = ("a100_mast_level1_diagnostic_reader", "export_a100_mast_diagnostic_supplement")


def _json(path):
    return json.loads(path.read_bytes())


def _uda(field):
    return field["source_metadata"].get("source_uda_name")


def _reason(path, shot, field, reason):
    return {"path": path, "source_batch": str(shot.source.root), "source_metadata": field["source_metadata"],
            "reason": reason}


def _same_columns(shot, a, b):
    if a["storage"] != b["storage"] or a["shape"] != b["shape"] or "columns" not in a or "columns" not in b:
        return False
    left, right = slice(*a["columns"]), slice(*b["columns"])
    return all(np.array_equal(array[:, left], array[:, right], equal_nan=True)
               for array in (shot.array(f"{a['storage']}.{part}.npy") for part in ("values", "flags")))


def select_fields(inputs):
    """选择核验过的原生 q90 和 β，登记已证实的同源字段。"""
    primary = inputs[0]
    base = {field["path"]: field for field in primary.metadata["fields"]}
    q90, q100 = base.get(Q90), base.get(Q100)
    retained, duplicates, replacements = {}, [], []
    for field in base.values():
        path = field["path"]
        if path == "equilibrium/j_tor" and _uda(field) == "EFM_PLASMA_CURR(R,Z)":
            field["ids_path"] = J_PHI
            field["source_metadata"].update(canonical_conversion="pending", target_cocos=17,
                                            ids_mapping_basis="IMAS DD 4.1.1 profiles_2d j_tor alias")
        if field is q90 and _uda(field) == "EFM_Q_100":
            if q100 is not None and _uda(q100) == "EFM_Q_100" and _same_columns(primary, q90, q100):
                duplicates.append(_reason(Q90, primary, field, "duplicate_efm_q100"))
                continue
            path = Q100 if q100 is None else "equilibrium/q100_archive_variant"
            field["path"] = path
            field["source_metadata"].update(original_field_path=Q90, nominal_psi_norm=1.0)
        retained[path] = primary, field

    native_scalars = {Q90: "EFM_Q_90", BETA: "EFM_BETAT"}
    for shot in inputs[1:]:
        for field in shot.metadata["fields"]:
            path = field["path"]
            if _uda(field) == PRAD and any(_uda(existing) == PRAD for _, existing in retained.values()):
                duplicates.append(_reason(path, shot, field, "same_uda_bolometric_total"))
                continue
            if path in native_scalars and _uda(field) == native_scalars[path]:
                previous = retained.get(path)
                if previous is not None or (path == Q90 and q90 is not None):
                    owner, old = previous if previous is not None else (primary, q90)
                    replacements.append({**_reason(path, owner, old, "verified_level1_source"),
                                         "replacement_batch": str(shot.source.root), "replacement_uda_name": _uda(field)})
                retained[path] = shot, field
                continue
            if path in retained:
                owner, previous = retained[path]
                if not previous["valid_points"] and field["valid_points"]:
                    replacements.append({**_reason(path, owner, previous, "no_target_radial_support"),
                                         "replacement_batch": str(shot.source.root), "replacement_uda_name": _uda(field)})
                    retained[path] = shot, field
                elif not field["valid_points"]:
                    duplicates.append(_reason(path, shot, field, "no_target_radial_support"))
                else:
                    aligned_merge._deduplicate((owner, previous), (shot, field))
                    duplicates.append(_reason(path, shot, field, "byte_equal_aligned_signal"))
                continue
            retained[path] = shot, field
    return [retained[path] for path in sorted(retained)], duplicates, replacements


def _campaigns(roots, marker, selected, *, exact, census_sha=None, source_format=None):
    by_shot, reports = {}, []
    census = set(selected)
    for root in roots:
        root = root.resolve(strict=True)
        plan, ready = _json(root / "plan.json"), _json(root / marker)
        digest = _digest_json(plan)
        shots = plan["requested_shots"]
        first = plan["offset"]
        if (ready["plan_sha256"] != digest or ready["pending"] or len(shots) != len(set(shots))
                or ready["requested"] != len(shots) or set(ready["receipts"]) != set(shots) or set(shots) - census
                or (source_format is not None and (plan["format"] != source_format or ready["format"] != source_format))
                or (exact and (plan["shot_list_sha256"] != census_sha or first < 0
                               or selected[first:first + len(shots)] != shots))):
            raise ValueError(f"Invalid completed Level 1 source scope: {root}")
        for shot in shots:
            if exact and shot in by_shot:
                raise ValueError(f"Level 1 campaign scope repeats {shot}")
            origin = root / "shots", digest, ready["receipts"][shot]
            if exact:
                by_shot[shot] = origin
            else:
                by_shot.setdefault(shot, []).append(origin)
        reports.append({"path": str(root), "plan_sha256": digest, "ready_sha256": _hash_file(root / marker)})
    if exact and set(by_shot) != census:
        raise ValueError(f"Level 1 source scope is missing {len(census - by_shot.keys())} shots")
    return by_shot, reports


def _read_efm(shot, origin):
    directory, digest, expected = origin
    receipt, receipt_sha = efm.read_receipt(directory, shot, digest, verify_payload=True)
    if receipt_sha != expected:
        raise ValueError(f"Native EFM receipt changed: {shot}")
    signals = []
    if receipt["archive"] is not None:
        with np.load(directory / shot / receipt["archive"]["name"], allow_pickle=False) as native:
            for field in receipt["fields"]:
                key = field["key"]
                axes = tuple(field["axes"])
                source = {**field["metadata"], "native_receipt_sha256": receipt_sha,
                          "native_archive_sha256": receipt["archive"]["sha256"]}
                signals.append(Signal(path=field["path"], time=native[f"{key}_time"], values=native[f"{key}_values"],
                                      time_path=field["time_path"], unit=field["unit"], role=field["role"],
                                      kind=field["kind"], axes=axes, ids_path=field["ids_path"], metadata=source,
                                      coords={"psi_norm": native[f"{key}_psi_norm"]} if axes else {}))
    return signals, receipt["audit"], receipt_sha


def _same_array(left, right):
    return (left.dtype == right.dtype and left.shape == right.shape
            and np.array_equal(np.ascontiguousarray(left).view(np.uint8), np.ascontiguousarray(right).view(np.uint8)))


def _same_signal(left, right):
    identity = ("unit", "role", "kind", "axes", "ids_path", "time_path")
    return (all(getattr(left, key) == getattr(right, key) for key in identity)
            and left.metadata.get("source_uda_name") == right.metadata.get("source_uda_name")
            and _same_array(left.time, right.time) and _same_array(left.values, right.values)
            and left.coords.keys() == right.coords.keys()
            and all(_same_array(left.coords[axis], right.coords[axis]) for axis in left.coords))


def _receipt_path(shot, directory, expected):
    path = _file(directory, f"{shot}/receipt.json")
    if _hash_file(path) != expected:
        raise ValueError(f"Native Level 1 receipt changed: {path}")
    return path


def _fallback_labels(name, sources):
    return [(f"{name}_fallback_{number:02d}", source) for number, source in enumerate(sources)]


def _native_shot(shot, public, fallback, wave, existing_uda_names=(), wave_fallback=()):
    signals, audit, public_sha = _read_efm(shot, public[shot])
    selected = {signal.path: signal for signal in signals}
    evidence = {"efm_public": public_sha}
    included_efm_paths = {signal.metadata.get("source_path") for signal in signals}
    missing = {path: item["status"] for path, item in audit["fields"].items()
               if path not in included_efm_paths and item["status"] != "included"}
    for label, source in _fallback_labels("efm", fallback.get(shot, ())):
        recovered, _, fallback_sha = _read_efm(shot, source)
        evidence[label] = fallback_sha
        for signal in recovered:
            previous = selected.setdefault(signal.path, signal)
            if previous is not signal and not _same_signal(previous, signal):
                raise ValueError(f"EFM supplement disagrees with the primary source for {shot} {signal.path}")
            missing.pop(signal.metadata.get("source_path"), None)
    if wave:
        from export_a100_mast_wave_supplement import load_wave_signals

        wave_signals, available_paths = {}, set()
        for label, source in [("waves", wave[shot]), *_fallback_labels("waves", wave_fallback)]:
            directory, digest, expected = source
            _receipt_path(shot, directory, expected)
            waves, receipt = load_wave_signals(directory, shot, digest, existing_uda_names=existing_uda_names)
            evidence[label] = expected
            for path, item in receipt["audit"]["fields"].items():
                if item["status"] in {"available", "included", "existing_source_lineage"}:
                    available_paths.add(path)
                else:
                    missing.setdefault(path, item["status"])
            for signal in waves:
                signal.metadata.update(native_receipt_sha256=expected, native_archive_sha256=receipt["archive"]["sha256"])
                previous = wave_signals.setdefault(signal.path, signal)
                if previous is not signal and not _same_signal(previous, signal):
                    raise ValueError(f"Public and local wave data disagree for {shot} {signal.path}")
        if selected.keys() & wave_signals.keys():
            raise ValueError(f"Repeated Level 1 physical field in {shot}")
        selected.update(wave_signals)
        for path in available_paths:
            missing.pop(path, None)
    return Shot("MAST", shot, list(selected.values()), [f"{path}: {status}" for path, status in sorted(missing.items())],
                {"source_kind": "experiment", "level1_native_receipts": evidence})


def _diagnostic_reference(path, grids):
    group, quantity = path.split("/")[0], path.split("/")[-1]
    key = f"MAST:{group}/{quantity}@major_radius"
    grid = grids[key]
    if grid["axis"] != "major_radius" or grid["unit"] != "m" or grid["points"] != 65:
        raise ValueError(f"Invalid diagnostic radial reference: {key}")
    return grid["values"]


def _same_diagnostic(left, right):
    return (left.unit == right.unit and left.role == right.role
            and left.metadata["source_uda_name"] == right.metadata["source_uda_name"]
            and all(_same_array(getattr(left, key), getattr(right, key))
                    for key in ("time", "radius", "values", "valid_pairs")))


def _add_diagnostics(shot, origin, grids, existing_uda_names, fallback=()):
    from a100_mast_level1_diagnostic_reader import radialize_native_diagnostic_profile
    from export_a100_mast_diagnostic_supplement import load_diagnostic_profiles

    candidates, invalid = {}, {}
    for label, item in [("diagnostics", origin), *_fallback_labels("diagnostics", fallback)]:
        directory, digest, expected = item
        source = _receipt_path(shot.shot_id, directory, expected)
        profiles, receipt = load_diagnostic_profiles(directory, shot.shot_id, digest,
                                                     existing_uda_names=existing_uda_names)
        shot.metadata["level1_native_receipts"][label] = expected
        by_path = {field["path"]: field for field in receipt["fields"]}
        archive = receipt["archive"]
        if archive is not None:
            archive_file = _file(source.parent, archive["name"])
            archive_name = f"mast.level1.{label}.npz"
        for profile in profiles:
            previous = candidates.setdefault(profile.path, (profile, by_path[profile.path], expected,
                                             archive["sha256"], archive_name, archive_file))
            if previous[0] is not profile and not _same_diagnostic(previous[0], profile):
                raise ValueError(f"Public and local diagnostic data disagree for {shot.shot_id} {profile.path}")
        for entry in receipt["audit"]["fields"].values():
            if entry["status"] == "source_invalid":
                invalid.setdefault(entry["path"], entry["reason"])

    masks, archives = {}, {}
    existing_paths = {signal.path for signal in shot.signals}
    for profile, item, expected, archive_hash, archive_name, archive_file in candidates.values():
        radius = _diagnostic_reference(profile.path, grids)
        try:
            signal, interpolated = radialize_native_diagnostic_profile(profile, radius)
        except ValueError as error:
            if not str(error).startswith("No actual measured pairs overlap the fixed radial grid:"):
                raise
            shot.skipped.append(f"{profile.path}: {error}")
            continue
        group, quantity = signal.path.split("/")[0], signal.path.split("/")[-1]
        if signal.metadata.get("mapping_status") != "pending_source_units":
            signal.ids_path = _IDS_PATHS.get(f"{group}/{quantity}")
            if quantity == "n_e":
                signal.unit = "m^-3"
            elif quantity in {"t_e", "t_i"}:
                signal.unit = "eV"
            elif quantity == "v_i":
                signal.unit = "m/s"
        signal.metadata.update(native_receipt_sha256=expected, native_archive_sha256=archive_hash,
                               native_profile_source={"file": archive_name, "sha256": archive_hash,
                                                      **{key: item[key] for key in
                                                         ("values_key", "time_key", "radius_key", "valid_pairs_key")}})
        if signal.path in existing_paths:
            raise ValueError(f"Repeated MAST diagnostic field: {shot.shot_id} {signal.path}")
        shot.signals.append(signal)
        masks[signal.path] = signal.time, interpolated
        archives[archive_name] = archive_file, archive_hash
    shot.skipped.extend(f"{path}: {reason}" for path, reason in sorted(invalid.items()) if path not in masks)
    return masks, archives


def _retain_diagnostic_source(directory, record, masks, archives):
    if not masks:
        return
    metadata = _json(directory / "shot.json")
    ticks = (record["first_tick"] + np.arange(record["rows"], dtype=np.float64)) * DT
    retained = set()
    for field in metadata["fields"]:
        if field["path"] not in masks:
            continue
        source_time, interpolated = masks[field["path"]]
        aligned, _, method = resample(source_time, interpolated, ticks, kind="profile", sparse=True)
        if field["time_method"] != method:
            raise ValueError(f"Diagnostic time provenance disagrees: {field['path']}")
        flags = np.load(directory / f"{field['storage']}.flags.npy", mmap_mode="r+", allow_pickle=False)
        flags[((flags & VALID) != 0) & (aligned != 0)] |= radial.RADIAL_INTERPOLATED
        flags.flush()
        retained.add(field["source_metadata"]["native_profile_source"]["file"])
    for name in sorted(retained):
        archive, expected = archives[name]
        path = directory / name
        try:
            os.link(archive, path)
        except OSError:
            copyfile(archive, path)
            if _hash_file(path) != expected:
                raise ValueError(f"Copied diagnostic archive differs: {path}")


def _aligned(base, target, grid, public, fallback, wave, plan_hash, diagnostics=None, *,
             wave_fallback=None, diagnostic_fallback=None, radial_scratch=None):
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        existing = _open_source(target)
        if existing.manifest.get("level1_supplement_plan_sha256") != plan_hash:
            raise ValueError(f"Existing aligned Level 1 scope changed: {target}")
        return existing
    grids = _json(grid)["radial_grids"] if diagnostics else None
    with TemporaryDirectory(prefix=f".{target.name}.level1-", dir=target.parent) as temporary:
        draft = Path(temporary) / target.name
        draft.mkdir()
        records = []
        for record in base.manifest["shots"]:
            shot_id = str(record["shot_id"])
            baseline_fields = (_json(_file(base.root, f"{record['directory']}/shot.json"))["fields"]
                               if (wave or diagnostics) and "directory" in record else ())
            existing = {_uda(field) for field in baseline_fields if field["valid_points"]}
            shot = _native_shot(shot_id, public, fallback, wave, existing, (wave_fallback or {}).get(shot_id, ()))
            masks, archives = ({}, {})
            if diagnostics:
                masks, archives = _add_diagnostics(shot, diagnostics[shot_id], grids, existing,
                                                   (diagnostic_fallback or {}).get(shot_id, ()))
            if not shot.signals:
                records.append({"device": "MAST", "shot_id": shot.shot_id, "status": "no_usable_fields",
                                "error": "; ".join(shot.skipped)})
                continue
            temporary_shot = draft / f"MAST-{shot.shot_id}"
            result = _write_shot(temporary_shot, shot, "MAST", base.manifest["devices"])
            _retain_diagnostic_source(temporary_shot, result, masks, archives)
            directory = draft / "MAST" / "experiment" / result["split"] / result["layout_id"] / shot.shot_id
            directory.parent.mkdir(parents=True, exist_ok=True)
            temporary_shot.rename(directory)
            records.append({**result, "directory": directory.relative_to(draft).as_posix()})
        files = [{"path": path.relative_to(draft).as_posix(), "bytes": path.stat().st_size, "sha256": _hash_file(path)}
                 for path in sorted(draft.rglob("*")) if path.is_file()]
        manifest = {**{key: base.manifest[key] for key in aligned_merge.SETTINGS}, "dataset_id": draft.name,
                    "devices": base.manifest["devices"], "source_kind": "experiment", "status": "pilot",
                    "shots": records, "files": files, "level1_supplement_plan_sha256": plan_hash}
        write_json(draft / "manifest.json", manifest)
        write_json(draft / "PILOT_READY.json", {"dataset_id": draft.name,
                   "converted": sum(record["status"] == "converted" for record in records),
                   "manifest_sha256": _hash_file(draft / "manifest.json")})
        scratch_options = {"_scratch": radial_scratch} if radial_scratch is not None else {}
        radial.run([draft], target, 65, grid_reference=grid, **scratch_options)
    return _open_source(target)


def _batch_input(base, grid, plan, public, fallback, wave, diagnostics, local_wave, local_diagnostic):
    def origins(shot, primary, supplemental):
        if not primary:
            return []
        return [[str(path), digest, receipt] for path, digest, receipt in
                (primary[shot], *supplemental.get(shot, ()))]

    rows = []
    for record in base.manifest["shots"]:
        shot = str(record["shot_id"])
        rows.append({"shot_id": shot, "efm": origins(shot, public, fallback),
                     "wave": origins(shot, wave, local_wave),
                     "diagnostic": origins(shot, diagnostics, local_diagnostic)})
    return {"schema": 1, "baseline": {"path": str(base.root), "manifest_sha256": base.digest},
            "grid": {"path": str(grid), "sha256": plan["grid_sha256"]}, "shots": rows,
            **{name: plan[name] for name in ("merge_code_sha256", "code_sha256", "runtime_dependencies_sha256")}}


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _is_shot_id(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9]+", value) is not None


def _diagnostic_digests(codes):
    return (isinstance(codes, dict) and set(codes) == set(DIAGNOSTIC_DEPENDENCIES)
            and all(_is_sha256(value) for value in codes.values()))


def _prestage_binding(path):
    if _size(path) is None:
        return None, None
    raw = path.read_bytes()
    binding = json.loads(raw)
    if (not isinstance(binding, dict) or set(binding) != {"batch_input_sha256", "input", "request_sha256"}
            or binding["batch_input_sha256"] != _digest_json(binding["input"])
            or not _is_sha256(binding["request_sha256"])):
        raise ValueError(f"Invalid MAST prestage input receipt: {path}")
    return binding, sha256(raw).hexdigest()


def _read_prestage_equivalence(path):
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"Repeated key in MAST prestage equivalence: {path}")
        return result

    raw = path.read_bytes()
    proof = json.loads(raw, object_pairs_hook=unique_object)
    digests = ("grid_sha256", "request_sha256", "merge_code_sha256", "old_merge_code_sha256", "new_merge_code_sha256")
    if (not isinstance(proof, dict) or type(proof.get("schema")) is not int or proof["schema"] != 1
            or proof.get("kind") != PRESTAGE_EQUIVALENCE_KIND or proof.get("status") != "pass"
            or not all(_is_sha256(proof.get(name)) for name in digests)
            or proof["merge_code_sha256"] != proof["old_merge_code_sha256"]):
        raise ValueError(f"Invalid MAST prestage equivalence: {path}")
    for name in ("old_code_sha256", "new_code_sha256"):
        if not _diagnostic_digests(proof.get(name)):
            raise ValueError(f"Invalid MAST prestage equivalence dependencies: {path}")
    aligned_codes = ("old_aligned_merge_code_sha256", "new_aligned_merge_code_sha256")
    if any(key in proof for key in aligned_codes) and not all(_is_sha256(proof.get(key)) for key in aligned_codes):
        raise ValueError(f"Invalid aligned merge dependencies in MAST prestage equivalence: {path}")
    excluded = proof.get("excluded_act_shots")
    batches = proof.get("batches")
    if (not isinstance(excluded, list) or not all(_is_shot_id(shot) for shot in excluded)
            or len(excluded) != len(set(excluded)) or not isinstance(batches, dict) or not batches):
        raise ValueError(f"Invalid MAST prestage equivalence scope: {path}")
    for name, record in batches.items():
        if (re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) is None or not isinstance(record, dict)
                or type(record.get("shots")) is not int or record["shots"] < 1
                or not all(_is_sha256(record.get(key)) for key in
                           ("prestage_receipt_sha256", "batch_input_sha256", "old_sha256", "new_sha256",
                            "baseline_manifest_sha256", "aligned_manifest_sha256", "view_manifest_sha256"))
                or record["old_sha256"] != record["new_sha256"]):
            raise ValueError(f"Invalid MAST prestage batch equivalence: {path} {name}")
        if (record.get("binding_name", name) not in {name, f"{name}-bound-{record['batch_input_sha256']}"}
                or not _is_sha256(record.get("prior_request_sha256", proof["request_sha256"]))
                or not _is_sha256(record.get("prior_merge_code_sha256", proof["old_merge_code_sha256"]))
                or ("prior_aligned_merge_code_sha256" in record
                    and ("new_aligned_merge_code_sha256" not in proof
                         or not _is_sha256(record["prior_aligned_merge_code_sha256"])))
                or not _diagnostic_digests(record.get("prior_diagnostic_code_sha256", proof["old_code_sha256"]))):
            raise ValueError(f"Invalid MAST prestage artifact binding: {path} {name}")
    if type(proof.get("total_shots")) is not int or proof["total_shots"] != sum(row["shots"] for row in batches.values()):
        raise ValueError(f"Incorrect MAST prestage equivalence shot count: {path}")
    return proof, sha256(raw).hexdigest()


def _equivalent_prestage_bindings(output, proof):
    bindings, seen = {}, set(proof["excluded_act_shots"])
    for name, evidence in proof["batches"].items():
        artifact = evidence.get("binding_name", name)
        path = _file(output, f"prestage/{artifact}.json")
        binding, receipt_sha = _prestage_binding(path)
        if (binding is None or receipt_sha != evidence["prestage_receipt_sha256"]
                or binding["batch_input_sha256"] != evidence["batch_input_sha256"]
                or binding["request_sha256"] != evidence.get("prior_request_sha256", proof["request_sha256"])):
            raise ValueError(f"MAST prestage equivalence differs from the bound receipt: {path}")
        inputs = binding["input"]
        prior_code = evidence.get("prior_merge_code_sha256", proof["old_merge_code_sha256"])
        prior_diagnostics = evidence.get("prior_diagnostic_code_sha256", proof["old_code_sha256"])
        prior_aligned = evidence.get("prior_aligned_merge_code_sha256", proof.get("old_aligned_merge_code_sha256"))
        if (not isinstance(inputs, dict) or not isinstance(inputs.get("grid"), dict)
                or not isinstance(inputs.get("baseline"), dict)
                or inputs["baseline"].get("manifest_sha256") != evidence["baseline_manifest_sha256"]
                or inputs["grid"].get("sha256") != proof["grid_sha256"]
                or inputs.get("code_sha256") != prior_code
                or (prior_aligned is not None and inputs.get("merge_code_sha256") != prior_aligned)
                or not isinstance(inputs.get("runtime_dependencies_sha256"), dict)
                or any(inputs["runtime_dependencies_sha256"].get(key) != value
                       for key, value in prior_diagnostics.items())):
            raise ValueError(f"MAST prestage equivalence differs from bound baseline, grid or runtime: {path}")
        shots = inputs.get("shots")
        if (not isinstance(shots, list) or len(shots) != evidence["shots"]
                or not all(isinstance(row, dict) and _is_shot_id(row.get("shot_id")) for row in shots)):
            raise ValueError(f"MAST prestage equivalence differs from the bound shot count: {path}")
        shot_ids = {row["shot_id"] for row in shots}
        if len(shot_ids) != len(shots) or not seen.isdisjoint(shot_ids):
            raise ValueError(f"MAST prestage equivalence repeats or includes excluded shots: {path}")
        seen.update(shot_ids)
        bindings[name] = binding
    return bindings


def _same_prestage_inputs(inputs, binding, proof):
    previous = binding["input"]
    # 只替换等价证明覆盖的代码摘要，其余输入逐项相等。
    updated = {**previous, "code_sha256": proof["new_merge_code_sha256"],
               "runtime_dependencies_sha256": {**previous["runtime_dependencies_sha256"], **proof["new_code_sha256"]}}
    if "new_aligned_merge_code_sha256" in proof:
        updated["merge_code_sha256"] = proof["new_aligned_merge_code_sha256"]
    return inputs == updated


@contextmanager
def _campaign_lock(path, *, wait):
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(_locked(path))
            except BlockingIOError:
                if not wait:
                    raise
                sleep(5)
            else:
                break
        yield


def run(baseline_index, shot_list, grid, output, efm_roots, *, fallback_roots=(), wave_roots=(),
        diagnostic_roots=(), wave_fallback_roots=(), diagnostic_fallback_roots=(), workers=2,
        scratch_dir=None, scratch_max_mib=2048, source_coverage_sha256=None,
        prestage_exclude_shots=None, prestage_request_sha256=None, prestage_batch_limit=None,
        prestage_equivalence=None, prestage_allow_bound_variant=False):
    if workers < 1 or scratch_max_mib < 1:
        raise ValueError("Expected positive batch concurrency and scratch capacity")
    if (wave_fallback_roots and not wave_roots) or (diagnostic_fallback_roots and not diagnostic_roots):
        raise ValueError("Local fallback requires the corresponding complete public source scope")
    prestage = prestage_exclude_shots is not None
    proof, equivalence_sha = None, None
    if prestage_equivalence is not None:
        if prestage:
            raise ValueError("MAST prestage equivalence requires the canonical merge")
        proof, equivalence_sha = _read_prestage_equivalence(prestage_equivalence)
    if prestage:
        if (not isinstance(prestage_request_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", prestage_request_sha256)
                or not wave_roots or not diagnostic_roots or source_coverage_sha256 is not None
                or (prestage_batch_limit is not None and (type(prestage_batch_limit) is not int or prestage_batch_limit < 1))):
            raise ValueError("Prestage requires a frozen request, complete public scope and an optional positive batch limit")
    elif prestage_request_sha256 is not None or prestage_batch_limit is not None or prestage_allow_bound_variant:
        raise ValueError("Prestage options require the frozen request shot scope")
    census_sha, selected = efm._shot_list(shot_list, 0, None)
    baseline = _json(baseline_index)
    paths = [Path(path).resolve(strict=True) for path in baseline["sources"]]
    source_records = {item["path"]: item["manifest_sha256"] for item in baseline["source_records"]}
    bases = [_open_source(path) for path in paths]
    if (len(paths) != len(source_records) or len({path.name for path in paths}) != len(paths)
            or any(source_records.get(str(base.root)) != base.digest for base in bases)
            or [str(record["shot_id"]) for base in bases for record in base.manifest["shots"]] != selected
            or any(record["device"] != "MAST" for base in bases for record in base.manifest["shots"])):
        raise ValueError("Baseline must match the exact ordered MAST census and manifest hashes")
    if prestage:
        excluded = set(prestage_exclude_shots)
        if excluded - set(selected):
            raise ValueError("Prestage request contains shots outside the frozen MAST census")
        bases = [base for base in bases
                 if all(str(record["shot_id"]) not in excluded for record in base.manifest["shots"])][:prestage_batch_limit]
    public, public_reports = _campaigns(efm_roots, efm.READY, selected, exact=True,
                                        census_sha=census_sha, source_format=efm.FORMAT)
    fallback, fallback_reports = _campaigns(fallback_roots, efm.READY, selected, exact=False, source_format=efm.FORMAT)
    wave, wave_reports = _campaigns(wave_roots, "WAVE_SUPPLEMENT_READY.json", selected, exact=bool(wave_roots),
                                    census_sha=census_sha, source_format="mast_level1_wave_supplement_v2")
    diagnostics, diagnostic_reports = _campaigns(diagnostic_roots, DIAGNOSTIC_READY, selected,
                                                 exact=bool(diagnostic_roots), census_sha=census_sha,
                                                 source_format="mast_level1_diagnostic_supplement_v1")
    local_wave, local_wave_reports = _campaigns(wave_fallback_roots, "WAVE_SUPPLEMENT_READY.json", selected,
                                                exact=False, source_format="mast_level1_wave_supplement_v2")
    local_diagnostic, local_diagnostic_reports = _campaigns(diagnostic_fallback_roots, DIAGNOSTIC_READY, selected,
                                                            exact=False, source_format="mast_level1_diagnostic_supplement_v1")
    output = output.resolve()
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in paths):
        raise ValueError("Use a new output root separate from aligned inputs")
    radial_scratch = (radial._scratch_budget(scratch_dir, scratch_max_mib, [*paths, grid, output])
                      if scratch_dir is not None else None)
    output.mkdir(parents=True, exist_ok=True)
    dependencies = ["a100_data_types", "a100_mast_reader", "a100_mast_level1_extra_reader",
                    "a100_mast_level1_profiles", "a100_psi_codec", "a100_resampling", "prepare_a100_data",
                    "pack_a100_train_view", "unify_a100_profiles", "export_a100_mast_efm_supplement"]
    if wave:
        dependencies.extend(("a100_mast_level1_wave_reader", "export_a100_mast_wave_supplement"))
    if diagnostics:
        dependencies.extend(DIAGNOSTIC_DEPENDENCIES)
    plan = {"schema": 1, "baseline_index_sha256": _hash_file(baseline_index), "shot_list_sha256": census_sha,
            "grid_sha256": _hash_file(grid), "efm": public_reports, "efm_fallback": fallback_reports,
            "waves": wave_reports, "diagnostics": diagnostic_reports,
            "wave_fallback": local_wave_reports, "diagnostic_fallback": local_diagnostic_reports,
            "merge_code_sha256": _hash_file(Path(aligned_merge.__file__)),
            "code_sha256": _hash_file(Path(__file__)),
            "runtime_dependencies_sha256": {name: _hash_file(Path(import_module(name).__file__))
                                            for name in dependencies}}
    if source_coverage_sha256 is not None:
        plan["source_coverage_sha256"] = source_coverage_sha256
    if equivalence_sha is not None:
        plan["prestage_equivalence_sha256"] = equivalence_sha
    digest = _digest_json(plan)
    equivalent_bindings = {}

    def merge_batch(base):
        name = base.root.name
        batch_hash = digest
        batch_record = {}
        reuse = None
        binding_path = _file(output, f"prestage/{name}.json")
        binding = equivalent_bindings.get(name)
        evidence = proof["batches"][name] if binding is not None else None
        artifact = evidence.get("binding_name", name) if evidence is not None else name
        if binding is None:
            binding, _ = _prestage_binding(binding_path)
        if prestage or binding is not None:
            inputs = _batch_input(base, grid, plan, public, fallback, wave, diagnostics, local_wave, local_diagnostic)
            batch_hash = _digest_json(inputs)
            if prestage:
                expected = {"request_sha256": prestage_request_sha256, "batch_input_sha256": batch_hash, "input": inputs}
                if binding is not None and binding["batch_input_sha256"] != batch_hash and prestage_allow_bound_variant:
                    artifact = f"{name}-bound-{batch_hash}"
                    binding_path = _file(output, f"prestage/{artifact}.json")
                    binding, _ = _prestage_binding(binding_path)
                if binding is None:
                    _atomic_json(binding_path, expected)
                    binding = expected
                elif binding != expected:
                    raise ValueError(f"Existing MAST prestage inputs differ: {binding_path}")
            if binding["batch_input_sha256"] == batch_hash:
                name = artifact
                batch_record["prestage_request_sha256"] = binding["request_sha256"]
            elif (evidence is not None and _same_prestage_inputs(inputs, binding, proof)
                  and _file(output, f"aligned/{artifact}").is_dir() and _file(output, f"views/{artifact}").is_dir()):
                reuse = evidence
                name = artifact
                batch_record.update(prestage_request_sha256=binding["request_sha256"],
                                    prestage_equivalence_sha256=equivalence_sha,
                                    prestage_projection_sha256=reuse["old_sha256"],
                                    canonical_batch_input_sha256=batch_hash)
                batch_hash = binding["batch_input_sha256"]
            else:
                # 保留提前合并的目录，避免更改已写入的绝对谱系路径。
                name = f"{name}-bound-{batch_hash}"
            batch_record["batch_input_sha256"] = batch_hash
        supplement = _aligned(base, _file(output, f"aligned/{name}"), grid, public, fallback, wave, batch_hash, diagnostics,
                              wave_fallback=local_wave, diagnostic_fallback=local_diagnostic,
                              radial_scratch=radial_scratch)
        target = _file(output, f"views/{name}")
        if reuse is None and not target.exists():
            aligned_merge.run(base.root, [supplement.root], target, device="MAST", field_selector=select_fields,
                              scratch_dir=scratch_dir, scratch_max_mib=scratch_max_mib)
        merged = _open_source(target)
        if reuse is not None and (base.digest != reuse["baseline_manifest_sha256"]
                                  or supplement.digest != reuse["aligned_manifest_sha256"]
                                  or merged.digest != reuse["view_manifest_sha256"]):
            raise ValueError(f"MAST prestage output manifests differ from equivalence evidence: {target}")
        lineage = merged.manifest["supplement_merge"]
        if (merged.manifest["dataset_id"] != name or lineage["primary"] != str(base.root)
                or lineage["primary_manifest_sha256"] != base.digest
                or [source["path"] for source in lineage["supplements"]] != [str(supplement.root)]
                or [source["manifest_sha256"] for source in lineage["supplements"]] != [supplement.digest]
                or [record["shot_id"] for record in merged.manifest["shots"]]
                != [record["shot_id"] for record in base.manifest["shots"]]):
            raise ValueError(f"MAST merged lineage differs: {target}")
        return {"path": str(merged.root), "manifest_sha256": merged.digest,
                "shots": len(merged.manifest["shots"]), "fields_added": lineage.get("fields_added", 0),
                "fields_replaced": lineage.get("fields_replaced", 0), **batch_record}

    with _campaign_lock(output / ".mast-level1-campaign", wait=source_coverage_sha256 is not None):
        if proof is not None:
            equivalent_bindings.update(_equivalent_prestage_bindings(output, proof))
        plan_path = output / "plan.json"
        path = output / "index.json"
        if prestage:
            if _size(plan_path) is not None or _size(path) is not None:
                raise ValueError("MAST final merge already owns the campaign")
            (output / "prestage").mkdir(exist_ok=True)
        elif _size(plan_path) is None:
            _atomic_json(plan_path, plan)
        elif _json(plan_path) != plan:
            raise ValueError("MAST Level 1 merge plan differs")
        (output / "views").mkdir(exist_ok=True)
        records = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for record in pool.map(merge_batch, bases):
                records.append(record)
                print(json.dumps(record), flush=True)
        counts = Counter()
        for record in records:
            counts.update({name: record[name] for name in ("shots", "fields_added", "fields_replaced")})
        if prestage:
            return {"prestage_request_sha256": prestage_request_sha256, "batches": len(records), **counts}
        index = {"schema": 1, "plan_sha256": digest, "sources": [record["path"] for record in records],
                 "source_records": records, **counts}
        if _size(path) is None:
            _atomic_json(path, index)
        elif _json(path) != index:
            raise ValueError("MAST supplement source index differs")
    return {"index": str(path), "batches": len(records), **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-index", type=Path, required=True)
    parser.add_argument("--shot-list", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--efm-roots", type=Path, action="append", required=True)
    parser.add_argument("--fallback-roots", type=Path, action="append", default=[])
    parser.add_argument("--wave-roots", type=Path, action="append", default=[])
    parser.add_argument("--diagnostic-roots", type=Path, action="append", default=[])
    parser.add_argument("--wave-fallback-roots", type=Path, action="append", default=[])
    parser.add_argument("--diagnostic-fallback-roots", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--scratch-dir", type=Path)
    parser.add_argument("--scratch-max-mib", type=int, default=2048)
    parser.add_argument("--prestage-equivalence", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
