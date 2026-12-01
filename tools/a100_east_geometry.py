"""登记 TokEvolve EAST 模型几何与已核验的 PCPF 源通道对应关系。"""

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path

import h5py
import numpy as np


GEOMETRY_ID = "east-tokevolve-static"
PCPF_SOURCE = "EAST_lastest_data"
PCPF_CHANNELS = tuple(f"PCPF{index}" for index in (*range(1, 9), *range(11, 15)))
PCPF_CIRCUITS = ("PF1", "PF3", "PF5", "PF7_PF9", "PF11", "PF13",
                 "PF2", "PF4", "PF6", "PF8_PF10", "PF12", "PF14")
REGISTERED_SOURCE_ORDER = (0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11)
PCPF_MAPPING_REVISION = "e31f963f"


@dataclass(frozen=True)
class EastGeometry:
    version: str
    sources: dict
    pcpf_to_circuit: dict
    windings: dict
    vessel_inner_wall: dict


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _asset(path):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def _resource(archive):
    if archive.attrs.get("file_kind") != "tokevolve-resource" or archive.attrs.get("schema_version") != 2:
        raise ValueError(f"Expected a TokEvolve v2 HDF5 resource: {archive.filename}")


def _rz(group):
    r, z = (np.asarray(group[name], dtype=np.float64) for name in ("r", "z"))
    if r.ndim != 1 or r.shape != z.shape or not len(r) or not np.isfinite(r).all() or not np.isfinite(z).all():
        raise ValueError(f"Invalid modeled EAST R/Z coordinates: {group.name}")
    units = {name: _text(group[name].attrs.get("units", "")) for name in ("r", "z")}
    if set(units.values()) - {"m", "1"}:
        raise ValueError(f"Unexpected TokEvolve R/Z units: {group.name}")
    return np.column_stack((r, z)).tolist(), units


def load_east_geometry(machine, pcpf_mapping):
    """验证已知机器轴和登记的通道置换，分别保留两份原档的哈希。"""
    sources = {"machine": _asset(machine), "pcpf_mapping": {**_asset(pcpf_mapping),
                                                             "source_revision": PCPF_MAPPING_REVISION}}
    windings = defaultdict(list)
    with h5py.File(machine, "r") as archive:
        _resource(archive)
        table = archive["machine"]
        circuit_axis = tuple(_text(value) for value in table["axes/coil_current_names"][()])
        if circuit_axis != (*PCPF_CIRCUITS, "IC"):
            raise ValueError("EAST machine current axis differs from the registered PCPF contract")
        for name, element in table["pf_coils"].items():
            circuit = _text(element.attrs["current_name"])
            winding = _text(element.attrs["name"])
            coordinates, units = _rz(element)
            turns = float(element["turns"][()])
            if circuit not in circuit_axis or not winding or not np.isfinite(turns):
                raise ValueError(f"Invalid modeled EAST winding: {element.name}")
            windings[circuit].append({"winding_id": winding, "path": f"machine/pf_coils/{name}",
                                      "axes": ["R", "Z"], "unit": "m", "filaments": coordinates,
                                      "resource_axis_units": units, "modeled_turns": turns})
        grouped = {"PF7_PF9", "PF8_PF10", "IC"}
        if (set(windings) != set(circuit_axis)
                or any(len(items) != (2 if circuit in grouped else 1) for circuit, items in windings.items())
                or len({item["winding_id"] for items in windings.values() for item in items}) != 16):
            raise ValueError("Modeled EAST winding membership differs from the registered 16-winding geometry")
        outline, units = _rz(table["boundary/wall"])
        if len(outline) != 40:
            raise ValueError("Expected the registered 40-point EAST vessel inner wall")
    with h5py.File(pcpf_mapping, "r") as archive:
        _resource(archive)
        source_order = np.asarray(archive["mapping/solver_from_pcpf"])
        if source_order.dtype.kind not in "iu" or tuple(source_order.tolist()) != REGISTERED_SOURCE_ORDER:
            raise ValueError("EAST PCPF source permutation differs from its registered mapping revision")
    mapping = {PCPF_CHANNELS[index]: circuit for index, circuit in zip(source_order, PCPF_CIRCUITS, strict=True)}
    version_inputs = {name: source["sha256"] for name, source in sources.items()}
    version = sha256(json.dumps(version_inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    wall = {"path": "machine/boundary/wall", "axes": ["R", "Z"], "unit": "m", "outline": outline,
            "resource_axis_units": units, "geometry_role": "tokevolve_modeled_vessel_inner_wall"}
    return EastGeometry(version, sources, mapping, dict(windings), wall)


def _attach(device, shot_id, source, fields, geometry):
    if device != "EAST":
        raise ValueError("The registered PCPF geometry is specific to EAST")
    identity = {"geometry_id": GEOMETRY_ID, "geometry_version": geometry.version}
    updates = [(source, {**identity, "geometry_sources": deepcopy(geometry.sources),
                         "modeled_vessel_inner_wall": deepcopy(geometry.vessel_inner_wall),
                         "geometry_role": "registered_static_model_geometry"})]
    attached = {}
    for path, metadata in fields:
        archive, _, channel = path.partition("/")
        if archive != PCPF_SOURCE or channel not in geometry.pcpf_to_circuit:
            continue
        if channel in attached:
            raise ValueError(f"Duplicate exact EAST PCPF field: {path}")
        circuit = geometry.pcpf_to_circuit[channel]
        attached[channel] = circuit
        updates.append((metadata, {**identity, "geometry_circuit_id": circuit, "geometry_source_channel": channel,
                                  "geometry_modeled_windings": deepcopy(geometry.windings[circuit]),
                                  "geometry_mapping_source": deepcopy(geometry.sources["pcpf_mapping"]),
                                  "geometry_calibration_applied": False}))
    for metadata, update in updates:
        if any(key in metadata and metadata[key] != value for key, value in update.items()):
            raise ValueError(f"Conflicting registered geometry in EAST:{shot_id}")
    for metadata, update in updates:
        metadata.update(update)
    return attached


def attach_east_geometry(shot, geometry):
    """按原字段路径补充静态几何与电路 ID。原值、原时钟和 EFIT 限制器原样保留。"""
    fields = ((signal.path, signal.metadata) for signal in shot.signals)
    return _attach(shot.device, shot.shot_id, shot.metadata, fields, geometry)


def attach_east_geometry_metadata(payload, geometry):
    """在内存中补齐已对齐的 shot.json。数组引用、字段顺序和 layout_id 原样保留。"""
    shot_id = payload.get("shot_id")
    source, fields = payload.get("source"), payload.get("fields")
    if (not isinstance(shot_id, str) or not shot_id.isascii() or not shot_id.isdecimal()
            or not isinstance(payload.get("layout_id"), str) or not payload["layout_id"]
            or not isinstance(source, dict) or not isinstance(fields, list) or payload.get("field_count") != len(fields)
            or any(not isinstance(field, dict) or not isinstance(field.get("path"), str)
                   or not isinstance(field.get("source_metadata"), dict) for field in fields)
            or len({field["path"] for field in fields}) != len(fields)):
        raise ValueError("Expected an aligned EAST shot.json with consistent identity and fields")
    return _attach(payload.get("device"), shot_id, source,
                   ((field["path"], field["source_metadata"]) for field in fields), geometry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", type=Path, required=True, help="TokEvolve east/common/east_common.h5")
    parser.add_argument("--pcpf-mapping", type=Path, required=True, help="TokEvolve east/parameters/pcpf_mapping/mapping.h5")
    parser.add_argument("--archive-root", type=Path, help="Optional EAST raw root for a read-only shot check")
    parser.add_argument("--shot", help="Shot ID for the read-only check")
    parser.add_argument("--aligned-shot", type=Path, help="Optional existing shot.json for a read-only metadata check")
    args = parser.parse_args()
    if bool(args.archive_root) != bool(args.shot):
        parser.error("Supply --archive-root and --shot together")
    if args.aligned_shot and args.shot:
        parser.error("Choose the raw shot or aligned metadata check")
    geometry = load_east_geometry(args.machine.resolve(), args.pcpf_mapping.resolve())
    report = {"geometry_id": GEOMETRY_ID, "geometry_version": geometry.version, "sources": geometry.sources,
              "registered_pcpf": geometry.pcpf_to_circuit, "vessel_inner_wall_points": len(geometry.vessel_inner_wall["outline"])}
    if args.shot:
        from a100_east_reader import read_east

        shot = read_east(args.archive_root.resolve(), args.shot)
        report.update(shot=args.shot, attached_pcpf=attach_east_geometry(shot, geometry))
    if args.aligned_shot:
        payload = json.loads(args.aligned_shot.read_bytes())
        report.update(shot=payload.get("shot_id"), layout_id=payload.get("layout_id"),
                      attached_pcpf=attach_east_geometry_metadata(payload, geometry))
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
