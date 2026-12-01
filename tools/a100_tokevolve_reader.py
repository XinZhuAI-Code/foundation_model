"""将已核验的 MAST 30282 TokEvolve 冻结轨迹读入训练视图。"""

from hashlib import file_digest, sha256
import json
from pathlib import Path

import h5py
import numpy as np

from a100_data_types import Shot, Signal
from a100_resampling import sample_lcfs


CASE_ID = "mast_30282_flux_corrected_99"
SOURCE_SHA256 = "48953d95ace01d9385da53c4f9151d115a6c8f7708fcaa89724deda44d062a79"
PARENT_SHOT = "30282"
_TIME = "/fields/time_s"
_PARAM = "/parameters/"
_EQ = "equilibrium/time_slice[]"
_RADIAL = "rho_node_norm"
_PROFILES = "core_profiles/profiles_1d[]"

# 源字段对应训练路径、分片类别、空间坐标和可确认的 IDS 语义。
_FIELDS = {
    "passive_currents_a": ("pf_passive/current", "wave", ("passive",), None),
    "plasma_current_a": ("equilibrium/ip", "equilibrium", (), f"{_EQ}/global_quantities/ip"),
    "r_axis_m": ("equilibrium/magnetic_axis_r", "equilibrium", (), f"{_EQ}/global_quantities/magnetic_axis/r"),
    "z_axis_m": ("equilibrium/magnetic_axis_z", "equilibrium", (), f"{_EQ}/global_quantities/magnetic_axis/z"),
    "kappa": ("equilibrium/elongation", "equilibrium", (), f"{_EQ}/boundary/elongation"),
    "triangularity": ("equilibrium/triangularity", "equilibrium", (), None),
    "li": ("equilibrium/li", "equilibrium", (), None),
    "xpoint_r_m": ("equilibrium/x_point_r", "equilibrium", (), f"{_EQ}/contour_tree/node[]/r"),
    "xpoint_z_m": ("equilibrium/x_point_z", "equilibrium", (), f"{_EQ}/contour_tree/node[]/z"),
    "loop_voltage_v": ("equilibrium/loop_voltage", "equilibrium", (), None),
    "plasma_resistance_ohm": ("equilibrium/plasma_resistance", "equilibrium", (), None),
    "thermal_energy_j": ("transport/thermal_energy", "equilibrium", (), None),
    "density_m3": ("transport/density", "equilibrium", (), None),
    "ohmic_power_w": ("transport/ohmic_power", "equilibrium", (), None),
    "current_shape": ("current/shape", "profile", (_RADIAL,), None),
    "electron_density_profile_m3": ("transport/electron_density", "profile", (_RADIAL,), f"{_PROFILES}/electrons/density"),
    "electron_temperature_profile_ev": ("transport/electron_temperature", "profile", (_RADIAL,),
                                        f"{_PROFILES}/electrons/temperature"),
    "ion_temperature_profile_ev": ("transport/ion_temperature", "profile", (_RADIAL,), f"{_PROFILES}/ion[]/temperature"),
    "equilibrium_flux_2d_wb": ("equilibrium/psi_plasma", "psi", ("Z", "R"), None),
    "equilibrium_jphi_2d_a_m2": ("equilibrium/j_phi", "profile", ("Z", "R"), f"{_EQ}/profiles_2d[]/j_phi"),
    "equilibrium_grid_current_a": ("equilibrium/grid_current", "profile", ("grid_point",), None),
}

_QUALITY = (
    "gs_iteration_converged", "gs_endpoint_pde_residual", "gs_current_integral_relative_error",
    "circuit_converged", "circuit_endpoint_residual", "passive_closure_converged",
    "predictor_converged", "flux_correction_converged", "weighted_flux_fallback",
)


def _coordinates(archive):
    grid = _PARAM + "models.equilibrium.magnetic_grid."
    r, z = archive[grid + "r_grid_m"][:], archive[grid + "z_grid_m"][:]
    rho = archive[_PARAM + "models.transport.environment.rho_node_norm"][:]
    if not (np.array_equal(r, np.broadcast_to(r[0], r.shape))
            and np.array_equal(z, np.broadcast_to(z[:, :1], z.shape))):
        raise ValueError("冻结平衡网格不是直角 R/Z 网格")
    return {
        "R": r[0], "Z": z[:, 0], _RADIAL: rho, "coil": np.arange(13),
        "passive": np.arange(126), "grid_point": np.arange(r.size),
    }


def _read_field(field, spec, time, coordinates, xpoint_found):
    path, kind, axes, ids_path = spec
    values = field[:]
    coords = {axis: coordinates[axis] for axis in axes}
    if values.shape != (len(time), *(len(coords[a]) for a in axes)):
        raise ValueError(f"冻结轨迹字段与坐标维度不符: {field.name} {values.shape}")
    unit = str(field.attrs["units"])
    metadata = {"source_path": field.name, "source_unit": unit, "native_dims": json.loads(field.attrs["dims"])}
    if field.name.endswith(("/xpoint_r_m", "/xpoint_z_m")):
        values = np.where(xpoint_found, values, np.nan)
        metadata["validity_source"] = "/fields/xpoint_found"
    if kind == "psi":
        # 与同文件 Jφ 重放离散 GS 方程，核实了历史 Wb 标签下的每弧度数值。
        metadata.update({
            "source_attribute_unit": unit, "source_unit": "Wb/rad", "flux_component": "plasma_self",
            "canonical_cocos_confirmed": False,
            "flux_unit_evidence": {
                "equation": "Delta* psi = -mu0 R j_phi",
                "max_relative_residual": 1.25e-6,
                "matched_current_field": "/fields/equilibrium_jphi_2d_a_m2",
            },
        })
        unit = "Wb/rad"
    return Signal(path=path, time=time, values=values, time_path=_TIME, unit=unit,
                  role="command" if kind == "command" else "simulated",
                  kind=kind, axes=axes, coords=coords, ids_path=ids_path, metadata=metadata)


def _lcfs(fields, time):
    outline = np.stack((fields["lcfs_r_m"][:], fields["lcfs_z_m"][:]), axis=-1)
    valid = fields["lcfs_valid"][:]
    values = np.stack([sample_lcfs(frame) if good else np.full((32, 2), np.nan)
                       for frame, good in zip(outline, valid, strict=True)])
    return Signal(
        path="equilibrium/lcfs", time=time, values=values, time_path=_TIME, unit="m",
        role="simulated", kind="profile", axes=("boundary_point", "component"),
        coords={"boundary_point": np.arange(32), "component": np.asarray(("R", "Z"))},
        ids_path=f"{_EQ}/boundary/outline/{{r,z}}",
        metadata={"source_paths": ["/fields/lcfs_r_m", "/fields/lcfs_z_m"],
                  "validity_source": "/fields/lcfs_valid", "spatial_resampling": "closed_outline_arclength"},
    )


def _coil_drive(archive, fields, time, coordinates, xpoint_found):
    source = _PARAM + "temporal.coil_current_program_a"
    prescribed = archive[source][:]
    # 该轨迹每步直接重放电流，不能把重放值同时当成模型响应。
    if not np.array_equal(prescribed, fields["coil_currents_a"][:]):
        raise ValueError("冻结轨迹的主动线圈电流与重放输入不一致")
    signal = _read_field(fields["coil_currents_a"], ("pf_active/prescribed_coil_current", "command", ("coil",), None),
                         time, coordinates, xpoint_found)
    signal.metadata.update({
        "source_path": source, "history_path": "/fields/coil_currents_a",
        "drive_type": "prescribed_coil_current_replay", "interpolation": "linear",
    })
    return signal


def read_tokevolve_weighted_flux(path: Path) -> Shot:
    """读取冻结轨迹的原生时钟和物理量。上层负责 1 kHz 映射与发布。"""
    path = Path(path)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"未知的冻结 TokEvolve 轨迹: {path} ({digest})")

    with h5py.File(path, "r") as archive:
        provenance = archive["provenance"].attrs
        case_id = json.loads(provenance["case_id"])
        schema_version = int(archive.attrs["schema_version"])
        if case_id != CASE_ID or schema_version != 5:
            raise ValueError(f"冻结 TokEvolve 轨迹身份不一致: {case_id}, schema {schema_version}")
        fields = archive["fields"]
        time = archive[_TIME][:]
        coordinates = _coordinates(archive)
        xpoint_found = fields["xpoint_found"][:]
        signals = [_read_field(fields[name], spec, time, coordinates, xpoint_found)
                   for name, spec in _FIELDS.items()]
        signals.append(_coil_drive(archive, fields, time, coordinates, xpoint_found))
        signals.append(_lcfs(fields, time))
        diagnostics = archive["diagnostics"]
        metadata = {
            "source_kind": "simulation", "backend": "TokEvolve", "parent_device": "MAST",
            "parent_shot_id": PARENT_SHOT, "trajectory_id": CASE_ID,
            "archive": str(path), "archive_sha256": digest, "source_schema_version": schema_version,
            "source_commit": json.loads(provenance["oracle_source_head"]),
            "source_worktree_dirty": json.loads(provenance["oracle_source_worktree_dirty"]),
            "source_snapshot_sha256": json.loads(provenance["oracle_source_snapshot_sha256"]),
            "source_config_sha256": json.loads(provenance["config_sha256"]),
            "baseline_basis": json.loads(provenance["baseline_basis"]),
            "drive_type": "prescribed_coil_current_replay",
            "training_eligible": False, "quality_class": "archived_regression_reference",
            "quality_basis": {
                "source": "TokEvolve docs/adr/20261022-retire-pressure-prediction-weighted-flux.md",
                "reason": "retired weighted-flux correction does not implement the Faraday flux balance",
                "ip_rmse_a": 14000.0, "ip_hold_baseline_rmse_a": 7700.0,
            },
            "native_status": {name: fields[name][:] for name in ("step", "lcfs_valid", "xpoint_found", "topology_code")},
            "native_diagnostics": {
                name: {"step": diagnostics[name]["step"][:], "value": diagnostics[name]["value"][:]}
                for name in _QUALITY
            },
            "source_only_arrays": [
                "/fields/applied_voltage_v", _PARAM + "temporal.voltage_program_v",
                _PARAM + "temporal.control_reference_program", _PARAM + "temporal.plasma_source_program",
                "/fields/equilibrium_source_mask", "/fields/transport_density_anchor_m3",
                "/fields/transport_thermal_energy_anchor_j", "/fields/transport_use_moment_anchors",
            ],
        }
    return Shot(device="MAST", shot_id=PARENT_SHOT, signals=signals, skipped=[], metadata=metadata)


_REPAIRED_ARCHIVE_REVISION = "eaa31726d717c11eac55b235557ebc4524f82ca7"
_REPAIRED_PRODUCER_REVISION = "b835011eb8d8305d235f8eb6c3e8e1578f939c34"
_REPAIRED_CASE = "mast-30282-strict-v2"
_REPAIRED_TIME = "metadata.json:time"
_REPAIRED_RADIAL = "rho_cell_center_norm"
# NPZ 固定仓库归档字节，文本哈希使用 Git 中的 LF。生产端另有一套输出哈希。
_REPAIRED_HASHES = {
    "output.npz": "b1e537e5a438555bc21ba6a94e7ff581efdffd5aa822165bf3e0b554a19fb21f",
    "metadata.json": "352b24675b0202df5cca8be7c0d45ad108c469cc8fcab01d2cf2262b5d270ec8",
    "benchmark.json": "c171c077e829d421afdd08e304f71a8475a266a6c40173010ba601717e6ac7a0",
    "resolved_config.json": "571aa867cdc669b80572d04a36ec4334dec5134d0ce13559c2cec5de88b62439",
    "provenance.json": "557f5d028fe20410107ca5242e6ffea270ca4e53061371b51f30940f737c11be",
    "runtime-repair.patch": "dddddbc63b4f95285ad1d9f70a294541f29dbde3c920f6a1a6d6bb72459dc6ef",
}

_REPAIRED_FIELDS = {
    "state.ip": ("equilibrium/ip", "A", "equilibrium", (), f"{_EQ}/global_quantities/ip"),
    "state.r_axis": ("equilibrium/magnetic_axis_r", "m", "equilibrium", (), f"{_EQ}/global_quantities/magnetic_axis/r"),
    "state.z_axis": ("equilibrium/magnetic_axis_z", "m", "equilibrium", (), f"{_EQ}/global_quantities/magnetic_axis/z"),
    "state.kappa": ("equilibrium/elongation", "1", "equilibrium", (), f"{_EQ}/boundary/elongation"),
    "state.li": ("equilibrium/li", "1", "equilibrium", (), None),
    "state.thermal_energy": ("transport/thermal_energy", "J", "equilibrium", (), None),
    "state.density": ("transport/density", "m^-3", "equilibrium", (), None),
    "state.passive_current": ("pf_passive/current", "A", "wave", ("passive",), None),
    "equilibrium_solution.triangularity": ("equilibrium/triangularity", "1", "equilibrium", (), None),
    "equilibrium_solution.psi_axis": ("equilibrium/psi_axis", "Wb/rad", "equilibrium", (), None),
    "equilibrium_solution.psi_boundary": ("equilibrium/psi_boundary", "Wb/rad", "equilibrium", (), None),
    "equilibrium_grid_diagnostics.psi_total": ("equilibrium/psi_total", "Wb/rad", "psi", ("Z", "R"),
                                               f"{_EQ}/profiles_2d[]/psi"),
    "equilibrium_solution.j_tor": ("equilibrium/j_phi", "A/m^2", "profile", ("Z", "R"), f"{_EQ}/profiles_2d[]/j_phi"),
    "equilibrium_solution.plasma_current_grid": ("equilibrium/grid_current", "A", "profile", ("grid_point",), None),
    "radial_transport_profile.electron_density": ("transport/electron_density", "m^-3", "profile", (_REPAIRED_RADIAL,),
                                                  f"{_PROFILES}/electrons/density"),
    "radial_transport_profile.electron_temperature": ("transport/electron_temperature", "eV", "profile",
                                                      (_REPAIRED_RADIAL,), f"{_PROFILES}/electrons/temperature"),
    "radial_transport_profile.ion_temperature": ("transport/ion_temperature", "eV", "profile",
                                                 (_REPAIRED_RADIAL,), f"{_PROFILES}/ion[]/temperature"),
}
_REPAIRED_STATUS = (
    "status.code", "status.iterations", "status.residual", "strict_gs_acceptance.accepted",
    "strict_gs_acceptance.endpoint_valid", "strict_gs_acceptance.gs_pde_residual",
    "strict_gs_acceptance.circuit_residual", "strict_gs_acceptance.ip_circuit_residual",
    "full_coupled_diagnostics.failure_reason_code",
)


def _repaired_bundle(path):
    bundle = {}
    for name, expected in _REPAIRED_HASHES.items():
        if name == "output.npz":
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
        else:
            contents = path.with_name(name).read_bytes().replace(b"\r\n", b"\n")
            digest = sha256(contents).hexdigest()
        if digest != expected:
            raise ValueError(f"TokEvolve 归档与固定来源不符: {name} ({digest})")
        if name.endswith(".json"):
            bundle[name] = json.loads(contents)
    return bundle


def _repaired_coordinates(data, config):
    r, z = data["equilibrium_setup.r_grid"], data["equilibrium_setup.z_grid"]
    if not (np.array_equal(r, np.broadcast_to(r[0], r.shape))
            and np.array_equal(z, np.broadcast_to(z[:, :1], z.shape))):
        raise ValueError("参考轨迹平衡网格不是直角 R/Z 网格")
    n_rho = config["models"]["transport"]["options"]["n_rho"]
    # b835011e 的径向输运采用等宽面之间的单元中心，端点不在原生剖面内。
    faces = np.linspace(0, 1, n_rho + 1)
    machine = config["machine"]
    return {
        "R": r[0], "Z": z[:, 0], _REPAIRED_RADIAL: (faces[:-1] + faces[1:]) / 2,
        "coil": np.asarray(machine["coil_names"]),
        "passive": np.asarray([item["name"] for item in machine["passive_structures"]]),
        "grid_point": np.arange(r.size),
    }


def _repaired_signal(name, spec, time, values, coordinates, *, time_path=_REPAIRED_TIME, metadata=None):
    path, unit, kind, axes, ids_path = spec
    coords = {axis: coordinates[axis] for axis in axes}
    if values.shape != (len(time), *(len(coords[a]) for a in axes)) or not np.isfinite(values).all():
        raise ValueError(f"参考轨迹字段无效: {name} {values.shape}")
    return Signal(
        path=path, time=time, values=values, time_path=time_path, unit=unit,
        role="command" if kind == "command" else "simulated", kind=kind, axes=axes,
        coords=coords, ids_path=ids_path, metadata={"source_path": name, **(metadata or {})},
    )


def _repaired_programs(config, data, time, coordinates):
    scenario = config["scenario"]
    commands = scenario["magnetic_drive"]["coil_current"]
    replay = np.column_stack([np.interp(time, *np.asarray(commands[name]).T) for name in coordinates["coil"]])
    if not np.array_equal(replay, data["state.coil_current"]):
        raise ValueError("参考轨迹的主动线圈电流与输入波形重放不一致")
    metadata = {
        "interpolation": "linear", "sampled_at_trajectory_endpoints": True,
        "history_path": "output.npz:state.coil_current", "drive_type": "prescribed_coil_current_replay",
    }
    yield _repaired_signal(
        "resolved_config.json:scenario/magnetic_drive/coil_current",
        ("pf_active/prescribed_coil_current", "A", "command", ("coil",), None),
        time, replay, coordinates, metadata={**metadata, "source_native_knots": commands},
    )
    for name, unit in (("aux_power", "W"), ("fueling_rate", "s^-1")):
        knots = scenario["plasma_sources"][name]
        yield _repaired_signal(
            f"resolved_config.json:scenario/plasma_sources/{name}", (f"transport/{name}_command", unit, "command", (), None),
            time, np.interp(time, *np.asarray(knots).T), coordinates,
            metadata={"interpolation": "linear", "sampled_at_trajectory_endpoints": True, "source_native_knots": knots},
        )


def read_tokevolve_repaired_reference(path: Path) -> Shot:
    """读取已归档的 50 ms MAST 30282 严格求解参考轨迹。"""
    path = Path(path)
    bundle = _repaired_bundle(path)
    config, benchmark = bundle["resolved_config.json"], bundle["benchmark.json"]
    provenance, timing = bundle["provenance.json"], bundle["metadata.json"]["time"]
    case, scenario = config["case"], config["scenario"]
    steps = int(timing["n_steps"])
    if not (
        str(case["shot"]) == PARENT_SHOT and case["device"] == "MAST" and case["case_id"] == _REPAIRED_CASE
        and provenance["revision"] == benchmark["repository_head_sha"] == _REPAIRED_PRODUCER_REVISION
        and provenance["repair_sha256"] == _REPAIRED_HASHES["runtime-repair.patch"]
        and steps == benchmark["n_steps"] == scenario["n_steps"] == 50
        and timing["start"] == scenario["t_start"] and timing["interval"] == scenario["dt"] == 0.001
        and benchmark["all_steps_success"] and benchmark["all_recorded_values_finite"]
        and benchmark["propagator_options"]["acceptance_mode"] == "strict_v2"
    ):
        raise ValueError("TokEvolve 参考轨迹身份、时钟或原生验收不符")
    time = timing["start"] + timing["interval"] * np.arange(steps + 1)
    with np.load(path, allow_pickle=False) as data:
        quality = {name: data[name] for name in _REPAIRED_STATUS}
        if not (
            all(values.shape == (steps,) and np.isfinite(values).all() for values in quality.values())
            and not quality["status.code"].any() and not quality["full_coupled_diagnostics.failure_reason_code"].any()
            and quality["strict_gs_acceptance.accepted"].all() and quality["strict_gs_acceptance.endpoint_valid"].all()
        ):
            raise ValueError("参考轨迹未通过全部 strict_v2 端点验收")
        coordinates = _repaired_coordinates(data, config)
        signals = []
        for name, spec in _REPAIRED_FIELDS.items():
            metadata = {}
            if spec[1] == "Wb/rad":
                metadata = {"flux_component": "total", "canonical_cocos_confirmed": False}
            if spec[2] == "psi":
                metadata["flux_unit_evidence"] = {
                    "equation": "Delta* psi = -mu0 R j_phi on plasma-current support",
                    "median_lhs_rhs_scale": 0.99953637, "max_relative_residual": 0.00394941,
                    "matched_current_field": "output.npz:equilibrium_solution.j_tor",
                }
            if _REPAIRED_RADIAL in spec[3]:
                metadata["coordinate_evidence"] = "b835011e radial_thermal_particle_1d._radial_grid; uniform cell centers"
            signals.append(_repaired_signal("output.npz:" + name, spec, time, data[name], coordinates, metadata=metadata))
        signals.extend(_repaired_programs(config, data, time, coordinates))
        valid = data["equilibrium_solution.lcfs_valid"]
        xpoints = data["equilibrium_solution.xpoint_found"]
        if valid.shape != time.shape or not valid.all() or xpoints.shape != time.shape or xpoints.any():
            raise ValueError("参考轨迹拓扑记录与归档身份不符")
        outlines = np.stack((data["equilibrium_solution.lcfs_r"], data["equilibrium_solution.lcfs_z"]), axis=-1)
        signals.append(_repaired_signal(
            "output.npz:equilibrium_solution.{lcfs_r,lcfs_z}",
            ("equilibrium/lcfs", "m", "profile", ("boundary_point", "component"), f"{_EQ}/boundary/outline/{{r,z}}"),
            time, np.stack([sample_lcfs(frame) for frame in outlines]),
            {"boundary_point": np.arange(32), "component": np.asarray(("R", "Z"))},
            metadata={"validity_source": "output.npz:equilibrium_solution.lcfs_valid",
                      "spatial_resampling": "closed_outline_arclength"},
        ))
        signals.append(_repaired_signal(
            "output.npz:full_coupled_diagnostics.loop_voltage", ("equilibrium/loop_voltage", "V", "equilibrium", (), None),
            time[1:], data["full_coupled_diagnostics.loop_voltage"], {}, time_path=_REPAIRED_TIME + ":step_end",
            metadata={"sampling_role": "completed_interval_end"},
        ))
        metadata = {
            "source_kind": "simulation", "backend": "TokEvolve", "parent_device": "MAST", "parent_shot_id": PARENT_SHOT,
            "trajectory_id": _REPAIRED_CASE + "-b835011e-repaired-50ms",
            "archive": str(path), "archive_sha256": _REPAIRED_HASHES["output.npz"],
            "archive_import_commit": _REPAIRED_ARCHIVE_REVISION, "archive_sha256_manifest": _REPAIRED_HASHES,
            "archive_text_hash_normalization": "LF", "source_commit": provenance["revision"],
            "source_patch_sha256": provenance["repair_sha256"], "source_snapshot_sha256": provenance["source_sha256"],
            "producer_output_sha256_manifest": provenance["outputs_sha256"],
            "source_resource_id": case["resource_id"], "source_resource_digest": case["resource_digest"],
            "source_calibration_id": case["calibration_id"], "source_calibration_digest": case["calibration_digest"],
            "source_calibration_labels": case["labels"],
            "reference_status": provenance["reference_status"],
            "drive_type": "prescribed_coil_current_replay", "quality_class": "simulation_commissioning_reference",
            "training_eligible": False, "experimental_quality_verified": False,
            "quality_basis": {
                "acceptance_mode": "strict_v2", "accepted_steps": steps,
                "max_endpoint_residual": float(quality["status.residual"].max()),
                "max_gs_pde_residual": float(quality["strict_gs_acceptance.gs_pde_residual"].max()),
                "max_circuit_residual": float(quality["strict_gs_acceptance.circuit_residual"].max()),
                "initialization_residual": benchmark["initialization_residual"],
                "calibration_limitation": "plasma-resistance-0p01-diagnostic",
            },
            "native_status": {"lcfs_valid": valid, "xpoint_found": xpoints,
                              "gs_converged": data["equilibrium_solution.converged"]},
            "native_diagnostics": {"step_end_time_s": time[1:], "fields": quality},
        }
    return Shot(device="MAST", shot_id=PARENT_SHOT, signals=signals,
                skipped=["equilibrium/x_point_r,z: no X-point found in the reference trajectory"], metadata=metadata)
