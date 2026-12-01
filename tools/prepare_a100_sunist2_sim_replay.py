"""将已登记的 TokEvolve OF1 回放转换成 1 kHz 的 10 点平衡窗口。"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import mkdtemp

import h5py
import numpy as np

from a100_data_types import Shot, Signal
from a100_resampling import DT, TIME_TOLERANCE, VALID, grid_psi, sample_lcfs
from prepare_a100_data import WINDOW_LENGTHS, _axis, _hash_file, _write_shot, write_json


DEVICE = "SUNIST2"
RECIPE = "sunist2_of1_current_replay_pilot"
SOURCE_COMMIT = "66c0bd99dcf58b5bc69bb899f673ec168b1977c1"
RUNNER_SHA = "68eded2385aa4e4c8ef14c41c8124479248612574bda0327032b33f027ed090d"
WALL_SHA = "ac395a203574ae6e7f22184ced4a717bdac74463f39bcf4f1bbc0218ad85338e"
ABSOLUTE_CLOCK = "clock.absolute_native.npy"
COIL_ORDER = ("CS1", "CS2", "CS3", "PFP0", "MCP1", "MCP2", "PFP3", "PFP2", "PFP1", "PFP4", "PFP5")
NATIVE_FILES = ("run_manifest.json", "acceptance.json", "metrics.json", "history.csv", "gs_history.npz",
                "psi_components.npz", "current_profile.npz")
CASES = {
    ("250626030", "te03"): (
        "c210bf7d2b42f0c22926b4b838468b50374965aa0dc9a0a59de516263e35f1b4",
        (
            "a783297bb0793728fbf28d375cfc869928b28d2c98e7c440d6da41ceb3a3b46e",
            "6079c727c4135ce4b77ba506069b00307f7727436385640bde242d9605a25671",
            "9426b3d22b8531482879608caa7de7ac12483f725f8b9c90f4252a6b1d586e22",
            "aa03919cc8edbf5d0bdbdd0fab949fc44a19d2a7440bc29fdb59d2271b1b1fa9",
            "3332bfb4e35c4b8cdbceb94355f9e6c18cd37f254060d2dad5debd612ceae2f0",
            "57dcc5386a44f30d7e66475cb51d2da055ede775ecb4ca56c06d317cd070e2cc",
            "2956322a827f0c9eb8c323d78a41e3ae35bfa4acd6e8ce27e28487893b8ddc34",
        ),
    ),
    ("250626030", "te05"): (
        "c210bf7d2b42f0c22926b4b838468b50374965aa0dc9a0a59de516263e35f1b4",
        (
            "9f8adf117c2d5c50ea865b749dbb3de8dc183df158515a54d05a745a62ee3194",
            "06e61769ef02498da2f69c084c0ccae7e15de9e140231bbc372cb0da78939ac4",
            "2ed4bafa48946a9549d5ad3e686c67f7c33f21cd4770b9e8130abbf08abbbede",
            "a468818fbbf72829c50d5269a4c7a43a97f363e57b01570a4514d45979ae8efe",
            "10e7d059deca37d63614412b1097171f6786e162792e67426a3d73591ecc5a12",
            "94fa2ea9b9f30c35b17f7eec3b6298da434e431a42dc7663759382cf32e5cb8c",
            "056dc82b7219b8701cfe0d5ff627ec0b41bad0ff71a4a3e16da5e1f21abcbfd2",
        ),
    ),
    ("251016018", "te05"): (
        "23da973e6b0052d2c9e0881421e4c85a1afedf64f9402873225a99164b4feb01",
        (
            "97e96e49665a58a5fdaf1521cdabd62a1dd5e70e346372cf91b8c4ec65b28cd1",
            "3ba4a7f93bbf568032a16842897296d56bc965bd4c405c8e2d2e63b5a06d607c",
            "04938e003cd93998580f2d0327b6daf03fc95cd63c37ee3e209c89a4b5af0086",
            "e00b831258dfe35e513a006b0fc223fccdb6f9ad551f411bb0315f3aaf7b769e",
            "eabc939c17e2f91b0c6251b9e0e9e6dde45982d302f8f761d2069bc3597e0566",
            "14b657c97914d2cd96305eca62c423c78d3897ca665b99e4d53689c513b46a6b",
            "deb47980c3b6edf05670fa6d5c3c247643f835360b1e118046cb23bc9de0d7ce",
        ),
    ),
}


def _text_bytes(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def _source_grid(wall_path):
    contents = _text_bytes(wall_path)
    if sha256(contents).hexdigest() != WALL_SHA:
        raise ValueError(f"Unexpected producer wall geometry: {wall_path}")
    wall = json.loads(contents)
    # 生产算例以设备壁为边界，66×66 均匀网格且 padding=0。
    return {axis: np.linspace(min(wall[key]), max(wall[key]), 66)
            for axis, key in (("R", "r_m"), ("Z", "z_m"))}


def _load_replay(archive_path, parent, time):
    with h5py.File(archive_path, "r") as archive:
        shot = archive[parent]
        raw_time = shot["t"][:]
        first = int(np.searchsorted(raw_time, time[0]))
        last = first + len(time)
        if not np.array_equal(raw_time[first:last], time):
            raise ValueError(f"Archived coil times do not match simulator samples: {parent}")
        names = tuple(shot["msr_names/coils"].asstr()[:])
        if len(names) != len(COIL_ORDER) or set(names) != set(COIL_ORDER):
            raise ValueError(f"Unexpected recorded coil names: {parent}")
        raw_current = shot["measurement/coils"][:, first:last]
        current = raw_current[[names.index(name) for name in COIL_ORDER]].T
    if current.shape != (len(time), len(COIL_ORDER)) or not np.isfinite(current).all():
        raise ValueError(f"Missing or invalid coil commands: {parent}")
    return current


def _flux_check(psi, plasma, current_density, coordinates):
    if not np.isfinite(psi).all() or not np.isfinite(plasma).all() or not np.isfinite(current_density).all():
        raise ValueError("Nonfinite simulated flux or current density")
    radius = coordinates["R"]
    dr = radius[1] - radius[0]
    dz = coordinates["Z"][1] - coordinates["Z"][0]
    center = plasma[:, 1:-1, 1:-1]
    inner_radius = radius[None, None, 1:-1]
    radial = (plasma[:, 1:-1, 2:] - 2 * center + plasma[:, 1:-1, :-2]) / dr**2
    first = (plasma[:, 1:-1, 2:] - plasma[:, 1:-1, :-2]) / (2 * dr * inner_radius)
    vertical = (plasma[:, 2:, 1:-1] - 2 * center + plasma[:, :-2, 1:-1]) / dz**2
    rhs = -4e-7 * np.pi * inner_radius * current_density[:, 1:-1, 1:-1]
    residual = np.linalg.norm(radial + vertical - first - rhs, axis=(1, 2)) / np.linalg.norm(rhs, axis=(1, 2))
    if not np.isfinite(residual).all() or np.max(residual) >= 1e-8:
        raise ValueError("Native plasma flux does not satisfy the per-radian discrete GS convention")
    return float(residual.max())


def _read_case(case, archive, coordinates, target):
    manifest_bytes = _text_bytes(case / "run_manifest.json")
    manifest_digest = sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    parent = str(manifest["shot"])
    registered = next(((variant, spec) for (shot, variant), spec in CASES.items()
                       if shot == parent and spec[1][0] == manifest_digest), None)
    if registered is None:
        raise ValueError(f"Unregistered OF1 replay: {case}")
    variant, (archive_sha, known_files) = registered
    file_hashes = dict(zip(NATIVE_FILES, known_files, strict=True))
    for name, expected in file_hashes.items():
        path = case / name
        actual = _hash_file(path) if name.endswith(".npz") else sha256(_text_bytes(path)).hexdigest()
        if actual != expected:
            raise ValueError(f"Unregistered OF1 replay artifact: {path}")
    if (manifest["archive_sha256"] != archive_sha or _hash_file(archive) != archive_sha
            or manifest["git_sha"] != SOURCE_COMMIT or manifest["runner_sha256"] != RUNNER_SHA
            or manifest["primary_ip_channel"] != "of1_equilibrium_ip_a"
            or tuple(manifest["coil_order"]) != ("x", *COIL_ORDER)
            or manifest["psi_axis_order"] != ["z", "r"] or manifest["grid"] != [66, 66]):
        raise ValueError(f"Inconsistent producer or parent provenance: {parent}")
    acceptance = json.loads(_text_bytes(case / "acceptance.json"))
    steps = manifest["n_steps"]
    if (not all(acceptance[name] is True for name in ("all_finite", "all_steps_accepted", "no_physical_blend"))
            or acceptance["status_codes"] != [0] * steps or acceptance["failure_reason_codes"] != [0] * steps):
        raise ValueError(f"Replay failed all-step acceptance: {parent}")

    scalar = np.genfromtxt(case / "history.csv", delimiter=",", names=True)
    with (np.load(case / "gs_history.npz", allow_pickle=False) as gs,
          np.load(case / "psi_components.npz", allow_pickle=False) as components,
          np.load(case / "current_profile.npz", allow_pickle=False) as profile):
        time = np.asarray(gs["time_s"], dtype=np.float64)
        if (time.shape != (steps + 1,) or not np.array_equal(time, components["time_s"])
                or not np.array_equal(time, scalar["time_s"])
                or [time[0], time[-1]] != manifest["window_s"]
                or not np.allclose(np.diff(time), manifest["dt_s"], rtol=0, atol=1e-12)):
            raise ValueError(f"Inconsistent native clocks: {parent}")
        current = _load_replay(archive, parent, time)
        flux = {component: components[f"psi_{component}_wb"] for component in ("total", "active", "passive", "plasma")}
        jphi = gs["j_tor_a_m2"]
        psi_norm, support = gs["psi_norm_grid"], gs["source_mask"]
        if any(array.shape != (len(time), 66, 66) or not np.isfinite(array).all()
               for array in (*flux.values(), jphi, psi_norm, support)) or support.dtype != np.dtype(bool):
            raise ValueError(f"Inconsistent native GS grid: {parent}")
        if not np.allclose(flux["total"], flux["active"] + flux["passive"] + flux["plasma"],
                           rtol=0, atol=1e-12):
            raise ValueError(f"Flux components do not sum to the saved total: {parent}")
        pde_residual = _flux_check(flux["total"], flux["plasma"], jphi, coordinates)
        owner = str(profile["owner"].item())
        if (owner != "current_diffusion_projected_to_gs" or not np.array_equal(profile["time_s"], time)
                or not np.array_equal(profile["j_tor_a_m2"], jphi)
                or not np.array_equal(profile["ip_a"], scalar["ip_a"])):
            raise ValueError(f"Current profile archive differs from the GS and scalar data: {parent}")
        outlines = np.stack((gs["lcfs_r_m"], gs["lcfs_z_m"]), axis=-1)
        if (outlines.shape != (len(time), 181, 2) or not np.isfinite(outlines).all()
                or not np.allclose(outlines[:, 0], outlines[:, -1], rtol=0, atol=1e-8)):
            raise ValueError(f"Invalid simulated LCFS: {parent}")
        snapshots = {
            "ip": (scalar["ip_a"], "A", "history.csv:ip_a"),
            "li": (scalar["li"], "1", "history.csv:li"),
            "magnetic_axis_r": (gs["r_axis_m"], "m", "gs_history.npz:r_axis_m"),
            "magnetic_axis_z": (gs["z_axis_m"], "m", "gs_history.npz:z_axis_m"),
            "elongation": (gs["kappa"], "1", "gs_history.npz:kappa"),
            "triangularity": (gs["triangularity"], "1", "gs_history.npz:triangularity"),
        }
    if any(values.shape != time.shape or not np.isfinite(values).all() for values, _, _ in snapshots.values()):
        raise ValueError(f"Invalid simulated scalars: {parent}")

    # 让同一绝对源窗内的最后一个完整毫秒落在统一的 8 ms 窗口锚点。
    end_tick = int(np.floor((time[-1] + TIME_TOLERANCE) / DT))
    origin = end_tick * DT
    clock = time - origin
    native = np.abs(clock - np.rint(clock / DT) * DT) <= TIME_TOLERANCE
    if np.count_nonzero(native) != 10:
        raise ValueError(f"Expected ten native 1 kHz equilibrium snapshots: {parent}")
    snapshot_clock = "gs_history.npz:time_s[on_1khz_grid]-origin"
    signals = [Signal(
        "pf_active/prescribed_coil_current", clock, current, f"{parent}/t-origin", "A", "command", "command",
        ("coil",), {"coil": np.asarray(COIL_ORDER)},
        metadata={"source_path": f"{parent}/measurement/coils", "interpolation": "linear",
                  "drive_type": "prescribed_coil_current_replay", "virtual_zero_coil_excluded": "x"},
    )]
    for key, (values, unit, path) in snapshots.items():
        signals.append(Signal(f"equilibrium/{key}", clock[native], values[native], snapshot_clock,
                              unit, "simulated", "equilibrium", metadata={"source_path": path}))
    flux_evidence = {"equation": "Delta* psi_plasma = -mu0 R j_phi", "max_relative_residual": pde_residual}
    spatial_coords = {**target, "source_R": coordinates["R"], "source_Z": coordinates["Z"]}
    spatial = [
        (f"psi_{component}", flux[component], "Wb/rad", None,
         {"source_path": f"psi_components.npz:psi_{component}_wb", "flux_component": component,
          "flux_unit_evidence": flux_evidence, "canonical_cocos_confirmed": False})
        for component in ("active", "passive", "plasma")
    ]
    spatial.extend([
        ("j_phi", jphi, "A/m^2", "equilibrium/time_slice[]/profiles_2d[]/j_phi",
         {"source_path": "gs_history.npz:j_tor_a_m2", "current_profile_owner": owner,
          "duplicate_source_path": "current_profile.npz:j_tor_a_m2"}),
        ("psi_norm_grid", psi_norm, "1", None, {"source_path": "gs_history.npz:psi_norm_grid"}),
        ("gs_source_support", support, "1", None,
         {"source_path": "gs_history.npz:source_mask", "mask_semantics": "gs_plasma_source_support"}),
    ])
    for key, values, unit, ids_path, metadata in spatial:
        method = "nearest" if values.dtype == np.dtype(bool) else "linear"
        mapped = grid_psi(values[native], coordinates["R"], coordinates["Z"], target["R"], target["Z"], method=method)
        signals.append(Signal(f"equilibrium/{key}", clock[native], mapped, snapshot_clock, unit, "simulated",
                              "profile", ("Z", "R"), spatial_coords, ids_path,
                              {**metadata, "spatial_resampling": method}))
    signals.extend([
        Signal("equilibrium/psi_total", clock[native], flux["total"][native], snapshot_clock,
               "Wb/rad", "simulated", "psi", ("Z", "R"), coordinates,
               ids_path="equilibrium/time_slice[]/profiles_2d[]/psi",
               metadata={"source_path": "psi_components.npz:psi_total_wb", "source_unit": "Wb/rad",
                         "flux_component": "total", "canonical_cocos_confirmed": False,
                         "flux_unit_evidence": flux_evidence}),
        Signal("equilibrium/lcfs", clock[native], np.stack([sample_lcfs(frame) for frame in outlines[native]]),
               snapshot_clock, "m", "simulated", "profile", ("boundary_point", "component"),
               {"boundary_point": np.arange(32), "component": np.asarray(("R", "Z"))},
               metadata={"source_paths": ["gs_history.npz:lcfs_r_m", "gs_history.npz:lcfs_z_m"],
                         "spatial_resampling": "closed_outline_arclength"}),
    ])
    trajectory = f"sunist2-{parent}-of1-region-{variant}-replay-10ms"
    metadata = {
        "source_kind": "simulation", "backend": "TokEvolve", "parent_device": DEVICE,
        "parent_shot_id": parent, "trajectory_id": trajectory, "recipe": RECIPE, "replay_variant": variant,
        "training_eligible": True, "quality_class": "numerically_accepted_current_replay_pilot",
        "training_scope": "10-point equilibrium MAE with prescribed real coil currents",
        "drive_type": "prescribed_coil_current_replay", "source_commit": SOURCE_COMMIT,
        "archive": str(archive), "archive_sha256": archive_sha, "source_case": str(case),
        "source_artifact_sha256": file_hashes, "source_wall_sha256": WALL_SHA, "producer_manifest": manifest,
        "quality_basis": {"accepted_steps": steps, "no_physical_blend": True,
                          "comparison": json.loads(_text_bytes(case / "metrics.json"))},
        "native_clock": {"absolute_time_file": ABSOLUTE_CLOCK, "origin_s": origin,
                         "absolute_s": "view_time_s + origin_s", "anchor_absolute_tick": end_tick,
                         "absolute_window_s": manifest["window_s"]},
        "geometry_id": "sunist2-fbee-of1-replay", "geometry_version": SOURCE_COMMIT,
    }
    return Shot(DEVICE, trajectory, signals, [], metadata), time


def run(cases, wall, reference, output):
    if output.exists():
        raise FileExistsError(output)
    source_coordinates = _source_grid(wall)
    grid = json.loads(reference.read_text(encoding="utf-8"))["devices"][DEVICE]
    grids = {DEVICE: {axis: _axis(grid, axis) for axis in ("R", "Z")}}
    if any(len(axis) != 65 for axis in grids[DEVICE].values()):
        raise ValueError("Expected registered 65x65 target R/Z grid")
    records = [_read_case(case, archive, source_coordinates, grids[DEVICE]) for case, archive in cases]
    if len({shot.shot_id for shot, _ in records}) != len(records):
        raise ValueError("Duplicate replay trajectory")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    summaries = []
    for shot, absolute_time in records:
        temporary = staging / shot.shot_id
        summary = _write_shot(temporary, shot, DEVICE, grids)
        windows = np.load(temporary / "windows.npy", allow_pickle=False)
        windows = windows[windows["kind"] == 1]
        if (len(windows) != 1 or windows[0]["window_length_flags"] != 1
                or summary["first_tick"] + int(windows[0]["end_row"]) != 0
                or summary["skipped_count"] or not summary["has_psi"]):
            raise ValueError(f"Replay did not produce the expected equilibrium pilot window: {shot.shot_id}")
        end = int(windows[0]["end_row"])
        for stack in ("eq.scalar", "wave"):
            flags = np.load(temporary / f"{stack}.flags.npy", allow_pickle=False)
            if not (flags[end - 9:end + 1] & VALID).all():
                raise ValueError(f"Missing {stack} samples inside the pilot window: {shot.shot_id}")
        np.save(temporary / "windows.npy", windows, allow_pickle=False)
        clock_path = temporary / ABSOLUTE_CLOCK
        np.save(clock_path, absolute_time, allow_pickle=False)
        metadata = json.loads((temporary / "shot.json").read_text(encoding="utf-8"))
        metadata["source"]["native_clock"]["absolute_time_sha256"] = _hash_file(clock_path)
        window_counts = {"windows": 1, "wave_windows": 0, "equilibrium_windows": 1}
        write_json(temporary / "shot.json", {**metadata, **window_counts})
        target = staging / DEVICE / "simulation" / "pilot" / summary["layout_id"] / shot.shot_id
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(target)
        summaries.append({**summary, **window_counts, "directory": target.relative_to(staging).as_posix()})

    manifest = {
        "dataset_id": output.name, "status": "pilot", "recipe": RECIPE,
        "created_utc": datetime.now(timezone.utc).isoformat(), "dt_s": DT, "psi_grid_shape": [65, 65],
        "window_lengths": WINDOW_LENGTHS, "window_stride_ms": 8,
        "window_kinds": {"0": "waveform_mae", "1": "equilibrium_mae"},
        "source_flags": {"1": "native", "2": "filtered", "3": "interpolated", "4": "held", "5": "projected"},
        "target_semantics": {"imas_dd_version": "4.1.1", "target_cocos": 17,
                             "pending_fields_keep_source_identity": True},
        "devices": grids, "grid_reference": str(reference), "shots": summaries,
        "psi_storage_preference": "dense", "code_sha256": _hash_file(Path(__file__)),
        "files": [{"path": path.relative_to(staging).as_posix(), "bytes": path.stat().st_size,
                   "sha256": _hash_file(path)} for path in sorted(staging.rglob("*")) if path.is_file()],
    }
    write_json(staging / "manifest.json", manifest)
    write_json(staging / "PILOT_READY.json", {"dataset_id": output.name, "converted": len(summaries),
                                            "manifest_sha256": _hash_file(staging / "manifest.json")})
    staging.rename(output)
    print(f"Published {output} with {len(summaries)} equilibrium pilot windows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, action="append", nargs=2, required=True,
                        metavar=("RUN_DIRECTORY", "PARENT_H5"))
    parser.add_argument("--wall", type=Path, required=True, help="TokEvolve sunist2_wall.json")
    parser.add_argument("--grid-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.case, args.wall, args.grid_manifest, args.output)


if __name__ == "__main__":
    main()
