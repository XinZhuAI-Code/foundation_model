"""Fit smoke-only per-device training statistics and attach pointwise soft QC."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


MODES = ("scalar", "diagnostic", "profile", "field2d", "boundary")


def streams(data, mode):
    if mode == "boundary":
        return (data["boundary"].reshape(-1, 64).T, data["boundary_flags"].reshape(-1, 64).T)
    if mode == "field2d":
        return data["values"].transpose(0, 1), data["source_flags"].transpose(0, 1)
    return data["values"], data["source_flags"]


def parameters(x, flux):
    if not len(x):
        return 0., 1., 0., 0., "empty"
    middle = np.median(x)
    mad = np.median(np.abs(x - middle))
    if len(x) < 2:
        return 0., 1., middle, mad, "singleton"
    center = np.mean(x) if flux else middle
    scale = np.std(x) if flux else np.subtract(*np.quantile(x, [.75, .25])) / 1.349
    method = "mean_population_std" if flux else "median_iqr"
    if scale < 1e-8:
        scale = np.std(x)
        method = "std_fallback"
    if scale < 1e-8:
        center, scale, method = 0., 1., "constant_fallback"
    return float(center), float(scale), float(middle), float(mad), method


def transform(x, pre, use_asinh):
    scaled = x.astype(np.float64) / pre
    return np.arcsinh(scaled) if use_asinh else scaled


def fit_device(base, device, rows, slots, digest, stats_path=None):
    packages = []
    for row in rows:
        assert row["split"] == "train"
        folder = base / row["directory"]
        files = {m: torch.load(folder / (m + ".pt"), map_location="cpu", weights_only=True, mmap=stats_path is not None)
                 for m in MODES if m != "boundary"}
        for d in files.values():
            if (d["registry_sha256"], d["device"], str(d["shot"]), d["split"]) != (digest, device, str(row["shot"]), "train"):
                raise ValueError(f"split or registry mismatch: {folder}")
        packages.append((folder, files))
    result = {"registry_sha256": digest, "fit_shots": [str(row["shot"]) for row in rows],
              "scope": "per-device smoke training split and selected time segments only"}
    for mode in MODES:
        boundary = mode == "boundary"
        meta = ([{"name": f"{axis}{i}", "transform_spec": {"scale": 1., "asinh": False}}
                 for i in range(32) for axis in ("R", "Z")] if boundary else slots[mode])
        names = [m["name"] for m in meta]
        pre = [1. / m["transform_spec"]["scale"] for m in meta]
        nonlinear = [m["transform_spec"]["asinh"] for m in meta]
        stats = {"names": names, "pre_scale": torch.tensor(pre, dtype=torch.float64),
                 "asinh": torch.tensor(nonlinear, dtype=torch.bool)}
        flux = [mode == "field2d" and k.lower().rsplit("/", 1)[-1] in ("psi", "psirz") for k in names]
        polarity = [-1. if is_flux and device == "EAST" else 1. for is_flux in flux]
        if mode == "field2d":
            stats["polarity"] = torch.tensor(polarity, dtype=torch.float64)
        medians, scales, mads, qc_centers, counts, methods = [], [], [], [], [], []
        buffers = []
        for _, files in packages:
            d = files["scalar" if boundary else mode]
            if not boundary and d["names"] != names:
                raise ValueError(f"slot order mismatch: {mode}")
            values, flags = streams(d, mode)
            soft = np.zeros(values.shape, dtype=bool) if stats_path is None else None
            buffers.append((d, values.numpy(), flags.numpy(), soft))
        for i, key in enumerate(names):
            samples = []
            interpolated = []
            for _, values, flags, _ in buffers:
                valid = ((flags[i] & 1) != 0) & np.isfinite(values[i])
                origins = (flags[i] >> 1) & 7
                # Avoid repeated held values and time interpolants in fitted distributions.
                # Field snapshots in this fixture originate from the native frame store/reviewed sparse clock.
                elig = np.isin(origins, (1, 2, 5) if mode in ("field2d", "boundary") else (1, 2))
                qualified = valid & ((flags[i] & 32) == 0)
                samples.append(transform(values[i][qualified & elig], pre[i], nonlinear[i]))
                if mode != "field2d":
                    interpolated.append(transform(values[i][qualified & (origins == 3)], pre[i], nonlinear[i]))
            x = np.concatenate(samples)
            offline_fallback = False
            if len(x) < 2 and interpolated and sum(map(len, interpolated)) >= 2:
                x = np.concatenate(interpolated)
                offline_fallback = True
            center, scale, qc_center, mad, how = parameters(x, flux[i])
            if offline_fallback:
                how = "offline_interpolated_" + how
            medians.append(center); scales.append(scale); mads.append(mad)
            qc_centers.append(qc_center); counts.append(len(x)); methods.append(how)
            if mad > 0. and stats_path is None:
                for _, values, flags, soft in buffers:
                    mask = ((flags[i] & 1) != 0) & np.isfinite(values[i])
                    soft[i][mask] = np.abs(transform(values[i][mask], pre[i], nonlinear[i]) - qc_center) > 10. * mad
        for k,v in (("median",medians), ("scale",scales), ("mad",mads), ("qc_median",qc_centers)):
            stats[k] = torch.tensor(v, dtype=torch.float64)
        stats["fit_points"] = torch.tensor(counts, dtype=torch.int64)
        stats["method"] = methods
        result[mode] = stats
        if stats_path is not None:
            continue
        for d, _, _, soft in buffers:
            if boundary:
                d["boundary_soft_qc"] = torch.from_numpy(soft.T.reshape(-1, 32, 2).copy())
            else:
                if mode == "field2d":
                    soft = soft.swapaxes(0, 1)
                d["soft_qc"] = torch.from_numpy(np.ascontiguousarray(soft))
    if stats_path is None:
        for folder, files in packages:
            for m, d in files.items():
                target = folder / (m + ".pt")
                tmp = target.with_suffix(".stats-part")
                torch.save(d, tmp); tmp.replace(target)
    else:
        result["scope"] = "per-device run training shots and selected physical time segments only"
    target = stats_path if stats_path is not None else base / device / "smoke_stats.pt"
    tmp = target.with_suffix(".stats-part")
    torch.save(result, tmp); tmp.replace(target)
    print(device, "fit", result["fit_shots"], "points", {m:int(result[m]["fit_points"].sum()) for m in MODES}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.json").read_text())
    reg = (args.root / "tokafm_registry_v2.4.json").read_bytes()
    digest = hashlib.sha256(reg).hexdigest()
    if digest != manifest["registry_sha256"]:
        raise ValueError("registry has changed")
    devices = json.loads(reg)["devices"]
    for device, slots in devices.items():
        rows = [r for r in manifest["shots"] if r["device"] == device]
        if rows:
            fit_device(args.root, device, rows, slots, digest)


if __name__ == "__main__":
    main()
