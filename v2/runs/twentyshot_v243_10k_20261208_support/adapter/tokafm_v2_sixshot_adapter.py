"""Export real six-shot offline windows for tokafm.train, without modifying source files."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import torch


def groups(slots):
    boundary = slots["boundary"][0]
    coordinates = [
        dict(boundary, name=f"LCFS/{axis}{k}", channel_id=boundary["component_channel_ids"][2*k+j])
        for k in range(32) for j,axis in enumerate(("R","Z"))
    ]
    return [slots["scalar"] + slots["diagnostic"] + coordinates, slots["profile"], slots["field2d"]]


def apply_qc(dataset, stats, streams):
    """Refit statistics and QC on train only. Apply identical thresholds to the withheld shot."""
    for mode in ("scalar", "diagnostic", "profile", "field2d", "boundary"):
        d = dataset.data["scalar" if mode == "boundary" else mode]
        x, f = streams(d, mode)
        s = stats[mode]
        shape = (len(s["names"]),) + (1,) * (x.ndim - 1)
        scaled = x.double() / s["pre_scale"].reshape(shape)
        scaled = torch.where(s["asinh"].reshape(shape), scaled.asinh(), scaled)
        mad = s["mad"].reshape(shape)
        soft = ((f & 1) != 0) & (mad > 0) & ((scaled-s["qc_median"].reshape(shape)).abs() > 10*mad)
        if mode == "boundary":
            d["boundary_soft_qc"] = soft.T.reshape(-1, 32, 2).contiguous()
        else:
            d["soft_qc"] = soft.transpose(0, 1).contiguous() if mode == "field2d" else soft


def choose(dataset):
    frames = dataset.data["field2d"]
    idx = frames["t_idx"][frames["valid"].flatten(1).any(1)]
    starts = [int(v) for v in dataset.starts if ((idx >= v) & (idx < v + 10)).any()]
    if not starts or starts[-1] - starts[0] < 10:
        raise ValueError(f"cannot choose disjoint windows containing native fields: {dataset.shot}")
    return [int(torch.where(dataset.starts == v)[0].item()) for v in (starts[0], starts[-1])]


def describe_dim(mod, field, name):
    if mod == 2:
        return "j" if name.rsplit("/", 1)[-1] in ("j_tor", "j_phi") else "psi"
    return "profile" if mod == 1 else ("lcfs" if name.startswith("LCFS/") else "scalar")


def geometry(src, mod, i):
    g = src[f"{mod}d"]
    valid, p = g["geometry_valid"][i], g["p_cont"][i]
    if mod == 0:
        return p.reshape(1, 5) if valid.item() else None
    if mod == 1:
        return p[2::5].contiguous() if valid[2::5].all() else None
    return p[2::5,2::5].reshape(169,5).contiguous() if valid[2::5,2::5].all() else None


def to_window(d, slots, trained, split, *, require_flux=True):
    device, shot, tick = d["device"], str(d["shot"]), int(d["tick_ms"][0])
    key = f"{device}:{shot}:{tick}ms"
    window = dict(key=key,device=d["device_id"],device_name=device,shot=shot,shot_id=shot,
                  start_tick_ms=tick,source_split="train",run_split=split,fields=[])
    valid_groups = defaultdict(list)
    skipped = defaultdict(list)
    total = Counter()
    fam_counts = Counter((m,s["quantity_id"]) for m,entries in enumerate(slots)
                         for s in entries if s["channel_id"] > 0)
    for m, entries in enumerate(slots):
        suffix = f"{m}d"
        for i, slot in enumerate(entries):
            chan, qty = slot["channel_id"], slot["quantity_id"]
            if int(d["channel_id_"+suffix][i]) != chan:
                raise ValueError("source/adapter channel order disagreement")
            valid = d["input_valid_"+suffix][i]
            if not valid.any():
                continue
            if not chan:
                raise ValueError("a reserved slot unexpectedly contains observations")
            if not trained[m][i]:
                skipped["missing_train_statistics"].append(chan)
                continue
            geom = geometry(d["geometry"],m,i)
            if m and geom is None:
                skipped["unknown_spatial_grid"].append(chan)
                continue
            w = d["obs_weight_"+suffix][i]
            name = slot["name"]
            kind = describe_dim(m,slot,name)
            f = dict(mod=m,qty=qty,chan=chan,role=slot["role_id"],name=name,kind=kind,
                     group=qty, family_count=fam_counts[m,qty],
                     # The source helper applies the versioned frozen transform already.
                     values=d["x_"+suffix][i].contiguous().clone(), obs_valid=valid.clone(),
                     target_valid=d["target_valid_"+suffix][i].clone(), obs_weight=w.clone())
            if geom is not None:
                f["geom"] = geom.clone()
            if not torch.isfinite(f["values"]).all() or f["values"][valid].abs().max() >= 1e20:
                raise ValueError(f"unusable normalized value: {key} {name}")
            window["fields"].append(f)
            total[kind] += int((w > 0).sum())
            if (w > 0).any():
                valid_groups[qty].append(chan)
    supported = set(valid_groups)
    # Include unsupervised sibling channels when the group has any eligible target.
    window["mask_groups"] = [[f["chan"] for f in window["fields"] if f["qty"] == q]
                              for q in sorted(supported)]
    if require_flux and (not supported or not total["psi"]):
        raise ValueError(f"no real supervised magnetic flux in {key}")
    return window, dict(key=key, split=split, count=len(window["fields"]), positive_target_points=dict(total),
                        omitted=dict(skipped))


def run(args, out):
    from tokafm_v243_smoke_stats import fit_device, streams
    from tokafm_v243_smoke_read import ShotWindows
    from tokafm.dataset import Collate,WindowDataset

    manifest = json.loads((args.source/"manifest.json").read_bytes())
    digest = manifest["registry_sha256"]
    reg_blob = (args.source/"tokafm_registry_v2.4.json").read_bytes()
    if hashlib.sha256(reg_blob).hexdigest() != digest:
        raise ValueError("registry checksum mismatch")
    slots = json.loads(reg_blob)["devices"]
    by_device = defaultdict(list)
    for r in manifest["shots"]:
        assert r["split"] == "train"
        by_device[r["device"]].append(r)
    if sorted(map(len,by_device.values())) != [2,2,2]:
        raise ValueError("expected two independent shots from each of three devices")
    report = dict(registry_sha256=digest, source=str(args.source), splits={}, windows=[],
                  transform="source v2.4.3 train-only normalized values, identity transform in tokafm.Collate")
    (out/"tokafm_registry_v2.4.json").write_bytes(reg_blob)
    for split in ("train","val","statistics"):
        (out/split).mkdir()
    with TemporaryDirectory(prefix="tokafm-sixshot-stats-") as td:
        work = Path(td)
        for device,(train,val) in by_device.items():
            assert str(train["shot"]) != str(val["shot"])
            copy = work/train["directory"]
            copy.mkdir(parents=True)
            for mode in ("scalar","diagnostic","profile","field2d"):
                shutil.copyfile(args.source/train["directory"]/(mode+".pt"),copy/(mode+".pt"))
            fit_device(work,device,[train],slots[device],digest)
            stats_path = out/"statistics"/(device+".pt")
            shutil.copyfile(work/device/"smoke_stats.pt",stats_path)
            s = torch.load(stats_path, weights_only=True)
            trained = [torch.cat([s[k]["fit_points"] for k in ("scalar","diagnostic","boundary")])>0,
                       s["profile"]["fit_points"]>0,s["field2d"]["fit_points"]>0]
            report["splits"][device] = {"train":train["shot"],"val":val["shot"],"stats_fit_shots":s["fit_shots"]}
            for split,row in (("train",train),("val",val)):
                ds = ShotWindows(args.source/row["directory"],stats=stats_path)
                apply_qc(ds,s,streams)
                for i in choose(ds):
                    window, summary = to_window(ds[i],groups(slots[device]),trained,split)
                    path = out/split/(window["key"].replace(":","_")+".pt")
                    torch.save(window,path)
                    # Exercise the same native loader and check positive supervised point weights.
                    w=WindowDataset([path])[0]
                    b=Collate(42,policy="random")([w])
                    if not any((g["score"] & (g["weight"]>0)).any() for g in b["queries"]["branches"]):
                        raise ValueError(f"new data reader has no scored targets for {window['key']}")
                    report["windows"].append(summary)
                    print(split,window["key"],summary["count"],summary["positive_target_points"],flush=True)
    (out/"adapter_receipt.json").write_text(json.dumps(report,indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source","output","helpers","repo"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    sys.path[:0]=[str(args.helpers.resolve()),str(args.repo.resolve())]
    torch.set_num_threads(2)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".real-sixshot-",dir=args.output.parent) as stage:
        candidate=Path(stage)/"data"
        candidate.mkdir()
        run(args,candidate)
        os.rename(candidate,args.output)


if __name__=="__main__":
    main()
