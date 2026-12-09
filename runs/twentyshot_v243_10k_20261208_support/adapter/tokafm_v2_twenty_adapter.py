"""Export non-overlapping 10 ms windows, with statistics fitted only on the run training shots."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tokafm_v243_smoke_stats import fit_device, streams
from tokafm_v243_smoke_read import ShotWindows
from tokafm_v2_sixshot_adapter import apply_qc, groups, to_window


DEVICES = {"MAST": (7, "15137"), "EAST": (7, "98626"), "SUNIST2": (6, "250711034")}


def json_file(path):
    return json.loads(path.read_bytes())


def windows_for_shot(args):
    from tokafm.dataset import Collate, WindowDataset
    torch.set_num_threads(1)
    source, stage, row = args
    device, shot, split = row["device"], str(row["shot"]), row["run_split"]
    final = stage / split / device / shot
    if final.is_dir():
        return json_file(final / "shot_receipt.json")
    slots = groups(json_file(stage / "tokafm_registry_v2.4.json")["devices"][device])
    stats = stage / "statistics" / (device + ".pt")
    ds = ShotWindows(source / row["directory"], stats=stats)
    s = ds.stats
    assert (ds.device, str(ds.shot)) == (device, shot)
    trained = [torch.cat([s[k]["fit_points"] for k in ("scalar", "diagnostic", "boundary")]) > 0,
               s["profile"]["fit_points"] > 0, s["field2d"]["fit_points"] > 0]
    apply_qc(ds, s, streams)
    start_ticks = ds.ticks[ds.starts].tolist()
    next_tick = -float("inf")
    selected = []
    for i, tick in enumerate(start_ticks):
        if tick >= next_tick:
            selected.append(i)
            next_tick = tick + 10
    points = Counter()
    with_targets = Counter()
    omitted = Counter()
    rejected = Counter()
    windows = []
    zero_random_draw = 0
    final.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=final.parent, prefix=".shot-") as td:
        folder = Path(td) / shot
        folder.mkdir()
        for i in selected:
            window, desc = to_window(ds[i], slots, trained, split, require_flux=False)
            # Source prepare() gives native/filtered/verified nearest targets weight
            # 1 (or 0.2 after soft QC), interpolated targets 0.4 (or 0.08).
            # A window of purely interpolated observations cannot stand alone.
            positive = desc["positive_target_points"]
            if not any(positive.values()):
                rejected["no_training_eligible_target"] += 1
                continue
            if not any(((f["obs_weight"] == 1.) | (f["obs_weight"] == .2)).any() for f in window["fields"]):
                rejected["interpolated_targets_only"] += 1
                continue
            key = window["key"]
            path = folder / (key.replace(":", "_") + ".pt")
            torch.save(window, path)
            loaded = WindowDataset([path])[0]
            assert loaded["key"] == key
            batch = Collate(43, policy="random")([loaded])
            scored = [int((v["score"] & v["valid"] & (v["weight"] > 0)).sum())
                      for v in batch["queries"]["branches"]]
            zero_random_draw += int(not any(scored))
            points.update(positive)
            with_targets.update(k for k, count in positive.items() if count)
            for reason, channels in desc["omitted"].items():
                omitted[reason] += len(channels)
            windows.append(dict(key=key, split=split, start_tick_ms=window["start_tick_ms"],
                                positive_target_points=positive, n_fields=desc["count"],
                                fixed_random_scored_0d_1d_2d=scored, size_bytes=path.stat().st_size))
        if not windows or zero_random_draw == len(windows):
            raise ValueError(f"No useful independent windows for {device} {shot}: {rejected}")
        report = dict(device=device, shot=shot, split=split, candidate_windows=len(selected),
                      windows=windows, rejected=dict(rejected), positive_target_points=dict(points),
                      windows_with_targets=dict(with_targets), omitted_field_instances=dict(omitted),
                      fixed_random_zero_score_windows=zero_random_draw, physical_ticks=len(ds.ticks),
                      physical_tick_range=[int(ds.ticks.min()), int(ds.ticks.max())])
        (folder / "shot_receipt.json").write_text(json.dumps(report))
        os.rename(folder, final)
    print(device, shot, split, "windows", len(windows), "candidate", len(selected), dict(with_targets), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    source, out = args.source, args.out
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    manifest = json_file(source / "manifest.json")
    blob = (source / "tokafm_registry_v2.4.json").read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    assert digest == manifest["registry_sha256"]
    rows = manifest["shots"]
    assert len({(r["device"], str(r["shot"])) for r in rows}) == len(rows) == 20
    stage = out.with_name(out.name + ".building")
    stage.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()
    identity = stage / "source_manifest.sha256"
    if identity.exists() and identity.read_text() != signature:
        raise ValueError("Unfinished output stage refers to a different manifest")
    identity.write_text(signature)
    (stage / "tokafm_registry_v2.4.json").write_bytes(blob)
    (stage / "statistics").mkdir(exist_ok=True)
    splits = {}
    registry = json.loads(blob)["devices"]
    for device, (n, val_id) in DEVICES.items():
        shots = [r for r in rows if r["device"] == device]
        assert len(shots) == n and all(r["split"] == "train" for r in shots)
        training = [r for r in shots if r["run_split"] == "train"]
        holdout = [str(r["shot"]) for r in shots if r["run_split"] == "val"]
        assert holdout == [val_id] and len(training) == n-1
        train_ids = sorted(str(r["shot"]) for r in training)
        path = stage / "statistics" / (device + ".pt")
        if not path.exists():
            fit_device(source, device, training, registry[device], digest, stats_path=path)
        stats = torch.load(path, weights_only=True)
        assert sorted(stats["fit_shots"]) == train_ids and stats["registry_sha256"] == digest
        splits[device] = dict(train=train_ids, val=holdout, stats_fit_shots=train_ids)
    # Process files independently on CPU. Preserve completed shot directories if interrupted.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        shot_reports = list(pool.map(windows_for_shot, [(source, stage, r) for r in rows]))
    records = [w for shot in shot_reports for w in shot["windows"]]
    assert len({w["key"] for w in records}) == len(records)
    from tokafm.train import splits as native_splits
    train, val, data_index = native_splits(stage)
    assert len(train) == sum(w["split"] == "train" for w in records)
    assert len(val) == len(records) - len(train)
    report = dict(source=str(source), registry_sha256=digest, source_manifest_sha256=signature,
                  data_index=data_index, splits=splits, n_train=len(train), n_val=len(val),
                  windows=records, shots=[{k:v for k,v in shot.items() if k!="windows"} for shot in shot_reports],
                  selection="All complete, sequential, nonoverlapping 10ms windows in processed segments with at least one eligible non-interpolated target.",
                  statistics="Per device, on training-shot physical segments only; validated frozen transform; entire validation shots withheld.")
    (stage / "adapter_receipt.json").write_text(json.dumps(report))
    os.rename(stage, out)
    print("PUBLISHED", out, len(train), len(val), data_index, flush=True)


if __name__ == "__main__":
    main()
