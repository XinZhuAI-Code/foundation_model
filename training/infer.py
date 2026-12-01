"""按炮号和结束 tick 重建 MAST 窗口并导出等离子体状态向量。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import Config, MODALITIES
from .dataset import Collate, MastReader, load_prepared, make_batcher
from .loss import prepare_batch
from .model import FusionMAE


def locate(view, partition, split, shot, end_tick, length, segment=None):
    with (view / "shots.jsonl").open(encoding="utf-8") as stream:
        record = next((item for line in stream if (item := json.loads(line))["device"] == "MAST"
                       and item["split"] == split and str(item["shot_id"]) == str(shot)), None)
    if record is None:
        raise ValueError(f"Unknown MAST {split} shot: {shot}")
    paths, rows = partition
    shard = paths.index(record["directory"])
    flags = 1 if length == 10 else 2
    candidates = np.flatnonzero((rows["shard"] == shard) & (rows["shot"] == record["shot_index"])
                                & ((rows["flags"] & flags) != 0))
    segments = np.load(view / record["directory"] / "segments.npy", allow_pickle=False)
    subset = rows[candidates]
    spans = segments[subset["segment"]]
    ticks = spans["first_tick"] + subset["end"] - spans["start_row"].astype(np.int64)
    matches = ticks == end_tick
    if segment is not None:
        matches &= (subset["segment"] - record["segment_ids"][0]) == segment
    if int(matches.sum()) != 1:
        raise ValueError(f"Expected one eligible window for shot={shot}, end_tick={end_tick}, segment={segment}")
    return int(candidates[matches][0])


def infer(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    config = Config(**checkpoint["config"])
    batcher = make_batcher(args.view_root)
    splits, _, identity = load_prepared(args.prepared, args.view_root, batcher)
    if identity != checkpoint["identity"]:
        raise ValueError("Checkpoint dataset and slot identity differs")
    partition = splits[args.split]
    index = locate(args.view_root, partition, args.split, args.shot, args.end_tick, config.length, args.segment)
    reader = MastReader(args.view_root, *partition)
    sample = reader.window(index, config.length)
    collate = Collate(batcher, config.length, checkpoint["seed"], 0, mask_policy=args.mask)
    values, valid, hidden, anchors = collate([sample])
    for group in (values, valid, hidden):
        for name in MODALITIES:
            group[name] = group[name].to(device)
    scales = {name: tuple(tensor.to(device) for tensor in stats) for name, stats in checkpoint["scales"].items()}
    with torch.device("meta"):
        model = FusionMAE(config, checkpoint["seed"])
    model.load_state_dict(checkpoint["model"], assign=True)
    model.to(device).eval()
    with torch.inference_mode():
        inputs, visible, _, physical, valid, point_masks = prepare_batch(values, valid, hidden, scales)
        estimates, state = model(inputs, visible)
        arrays = {"state": state.cpu().numpy(), "anchor": np.asarray(json.dumps(anchors[0])),
                  "slots": np.asarray(json.dumps(batcher.slots, ensure_ascii=False))}
        for name in MODALITIES:
            mean, std = physical[name]
            estimate = estimates[name].float() * std + mean
            arrays[f"{name}_reconstructed"] = estimate.cpu().numpy()
            arrays[f"{name}_valid"] = valid[name].cpu().numpy()
            arrays[f"{name}_hidden"] = point_masks[name].expand_as(valid[name]).cpu().numpy()
    with args.output.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("view-root", "prepared", "checkpoint", "output"):
        p.add_argument(f"--{option}", type=Path, required=True)
    p.add_argument("--split", choices=("train", "val", "test"), default="val")
    p.add_argument("--shot", required=True)
    p.add_argument("--end-tick", type=int, required=True)
    p.add_argument("--segment", type=int)
    p.add_argument("--device")
    p.add_argument("--mask", choices=("none", "random"), default="none")
    infer(p.parse_args())


if __name__ == "__main__":
    main()
