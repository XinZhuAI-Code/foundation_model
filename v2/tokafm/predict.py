"""Predict one canonical window with the best validation EMA checkpoint."""
import argparse
from pathlib import Path

import torch

from .dataset import Collate, WindowDataset, transform, window_fields
from .model import ModelConfig, TokaFM
from .train import atomic_save, move


def load_ema(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "config" not in ck or "model" not in ck:
        raise ValueError("supply selected_ema.pt")
    model = TokaFM(ModelConfig(**ck["config"]), decoder=ck["decoder"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, window, device):
    # Preserve the explicit request order even when modalities are interleaved.
    queries = window["queries"] if "queries" in window else window_fields(window)
    specs = [{k: v for k, v in q.items() if k not in ("values", "target", "target_valid")}
             for q in queries]
    batch = move(Collate(policy="none")([dict(window, queries=specs)]), device)
    output = {"key": window["key"], "device": window["device"], "predictions": []}
    if not batch["inputs"]["mask"].any():
        return output
    grids = model(batch)
    counts = [0, 0, 0]
    for q in specs:
        mod = q["mod"]
        value = grids[mod][0, counts[mod]].cpu()
        counts[mod] += 1
        ticks = torch.as_tensor(q.get("score_ticks", torch.arange(10) == 0
                                      if q.get("horizon", 0) else True), dtype=torch.bool)
        output["predictions"].append({
            **{k: q[k] for k in ("mod", "qty", "chan", "role", "chunk", "horizon") if k in q},
            "normalized": value, "physical": transform(value, q, inverse=True),
            "requested_slots": torch.broadcast_to(ticks, value.shape).clone(),
        })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--window", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    device = torch.device(args.device)
    result = predict(load_ema(args.checkpoint, device), WindowDataset([args.window])[0], device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(result, args.output)
    print(f"{len(result['predictions'])} predictions written to {args.output}")


if __name__ == "__main__":
    main()
