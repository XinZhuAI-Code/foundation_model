"""Run tokafm.train.main with single-rank per-update observations.

Invoke from the training repository with PYTHONPATH pointing at that checkout.
All CLI flags are tokafm.train flags. Records go to OUTPUT/step_witness.jsonl.
"""

import json
import math
import os
from pathlib import Path

import torch

from tokafm import train


def run():
    args = train.arguments()
    if args.workers or int(os.getenv("WORLD_SIZE", 1)) != 1 or args.resume:
        raise ValueError("This smoke witness requires one rank, workers=0 and a fresh run")
    train.arguments = lambda: args
    log_path = Path(args.output) / "step_witness.jsonl"
    pending = []
    current = {}
    probes = {}
    counter = {"attempt": 0, "step": 0}

    def emit(event, **data):
        with log_path.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(dict(event=event, **data), allow_nan=False) + "\n")

    class RecordingCollate(train.Collate):
        def __call__(self, windows):
            batch = super().__call__(windows)
            items = []
            for b, w in enumerate(windows):
                row = {k: w[k] for k in ("key", "device", "shot", "start_tick_ms", "source_split", "run_split")}
                row["visible_tokens"] = int(batch["inputs"]["mask"][b].sum())
                row["scored_points_by_mod"] = [
                    int((q["score"][b] & q["valid"][b] & (q["weight"][b] > 0)).sum())
                    for q in batch["queries"]["branches"]
                ]
                items.append(row)
            if torch.is_grad_enabled():
                pending.extend(items)
            else:
                emit("validation_batch", windows=items)
            return batch

    train.Collate = RecordingCollate
    original_denominators = train.step_denominators

    def denominators(*a, **kw):
        result = original_denominators(*a, **kw)
        if torch.is_grad_enabled():
            counter["attempt"] += 1
            current.clear()
            current.update(attempt=counter["attempt"], windows=pending.copy(), microbatch_losses=[],
                           effective_weights=dict(zip(train.NAMES, result.cpu().tolist())))
            pending.clear()
            emit("training_batch", attempt=counter["attempt"], windows=current["windows"])
        return result

    train.step_denominators = denominators
    original_loss = train.reconstruction_loss

    def loss(predictions, batch, dens):
        result, details = original_loss(predictions, batch, dens)
        if torch.is_grad_enabled():
            forward_ok = all(torch.isfinite(p.detach()).all().item() for p in predictions)
            current["microbatch_losses"].append(float(result.detach().cpu()))
            if not forward_ok or not math.isfinite(current["microbatch_losses"][-1]):
                raise FloatingPointError(f"nonfinite forward output or loss on attempt {counter['attempt']}")
        return result, details

    train.reconstruction_loss = loss
    original_clip = train.nn.utils.clip_grad_norm_

    def clip(params, *a, **kw):
        norm = original_clip(params, *a, **kw)
        current["gradient_norm_before_clipping"] = float(norm)
        return norm

    train.nn.utils.clip_grad_norm_ = clip
    original_optimizer = train.optimizer_for

    def optimizer_for(model, lr, device):
        opt = original_optimizer(model, lr, device)
        head_biases = {f"heads.{i}.bias": head.bias for i, head in enumerate(model.heads)}
        exempt = {id(p) for group in opt.param_groups if group["weight_decay"] == 0 for p in group["params"]}
        if not all(id(p) in exempt for p in head_biases.values()):
            raise ValueError("expected output head biases to be exempt from weight decay")
        emit("model", preset=args.preset, decoder=args.decoder, n_params=sum(p.numel() for p in model.parameters()),
             model_source=train.__file__, device=str(device),
             cuda_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None)

        def before(optimizer, step_args, step_kwargs):
            probes.clear()
            for name, param in head_biases.items():
                if param.grad is not None and torch.count_nonzero(param.grad):
                    probes[name] = param.detach().clone()

        def after(optimizer, step_args, step_kwargs):
            changes = {
                name: float((head_biases[name].detach() - before_value).abs().max())
                for name, before_value in probes.items()
            }
            deltas = list(changes.values())
            if not deltas or not all(math.isfinite(v) for v in deltas) or not max(deltas) > 0:
                raise RuntimeError("no finite output-bias update with nonzero gradient was observed")
            counter["step"] += 1
            emit("optimizer_step", step=counter["step"], **current, lr=optimizer.param_groups[0]["lr"],
                 max_abs_update_by_probe=changes,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)

        opt.register_step_pre_hook(before)
        opt.register_step_post_hook(after)
        return opt

    train.optimizer_for = optimizer_for
    train.main()
    if counter["step"] != (args.stop_after or args.steps):
        raise RuntimeError(f"witness recorded {counter['step']} updates")
    emit("finished", updates=counter["step"], attempts=counter["attempt"])


if __name__ == "__main__":
    run()
