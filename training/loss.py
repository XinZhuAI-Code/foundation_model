"""可重放的输入遮蔽、Z-score 和缺失安全的重建损失。"""

from hashlib import sha256

import numpy as np
import torch

from .config import BLOCKS, MODALITIES, PATCH, PROFILES, SECTIONS


def make_masks(batch, anchors, *, seed, epoch):
    masks = {"scalar": np.zeros((len(anchors), batch["scalar"]["valid"].shape[2]), bool),
             "profile": np.zeros((len(anchors), PROFILES, BLOCKS), bool),
             "section": np.zeros((len(anchors), SECTIONS, BLOCKS, BLOCKS), bool)}
    valid = {name: item["valid"][:, -10:] & np.isfinite(item["values"][:, -10:]) for name, item in batch.items()}
    eligible = {"scalar": valid["scalar"].any(axis=1),
                "profile": valid["profile"].reshape(-1, 10, PROFILES, BLOCKS, PATCH).any(axis=(1, 4)),
                "section": valid["section"].reshape(-1, 10, SECTIONS, BLOCKS, PATCH, BLOCKS, PATCH).any(axis=(1, 4, 6))}
    for i, anchor in enumerate(anchors):
        key = sha256(f"{seed}:{epoch}:{anchor}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
        scalar = np.flatnonzero(eligible["scalar"][i])
        if scalar.size:
            count = max(1, int(scalar.size * 0.25 + 0.5))
            masks["scalar"][i, rng.choice(scalar, size=count, replace=False)] = True
        for name in ("profile", "section"):
            for group, locations in zip(masks[name][i], eligible[name][i], strict=True):
                candidates = np.flatnonzero(locations)
                count = min(len(candidates), int(rng.integers(1, 3)))
                group.flat[rng.choice(candidates, size=count, replace=False)] = True
        if all(np.array_equal(masks[name][i], eligible[name][i]) for name in MODALITIES):
            for name in MODALITIES:
                selected = np.flatnonzero(masks[name][i])
                if selected.size:
                    masks[name][i].flat[selected[0]] = False
                    break
    return masks


def _point_mask(name, mask):
    if name != "scalar":
        mask = mask.repeat_interleave(PATCH, dim=-1)
    if name == "section":
        mask = mask.repeat_interleave(PATCH, dim=-2)
    return mask.unsqueeze(1)


def prepare_batch(values, valid, hidden, scales):
    inputs, visible, targets, physical, supervision, point_masks = {}, {}, {}, {}, {}, {}
    for name in MODALITIES:
        value = values[name].float()
        masked = _point_mask(name, hidden[name])
        shape = (1, 1, -1, *(1,) * (value.ndim - 3))
        mean, std = (item.float().view(shape) for item in scales[name])
        # 限制在冻结训练尺度的一百万倍内，避免其他通道的有限损坏值使平方误差溢出。
        global_distance = (value - mean).abs()
        valid_points = valid[name] & torch.isfinite(value) & (global_distance <= 2**20 * std)
        shown = valid_points & ~masked
        safe = torch.where(valid_points, value, 0)
        if name != "scalar":
            # 缩放后再累计二阶矩，避免密度等大数值在 FP32 方差中溢出。
            factor = torch.maximum(mean.abs(), std)
            scaled = safe / factor
            axes = (1, 3) if name == "profile" else (3, 4)
            count = shown.sum(dim=axes, keepdim=True)
            average = torch.where(shown, scaled, 0).sum(dim=axes, keepdim=True) / count.clamp_min(1)
            residual = torch.where(shown, scaled - average, 0)
            spread = (residual.square().sum(dim=axes, keepdim=True) / count.clamp_min(1)).sqrt()
            precision_floor = (std / factor) * torch.finfo(torch.float32).eps**0.5
            enough = (count >= 2) & (spread >= precision_floor) & (spread > 0) & torch.isfinite(spread)
            mean = torch.where(enough, average * factor, mean)
            std = torch.where(enough, spread * factor, std)
        target = torch.where(valid_points, (safe - mean) / std, 0)
        inputs[name] = torch.where(shown, target, 0)
        visible[name] = shown
        targets[name] = target
        physical[name] = (mean, std)
        supervision[name] = valid_points
        point_masks[name] = masked
    return inputs, visible, targets, physical, supervision, point_masks


def reconstruction_loss(predictions, targets, valid, hidden):
    per_mode, available, errors = [], [], {}
    for name in MODALITIES:
        mask = valid[name]
        chosen = hidden[name]
        weights = (0.2, 1.0) if name == "scalar" else (0.8, 1.2)
        prediction = torch.where(mask, predictions[name].float(), 0)
        target = torch.where(mask, targets[name].float(), 0)
        squared = (prediction - target).square()
        if name == "scalar":
            count = mask.sum(dim=1)
            channel_mse = squared.sum(dim=1) / count.clamp_min(1)
            weight = torch.where(chosen[:, 0], weights[1], weights[0]) * (count > 0)
            denom = weight.sum(dim=1)
            loss = (channel_mse * weight).sum(dim=1) / denom.clamp_min(torch.finfo(torch.float32).tiny)
        else:
            weight = torch.where(chosen, weights[1], weights[0]) * mask
            denom = weight.flatten(1).sum(dim=1)
            loss = (squared * weight).flatten(1).sum(dim=1) / denom.clamp_min(torch.finfo(torch.float32).tiny)
        per_mode.append(loss)
        available.append(denom > 0)
        for label, points in (("masked", mask & chosen), ("visible", mask & ~chosen)):
            errors[f"{name}/{label}"] = (torch.where(points, squared.detach(), 0).sum(), points.sum())
    count = torch.stack(available).sum(dim=0)
    return torch.stack(per_mode).sum(dim=0) / count.clamp_min(1), count > 0, errors
