"""可重放的输入遮蔽、Z-score 和缺失安全的重建损失。"""

from hashlib import sha256

import numpy as np
import torch

from .config import BLOCKS, MODALITIES, PATCH, PROFILES, SECTIONS


def make_masks(batch, anchors, *, seed, epoch):
    """
    inpput:
        batch: {"scalar": {"values": [B, 10, 805], "flags": , "valid": }, 
                "profile": {"values": [B, 10, 18, 65], "flags": , "valid": }, 
                "section": {"values": [B, 10, 2, 65, 65], "flags": , "valid": }}
        anchors: 
    return:
        masks: {"scalar": [B, 805], "profile": [B, 18, 13], "section": [B, 2, 13, 13]}, dtype都是bool, 表示被mask的位置
    """
    masks = {"scalar": np.zeros((len(anchors), batch["scalar"]["valid"].shape[2]), bool),  # 初始化三个mask，dtype都是bool, [B, 805], 每个元素初始化为 False
             "profile": np.zeros((len(anchors), PROFILES, BLOCKS), bool),                  # [B, 18, 13]
             "section": np.zeros((len(anchors), SECTIONS, BLOCKS, BLOCKS), bool)}          # [B, 2, 13, 13]
    valid = {name: item["valid"][:, -10:] & np.isfinite(item["values"][:, -10:]) for name, item in batch.items()}  # 每个值都是numpy数组，bool类型，和输入数组形状相同, 找出valid=True且值有限的那些值
    eligible = {"scalar": valid["scalar"].any(axis=1),                                                                    # 找出哪些block具备被mask的资格, [B, 10, 805] -> [B, 805], dtype=bool
                "profile": valid["profile"].reshape(-1, 10, PROFILES, BLOCKS, PATCH).any(axis=(1, 4)),                    # [B, 10, 18, 65] -> [B, 10, 18, 13, 5] -> [B, 18, 13], dtype=bool
                "section": valid["section"].reshape(-1, 10, SECTIONS, BLOCKS, PATCH, BLOCKS, PATCH).any(axis=(1, 4, 6))}  # [B, 10, 2, 65, 65] -> [B, 10, 2, 13, 5, 13, 5] -> [B, 2, 13, 13], dtype=bool
    for i, anchor in enumerate(anchors):
        key = sha256(f"{seed}:{epoch}:{anchor}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
        scalar = np.flatnonzero(eligible["scalar"][i])                  # [805], 找出所有True的位置, int64
        if scalar.size:
            count = max(1, int(scalar.size * 0.25 + 0.5))
            masks["scalar"][i, rng.choice(scalar, size=count, replace=False)] = True  # masks["scalar"][i]中count个位置被换成True, rng.choice(scalar, size=count, replace=False)是随机选中的 count 个有效特征的索引
        for name in ("profile", "section"):
            for group, locations in zip(masks[name][i], eligible[name][i], strict=True):
                candidates = np.flatnonzero(locations)
                count = min(len(candidates), int(rng.integers(1, 3)))
                group.flat[rng.choice(candidates, size=count, replace=False)] = True
        if all(np.array_equal(masks[name][i], eligible[name][i]) for name in MODALITIES):  # 防止所有可用区域都被mask
            for name in MODALITIES:
                selected = np.flatnonzero(masks[name][i])  # 当前模态中所有被mask的位置
                if selected.size:
                    masks[name][i].flat[selected[0]] = False  # 取消第一个位置的mask
                    break
    return masks


def _point_mask(name, mask):
    if name != "scalar":
        mask = mask.repeat_interleave(PATCH, dim=-1)
    if name == "section":
        mask = mask.repeat_interleave(PATCH, dim=-2)
    return mask.unsqueeze(1)


def prepare_batch(values, valid, hidden, scales):
    """
    input:
        values: {"scalar": [B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, dtype: float32
        valid: {"scalar": [B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, dtype: bool
        hidden: {"scalar": [B, 805], "profile": [B, 18, 13], "section": [B, 2, 13, 13]}, dtype: bool, 就是make_masks的输出, 表示被mask的位置
        scales: {"scalar": [mean, std], "profile": [mean, std], "section": [mean, std]}, dtype: float32

    return:
        inputs: {"scalar"[B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, float32
        visible: {"scalar"[B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, bool
        targets: {"scalar"[B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, float32
        physical: {"scalar": [1, 1, 805], "profile": [B, 1, 18, 1], "section": [B, 10, 2, 1, 1]}, float32
        supervision: {"scalar"[B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, bool
        point_masks: {"scalar": [B, 1, 805], "profile": [B, 1, 18, 65], "section": [B, 1, 2, 65, 65]}, bool
    """
    inputs, visible, targets, physical, supervision, point_masks = {}, {}, {}, {}, {}, {}
    for name in MODALITIES:
        value = values[name].float()
        masked = _point_mask(name, hidden[name])         # [B, 1, 805], [B, 1, 18, 65], [B, 1, 2, 65, 65], 被mask的点
        shape = (1, 1, -1, *(1,) * (value.ndim - 3))
        mean, std = (item.float().view(shape) for item in scales[name])  # [1, 1, 805], [1, 1, 18, 1], [1, 1, 2, 1, 1]
        global_distance = (value - mean).abs()      # [B, 10, 805], [B, 10, 18, 65], [B, 10, 2, 65, 65]
        valid_points = valid[name] & torch.isfinite(value) & (global_distance <= 2**20 * std)      # [B, 10, 805], [B, 10, 18, 65], [B, 10, 2, 65, 65], bool, 有效且有限且非异常, 即可用点
        shown = valid_points & ~masked              # [B, 10, 805], [B, 10, 18, 65], [B, 10, 2, 65, 65], 可用且未被mask, bool
        safe = torch.where(valid_points, value, 0)  # [B, 10, 805], [B, 10, 18, 65], [B, 10, 2, 65, 65], 保留可用点，其他变成0
        if name != "scalar":
            factor = torch.maximum(mean.abs(), std)    # 缩放因子
            scaled = safe / factor                     # 进行缩放，避免大数值在FP32溢出
            axes = (1, 3) if name == "profile" else (3, 4)
            count = shown.sum(dim=axes, keepdim=True)  # 可用且未被mask的点的数量，[B, 1, 18, 1]或者[B, 10, 2, 1, 1]
            average = torch.where(shown, scaled, 0).sum(dim=axes, keepdim=True) / count.clamp_min(1)  # 可用且未被mask的点的平均值，[B, 1, 18, 1]或者[B, 10, 2, 1, 1]
            residual = torch.where(shown, scaled - average, 0)  # 可用且未被mask的点减去平均值，其他变成0，[B, 10, 18, 65]或者[B, 10, 2, 65, 65]
            spread = (residual.square().sum(dim=axes, keepdim=True) / count.clamp_min(1)).sqrt()  # 可用且未被mask的点的标准差，[B, 1, 18, 1]或者[B, 10, 2, 1, 1]
            precision_floor = (std / factor) * torch.finfo(torch.float32).eps**0.5  # 样本方差比上总体方差的下限，避免样本方差过小导致Z-score过大，[1, 1, 18, 1]或者[B, 10, 2, 1, 1]
            enough = (count >= 2) & (spread >= precision_floor) & (spread > 0) & torch.isfinite(spread)  # 判断由样本计算的均值、标准差是否可以使用, 至少有两个可用点、标准差不能低于精度下限、标准差必须大于零、标准差必须是有限数值, [B, 1, 18, 1]或者[B, 10, 2, 1, 1]
            mean = torch.where(enough, average * factor, mean)  # 恢复尺度, [B, 1, 18, 1]或者[B, 10, 2, 1, 1]
            std = torch.where(enough, spread * factor, std)  # [B, 1, 18, 1]或者[B, 10, 2, 1, 1]
        target = torch.where(valid_points, (safe - mean) / std, 0)  # 把可用点Z-score，然后非可用点变0，[B, 10, 805], [B, 10, 18, 65], [B, 10, 2, 65, 65], float32
        inputs[name] = torch.where(shown, target, 0)                # 可用且未被mask的点是target，其他是0，[B, 10, 805], [B, 10, 18, 65], [B, 10, 2, 65, 65], float32
        visible[name] = shown                                       # 可用且未被mask, [B, 10, 805], [B, 10, 18, 65], [B, 10, 2, 65, 65], bool
        targets[name] = target
        physical[name] = (mean, std)                                # 均值和方差，[1, 1, 805], [B, 1, 18, 1], [B, 10, 2, 1, 1], float32
        supervision[name] = valid_points                            # 有效且有限且非异常, 即可用点, [B, 10, 805], [B, 10, 18, 65], [B, 10, 2, 65, 65], bool
        point_masks[name] = masked                                  # 被mask的点, [B, 1, 805], [B, 1, 18, 65], [B, 1, 2, 65, 65], bool
    return inputs, visible, targets, physical, supervision, point_masks


def reconstruction_loss(predictions, targets, valid, hidden):
    """
    input:
        predictions: {"scalar": [B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, 模型输出, dtype: float32
        targets: {"scalar": [B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, 模型输入, dtype: float32
        valid: {"scalar": [B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, 有效性掩码, dtype: bool
        hidden: {"scalar": [B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, 被mask token替换的区域的掩码
    return:
        losses: shape(B,), 一个batch中每个样本的loss, 已经对每个模态取平均了
        active: shape(B,), 一个样本中是否至少有一个有效模态
        errors: dict, {"scalar/masked": (平方误差总和, 有效数据点数量), "scalar/visible": (), "profile/masked": (), "profile/visible": (), "section/masked": (), "section/visible": ()}, 统计每个模态中被Mask的位置和未被Mask的位置的重建误差
    """
    per_mode, available, errors = [], [], {}
    for name in MODALITIES:
        mask = valid[name]
        chosen = hidden[name]
        weights = (0.2, 1.0) if name == "scalar" else (0.8, 1.2)
        "prediction, target, squared 的形状由name决定, 分别为: [B, 10, 805], [B, 10, 18, 65], [B, 10, 2, 65, 65]"
        prediction = torch.where(mask, predictions[name].float(), 0)
        target = torch.where(mask, targets[name].float(), 0)
        squared = (prediction - target).square()
        if name == "scalar":
            count = mask.sum(dim=1)                                # [B, 805]
            channel_mse = squared.sum(dim=1) / count.clamp_min(1)  # [B, 805], 预测误差的平方沿时间维度求和, 然后除以一个 token中的有效数量
            weight = torch.where(chosen[:, 0], weights[1], weights[0]) * (count > 0)  # [B, 805]，由1.0，0.2，0.0构成，无效数据是0，有效但没mask是0.2，mask是1.0
            denom = weight.sum(dim=1)                              # (B,)，每个样本的每个token的weight值求和
            loss = (channel_mse * weight).sum(dim=1) / denom.clamp_min(torch.finfo(torch.float32).tiny)  # (B,)，每个样本的每个token的loss乘以权重，然后求和，然后除以weight值的和。分母中.clamp_min(torch.finfo(torch.float32).tiny)用来防止除以0
        else:
            weight = torch.where(chosen, weights[1], weights[0]) * mask  # [B, 10, 18, 65]或者[B, 10, 2, 65, 65], 由1.2，0.8，0.0构成，无效数据是0，有效但没mask是0.8，mask是1.2
            denom = weight.flatten(1).sum(dim=1)                         # [B, 11700] -> (B,) 或者 [B, 84500] -> (B,), 每个样本的每个像素的weight值求和
            loss = (squared * weight).flatten(1).sum(dim=1) / denom.clamp_min(torch.finfo(torch.float32).tiny)  # (B,)，每个样本的每个像素的loss乘以权重，然后求和，然后除以weight值的和。
        per_mode.append(loss)
        available.append(denom > 0)  # [(B,), (B,), (B,)], dtyoe: bool, available列表中有三个张量，分别表示一个模态中是否至少有一个数据
        for label, points in (("masked", mask & chosen), ("visible", mask & ~chosen)):  # 第一个是有效且mask的部分，第二个是有效且没有被mask的部分
            errors[f"{name}/{label}"] = (torch.where(points, squared.detach(), 0).sum(), points.sum())  # (平方误差总和, 有效数据点数量)
    count = torch.stack(available).sum(dim=0)  # [3, B] -> (B,)
    return torch.stack(per_mode).sum(dim=0) / count.clamp_min(1), count > 0, errors  # losses: [3, B] -> (B,), 对每个模态取平均，三个模态都有效时，该样本的 loss 是 (标量 loss + 剖面 loss + 截面 loss) / 3。如果只有标量和截面有效，就除以 2。这里的 count 就是这个样本的有效模态数。
