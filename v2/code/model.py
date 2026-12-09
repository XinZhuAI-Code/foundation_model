"""按物理局部块编码的三模态 FusionMAE。"""

from hashlib import sha256
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


BLOCKS = 13
GRID = 65
MODALITIES = ("scalar", "profile", "section")
PATCH = 5
PROFILES = 18
SECTIONS = 2
TOKEN_COUNTS = (805, 18*13, 2*13*13)
TOKENS = sum(TOKEN_COUNTS)
TOKEN_WIDTH = 128

from config import BLOCKS, GRID, MODALITIES, PATCH, PROFILES, SECTIONS, TOKEN_COUNTS, TOKENS, TOKEN_WIDTH


def _generator(seed, name, device):
    digest = sha256(f"{seed}:{name}".encode()).digest()
    return torch.Generator(device=device).manual_seed(int.from_bytes(digest[:8], "little"))


class InputProjection(nn.Module):
    def __init__(self, length, independent):
        super().__init__()
        self.independent = independent
        self.weight = nn.Parameter(torch.empty(TOKEN_WIDTH, PATCH, PATCH, length))
        self.bias = nn.Parameter(torch.empty(TOKEN_WIDTH))
        if independent:
            self.scalar_weight = nn.Parameter(torch.empty(TOKEN_WIDTH, length))
            self.scalar_bias = nn.Parameter(torch.empty(TOKEN_WIDTH))
            self.profile_weight = nn.Parameter(torch.empty(TOKEN_WIDTH, PATCH, length))
            self.profile_bias = nn.Parameter(torch.empty(TOKEN_WIDTH))

    @torch.no_grad()
    def initialize(self, seed):
        bound = 1 / sqrt(self.weight[0].numel())
        self.weight.uniform_(-bound, bound, generator=_generator(seed, "input.weight", self.weight.device))
        self.bias.uniform_(-bound, bound, generator=_generator(seed, "input.bias", self.bias.device))
        if self.independent:
            self.scalar_weight.copy_(self.weight[:, PATCH // 2, PATCH // 2])
            self.profile_weight.copy_(self.weight[:, PATCH // 2])
            self.scalar_bias.copy_(self.bias)
            self.profile_bias.copy_(self.bias)

    def forward(self, scalar, profile, section):
        """
        input:
            scalar: [B, 805, 10]
            profile: [B, 18, 65, 10]
            section: [B, 2, 65, 65, 10]
        return:
            scalar: [B, 805, 128]
            profile: [B, 18*13, 128]
            section: [B, 2*13*13, 128]
        """
        batch, _, length = scalar.shape
        if self.independent:
            sw, sb = self.scalar_weight, self.scalar_bias
            pw, pb = self.profile_weight, self.profile_bias
        else:
            sw, sb = self.weight[:, PATCH // 2, PATCH // 2], self.bias
            pw, pb = self.weight[:, PATCH // 2], self.bias
        scalar = F.linear(scalar, sw, sb)                                             # [B, 805, 10] -> [B, 805, 128]
        profile = F.conv2d(profile.reshape(-1, 1, GRID, length), pw.unsqueeze(1), pb, stride=(PATCH, length))                               # [B, 18, 65, 10] -> [B*18, 1, 65, 10] ->卷积-> [B*18, 128, 13, 1]
        section = F.conv3d(section.reshape(-1, 1, GRID, GRID, length), self.weight.unsqueeze(1), self.bias, stride=(PATCH, PATCH, length))  # [B, 2, 65, 65, 10] -> [B*2, 1, 65, 65, 10] ->卷积-> [B*2, 128, 13, 13, 1]
        profile = profile.flatten(2).transpose(1, 2).reshape(batch, -1, TOKEN_WIDTH)  # [B*18, 128, 13, 1] -> [B*18, 128, 13] -> [B*18, 13, 128] -> [B, 18*13, 128]
        section = section.flatten(2).transpose(1, 2).reshape(batch, -1, TOKEN_WIDTH)  # [B*2, 128, 13, 13, 1] -> [B*2, 128, 13*13] -> [B*2, 13*13, 128] -> [B, 2*13*13, 128]
        return scalar, profile, section


class Block(nn.Module):
    def __init__(self, width, heads, hidden, dropout, separate_ffn=False):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffns = nn.ModuleList(nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, width)) for _ in range(3 if separate_ffn else 1))

    def forward(self, tokens, position_query=None):
        """
        input: [B, seq_len, d]
        return: [B, seq_len, d]
        """
        batch, n, width = tokens.shape
        content = self.attn_norm(tokens)
        if position_query is None:
            q, k, v = self.qkv(content).chunk(3, dim=-1)
        else:
            weight, bias = self.qkv.weight, self.qkv.bias
            q = F.linear(position_query, weight[:width], bias[:width]).expand(batch, -1, -1)
            k, v = F.linear(content, weight[width:], bias[width:]).chunk(2, dim=-1)
        q, k, v = (x.reshape(batch, n, self.heads, width // self.heads).transpose(1, 2) for x in (q, k, v))
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)  # [B, num_heads, seq_len, d_k]
        attended = attended.transpose(1, 2).reshape(batch, n, width)
        tokens = tokens + F.dropout(self.attn_out(attended), self.dropout, self.training)
        content = self.ffn_norm(tokens)
        if len(self.ffns) == 1:
            change = self.ffns[0](content)
        else:
            parts = torch.split(content, TOKEN_COUNTS, dim=1)
            change = torch.cat([ffn(part) for ffn, part in zip(self.ffns, parts, strict=True)], dim=1)
        return tokens + F.dropout(change, self.dropout, self.training)


class FusionMAE(nn.Module):
    def __init__(self, cfg, seed):
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing = False
        length = cfg.length
        self.mask_tokens = nn.ParameterDict({name: nn.Parameter(torch.empty(*(PATCH,) * i, length)) for i, name in enumerate(MODALITIES)})
        self.input = InputProjection(length if cfg.history_axis == "whole" else length // 4, cfg.separate_inputs)
        self.position = nn.Parameter(torch.empty(TOKENS, TOKEN_WIDTH))
        if cfg.history_axis != "whole":
            self.time_position = nn.Parameter(torch.empty(4, TOKEN_WIDTH))
            self.history_merge = nn.Linear(3 * TOKEN_WIDTH, TOKEN_WIDTH, bias=False)
        self.widen = nn.Identity() if cfg.width == TOKEN_WIDTH else nn.Linear(TOKEN_WIDTH, cfg.width)
        self.narrow = nn.Identity() if cfg.width == TOKEN_WIDTH else nn.Linear(cfg.width, TOKEN_WIDTH)
        self.encoder = nn.ModuleList(Block(cfg.width, cfg.heads, cfg.ffn, cfg.dropout, cfg.separate_ffn) for _ in range(cfg.encoder_layers))
        self.compress = nn.Linear(TOKENS * TOKEN_WIDTH, cfg.state)   # 底层MLP，encoder
        self.expand = nn.Linear(cfg.state, TOKENS * TOKEN_WIDTH)     # 底层MLP，decoder
        self.decoder = nn.ModuleList(Block(TOKEN_WIDTH, 4, 512, cfg.dropout) for _ in range(cfg.decoder_layers))
        self.scalar_head = nn.Linear(TOKEN_WIDTH, length)
        self.profile_head = nn.ConvTranspose2d(TOKEN_WIDTH, 1, (PATCH, length), stride=(PATCH, length))    # 一个token中128个数，每个数映射到一个5*10矩阵然后求和，13个token每个得到图像中的一块，且互不重叠
        self.section_head = nn.ConvTranspose3d(TOKEN_WIDTH, 1, (PATCH, PATCH, length), stride=(PATCH, PATCH, length))
        self._initialize(seed)

    @torch.no_grad()
    def _initialize(self, seed):
        # 按模块名派生种子，形状相同的模块跨实验共享第零步权重。
        if self.position.is_meta:
            return
        self.input.initialize(seed)
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.ConvTranspose2d, nn.ConvTranspose3d)):
                paired_name = name.replace(".ffns.1.", ".ffns.0.").replace(".ffns.2.", ".ffns.0.")
                fan_in = module.weight[0].numel()
                bound = 1 / sqrt(fan_in)
                module.weight.uniform_(-bound, bound, generator=_generator(seed, paired_name + ".weight", module.weight.device))
                if module.bias is not None:
                    module.bias.uniform_(-bound, bound, generator=_generator(seed, paired_name + ".bias", module.bias.device))
        for name, tensor in self.named_parameters():
            if name in {"position", "time_position"} or name.startswith("mask_tokens."):
                tensor.normal_(std=0.02, generator=_generator(seed, name, tensor.device))

    def _project(self, inputs, visible):
        length = self.cfg.length
        scalar = inputs["scalar"].transpose(1, 2)           # [B, 805, 10]
        profile = inputs["profile"].permute(0, 2, 3, 1)     # [B, 18, 65, 10]
        section = inputs["section"].permute(0, 2, 3, 4, 1)  # [B, 2, 65, 65, 10]
        scalar = torch.where(visible["scalar"].any(dim=1).unsqueeze(-1), scalar, self.mask_tokens["scalar"])
        profile_visible = visible["profile"].permute(0, 2, 3, 1).reshape(-1, PROFILES, BLOCKS, PATCH, length)  # [B, 18, 13, 5, 10], 13和5是由65得到的
        profile_has_value = profile_visible.any(dim=(-1, -2)).repeat_interleave(PATCH, dim=-1).unsqueeze(-1)
        profile = torch.where(profile_has_value, profile, self.mask_tokens["profile"].repeat(BLOCKS, 1))
        section_visible = visible["section"].permute(0, 2, 3, 4, 1)                                    # [B, 2, 65, 65, 10]
        section_visible = section_visible.reshape(-1, SECTIONS, BLOCKS, PATCH, BLOCKS, PATCH, length)  # [B, 2, 13, 5, 13, 5, 10]
        section_has_value = section_visible.any(dim=(3, 5, 6)).repeat_interleave(PATCH, dim=-2)
        section_has_value = section_has_value.repeat_interleave(PATCH, dim=-1).unsqueeze(-1)
        section = torch.where(section_has_value, section, self.mask_tokens["section"].repeat(BLOCKS, BLOCKS, 1))
        if self.cfg.history_axis == "whole":
            return torch.cat(self.input(scalar, profile, section), dim=1)
        projected = [torch.cat(self.input(*part), dim=1) for part in zip(scalar.chunk(4, -1), profile.chunk(4, -1), section.chunk(4, -1), strict=True)]
        history = torch.stack(projected, dim=1) + self.position[None, None] + self.time_position[None, :, None]
        batch = history.shape[0]
        if self.cfg.history_axis == "field":
            history = self.encoder[0](history.reshape(batch * 4, TOKENS, TOKEN_WIDTH)).reshape(batch, 4, TOKENS, TOKEN_WIDTH)
        else:
            history = history.transpose(1, 2).reshape(batch * TOKENS, 4, TOKEN_WIDTH)
            history = self.encoder[0](history).reshape(batch, TOKENS, 4, TOKEN_WIDTH).transpose(1, 2)
        return history[:, -1] + self.history_merge(history[:, :3].transpose(1, 2).flatten(2))

    def forward(self, inputs, visible, *, trace=False):
        """
        input:
            inputs: {scalar": [B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, 输入数据
            visible: {scalar": [B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}, 就是valid

        return:
            result: {scalar": [B, 10, 805], "profile": [B, 10, 18, 65], "section": [B, 10, 2, 65, 65]}
            state: torch.tensor, shape: [B, cfg.state]
        """
        projected = self._project(inputs, visible)  # [B, 805 + 18*13 + 2*13*13, 128]
        whole = self.cfg.history_axis == "whole"
        content = self.widen(projected + self.position if whole else projected)
        for layer in self.encoder[0 if whole else 1:]:
            if self.gradient_checkpointing and self.training:
                content = checkpoint(layer, content, use_reentrant=False)
            else:
                content = layer(content)                                      # [B, TOKENS, TOKEN_WIDTH]
        encoded_shape = tuple(content.shape)
        state = self.compress(self.narrow(content).flatten(1))                # [B, TOKENS, TOKEN_WIDTH] -> [B, TOKENS * TOKEN_WIDTH] -> [B, cfg.state]
        content = self.expand(state).reshape(-1, TOKENS, TOKEN_WIDTH)         # [B, cfg.state] -> [B, TOKENS * TOKEN_WIDTH] -> [B, TOKENS, TOKEN_WIDTH]
        for layer in self.decoder[:-1]:
            content = layer(content)                                          # [B, TOKENS, TOKEN_WIDTH]
        content = self.decoder[-1](content, self.position.unsqueeze(0))       # [B, TOKENS, TOKEN_WIDTH]
        scalar, profile, section = torch.split(content, TOKEN_COUNTS, dim=1)  # scalar: [B, 805, 128], profile: [B, 18*13, 128], section: [B, 2*13*13, 128]
        batch, length = state.shape[0], self.cfg.length
        profile = profile.reshape(batch * PROFILES, BLOCKS, TOKEN_WIDTH).transpose(1, 2).unsqueeze(-1)              # [B, 18*13, 128] -> [B*18, 13, 128] -> [B*18, 128, 13] -> [B*18, 128, 13, 1]
        section = section.reshape(batch * SECTIONS, BLOCKS, BLOCKS, TOKEN_WIDTH).permute(0, 3, 1, 2).unsqueeze(-1)  # [B, 2*13*13, 128] -> [B*2, 13, 13, 128] -> [B*2, 128, 13, 13] -> [B*2, 128, 13, 13, 1]
        result = {"scalar": self.scalar_head(scalar).transpose(1, 2),                                                         # [B, 805, 128] -> [B, 805, 10]
                  "profile": self.profile_head(profile).reshape(batch, PROFILES, GRID, length).permute(0, 3, 1, 2),           # [B*18, 128, 13, 1] -> [B*18, 1, 65, 10] -> [B, 18, 65, 10] -> [B, 10, 18, 65]
                  "section": self.section_head(section).reshape(batch, SECTIONS, GRID, GRID, length).permute(0, 4, 1, 2, 3)}  # [B*2, 128, 13, 13, 1] -> [B*2, 1, 65, 65, 10] -> [B, 2, 65, 65, 10] -> [B, 10, 2, 65, 65]
        if trace:
            shapes = {"projected": tuple(projected.shape), "encoder": encoded_shape,
                      "state": tuple(state.shape), "decoder": tuple(content.shape),
                      **{name: tuple(value.shape) for name, value in result.items()}}
            return result, state, shapes
        return result, state



if __name__ == "__main__":
    from config import Config
    model = FusionMAE(Config, seed=0)
    B = 2
    input = {"scalar": torch.rand(B, 10, 805), "profile": torch.rand(B, 10, 18, 65), "section": torch.rand(B, 10, 2, 65, 65)}
    output = model(input, input)
    param = sum(p.numel() for p in model.parameters())
    print(param)
    print(output[0]['scalar'].shape)
    print(output[0]['profile'].shape)
    print(output[0]['section'].shape)