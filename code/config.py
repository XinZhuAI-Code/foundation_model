"""首发和对照作业使用的冻结超参数。"""

from dataclasses import dataclass, replace


SCALARS, PROFILES, SECTIONS = 805, 18, 2
GRID, PATCH, TOKEN_WIDTH = 65, 5, 128
BLOCKS = GRID // PATCH
TOKEN_COUNTS = (SCALARS, PROFILES * BLOCKS, SECTIONS * BLOCKS**2)
TOKENS = sum(TOKEN_COUNTS)
MODALITIES = ("scalar", "profile", "section")
SEED = 20261116
REPEAT_SEEDS = (20261117, 20261118)
GLOBAL_BATCH = 128
EPOCH_MARKS = (0.05, 0.25, 0.5, 1.0)
LR, BETAS, EPS = 3e-4, (0.9, 0.95), 1e-8
WEIGHT_DECAY, CLIP_NORM = 0.05, 1.0
WARMUP, FINAL_LR_RATIO = 0.02, 0.1
FORMAL_MANIFEST = "71dec267e934e239f6e0a5493c29df9009a75b2253175c88c98f3a99d1338815"


@dataclass(frozen=True)
class Config:
    name: str
    node: int
    length: int = 10
    width: int = 128
    heads: int = 4
    ffn: int = 512
    state: int = 256
    microbatch: int = 8
    accumulation: int = 2
    separate_inputs: bool = False
    separate_ffn: bool = False
    history_axis: str = "whole"
    encoder_layers: int = 20
    decoder_layers: int = 4
    dropout: float = 0.2


base = Config("M0-S", 1)
PRESETS = {config.name: config for config in (
    base,
    replace(base, name="M1-S", node=2, separate_inputs=True),
    replace(base, name="M2-S", node=3, separate_inputs=True, separate_ffn=True, microbatch=4, accumulation=4),
    replace(base, name="M3-S", node=4, length=32, microbatch=2, accumulation=8),
    replace(base, name="M0-M", node=5, width=1280, heads=40, ffn=5120, microbatch=2, accumulation=8),
    replace(base, name="M0-L", node=6, width=1920, heads=60, ffn=7680, microbatch=1, accumulation=16),
    replace(base, name="M0-S-z128", state=128),
    replace(base, name="M0-S-z512", state=512),
    replace(base, name="M1-S-ffn1536", node=3, separate_inputs=True, ffn=1536, microbatch=4, accumulation=4),
    replace(base, name="M4-C", node=4, length=32, microbatch=2, accumulation=8, history_axis="field"),
    replace(base, name="M4-S", node=4, length=32, microbatch=2, accumulation=8, history_axis="time"),
)}
FIRST_WAVE = ("M0-S", "M1-S", "M2-S", "M3-S", "M0-M", "M0-L")
EXPECTED_PARAMS = dict(zip(FIRST_WAVE, (95426498, 95434434, 100702914, 95584898, 485338946, 977189826)))