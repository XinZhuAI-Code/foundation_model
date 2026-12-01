"""装置读取器与训练视图之间的数据接口。"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Signal:
    path: str
    time: np.ndarray
    values: np.ndarray
    time_path: str
    unit: str = ""
    role: str = "diagnostic"
    kind: str = "wave"
    axes: tuple[str, ...] = ()
    coords: dict[str, np.ndarray] = field(default_factory=dict)
    ids_path: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Shot:
    device: str
    shot_id: str
    signals: list[Signal]
    skipped: list[str]
    metadata: dict = field(default_factory=dict)
