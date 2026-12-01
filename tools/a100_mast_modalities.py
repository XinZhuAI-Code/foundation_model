"""将已读取的 MAST 窗口组批为标量、径向剖面和 R–Z 截面。

从训练视图初始化一次字段顺序，供所有划分共用。

    batcher = MastModalityBatcher.from_view(root)
    batch = batcher.collate([(layout_id, blocks)], window_length=10)
    scalar_values = batch["scalar"]["values"]

blocks 以布局的 storage 为键，值为已切窗的 (float32 数值, uint8 标记)。
压缩磁通使用 a100_psi_codec.decode_psi 的输出，键为 eq.psi。
每个模态返回 values、flags 和布尔 valid。缺失位置补零，valid 为 False。
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path

import numpy as np

from a100_resampling import VALID
from a100_training_fields import select_training_fields


MODALITIES = ("scalar", "profile", "section")
SPATIAL_SHAPES = {"scalar": (), "profile": (65,), "section": (65, 65)}
X_POINT_FIELDS = {"equilibrium/x_point_r", "equilibrium/x_point_z"}


@dataclass(frozen=True)
class _Storage:
    modality: str
    shape: tuple[int, ...]
    slots: tuple
    transpose: bool = False


@dataclass(frozen=True)
class _Placement:
    storage: _Storage
    destination: np.ndarray | int | None
    source_columns: np.ndarray | None = None


def _field_storage(field):
    path = field["path"]
    shape = tuple(field["shape_tail"])
    axes = tuple(field["axes"])
    identity = (path, field["role"], field["unit"])
    coordinates = field["coordinates"]

    if path == "equilibrium/lcfs":
        components = coordinates.get("component", {}).get("values", ["R", "Z"])
        if shape != (32, 2) or axes != ("point", "component") or sorted(components) != ["R", "Z"]:
            raise ValueError(f"Invalid LCFS layout: {shape}, {axes}, {components}")
        slots = tuple((*identity, "point", point, component) for point in range(32) for component in components)
        return _Storage("scalar", shape, slots)

    if path in X_POINT_FIELDS:
        if shape != (2,):
            raise ValueError(f"Invalid X-point layout: {path}, {shape}")
        return _Storage("scalar", shape, tuple((*identity, "point", point) for point in range(2)))

    channel_axis = len(axes) == 1 and (
        "channel" in axes[0].lower() or axes[0].lower() in {"chord", "chords"}
    )
    scalar = field["storage"] in {"wave", "eq.scalar"} or (channel_axis and not field.get("radial_grid_id"))
    if scalar:
        if len(shape) > 1 or len(shape) != len(axes):
            raise ValueError(f"Invalid scalar channel layout: {path}, {shape}, {axes}")
        if not axes:
            return _Storage("scalar", shape, ((*identity, "scalar"),))
        axis = axes[0]
        labels = coordinates.get(axis, {}).get("values", [])
        basis = "named_channel"
        if len(labels) != shape[0] or not all(isinstance(label, (str, int, float)) for label in labels):
            labels = range(shape[0])
            basis = "column_index"
        counts = Counter(labels)
        slots = tuple((*identity, basis, axis, label, index if counts[label] > 1 else None)
                      for index, label in enumerate(labels))
        return _Storage("scalar", shape, slots)

    if shape == (65,) and len(axes) == 1 and field.get("radial_grid_id"):
        return _Storage("profile", shape, (path,))

    rz_axes = tuple("r" if axis.lower() == "major_radius" else axis.lower() for axis in axes)
    if shape == (65, 65) and rz_axes in {("z", "r"), ("r", "z")}:
        return _Storage("section", shape, (path,), transpose=rz_axes == ("r", "z"))

    raise ValueError(f"Unclassified MAST field: {path}, {shape}, {axes}")


def _layout_storages(layout):
    if layout["device"] != "MAST":
        raise ValueError(f"Expected a MAST layout, got {layout['device']}")

    slots_seen = set()
    packed = defaultdict(list)
    storages = {}
    for field in select_training_fields(layout):
        source = _field_storage(field)
        name = field["storage"]
        for slot in source.slots:
            key = (source.modality, slot)
            if key in slots_seen:
                raise ValueError(f"Repeated MAST output slot in {layout['layout_id']}: {slot}")
            slots_seen.add(key)
        if field["columns"] is None:
            if name in storages or name in packed:
                raise ValueError(f"Repeated storage {name} in {layout['layout_id']}")
            storages[name] = source
        else:
            start, stop = field["columns"]
            if (name in storages or source.modality != "scalar" or start != len(packed[name])
                    or stop - start != len(source.slots)):
                raise ValueError(f"Invalid packed columns for {field['path']} in {layout['layout_id']}")
            packed[name].extend(source.slots)

    for name, slots in packed.items():
        storages[name] = _Storage("scalar", (len(slots),), tuple(slots))
    return storages


def _read_layouts(directory):
    for layout_dir in sorted(directory.iterdir()):
        path = next(layout_dir.glob("shard-*/layout.json"), None)
        if path is None:
            continue
        layout = json.loads(path.read_text(encoding="utf-8"))
        if layout["layout_id"] != layout_dir.name:
            raise ValueError(f"Layout ID differs from its directory: {path}")
        yield layout


def _slot_order(slot):
    # 保证 LCFS 点号按数值排列，每个点的 R 在 Z 之前。
    if isinstance(slot, tuple) and slot[0] == "equilibrium/lcfs":
        return (slot[0], repr(slot[1:3]), slot[4], slot[5])
    if isinstance(slot, str):
        return (slot,)
    return (slot[0], repr(slot[1:]))


class MastModalityBatcher:
    """固定训练字段顺序，缓存每种磁盘布局到批次槽位的映射。"""

    def __init__(self, training_layouts):
        layouts = {}
        slot_sets = {mode: set() for mode in MODALITIES}
        for layout in training_layouts:
            layout_id = layout["layout_id"]
            storages = _layout_storages(layout)
            if layout_id in layouts and layouts[layout_id] != storages:
                raise ValueError(f"Conflicting training layout: {layout_id}")
            layouts[layout_id] = storages
            for source in storages.values():
                slot_sets[source.modality].update(source.slots)
        if not layouts:
            raise ValueError("No MAST training layouts were supplied")

        self.slots = {mode: tuple(sorted(slots, key=_slot_order)) for mode, slots in slot_sets.items()}
        self.shapes = {mode: (len(self.slots[mode]), *SPATIAL_SHAPES[mode]) for mode in MODALITIES}
        self._indices = {mode: {slot: i for i, slot in enumerate(self.slots[mode])} for mode in MODALITIES}
        self._placements = {}
        self.unseen_slots = {}
        for layout_id, storages in layouts.items():
            self._register(layout_id, storages)

    @classmethod
    def from_view(cls, root):
        """从 packed v1 的 MAST 训练布局拟定槽位，并登记已有的验证、测试布局。"""
        base = Path(root) / "MAST" / "experiment"
        batcher = cls(_read_layouts(base / "train"))
        for split in ("val", "test"):
            directory = base / split
            if directory.is_dir():
                for layout in _read_layouts(directory):
                    if layout["layout_id"] not in batcher._placements:
                        batcher.register_layout(layout)
        return batcher

    def register_layout(self, layout):
        """登记其他布局，仅使用训练槽位，留出集独有槽位记录在 unseen_slots 中。"""
        layout_id = layout["layout_id"]
        if layout_id in self._placements:
            return
        self._register(layout_id, _layout_storages(layout))

    def _register(self, layout_id, storages):
        placements = {}
        unseen = {mode: [] for mode in MODALITIES}
        for name, source in storages.items():
            indices = self._indices[source.modality]
            unseen[source.modality].extend(slot for slot in source.slots if slot not in indices)
            matches = [(column, indices[slot]) for column, slot in enumerate(source.slots) if slot in indices]
            if not matches:
                placements[name] = _Placement(source, None)
            elif source.modality == "scalar":
                columns, destination = zip(*matches)
                source_columns = np.asarray(columns, dtype=np.intp) if len(matches) < len(source.slots) else None
                placements[name] = _Placement(source, np.asarray(destination, dtype=np.intp), source_columns)
            else:
                placements[name] = _Placement(source, matches[0][1])
        self.unseen_slots[layout_id] = {mode: tuple(slots) for mode, slots in unseen.items()}
        self._placements[layout_id] = placements

    def collate(self, windows, *, window_length):
        """组批同窗长的 (layout_id, {storage: (values, flags)}) 样本。"""
        samples = tuple(windows)
        if not samples or window_length < 1:
            raise ValueError("Expected a nonempty batch and positive window length")
        batch = {}
        for mode, tail in self.shapes.items():
            shape = (len(samples), window_length, *tail)
            batch[mode] = {"values": np.zeros(shape, dtype=np.float32), "flags": np.zeros(shape, dtype=np.uint8)}

        for index, (layout_id, blocks) in enumerate(samples):
            plan = self._placements[layout_id]
            for name, (values, flags) in blocks.items():
                block = plan[name]
                expected = (window_length, *block.storage.shape)
                if (values.shape != expected or flags.shape != expected
                        or values.dtype != np.float32 or flags.dtype != np.uint8):
                    raise ValueError(f"Expected float32 values and uint8 flags of shape {expected}: {layout_id}/{name}")
                if block.destination is None:
                    continue
                target = batch[block.storage.modality]
                if block.storage.modality == "scalar":
                    values, flags = values.reshape(window_length, -1), flags.reshape(window_length, -1)
                    if block.source_columns is not None:
                        values, flags = values[:, block.source_columns], flags[:, block.source_columns]
                    target["values"][index][:, block.destination] = values
                    target["flags"][index][:, block.destination] = flags
                else:
                    if block.storage.transpose:
                        values, flags = values.swapaxes(-1, -2), flags.swapaxes(-1, -2)
                    target["values"][index, :, block.destination] = values
                    target["flags"][index, :, block.destination] = flags

        for modality in batch.values():
            modality["valid"] = (modality["flags"] & VALID) != 0
        return batch
