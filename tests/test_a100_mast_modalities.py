from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from a100_mast_modalities import MastModalityBatcher


def field(path, storage, shape, axes, *, coordinates=None, columns=None, radial_grid_id=None):
    return {"path": path, "storage": storage, "shape_tail": shape, "axes": axes,
            "role": "diagnostic", "unit": "A", "columns": columns,
            "coordinates": coordinates or {}, "radial_grid_id": radial_grid_id}


def layout(name, *fields):
    return {"layout_id": name, "device": "MAST", "fields": list(fields)}


def wave(name, channels):
    return layout(name, field("magnetics/probe", "wave", (2,), ("channel",),
                              coordinates={"channel": {"values": channels}}, columns=(0, 2)))


def block(values, flags=3):
    values = np.asarray(values, dtype=np.float32)
    return values, np.broadcast_to(np.asarray(flags, dtype=np.uint8), values.shape)


class MastModalityTests(unittest.TestCase):
    def test_channel_order_and_heldout_only_columns(self):
        batcher = MastModalityBatcher([wave("train", ["B", "A"])])
        batcher.register_layout(wave("val", ["C", "B"]))
        batch = batcher.collate([
            ("train", {"wave": block([[10, 20]], [[3, 6]])}),
            ("val", {"wave": block([[30, 11]])}),
        ], window_length=1)
        scalar = batch["scalar"]
        np.testing.assert_array_equal(scalar["values"][:, 0], [[20, 10], [0, 11]])
        np.testing.assert_array_equal(scalar["flags"][:, 0], [[6, 3], [0, 3]])
        np.testing.assert_array_equal(scalar["valid"][:, 0], [[False, True], [False, True]])
        self.assertEqual(len(batcher.unseen_slots["val"]["scalar"]), 1)

    def test_channels_and_contours_are_scalar_and_sections_use_z_r(self):
        fields = layout(
            "full",
            field("equilibrium/lcfs", "profile.45", (32, 2), ("point", "component"),
                  coordinates={"component": {"values": ["Z", "R"]}}),
            field("equilibrium/x_point_r", "profile.48", (2,), ("point",)),
            field("abm/tco_emis", "profile.20", (2,), ("chord",)),
            field("equilibrium/j_tor", "profile.44", (65, 65), ("major_radius", "z")),
            field("equilibrium/psi", "eq.psi", (65, 65), ("Z", "R")),
            field("thomson_scattering/t_e", "profile.57", (65,), ("major_radius",), radial_grid_id="ayc"),
            field("thomson_scattering/edge/t_e", "profile.58", (65,), ("major_radius",), radial_grid_id="aye"),
        )
        batcher = MastModalityBatcher([fields])
        contours = np.arange(64).reshape(1, 32, 2)
        j_tor = np.arange(65 * 65).reshape(1, 65, 65)
        sources = {"profile.45": block(contours), "profile.48": block([[42, 43]]),
                   "profile.20": block([[7, 15]]), "profile.44": block(j_tor),
                   "eq.psi": block(j_tor + 100), "profile.57": block(np.full((1, 65), 15)),
                   "profile.58": block(np.full((1, 65), 25))}
        batch = batcher.collate([("full", sources), ("full", {"profile.20": sources["profile.20"]})],
                               window_length=1)
        lcfs_cols = [i for i, slot in enumerate(batcher.slots["scalar"]) if slot[0] == "equilibrium/lcfs"]
        self.assertEqual(batch["scalar"]["values"].shape, (2, 1, 68))
        np.testing.assert_array_equal(batch["scalar"]["values"][0, 0, lcfs_cols], contours[..., ::-1].ravel())
        np.testing.assert_array_equal(batch["profile"]["values"][0, 0, :, 0], [25, 15])
        np.testing.assert_array_equal(batch["section"]["values"][0, :, 0], j_tor.swapaxes(-1, -2))
        np.testing.assert_array_equal(batch["section"]["values"][0, :, 1], j_tor + 100)
        self.assertFalse(batch["profile"]["valid"][1].any())
        self.assertFalse(batch["section"]["valid"][1].any())

    def test_rejects_wrong_window_shape(self):
        batcher = MastModalityBatcher([wave("train", ["A", "B"])])
        with self.assertRaisesRegex(ValueError, "shape.*train/wave"):
            batcher.collate([("train", {"wave": block([[1, 2]])})], window_length=2)


if __name__ == "__main__":
    unittest.main()
