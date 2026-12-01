from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import json

import numpy as np

from training.launch import _training_devices, receipt

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from training.campaign import Campaign, improves
    from training.config import BLOCKS, EXPECTED_PARAMS, PRESETS, SEED, TOKEN_COUNTS, TOKENS, TOKEN_WIDTH
    from training.dataset import INDEX, _limit_signal, epoch_order, evaluation_order, window_index
    from training.loss import make_masks, prepare_batch
    from training.model import FusionMAE
    from training.train import RankSampler, _groups, _save_progress, lr_at


@unittest.skipUnless(torch is not None, "PyTorch is available in the A100 training environment")
class FusionMAETrainingTests(unittest.TestCase):
    def test_modes_counts(self):
        with torch.device("meta"):
            for name, size in EXPECTED_PARAMS.items():
                model = FusionMAE(PRESETS[name], SEED)
                self.assertEqual(sum(p.numel() for p in model.parameters()), size)

    def test_output_heads_preserve_radial_time_and_section_zr_axes(self):
        cfg = replace(PRESETS["M0-S"], encoder_layers=0, decoder_layers=1, state=1)
        model = FusionMAE(cfg, SEED).eval()
        tokens = torch.zeros(1, TOKENS, TOKEN_WIDTH)
        scalars, profiles, _ = TOKEN_COUNTS
        tokens[0, scalars + 3 * BLOCKS + 4, 0] = 1
        tokens[0, scalars + profiles + BLOCKS**2 + 2 * BLOCKS + 7, 0] = 1
        with torch.no_grad():
            for head in (model.profile_head, model.section_head):
                head.weight.zero_()
                head.bias.zero_()
            model.profile_head.weight[0, 0, 1, 6] = 2
            model.section_head.weight[0, 0, 3, 1, 8] = 4
        model.decoder[0].register_forward_hook(lambda _block, _args, _output: tokens)
        inputs = {"scalar": torch.zeros(1, 10, 805), "profile": torch.zeros(1, 10, 18, 65),
                  "section": torch.zeros(1, 10, 2, 65, 65)}
        with torch.inference_mode():
            out, _ = model(inputs, {name: torch.zeros_like(x, dtype=torch.bool) for name, x in inputs.items()})
        self.assertEqual(out["profile"].nonzero().tolist(), [[0, 6, 3, 21]])
        self.assertEqual(out["section"].nonzero().tolist(), [[0, 8, 1, 13, 36]])
        self.assertEqual(float(out["profile"][0, 6, 3, 21]), 2.0)
        self.assertEqual(float(out["section"][0, 8, 1, 13, 36]), 4.0)

    def test_merge_window_kinds_and_pair_order(self):
        with TemporaryDirectory() as tmp:
            view = Path(tmp)
            shard = view / "MAST/experiment/train/layout/shard-0"
            shard.mkdir(parents=True)
            windows = np.array([(0, 35, 0, 1), (0, 35, 1, 2), (0, 10, 0, 1), (0, 43, 1, 3)],
                               dtype=[("segment_id", "i4"), ("end_row", "i8"), ("kind", "u1"),
                                      ("window_length_flags", "u1")])
            segments = np.array([(0, 60, 0)], dtype=[("start_row", "i8"), ("n_rows", "i8"), ("shot_index", "i4")])
            np.save(shard / "windows.npy", windows, allow_pickle=False)
            np.save(shard / "segments.npy", segments, allow_pickle=False)
            _, rows = window_index(view, "train")
        self.assertEqual(rows["end"].tolist(), [10, 35, 43])
        self.assertEqual(rows["flags"].tolist(), [1, 3, 3])
        short = epoch_order(rows, 10, SEED, 0)
        long = epoch_order(rows, 32, SEED, 0)
        np.testing.assert_array_equal(short[:len(long)], long)
        groups = _groups(short, 4, paired_count=2)
        self.assertEqual(groups[0, -2:].tolist(), [-1, -1])
        flat = list(RankSampler(groups, 0, 2, 1)) + list(RankSampler(groups, 1, 2, 1))
        self.assertEqual(sorted(x[0] for x in flat if x[0] >= 0), [0, 1, 2])

    def test_seven_rank_padding_keeps_the_eight_rank_window_stream(self):
        groups = _groups(np.arange(240), 128, paired_count=130)
        for world, accumulation in ((7, 19), (8, 16)):
            ranks = [list(RankSampler(groups, r, world, 1)) for r in range(world)]
            self.assertEqual({len(rank) for rank in ranks}, {len(groups) * accumulation})
            for step, expected in enumerate(groups):
                actual = [v for rank in ranks for (v,) in rank[step*accumulation:(step+1)*accumulation] if v >= 0]
                self.assertEqual(actual, expected[expected >= 0].tolist())

    def test_evaluation_covers_shots_before_resampling(self):
        rows = np.array([(j, 0, i, 0, 3) for j in range(4) for i in range(10)], dtype=INDEX)
        order = evaluation_order(rows, 4, SEED)
        np.testing.assert_array_equal(rows["shard"][order], [0, 1, 2, 3])

    def test_masks_and_visible_statistics_are_independent_of_hidden_values(self):
        rng = np.random.default_rng(912)
        tails = {"scalar": (805,), "profile": (18, 65), "section": (2, 65, 65)}
        raw = {name: rng.normal(size=(1, 32, *shape)).astype(np.float32) for name, shape in tails.items()}
        valid = {name: np.ones_like(value, dtype=bool) for name, value in raw.items()}
        masks = []
        for length in (10, 32):
            batch = {name: {"values": value[:, -length:], "valid": valid[name][:, -length:]} for name, value in raw.items()}
            masks.append(make_masks(batch, [(30282, 0, 314)], seed=SEED, epoch=0))
        for name in tails:
            np.testing.assert_array_equal(masks[0][name], masks[1][name])
        raw = {name: torch.from_numpy(ary) for name, ary in raw.items()}
        valid = {name: torch.from_numpy(ary) for name, ary in valid.items()}
        hidden = {name: torch.from_numpy(ary) for name, ary in masks[1].items()}
        scales = {name: (torch.zeros(shape[0]), torch.ones(shape[0])) for name, shape in tails.items()}
        normalized = prepare_batch(raw, valid, hidden, scales)
        changed = {name: torch.where(normalized[-1][name], value + 100, value) for name, value in raw.items()}
        second = prepare_batch(changed, valid, hidden, scales)
        for name in tails:
            torch.testing.assert_close(normalized[0][name], second[0][name], atol=0, rtol=0)

    def test_lr_and_promotion(self):
        self.assertAlmostEqual(lr_at(2, 100), 3e-4)
        self.assertAlmostEqual(lr_at(100, 100), 3e-5)
        def results(diag, forecast, eq):
            return {"diagnostics": {"mean": diag}, "forecast": {"20": {"mean": forecast}}, "balance": {"mean": eq}}
        base = results(1., 1., 1.)
        self.assertTrue(improves(results(.98, 1.02, 1.), base, "diagnostics"))
        self.assertFalse(improves(results(.96, 1.021, 1.), base, "diagnostics"))

    def test_paired_reports_use_common_shots_and_matched_baseline(self):
        with TemporaryDirectory() as tmp:
            campaign = Campaign(SimpleNamespace(node=1, campaign_root=Path(tmp)))
            for name, tag, score, duration in (("M3-S", "epoch-0.05", 0.5, 0.7), ("M0-S", "paired-0.05", 0.75, 0.3)):
                metric = {"mean": score, "per_shot": {"30282": score, name: 2.0}}
                campaign.report(name, tag).write_text(json.dumps({"diagnostics": metric, "balance": metric,
                                                                 "forecast": {"20": metric}, "gpu_hours": duration}))
            pair = campaign.paired_table("M3-S", "M0-S", reference_paired=True, marks=(0.05,))["epoch-0.05"]
        self.assertEqual(pair["forecast"]["shots"], 1)
        self.assertAlmostEqual(pair["forecast"]["mean_difference"], -0.25)
        self.assertAlmostEqual(pair["reference_gpu_hours"], 0.3)

    def test_cost_snapshot_does_not_join_resumable_checkpoint_collective(self):
        args = SimpleNamespace(checkpoint_every=500, stop_step=1000)
        cfg = PRESETS["M0-M"]
        with patch("training.train.dist.gather_object") as gather:
            _save_progress(None, None, args, cfg, {}, {}, 239, 128 * 239, .35, 1000, 1, 8,
                           torch.device("cpu"), None, cost_mark=.35)
            gather.assert_not_called()
            _save_progress(None, None, args, cfg, {}, {}, 500, 128 * 500, .75, 1000, 1, 8,
                           torch.device("cpu"), None)
            gather.assert_called_once()

    def test_quality_filter_removes_valid_markers_on_corrupted_raw_values(self):
        raw = np.array([3.0e5, -2.0e5, 7.66e36, -3.1e33, np.nan], dtype=np.float32)
        flags = np.array([3, 7, 7, 7, 0], dtype=np.uint8)
        values, quality = _limit_signal(raw, flags, 1e7)
        np.testing.assert_array_equal(quality, [3, 7, 0, 0, 0])
        np.testing.assert_array_equal(values[:4], [3e5, -2e5, 0, 0])
        self.assertEqual(int(flags[2]), 7)
        voltage, flags = _limit_signal(np.array([8.0, 3.7e19], np.float32), np.array([3, 7], np.uint8), 1e4)
        np.testing.assert_array_equal(voltage, [8, 0])
        np.testing.assert_array_equal(flags, [3, 0])


class LaunchReceiptTests(unittest.TestCase):
    def test_accepts_run_path_as_payload(self):
        with TemporaryDirectory() as tmp:
            journal = Path(tmp) / "launch.json"
            receipt(journal, status="short_test", path="/example/short-01")
            self.assertEqual(json.loads(journal.read_text())["path"], "/example/short-01")

    def test_spare_mode_excludes_the_occupied_gpu(self):
        inventory = [f"GPU-{i}" for i in range(8)]
        available = inventory[:2] + inventory[3:]
        with patch("training.launch._gpu_inventory", return_value=(inventory, available)):
            self.assertEqual(_training_devices(SimpleNamespace(start_with_seven=True)), (available, "GPU-2"))


if __name__ == "__main__":
    unittest.main()
