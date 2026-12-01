from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import merge_a100_mast_level1 as merge


class MASTLevel1MergeTests(unittest.TestCase):
    def test_supported_native_profile_replaces_empty_aligned_profile(self):
        path = "thomson_scattering/p_e"
        empty = {"path": path, "valid_points": 0, "source_metadata": {"source_uda_name": "AYC_PE"}}
        recovered = {**empty, "valid_points": 180}
        primary = SimpleNamespace(metadata={"fields": [empty]}, source=SimpleNamespace(root=Path("primary")))
        local = SimpleNamespace(metadata={"fields": [recovered]}, source=SimpleNamespace(root=Path("local")))
        retained, duplicates, replacements = merge.select_fields((primary, local))
        self.assertEqual(retained, [(local, recovered)])
        self.assertEqual(duplicates, [])
        self.assertEqual([row["reason"] for row in replacements], ["no_target_radial_support"])

    def test_bound_prestage_reuse_requires_exact_native_inputs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prestage").mkdir()
            name = "batch-00020"
            prior_diagnostics = dict.fromkeys(merge.DIAGNOSTIC_DEPENDENCIES, "1" * 64)
            current_diagnostics = dict.fromkeys(merge.DIAGNOSTIC_DEPENDENCIES, "2" * 64)
            old = {"baseline": {"manifest_sha256": "3" * 64}, "grid": {"sha256": "4" * 64},
                   "shots": [{"shot_id": "13644", "wave": ["record"]}], "code_sha256": "5" * 64,
                   "merge_code_sha256": "6" * 64, "runtime_dependencies_sha256": prior_diagnostics}
            digest = merge._digest_json(old)
            artifact = f"{name}-bound-{digest}"
            binding = root / "prestage" / f"{artifact}.json"
            merge.write_json(binding, {"batch_input_sha256": digest, "input": old, "request_sha256": "7" * 64})
            proof_path = root / "proof.json"
            evidence = {"binding_name": artifact, "prior_request_sha256": "7" * 64, "shots": 1,
                        "prior_merge_code_sha256": "5" * 64, "prior_diagnostic_code_sha256": prior_diagnostics,
                        "prior_aligned_merge_code_sha256": "6" * 64,
                        "prestage_receipt_sha256": merge._hash_file(binding), "batch_input_sha256": digest,
                        "old_sha256": "a" * 64, "new_sha256": "a" * 64,
                        "baseline_manifest_sha256": "3" * 64, "aligned_manifest_sha256": "b" * 64,
                        "view_manifest_sha256": "c" * 64}
            proof = {"schema": 1, "kind": merge.PRESTAGE_EQUIVALENCE_KIND, "status": "pass",
                     "grid_sha256": "4" * 64, "request_sha256": "d" * 64, "merge_code_sha256": "e" * 64,
                     "old_merge_code_sha256": "e" * 64, "new_merge_code_sha256": "f" * 64,
                     "old_aligned_merge_code_sha256": "9" * 64, "new_aligned_merge_code_sha256": "8" * 64,
                     "old_code_sha256": current_diagnostics, "new_code_sha256": current_diagnostics,
                     "excluded_act_shots": [], "batches": {name: evidence}, "total_shots": 1}
            merge.write_json(proof_path, proof)
            verified, _ = merge._read_prestage_equivalence(proof_path)
            inputs = merge._equivalent_prestage_bindings(root, verified)[name]
            current = {**old, "code_sha256": "f" * 64, "merge_code_sha256": "8" * 64,
                       "runtime_dependencies_sha256": current_diagnostics}
            self.assertTrue(merge._same_prestage_inputs(current, inputs, verified))
            self.assertFalse(merge._same_prestage_inputs({**current, "shots": []}, inputs, verified))

    def test_empty_registered_radial_profile_is_preserved(self):
        merger = merge.aligned_merge
        with TemporaryDirectory() as temporary, patch.object(merger, "_npy", side_effect=np.load):
            source = SimpleNamespace(root=Path(temporary), verified=lambda path: {})
            shot = source.root / "13644"
            shot.mkdir()
            field = {"path": "thomson_scattering/p_e", "kind": "profile", "storage": "profile.0",
                     "axes": ["major_radius"], "shape": [2, 65], "valid_points": 0,
                     "radial_grid_id": "MAST:thomson_scattering/p_e@major_radius"}
            record = {"directory": "13644", "shot_id": "13644", "device": "MAST", "first_tick": 7, "rows": 2,
                      "status": "converted", "field_count": 1, "windows": 0}
            merger.write_json(shot / "shot.json", {**record, "fields": [field], "source": {}, "skipped": []})
            np.save(shot / "segments.npy", np.array([(0, 0, 2, 7)], dtype=merger.SEGMENT), allow_pickle=False)
            np.save(shot / "profile.0.values.npy", np.zeros((2, 65), dtype=np.float32), allow_pickle=False)
            flags = np.zeros((2, 65), dtype=np.uint8)
            np.save(shot / "profile.0.flags.npy", flags, allow_pickle=False)
            self.assertEqual(merger._shot(source, 0, record).metadata["fields"], [field])

            flags[0, 0] = 1
            np.save(shot / "profile.0.flags.npy", flags, allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "Nonempty mask"):
                merger._shot(source, 0, record)

    def test_efm_audit_keeps_excluded_zero_rotation_only(self):
        primary, zero, excluded = "efm/ffpsi_c", "efm/betat", "efm/omega"
        signals = [merge.Signal(path, np.array([0.001]), np.array([value]), "efm/time",
                                metadata={"source_path": path})
                   for path, value in ((primary, 1.0), (zero, 0.0))]
        fields = {primary: {"status": "available", "included": True},
                  zero: {"status": "all_zero", "included": True},
                  excluded: {"status": "all_zero", "included": False}}
        with patch.object(merge, "_read_efm", return_value=(signals, {"fields": fields}, "3" * 64)):
            shot = merge._native_shot("30282", {"30282": object()}, {}, {})

        self.assertEqual([value.path for value in shot.signals], [primary, zero])
        self.assertEqual(shot.skipped, [f"{excluded}: all_zero"])

    def test_wave_audit_clears_availability_from_skipped_fields(self):
        def signal(path):
            return merge.Signal(path, np.array([0.001, 0.002]), np.array([1.0, 2.0]), "abm/time")

        primary = "abm/i-bol"
        recovered = "abm/prad_pol"
        missing = "abm/tco_emis"
        public_wave = ([signal(primary)], {
            "audit": {"fields": {primary: {"status": "available"}, recovered: {"status": "source_absent"},
                                 missing: {"status": "source_invalid"}}},
            "archive": {"sha256": "1" * 64},
        })
        local_wave = ([signal(recovered)], {
            "audit": {"fields": {recovered: {"status": "available"}}},
            "archive": {"sha256": "2" * 64},
        })
        public = (Path("public"), "0" * 64, "1" * 64)
        local = (Path("local"), "0" * 64, "2" * 64)
        with (patch.object(merge, "_read_efm", return_value=([], {"fields": {}}, "3" * 64)),
              patch.object(merge, "_receipt_path"),
              patch("export_a100_mast_wave_supplement.load_wave_signals", side_effect=(public_wave, local_wave))):
            shot = merge._native_shot("30282", {"30282": public}, {}, {"30282": public}, wave_fallback=(local,))

        self.assertEqual([value.path for value in shot.signals], [primary, recovered])
        self.assertEqual(shot.skipped, [f"{missing}: source_invalid"])


if __name__ == "__main__":
    unittest.main()
