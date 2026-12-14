#!/usr/bin/env python3
"""Regression checks for newly prepared subjects 00/01/04 configs."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_hybrid_generalization as comparison


class MissingHybridConfigTests(unittest.TestCase):
    def test_subject_configs_resolve_to_distinct_fresh_data_outputs(self):
        names = ("00_peanuts_dark_hybrid_auto_v2.json",
                 "01_peanuts_light_hybrid_auto_v2.json", "04_floor_loop_hybrid_auto_v1.json")
        outputs = []
        for name in names:
            cfg = json.loads((ROOT / "configs/dataset_evaluation" / name).read_text())
            output = Path(cfg["output_root"]).resolve()
            self.assertTrue(output.is_relative_to(Path("/media/fabio/DATA")))
            if output.exists():
                self.assertTrue(output.is_dir())
                metadata = json.loads((output / "run_metadata.json").read_text())
                self.assertEqual(Path(metadata["config"]["output_root"]).resolve(), output)
            outputs.append(output)
        self.assertEqual(len(outputs), len(set(outputs)))

    def test_00_full_baseline_is_reused_and_hybrid_protects_existing_runs(self):
        configs = ROOT / "configs/dataset_evaluation"
        hybrid = json.loads((configs / "00_peanuts_dark_hybrid_auto_v2.json").read_text())
        baseline = "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/00_peanuts_dark/matched_v1"
        self.assertEqual(hybrid["comparison_baseline"], baseline)
        self.assertEqual(hybrid["reuse_prepared_from"], baseline)
        self.assertTrue(Path(hybrid["reuse_prepared_audit_output"]).is_relative_to(
            Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/00_peanuts_dark/hybrid_auto_v2")))
        self.assertIn("pilot_v1", hybrid["isolation_roots"])
        self.assertEqual(hybrid["isolation_roots"]["exhaustive_baseline"], baseline)
        self.assertFalse((Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/00_peanuts_dark/matched_v2")).exists())

    def test_subject01_legacy_sources_and_comparison_are_explicit(self):
        cfg = json.loads((ROOT / "configs/dataset_evaluation/01_peanuts_light_hybrid_auto_v2.json").read_text())
        legacy = ROOT / "data/01_peanuts_light"
        self.assertEqual(Path(cfg["data_root"]).resolve(), legacy.resolve())
        self.assertEqual(Path(cfg["comparison_baseline"]).resolve(), legacy.resolve())
        self.assertEqual(cfg["query_count"], 22)
        self.assertTrue(Path(cfg["legacy_query_list"]).is_file())
        self.assertTrue(Path(cfg["legacy_reference_list"]).is_file())
        self.assertEqual(comparison.SUITE_ROOTS["01_peanuts_light"],
                         (None, "hybrid_auto_v2", "01_peanuts_light_hybrid_auto_v2.json"))

    def test_subject04_reuses_exact_saved_map_as_reference_only(self):
        cfg = json.loads((ROOT / "configs/dataset_evaluation/04_floor_loop_hybrid_auto_v1.json").read_text())
        baseline = "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/04_floor_loop/matched_v1"
        self.assertEqual(cfg["reuse_prepared_from"], baseline)
        self.assertEqual(cfg["comparison_baseline"], baseline)
        self.assertEqual(cfg["isolation_roots"]["exhaustive_baseline"], baseline)
        self.assertEqual(cfg["output_root"], baseline.replace("matched_v1", "hybrid_auto_v1"))

    def test_suite_aggregation_includes_00_to_04_and_keeps_02_03_roots(self):
        self.assertEqual(set(comparison.SUITE_ROOTS), {"00_peanuts_dark", "01_peanuts_light",
            "02_rocket_earth_light", "03_rocket_earth_dark", "04_floor_loop"})
        self.assertEqual(comparison.SUITE_ROOTS["02_rocket_earth_light"][:2], ("matched_v1", "hybrid_auto_v1"))
        self.assertEqual(comparison.SUITE_ROOTS["03_rocket_earth_dark"][:2], ("matched_v1", "hybrid_auto_v1"))


if __name__ == "__main__":
    unittest.main()
