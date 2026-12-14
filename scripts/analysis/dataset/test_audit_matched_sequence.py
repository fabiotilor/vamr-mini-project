#!/usr/bin/env python3
"""Regression tests for parsing saved poses in the full protocol audit."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_matched_sequence_wp1_wp2 import (
    _parse_pose_lines, _scoped_map_statistics, _validate_legacy_refresh_target,
)


class FakeReconstruction:
    def num_reg_images(self):
        return 207

    def num_points3D(self):
        return 3456

    def compute_num_observations(self):
        return 56919

    def compute_mean_track_length(self):
        return 16.4696

    def compute_mean_reprojection_error(self):
        return 1.48553


class AuditPoseParsingTests(unittest.TestCase):
    def test_full_audit_pose_parser_uses_module_numpy_import(self):
        parsed = _parse_pose_lines(
            ["frame_0000000123.png 1 0 0 0 1.5 -2 3", ""], "WP1_RGB")
        self.assertEqual(list(parsed), ["frame_0000000123.png"])
        self.assertEqual(parsed["frame_0000000123.png"].tolist(),
                         [1.0, 0.0, 0.0, 0.0, 1.5, -2.0, 3.0])

    def test_full_audit_pose_parser_rejects_non_normalized_quaternion(self):
        with self.assertRaisesRegex(ValueError, "Non-normalized pose quaternion"):
            _parse_pose_lines(["query.png 2 0 0 0 0 0 0"], "WP1_RGB")

    def test_scoped_map_statistics_are_read_from_saved_reconstruction(self):
        stats = _scoped_map_statistics(FakeReconstruction(), 207)
        self.assertEqual(stats, {"input_reference_images": 207,
            "registered_reference_images": 207, "points3D": 3456,
            "observations": 56919, "mean_track_length": 16.4696,
            "mean_reprojection_error_px": 1.48553})

    def test_scoped_map_statistics_reject_invalid_map_cardinality(self):
        with self.assertRaisesRegex(ValueError, "invalid reconstruction cardinality"):
            _scoped_map_statistics(FakeReconstruction(), 100)

    def test_refresh_target_accepts_only_passed_legacy_full_audit_missing_scoped_stats(self):
        legacy = {"status": "passed", "audit_scope": "full_protocol",
            "sequence": "00_peanuts_dark", "map_pair_generation": {
                "strategy": "exhaustive", "final_unique_pairs": 21321},
            "map_pairs_validated": 21321, "registered_reference_count": 207,
            "selected_reference_count": 207, "map_points3D": 3456}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audit.json"
            path.write_text(json.dumps(legacy))
            self.assertEqual(_validate_legacy_refresh_target(path, "00_peanuts_dark"), legacy)

    def test_refresh_target_rejects_failed_wrong_sequence_or_already_modern_audit(self):
        cases = (
            {"status": "failed", "audit_scope": "full_protocol", "sequence": "00_peanuts_dark"},
            {"status": "passed", "audit_scope": "full_protocol", "sequence": "01_peanuts_light"},
            {"status": "passed", "audit_scope": "full_protocol", "sequence": "00_peanuts_dark",
             "map_statistics": {"registered_reference_images": 207}},
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audit.json"
            for report in cases:
                with self.subTest(report=report):
                    path.write_text(json.dumps(report))
                    with self.assertRaisesRegex(ValueError, "not the passed legacy full audit"):
                        _validate_legacy_refresh_target(path, "00_peanuts_dark")


if __name__ == "__main__":
    unittest.main()
