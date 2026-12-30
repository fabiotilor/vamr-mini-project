#!/usr/bin/env python3
"""Regression tests for sweep cache identity and report denominators."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate_wp2_window_sweep as report
import run_sequence_wp1_wp2 as runner
from run_wp2_trailing_window_sweep import representation_cache_fingerprint
from run_wp2_trailing_window_sweep import DURATIONS_MS, METHODS


class WindowReportTests(unittest.TestCase):
    def test_new_default_is_trailing_10ms(self):
        config = runner.normalize_event_window_config({})
        self.assertEqual(config["event_window_alignment"], "trailing")
        self.assertEqual(config["event_window_ms"], 10)

    def test_explicit_centered_mode_remains_available(self):
        config = runner.normalize_event_window_config({"event_window_alignment": "centered"})
        self.assertEqual(config["event_window_alignment"], "centered")
        self.assertEqual(runner.event_window_bounds(100_000, 10, config["event_window_alignment"]),
                         (95_000, 105_000))

    def test_legacy_saved_metadata_without_alignment_remains_centered(self):
        self.assertEqual(runner.saved_window_alignment({"event_window_ms": 10}), "centered")
        self.assertEqual(runner.saved_window_alignment({"event_window_alignment": "trailing"}), "trailing")

    def test_trailing_interval_is_lower_inclusive_upper_exclusive(self):
        self.assertEqual(runner.event_window_bounds(100_000, 10, "trailing"), (90_000, 100_000))

    def test_window_metadata_update_preserves_query_selection(self):
        prepared = {"query_windows": [{"frame": 7, "query": "q7.png", "timestamp_us": 100_000}]}
        changed = runner.apply_query_window_metadata(prepared, runner.normalize_event_window_config({}))
        self.assertEqual([(q["frame"], q["query"]) for q in changed["query_windows"]], [(7, "q7.png")])
        self.assertEqual(changed["query_windows"][0]["window_start_us"], 90_000)

    def test_sweep_matrix_uses_all_durations_for_all_event_methods(self):
        self.assertEqual(DURATIONS_MS, (5, 10, 20, 50, 100))
        self.assertEqual(set(METHODS), {"WP2_count", "WP2_time_surface", "WP2_E2VID"})

    def test_cache_key_changes_with_duration_and_representation_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            image = directory / "q.png"
            image.write_bytes(b"representation-a")
            base = representation_cache_fingerprint("WP2_time_surface", 10, "trailing", directory, ["q.png"])
            same = representation_cache_fingerprint("WP2_time_surface", 10, "trailing", directory, ["q.png"])
            other_duration = representation_cache_fingerprint("WP2_time_surface", 50, "trailing", directory, ["q.png"])
            image.write_bytes(b"representation-b")
            other_pixels = representation_cache_fingerprint("WP2_time_surface", 10, "trailing", directory, ["q.png"])
        self.assertEqual(base, same)
        self.assertNotEqual(base, other_duration)
        self.assertNotEqual(base, other_pixels)

    def test_report_success_and_error_denominators(self):
        rows = [
            {"groundtruth_valid": True, "localization_returned": True,
             "success_0p10m_5deg": True, "position_error_m": "0.01", "rotation_error_deg": "1"},
            {"groundtruth_valid": True, "localization_returned": True,
             "success_0p10m_5deg": False, "position_error_m": "0.2", "rotation_error_deg": "8"},
            {"groundtruth_valid": True, "localization_returned": False,
             "success_0p10m_5deg": False, "position_error_m": "", "rotation_error_deg": ""},
            {"groundtruth_valid": False, "localization_returned": True,
             "success_0p10m_5deg": True, "position_error_m": "0", "rotation_error_deg": "0"},
        ]
        result = report.aggregate_rows(rows, unit="synthetic")
        self.assertEqual(result["query_attempts"], 4)
        self.assertEqual(result["evaluated_queries"], 3)
        self.assertEqual(result["groundtruth_invalid_queries"], 1)
        self.assertEqual(result["localization_failures"], 1)
        self.assertEqual(result["successful_localizations"], 1)
        self.assertAlmostEqual(result["success_rate"], 1/3)
        self.assertEqual(result["error_evaluated_queries"], 2)
        self.assertAlmostEqual(result["median_position_error_m"], 0.105)


if __name__ == "__main__":
    unittest.main()
