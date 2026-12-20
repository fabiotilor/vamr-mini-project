#!/usr/bin/env python3
"""Deterministic tests for trailing window boundaries and representations."""
from __future__ import annotations

import unittest
import numpy as np

from event_window import (count_representation, ordered_e2vid_events,
                          select_trailing_events, time_surface_representation,
                          trailing_bounds)
from run_sequence_wp1_wp2 import event_window_bounds


class EventWindowTests(unittest.TestCase):
    def test_all_sweep_durations_half_open_boundaries(self):
        t = 1_000_000
        for duration in (5, 10, 20, 50, 100):
            with self.subTest(duration=duration):
                start, end = trailing_bounds(t, duration)
                self.assertEqual((start, end), (t-duration*1000, t))
                ts = np.array([start-1, start, t-1, t, t+1])
                self.assertEqual(select_trailing_events(ts, t, duration).tolist(),
                                 [False, True, True, False, False])

    def test_empty_interval(self):
        self.assertFalse(select_trailing_events(np.array([10, 11]), 10, 5).any())

    def test_legacy_default_is_centered_and_explicit_trailing(self):
        t = 100_000
        self.assertEqual(event_window_bounds(t, 10, "centered"), (t-5000, t+5000))
        self.assertEqual(event_window_bounds(t, 10, "trailing"), (t-10000, t))

    def test_count_uses_every_selected_event(self):
        image = count_representation([1, 1, 2], [2, 2, 1], [1, -1, 1], shape=(4, 4))
        self.assertEqual(int(image[2, 1]), 2)

    def test_time_surface_decays_from_query_timestamp(self):
        t = 1_000_000
        image = time_surface_representation([1], [2], [t-1000], t, 5, shape=(4, 4))
        self.assertAlmostEqual(float(image[2, 1]), float(np.exp(-0.2)), places=6)

    def test_e2vid_input_order_and_query_exclusion(self):
        t = 100
        events = ordered_e2vid_events([95, 99, 100], [0, 1, 2], [0, 1, 2],
                                      [1, -1, 1], t, 0.005)
        self.assertEqual(events[:, 0].tolist(), [95, 99])


if __name__ == "__main__":
    unittest.main()
