"""Deterministic event-window selection and WP2 representations."""
from __future__ import annotations

import numpy as np


def trailing_bounds(timestamp_us: int, duration_ms: float) -> tuple[int, int]:
    duration_us = int(round(float(duration_ms) * 1000))
    if duration_us <= 0:
        raise ValueError("duration_ms must be positive")
    return int(timestamp_us) - duration_us, int(timestamp_us)


def select_trailing_events(timestamps_us, timestamp_us: int, duration_ms: float) -> np.ndarray:
    """Mask for [t-duration,t); assumes the source is chronologically ordered."""
    ts = np.asarray(timestamps_us)
    start, end = trailing_bounds(timestamp_us, duration_ms)
    return (ts >= start) & (ts < end)


def count_representation(x, y, polarity, shape=(480, 640)) -> np.ndarray:
    image = np.zeros(shape, dtype=np.uint32)
    np.add.at(image, (np.asarray(y, dtype=int), np.asarray(x, dtype=int)), 1)
    return image


def time_surface_representation(x, y, timestamps_us, query_timestamp_us: int,
                               tau_ms: float, shape=(480, 640)) -> np.ndarray:
    if tau_ms <= 0:
        raise ValueError("tau_ms must be positive")
    latest = np.full(shape, -1, dtype=np.int64)
    np.maximum.at(latest, (np.asarray(y, dtype=int), np.asarray(x, dtype=int)),
                  np.asarray(timestamps_us, dtype=np.int64))
    image = np.zeros(shape, dtype=np.float32)
    active = latest >= 0
    image[active] = np.exp(-(int(query_timestamp_us) - latest[active]) / (float(tau_ms) * 1000.0))
    return image


def ordered_e2vid_events(timestamps_us, x, y, polarity, timestamp_us: int,
                         duration_ms: float) -> np.ndarray:
    mask = select_trailing_events(timestamps_us, timestamp_us, duration_ms)
    result = np.column_stack((np.asarray(timestamps_us)[mask], np.asarray(x)[mask],
                              np.asarray(y)[mask], np.asarray(polarity)[mask]))
    if len(result) and np.any(result[1:, 0] < result[:-1, 0]):
        raise ValueError("E2VID events must be chronological")
    return result
