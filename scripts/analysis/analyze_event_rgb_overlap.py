#!/usr/bin/env python3

from pathlib import Path
import h5py
import numpy as np

ROOT = Path("data/01_peanuts_light")
CHUNK = 1_000_000

rgb_ts = np.loadtxt(ROOT / "images_timestamps.txt", dtype=np.int64)
exposure_us = 9994

n_frames = len(rgb_ts)

symmetric_counts = np.zeros(n_frames, dtype=np.int64)
forward_counts = np.zeros(n_frames, dtype=np.int64)

with h5py.File(ROOT / "events.h5", "r") as f:
    n_events = len(f["t"])
    first_event = int(f["t"][0])
    last_event = int(f["t"][-1])

    for start in range(0, n_events, CHUNK):
        end = min(start + CHUNK, n_events)
        t = f["t"][start:end]

        # Assign each event to its nearest RGB timestamp.
        idx = np.searchsorted(rgb_ts, t)
        idx = np.clip(idx, 0, n_frames - 1)

        left = np.maximum(idx - 1, 0)
        use_left = np.abs(t - rgb_ts[left]) < np.abs(t - rgb_ts[idx])
        idx[use_left] = left[use_left]

        delta = t - rgb_ts[idx]

        symmetric = np.abs(delta) <= 5000
        forward = (delta >= 0) & (delta <= exposure_us)

        symmetric_counts += np.bincount(
            idx[symmetric], minlength=n_frames
        )
        forward_counts += np.bincount(
            idx[forward], minlength=n_frames
        )

        if end == n_events or end % (10 * CHUNK) == 0:
            print(f"Processed {end:,}/{n_events:,} events")

print("\n" + "=" * 80)
print("EVENT/RGB OVERLAP")
print("=" * 80)

print(f"First event: {first_event}")
print(f"Last event:  {last_event}")
print(f"RGB frames: {n_frames}")

for name, counts in [
    ("Symmetric ±5 ms", symmetric_counts),
    ("Forward 9.994 ms", forward_counts),
]:
    covered = counts > 0

    print(f"\n{name}")
    print(f"Frames with events: {covered.sum()}/{n_frames}")
    print(f"Frames without events: {(~covered).sum()}")
    print(f"Median events/frame: {np.median(counts):,.0f}")
    print(f"P10 events/frame: {np.percentile(counts, 10):,.0f}")
    print(f"P90 events/frame: {np.percentile(counts, 90):,.0f}")

print("\n" + "=" * 80)
print("TEMPORAL COVERAGE")
print("=" * 80)

for i in [0, 100, 500, 1000, 1500, 1700, 1750, 1800, 1825, 1850, 1856]:
    print(
        f"Frame {i:4d} | "
        f"timestamp={rgb_ts[i]} | "
        f"symmetric={symmetric_counts[i]:8,} | "
        f"forward={forward_counts[i]:8,}"
    )

valid = np.where(symmetric_counts > 0)[0]

if len(valid):
    print("\nFirst RGB frame with event support:", valid[0])
    print("Last RGB frame with event support: ", valid[-1])
    print("Number of RGB frames with event support:", len(valid))
