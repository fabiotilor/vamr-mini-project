#!/usr/bin/env python3

from pathlib import Path
import h5py
import numpy as np

ROOT = Path("data/01_peanuts_light")
EVENTS = ROOT / "events.h5"
CHUNK = 1_000_000
BIN_US = 10_000  # 10 ms

rgb_ts = np.loadtxt(ROOT / "images_timestamps.txt", dtype=np.int64)

print("=" * 80)
print("RGB TIMING")
print("=" * 80)
print(f"RGB frames: {len(rgb_ts)}")
print(f"First RGB timestamp: {rgb_ts[0]} us")
print(f"Last RGB timestamp:  {rgb_ts[-1]} us")
print(f"RGB duration: {(rgb_ts[-1] - rgb_ts[0]) / 1e6:.6f} s")
print(f"Median RGB interval: {np.median(np.diff(rgb_ts)) / 1000:.3f} ms")

with h5py.File(EVENTS, "r") as f:
    n = len(f["t"])
    t0 = int(f["t"][0])
    t1 = int(f["t"][-1])

    print("\n" + "=" * 80)
    print("EVENT STREAM")
    print("=" * 80)
    print(f"Number of events: {n:,}")
    print(f"First event: {t0} us")
    print(f"Last event:  {t1} us")
    print(f"Duration: {(t1 - t0) / 1e6:.6f} s")
    print(f"Event/RGB start difference: {(t0 - rgb_ts[0]) / 1000:.3f} ms")
    print(f"Event/RGB end difference:   {(t1 - rgb_ts[-1]) / 1000:.3f} ms")

    x_min, x_max = 65535, 0
    y_min, y_max = 65535, 0
    p_values = set()
    polarity_counts = {}
    nonmonotonic = 0
    previous_t = None

    num_bins = int(np.ceil((t1 - t0 + 1) / BIN_US))
    event_bins = np.zeros(num_bins, dtype=np.int64)

    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)

        t = f["t"][start:end]
        x = f["x"][start:end]
        y = f["y"][start:end]
        p = f["p"][start:end]

        x_min = min(x_min, int(x.min()))
        x_max = max(x_max, int(x.max()))
        y_min = min(y_min, int(y.min()))
        y_max = max(y_max, int(y.max()))

        p_values.update(np.unique(p).tolist())

        for value, count in zip(*np.unique(p, return_counts=True)):
            polarity_counts[int(value)] = (
                polarity_counts.get(int(value), 0) + int(count)
            )

        if len(t) > 1:
            nonmonotonic += int(np.count_nonzero(np.diff(t) < 0))

        if previous_t is not None and int(t[0]) < previous_t:
            nonmonotonic += 1
        previous_t = int(t[-1])

        bins = ((t - t0) // BIN_US).astype(np.int64)
        event_bins += np.bincount(bins, minlength=num_bins)

        if start == 0:
            print("\nFirst chunk loaded.")
        if end == n or end % (10 * CHUNK) == 0:
            print(f"Processed {end:,}/{n:,} events")

    print("\n" + "=" * 80)
    print("SPATIAL AND POLARITY STATISTICS")
    print("=" * 80)
    print(f"x range: {x_min} .. {x_max}")
    print(f"y range: {y_min} .. {y_max}")
    print(f"Implied coordinate dimensions: {x_max + 1} x {y_max + 1}")
    print(f"Polarity values: {sorted(p_values)}")
    print(f"Polarity counts: {polarity_counts}")
    print(f"Timestamp ordering violations: {nonmonotonic:,}")

    print("\n" + "=" * 80)
    print("EVENT DENSITY PER 10 ms")
    print("=" * 80)
    print(f"Mean:   {event_bins.mean():,.0f}")
    print(f"Median: {np.median(event_bins):,.0f}")
    print(f"P10:    {np.percentile(event_bins, 10):,.0f}")
    print(f"P90:    {np.percentile(event_bins, 90):,.0f}")
    print(f"Min:    {event_bins.min():,}")
    print(f"Max:    {event_bins.max():,}")

    print("\nFirst 20 bins:")
    for i, count in enumerate(event_bins[:20]):
        print(
            f"{(t0 + i * BIN_US) / 1e6:.6f} s: "
            f"{count:>8,} events"
        )

    print("\n" + "=" * 80)
    print("RGB FRAME ALIGNMENT")
    print("=" * 80)

    for i in [0, 1, 2, 10, 100, 500, 1000, 1500, len(rgb_ts) - 1]:
        ts = int(rgb_ts[i])
        delta_start = (ts - t0) / 1000
        delta_end = (t1 - ts) / 1000

        nearest_bin = int((ts - t0) // BIN_US)
        nearest_bin = max(0, min(nearest_bin, len(event_bins) - 1))

        print(
            f"RGB frame {i:4d}: "
            f"t={ts}, "
            f"since event start={delta_start:9.3f} ms, "
            f"until event end={delta_end:9.3f} ms, "
            f"events in containing 10ms bin={event_bins[nearest_bin]:,}"
        )

print("\nDone.")
