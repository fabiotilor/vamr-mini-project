#!/usr/bin/env python3

from pathlib import Path
import h5py
import numpy as np

ROOT = Path("data/01_peanuts_light")
CHUNK = 1_000_000
BIN_US = 10_000

rgb_ts = np.loadtxt(ROOT / "images_timestamps.txt", dtype=np.int64)
n = len(rgb_ts)

windows = {
    "symmetric_10ms": (rgb_ts - 5000, rgb_ts + 5000),
    "forward_exposure": (rgb_ts, rgb_ts + 9994),
}

counts = {
    name: np.zeros(n, dtype=np.int64)
    for name in windows
}

with h5py.File(ROOT / "events.h5", "r") as f:
    t_ds = f["t"]
    n_events = len(t_ds)
    t0 = int(t_ds[0])
    t1 = int(t_ds[-1])

    n_bins = int(np.ceil((t1 - t0 + 1) / BIN_US))
    histogram = np.zeros(n_bins, dtype=np.int64)

    for start in range(0, n_events, CHUNK):
        end = min(start + CHUNK, n_events)
        t = t_ds[start:end]

        for name, (window_start, window_end) in windows.items():
            lo = np.searchsorted(t, window_start, side="left")
            hi = np.searchsorted(t, window_end, side="right")
            counts[name] += hi - lo

        bins = ((t - t0) // BIN_US).astype(np.int64)
        histogram += np.bincount(bins, minlength=n_bins)

        if end == n_events or end % (10 * CHUNK) == 0:
            print(f"Processed {end:,}/{n_events:,}")

print("\n" + "=" * 80)
print("EXACT RGB WINDOW COUNTS")
print("=" * 80)

for name, values in counts.items():
    valid = values > 0
    print(f"\n{name}")
    print(f"Frames with events: {valid.sum()}/{n}")
    print(f"Frames without events: {(~valid).sum()}")
    print(f"Median: {np.median(values):,.0f}")
    print(f"P10: {np.percentile(values, 10):,.0f}")
    print(f"P90: {np.percentile(values, 90):,.0f}")

print("\n" + "=" * 80)
print("EVERY 10TH RGB FRAME NEAR THE END")
print("=" * 80)

for i in range(1650, n, 10):
    print(
        f"Frame {i:4d} | "
        f"t={rgb_ts[i]} | "
        f"symmetric={counts['symmetric_10ms'][i]:9,} | "
        f"forward={counts['forward_exposure'][i]:9,}"
    )

print("\n" + "=" * 80)
print("EVENT DENSITY IN FINAL 3 SECONDS")
print("=" * 80)

first_bin = max(0, len(histogram) - 300)

for i in range(first_bin, len(histogram), 10):
    count = histogram[i:i + 10].sum()
    timestamp = (t0 + i * BIN_US) / 1e6
    print(f"{timestamp:.6f} s | {count:>10,} events / 100 ms")

print("\n" + "=" * 80)
print("LONGEST ZERO-EVENT INTERVAL")
print("=" * 80)

zero = histogram == 0
best_start = None
best_length = 0
current_start = None

for i, is_zero in enumerate(zero):
    if is_zero:
        if current_start is None:
            current_start = i
        length = i - current_start + 1
        if length > best_length:
            best_start = current_start
            best_length = length
    else:
        current_start = None

if best_length:
    print(f"Duration: {best_length * BIN_US / 1000:.1f} ms")
    print(f"Start: {(t0 + best_start * BIN_US) / 1e6:.6f} s")
    print(f"End:   {(t0 + (best_start + best_length) * BIN_US) / 1e6:.6f} s")
else:
    print("No empty 10 ms bins.")

print("\nDone.")
