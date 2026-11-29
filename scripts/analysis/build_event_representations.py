#!/usr/bin/env python3

from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("data/01_peanuts_light")
OUT = ROOT / "event_representations"
OUT.mkdir(parents=True, exist_ok=True)

FRAME_IDS = [500, 1740, 1750, 1770]
HALF_WINDOW_US = 5000

WIDTH = 640
HEIGHT = 480


def lower_bound(dataset, value):
    """Return the first index whose timestamp is >= value."""
    lo, hi = 0, len(dataset)

    while lo < hi:
        mid = (lo + hi) // 2
        if int(dataset[mid]) < value:
            lo = mid + 1
        else:
            hi = mid

    return lo


def normalize_counts(counts):
    """Robustly normalize event counts for visualization."""
    nonzero = counts[counts > 0]

    if len(nonzero) == 0:
        return np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

    scale = max(float(np.percentile(nonzero, 99.5)), 1.0)

    normalized = np.sqrt(counts.astype(np.float32) / scale)
    normalized = np.clip(normalized, 0.0, 1.0)

    return (normalized * 255).astype(np.uint8)


def make_representations(x, y, t, start_t, end_t):
    # ---------------------------------------------------------
    # 1. Polarity-agnostic event-count image
    # ---------------------------------------------------------
    counts = np.zeros((HEIGHT, WIDTH), dtype=np.uint32)

    np.add.at(counts, (y, x), 1)

    count_image = normalize_counts(counts)

    # ---------------------------------------------------------
    # 2. Time surface
    #
    # For each pixel, retain its most recent event timestamp.
    # Recent events are bright, older events are dark.
    # Pixels with no events remain black.
    # ---------------------------------------------------------
    last_event = np.full(
        (HEIGHT, WIDTH),
        -1,
        dtype=np.int64,
    )

    if len(t) > 0:
        np.maximum.at(last_event, (y, x), t)

    time_surface = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

    active = last_event >= 0

    if np.any(active):
        age = end_t - last_event[active]

        # Age is in microseconds.
        # Events close to the end of the window are bright.
        tau_us = 5000.0
        intensity = np.exp(-age.astype(np.float32) / tau_us)

        time_surface[active] = (
            np.clip(intensity, 0.0, 1.0) * 255
        ).astype(np.uint8)

    stats = {
        "events": len(t),
        "occupied_pixels": int(np.count_nonzero(counts)),
        "max_events_per_pixel": int(counts.max()),
        "positive": int(np.count_nonzero(counts)) if len(t) else 0,
    }

    return count_image, time_surface, stats


rgb_timestamps = np.loadtxt(
    ROOT / "images_timestamps.txt",
    dtype=np.int64,
)

with h5py.File(ROOT / "events.h5", "r") as f:
    t_ds = f["t"]
    x_ds = f["x"]
    y_ds = f["y"]

    for frame_id in FRAME_IDS:
        timestamp = int(rgb_timestamps[frame_id])

        start_t = timestamp - HALF_WINDOW_US
        end_t = timestamp + HALF_WINDOW_US

        start_idx = lower_bound(t_ds, start_t)
        end_idx = lower_bound(t_ds, end_t)

        x = np.asarray(x_ds[start_idx:end_idx], dtype=np.int64)
        y = np.asarray(y_ds[start_idx:end_idx], dtype=np.int64)
        t = np.asarray(t_ds[start_idx:end_idx], dtype=np.int64)

        count_img, time_img, stats = make_representations(
            x, y, t, start_t, end_t
        )

        rgb_path = ROOT / "images" / f"frame_{frame_id:010d}.png"
        rgb_img = Image.open(rgb_path).convert("RGB")

        count_pil = Image.fromarray(count_img, mode="L").convert("RGB")
        time_pil = Image.fromarray(time_img, mode="L").convert("RGB")

        # Three panels: RGB, event counts, time surface.
        header_height = 75
        canvas = Image.new(
            "RGB",
            (WIDTH * 3, HEIGHT + header_height),
            "black",
        )

        canvas.paste(rgb_img, (0, header_height))
        canvas.paste(count_pil, (WIDTH, header_height))
        canvas.paste(time_pil, (WIDTH * 2, header_height))

        draw = ImageDraw.Draw(canvas)

        draw.text((10, 8), f"RGB frame {frame_id}", fill="white")
        draw.text(
            (WIDTH + 10, 8),
            "Event count (both polarities)",
            fill="white",
        )
        draw.text(
            (WIDTH * 2 + 10, 8),
            "Time surface (recent = bright)",
            fill="white",
        )

        draw.text(
            (10, 32),
            f"Timestamp: {timestamp}",
            fill="white",
        )
        draw.text(
            (10, 52),
            f"Window: +/- {HALF_WINDOW_US / 1000:.1f} ms",
            fill="white",
        )

        draw.text(
            (WIDTH + 10, 32),
            f"Events: {stats['events']:,}",
            fill="white",
        )
        draw.text(
            (WIDTH + 10, 52),
            f"Occupied pixels: {stats['occupied_pixels']:,}",
            fill="white",
        )

        draw.text(
            (WIDTH * 2 + 10, 32),
            f"Max events/pixel: {stats['max_events_per_pixel']:,}",
            fill="white",
        )
        draw.text(
            (WIDTH * 2 + 10, 52),
            "Exponential decay, tau = 5 ms",
            fill="white",
        )

        output_path = OUT / f"representations_{frame_id:04d}.png"
        canvas.save(output_path)

        print(
            f"Frame {frame_id:4d}: "
            f"events={stats['events']:>9,} | "
            f"occupied={stats['occupied_pixels']:>7,} | "
            f"max/pixel={stats['max_events_per_pixel']:>5,} | "
            f"saved={output_path}"
        )

print(f"\nAll representations saved to: {OUT}")
