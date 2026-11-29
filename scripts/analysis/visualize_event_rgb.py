#!/usr/bin/env python3

from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("data/01_peanuts_light")
OUT = ROOT / "event_visualizations"
OUT.mkdir(exist_ok=True)

rgb_ts = np.loadtxt(ROOT / "images_timestamps.txt", dtype=np.int64)

FRAME_IDS = [500, 1000, 1500, 1700, 1740, 1750, 1770, 1790]
HALF_WINDOW_US = 5000
WIDTH, HEIGHT = 640, 480


def lower_bound(ds, value):
    """First index i for which ds[i] >= value."""
    lo, hi = 0, len(ds)

    while lo < hi:
        mid = (lo + hi) // 2
        if int(ds[mid]) < value:
            lo = mid + 1
        else:
            hi = mid

    return lo


def make_event_image(x, y, p):
    positive = np.zeros((HEIGHT, WIDTH), dtype=np.uint32)
    negative = np.zeros((HEIGHT, WIDTH), dtype=np.uint32)

    mask_pos = p == 1
    mask_neg = p == 0

    np.add.at(positive, (y[mask_pos], x[mask_pos]), 1)
    np.add.at(negative, (y[mask_neg], x[mask_neg]), 1)

    # Independent robust normalization for the two polarities.
    def normalize(channel):
        nonzero = channel[channel > 0]

        if len(nonzero) == 0:
            return np.zeros_like(channel, dtype=np.uint8)

        scale = max(float(np.percentile(nonzero, 99.5)), 1.0)
        values = np.sqrt(channel.astype(np.float32) / scale)
        return (np.clip(values, 0, 1) * 255).astype(np.uint8)

    pos_img = normalize(positive)
    neg_img = normalize(negative)

    # Positive polarity = red, negative polarity = blue.
    event_rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    event_rgb[:, :, 0] = pos_img
    event_rgb[:, :, 2] = neg_img

    occupied = np.count_nonzero((positive + negative) > 0)

    return Image.fromarray(event_rgb), {
        "positive": int(positive.sum()),
        "negative": int(negative.sum()),
        "occupied_pixels": int(occupied),
    }


with h5py.File(ROOT / "events.h5", "r") as f:
    t_ds = f["t"]
    x_ds = f["x"]
    y_ds = f["y"]
    p_ds = f["p"]

    for frame_id in FRAME_IDS:
        timestamp = int(rgb_ts[frame_id])
        start_t = timestamp - HALF_WINDOW_US
        end_t = timestamp + HALF_WINDOW_US

        start = lower_bound(t_ds, start_t)
        end = lower_bound(t_ds, end_t)

        x = x_ds[start:end]
        y = y_ds[start:end]
        p = p_ds[start:end]

        event_img, stats = make_event_image(x, y, p)

        rgb_path = ROOT / "images" / f"frame_{frame_id:010d}.png"
        rgb_img = Image.open(rgb_path).convert("RGB")

        # Side-by-side comparison. No geometric alignment is applied.
        canvas = Image.new("RGB", (WIDTH * 2, HEIGHT + 55), "black")
        canvas.paste(rgb_img, (0, 55))
        canvas.paste(event_img, (WIDTH, 55))

        draw = ImageDraw.Draw(canvas)
        draw.text((10, 10), f"RGB frame {frame_id}", fill="white")
        draw.text((WIDTH + 10, 10), "Events: positive=red, negative=blue",
                  fill="white")
        draw.text(
            (10, 32),
            f"Timestamp: {timestamp} | Window: +/- {HALF_WINDOW_US / 1000:.1f} ms",
            fill="white",
        )
        draw.text(
            (WIDTH + 10, 32),
            f"N={end-start:,} | +={stats['positive']:,} "
            f"| -={stats['negative']:,} | occupied={stats['occupied_pixels']:,}",
            fill="white",
        )

        output = OUT / f"comparison_{frame_id:04d}.png"
        canvas.save(output)

        print(
            f"Frame {frame_id:4d}: "
            f"{end-start:>9,} events | "
            f"positive={stats['positive']:>9,} | "
            f"negative={stats['negative']:>9,} | "
            f"occupied={stats['occupied_pixels']:>7,} | "
            f"{output}"
        )

print(f"\nSaved visualizations to: {OUT}")
