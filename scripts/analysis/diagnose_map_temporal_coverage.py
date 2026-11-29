import re
import numpy as np
import pycolmap
from pathlib import Path

ROOT = Path("data/01_peanuts_light")

rec = pycolmap.Reconstruction(
    str(ROOT / "reconstruction_superpoint_common")
)

timestamps = np.loadtxt(
    ROOT / "images_timestamps.txt",
    dtype=np.int64,
)

registered = []

for image in rec.images.values():
    match = re.search(r"frame_(\d+)", image.name)
    if match is None:
        continue

    frame = int(match.group(1))
    registered.append((frame, int(timestamps[frame]), image.name))

registered.sort()

print(f"Registered RGB images: {len(registered)}")

for query_frame in [500, 1770]:
    query_ts = int(timestamps[query_frame])

    offsets = np.array([
        (ts - query_ts) / 1000.0
        for _, ts, _ in registered
    ])

    absolute = np.abs(offsets)

    print("\n" + "=" * 75)
    print(f"QUERY FRAME {query_frame}")
    print("=" * 75)

    for window in [100, 250, 500, 1000, 2000, 5000]:
        print(
            f"Map images within ±{window:4d} ms: "
            f"{np.sum(absolute <= window)}"
        )

    nearest = np.argsort(absolute)[:15]

    print("\n15 temporally closest registered RGB images:")
    print(f"{'Frame':>8} {'Offset (ms)':>14}  Image")

    for idx in nearest:
        frame, ts, name = registered[idx]
        print(f"{frame:8d} {offsets[idx]:14.2f}  {name}")
