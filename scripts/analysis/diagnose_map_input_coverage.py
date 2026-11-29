import re
import h5py
import pycolmap
from pathlib import Path

ROOT = Path("data/01_peanuts_light")


def frame_number(name):
    match = re.search(r"frame_(\d+)", str(name))
    return int(match.group(1)) if match else None


def report_names(label, names):
    frames = sorted(
        f for name in names
        if (f := frame_number(name)) is not None
    )

    print(f"\n{label}")
    print("-" * 65)
    print(f"Images: {len(frames)}")

    if not frames:
        return

    print(f"Frame range: {frames[0]} to {frames[-1]}")
    print("Last 25 frames in input:")
    print(frames[-25:])

    print("Frames around 1770:")
    print([f for f in frames if 1650 <= f <= 1855])


# 1. Actual image files supplied to the reconstruction.
image_dir = ROOT / "colmap_images"
report_names(
    "COLMAP IMAGE DIRECTORY",
    [p.name for p in image_dir.glob("*.png")]
)

# 2. Images for which SuperPoint features were extracted.
with h5py.File(ROOT / "hloc/map_superpoint.h5", "r") as f:
    feature_names = list(f.keys())

report_names("SUPERPOINT FEATURE INPUT", feature_names)

# 3. Images appearing in the retrieval/matching pairs.
pair_file = ROOT / "hloc/map_pairs_netvlad.txt"
pair_names = set()

with open(pair_file) as f:
    for line in f:
        parts = line.split()
        if len(parts) >= 2:
            pair_names.update(parts[:2])

report_names("NETVLAD PAIR INPUT", pair_names)

# 4. Compare original and common reconstructions.
for folder in [
    ROOT / "reconstruction_superpoint",
    ROOT / "reconstruction_superpoint_common",
]:
    print(f"\nRECONSTRUCTION: {folder.name}")
    print("-" * 65)

    if not folder.exists():
        print("Directory does not exist.")
        continue

    rec = pycolmap.Reconstruction(str(folder))
    names = [image.name for image in rec.images.values()]
    report_names("REGISTERED IMAGES", names)
    print(f"3D points: {rec.num_points3D()}")
