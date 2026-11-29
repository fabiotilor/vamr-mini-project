import h5py
import numpy as np
import pycolmap
from pathlib import Path

ROOT = Path("data/01_peanuts_light")
IMAGE_NAME = "frame_0000000540.png"

FEATURE_PATH = ROOT / "hloc/map_superpoint.h5"
MODEL_PATH = ROOT / "reconstruction/calibrated/sparse/1"

rec = pycolmap.Reconstruction(str(MODEL_PATH))

image = next(
    im for im in rec.images.values()
    if im.name == IMAGE_NAME
)

# Original COLMAP observations.
original_xy = []
original_indices = []

for idx, p2d in enumerate(image.points2D):
    if p2d.has_point3D():
        original_xy.append(np.asarray(p2d.xy))
        original_indices.append(idx)

original_xy = np.asarray(original_xy)

# Extracted HLoc keypoints.
with h5py.File(FEATURE_PATH, "r") as f:
    print("HDF5 keys:", list(f.keys())[:5])

    group = f[IMAGE_NAME]
    print("Feature datasets:", list(group.keys()))

    hloc_xy = np.asarray(group["keypoints"])

print("\nOriginal COLMAP observations:", len(original_xy))
print("HLoc extracted keypoints:", len(hloc_xy))

# Nearest-neighbour coordinate distances.
from scipy.spatial import cKDTree

tree = cKDTree(original_xy)
distances, indices = tree.query(hloc_xy, k=1)

print("\nNearest original COLMAP observation:")
print(f"Median distance: {np.median(distances):.3f} px")
print(f"P10 distance:    {np.percentile(distances, 10):.3f} px")
print(f"P90 distance:    {np.percentile(distances, 90):.3f} px")
print(f"Within 1 px:      {np.mean(distances < 1):.2%}")
print(f"Within 3 px:      {np.mean(distances < 3):.2%}")
print(f"Within 5 px:      {np.mean(distances < 5):.2%}")

# Show coordinate ranges.
print("\nCoordinate ranges:")
print("Original COLMAP:")
print("  x:", original_xy[:, 0].min(), original_xy[:, 0].max())
print("  y:", original_xy[:, 1].min(), original_xy[:, 1].max())

print("HLoc:")
print("  x:", hloc_xy[:, 0].min(), hloc_xy[:, 0].max())
print("  y:", hloc_xy[:, 1].min(), hloc_xy[:, 1].max())

