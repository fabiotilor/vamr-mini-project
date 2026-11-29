import numpy as np
import pycolmap

MODEL = (
    "data/01_peanuts_light/reconstruction/"
    "late_pair_angle_05_filter_05/output/0"
)

IMAGE_ID = 344
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

rec = pycolmap.Reconstruction(MODEL)
image = rec.image(IMAGE_ID)

coordinates = []
angles = []

centers = {
    image_id: np.asarray(
        rec.image(image_id).cam_from_world().inverse().translation
    )
    for image_id in (344, 348)
}

for point in rec.points3D.values():
    observations = {
        element.image_id: element.point2D_idx
        for element in point.track.elements
    }

    if 344 not in observations or 348 not in observations:
        continue

    xy = np.asarray(
        image.points2D[observations[344]].xy
    )

    xyz = np.asarray(point.xyz)
    v1 = xyz - centers[344]
    v2 = xyz - centers[348]

    cosine = np.dot(v1, v2) / (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))

    coordinates.append(xy)
    angles.append(angle)

coordinates = np.asarray(coordinates)
angles = np.asarray(angles)

# Deduplicate exact pixel coordinates.
unique = {}
for xy, angle in zip(coordinates, angles):
    key = tuple(np.round(xy, 4))
    unique.setdefault(key, angle)

unique_xy = np.asarray(list(unique.keys()))
unique_angles = np.asarray(list(unique.values()))

print("Unique image coordinates:", len(unique_xy))

print("\n===== IMAGE COVERAGE =====")
print("X range:", unique_xy[:, 0].min(), unique_xy[:, 0].max())
print("Y range:", unique_xy[:, 1].min(), unique_xy[:, 1].max())

print("\n===== 4x3 IMAGE GRID =====")
grid = np.zeros((3, 4), dtype=int)

for x, y in unique_xy:
    col = min(int(x / IMAGE_WIDTH * 4), 3)
    row = min(int(y / IMAGE_HEIGHT * 3), 2)
    grid[row, col] += 1

print(grid)
print("Occupied cells:", np.count_nonzero(grid), "/ 12")

print("\n===== UNIQUE POINTS BY TRIANGULATION ANGLE =====")
for threshold in [1.0, 1.5, 2.0]:
    print(
        f"Below {threshold:.1f} degrees:",
        np.count_nonzero(unique_angles < threshold)
    )
