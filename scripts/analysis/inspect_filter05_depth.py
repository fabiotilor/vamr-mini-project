import numpy as np
import pycolmap

MODEL = (
    "data/01_peanuts_light/reconstruction/"
    "late_pair_angle_05_filter_05/output/0"
)

IMAGE_IDS = (344, 348)

rec = pycolmap.Reconstruction(MODEL)

centers = {}
for image_id in IMAGE_IDS:
    image = rec.image(image_id)
    centers[image_id] = np.asarray(
        image.cam_from_world().inverse().translation
    )

baseline = np.linalg.norm(centers[IMAGE_IDS[0]] - centers[IMAGE_IDS[1]])

rows = []

for point_id, point in rec.points3D.items():
    xyz = np.asarray(point.xyz)
    observations = list(point.track.elements)

    if len(observations) != 2:
        continue

    c1 = centers[observations[0].image_id]
    c2 = centers[observations[1].image_id]

    v1 = xyz - c1
    v2 = xyz - c2

    cosine = np.dot(v1, v2) / (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    distance = 0.5 * (
        np.linalg.norm(v1) + np.linalg.norm(v2)
    )

    rows.append((point_id, angle, distance, point.error))

print("Baseline:", baseline)
print("\nPOINT ID | ANGLE (deg) | MEAN DISTANCE | REPROJ ERROR")
print("-" * 65)

for point_id, angle, distance, error in sorted(rows, key=lambda x: x[1]):
    print(
        f"{point_id:8d} | {angle:11.3f} | "
        f"{distance:13.3f} | {error:12.4f}"
    )

angles = np.array([r[1] for r in rows])
distances = np.array([r[2] for r in rows])

print("\n===== DISTANCE BY TRIANGULATION ANGLE =====")
for threshold in [1.0, 1.5, 2.0, 3.0]:
    mask = angles < threshold
    if np.any(mask):
        print(
            f"Below {threshold:.1f} deg: "
            f"count={mask.sum()}, "
            f"median distance={np.median(distances[mask]):.3f}"
        )
