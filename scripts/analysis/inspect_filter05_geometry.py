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

angles = []
errors = []

for point in rec.points3D.values():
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

    angles.append(angle)
    errors.append(point.error)

angles = np.asarray(angles)
errors = np.asarray(errors)

print("===== TRIANGULATION ANGLES AFTER BA =====")
print("Points:", len(angles))
print("Minimum:", angles.min())
print("P10:", np.percentile(angles, 10))
print("Median:", np.median(angles))
print("P90:", np.percentile(angles, 90))
print("Maximum:", angles.max())

print("\n===== ANGLE THRESHOLDS =====")
for threshold in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    count = np.count_nonzero(angles < threshold)
    print(f"Below {threshold:3.1f} degrees: {count:2d} / {len(angles)}")

print("\n===== REPROJECTION ERROR BY ANGLE =====")
for threshold in [1.0, 1.5, 2.0]:
    mask = angles < threshold
    if np.any(mask):
        print(
            f"Below {threshold:.1f} degrees: "
            f"{np.count_nonzero(mask)} points, "
            f"median error {np.median(errors[mask]):.4f}px, "
            f"max error {np.max(errors[mask]):.4f}px"
        )

print("\n===== LOWEST-ANGLE POINTS =====")
for index in np.argsort(angles)[:15]:
    print(
        f"Angle: {angles[index]:7.3f} deg | "
        f"Reprojection error: {errors[index]:.4f}px"
    )
