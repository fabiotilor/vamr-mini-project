import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

MODEL = "data/01_peanuts_light/reconstruction/calibrated/sparse/1"
IMAGE_NAME = "frame_0000000245.png"

rec = pycolmap.Reconstruction(MODEL)

image = next(
    im for im in rec.images.values()
    if im.name == IMAGE_NAME
)

camera = rec.cameras[image.camera_id]
original_pose = image.cam_from_world()

# Collect the original COLMAP 2D-3D correspondences.
points2D = []
points3D = []

for observation in image.points2D:
    if not observation.has_point3D():
        continue

    point = rec.points3D[observation.point3D_id]

    points2D.append(observation.xy)
    points3D.append(point.xyz)

points2D = np.asarray(points2D, dtype=np.float64)
points3D = np.asarray(points3D, dtype=np.float64)

print("Image:", IMAGE_NAME)
print("2D-3D correspondences:", len(points2D))

# Independently estimate the camera pose.
result = pycolmap.estimate_and_refine_absolute_pose(
    points2D,
    points3D,
    camera,
)

if result is None:
    raise RuntimeError("Independent PnP failed.")

estimated_pose = result["cam_from_world"]

print("\nPnP result keys:", result.keys())
print("PnP inliers:", result.get("num_inliers", "not reported"))

# Compare the two world-to-camera rotations.
R_original = original_pose.rotation.matrix()
R_estimated = estimated_pose.rotation.matrix()

rotation_difference = R_original.T @ R_estimated

rotation_error = np.degrees(
    Rotation.from_matrix(rotation_difference).magnitude()
)

# Convert both poses to camera centres in world coordinates.
t_original = np.asarray(original_pose.translation)
t_estimated = np.asarray(estimated_pose.translation)

center_original = -R_original.T @ t_original
center_estimated = -R_estimated.T @ t_estimated

position_error = np.linalg.norm(
    center_original - center_estimated
)

print("\n" + "=" * 65)
print("INDEPENDENT PNP VS ORIGINAL COLMAP POSE")
print("=" * 65)

print("\nOriginal camera centre:")
print(center_original)

print("\nEstimated camera centre:")
print(center_estimated)

print(f"\nPosition error: {position_error:.6f} m")
print(f"Rotation error: {rotation_error:.6f} deg")

print("\nOriginal cam_from_world:")
print(original_pose)

print("\nEstimated cam_from_world:")
print(estimated_pose)
