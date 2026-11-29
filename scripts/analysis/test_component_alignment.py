import pycolmap
import numpy as np
import re
from pathlib import Path
from scipy.spatial.transform import Rotation

base = Path("data/01_peanuts_light/reconstruction/sparse")

def load_poses(model_id):
    rec = pycolmap.Reconstruction(base / str(model_id))
    poses = {}

    for image in rec.images.values():
        match = re.search(r"frame_(\d+)\.png", image.name)
        if match:
            frame = int(match.group(1))
            pose = image.cam_from_world().inverse()
            poses[frame] = (
                np.asarray(pose.translation),
                pose.rotation.matrix()
            )

    return poses

A = load_poses(0)
B = load_poses(2)
shared = sorted(set(A) & set(B))

# Camera centres and camera-to-world rotations.
X = np.array([B[f][0] for f in shared])
Y = np.array([A[f][0] for f in shared])

R0 = [A[f][1] for f in shared]
R2 = [B[f][1] for f in shared]

# Estimate world-coordinate rotation from camera orientations.
relative_rotations = [a @ b.T for a, b in zip(R0, R2)]
R_align = Rotation.from_matrix(relative_rotations).mean().as_matrix()

# Estimate scale and translation with rotation fixed.
X_rotated = (R_align @ X.T).T

mu_X = X_rotated.mean(axis=0)
mu_Y = Y.mean(axis=0)

Xc = X_rotated - mu_X
Yc = Y - mu_Y

scale = np.sum(Xc * Yc) / np.sum(Xc**2)
translation = mu_Y - scale * mu_X

position_errors = []
rotation_errors = []

print("Shared frames:", shared)
print(f"Scale: {scale:.6f}")
print("Rotation matrix:")
print(R_align)
print("Translation:", translation)

for frame, center2, center0, rot2, rot0 in zip(
    shared, X, Y, R2, R0
):
    aligned_center = scale * (R_align @ center2) + translation
    aligned_rotation = R_align @ rot2

    position_error = np.linalg.norm(aligned_center - center0)

    relative = rot0.T @ aligned_rotation
    cos_angle = np.clip((np.trace(relative) - 1) / 2, -1, 1)
    rotation_error = np.degrees(np.arccos(cos_angle))

    position_errors.append(position_error)
    rotation_errors.append(rotation_error)

    print(
        f"{frame:4d}: position={position_error:.5f}, "
        f"orientation={rotation_error:.4f} deg"
    )

print("\n=== Position residuals ===")
print(f"Median: {np.median(position_errors):.6f}")
print(f"Mean:   {np.mean(position_errors):.6f}")
print(f"Max:    {np.max(position_errors):.6f}")

print("\n=== Orientation residuals ===")
print(f"Median: {np.median(rotation_errors):.4f} deg")
print(f"Mean:   {np.mean(rotation_errors):.4f} deg")
print(f"Max:    {np.max(rotation_errors):.4f} deg")
