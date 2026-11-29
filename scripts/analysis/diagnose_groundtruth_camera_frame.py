import numpy as np
import pycolmap

from scipy.spatial.transform import Rotation

from evaluate_deduplicated_pnp import (
    frame_index,
    interpolate_gt,
    umeyama_alignment,
)

ROOT = "data/01_peanuts_light"

# T_cam1_cam0
R_10 = np.array([
    [ 0.9998964430808897, -0.0020335804041023736, -0.014246672065022661],
    [ 0.001703024953250547,  0.9997299470300024, -0.023176123864880376],
    [ 0.014289955220253567,  0.02314946137886846,  0.9996298813149167],
])
t_10 = np.array([
    -0.00011238613157578769,
    -0.0005981481496958399,
    -0.004416681577516066,
])

rec = pycolmap.Reconstruction(
    ROOT + "/reconstruction_superpoint_common"
)

rgb_ts = np.loadtxt(
    ROOT + "/images_timestamps.txt", dtype=np.int64
) / 1e6

gt = np.loadtxt(ROOT + "/stamped_groundtruth.txt", comments="#")
gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

indices = []
centers = []
rotations = []

for image in rec.images.values():
    pose = image.cam_from_world()
    R_cw = pose.rotation.matrix()
    t_cw = np.asarray(pose.translation)

    indices.append(frame_index(image.name))
    centers.append(-R_cw.T @ t_cw)
    rotations.append(R_cw.T)

indices = np.asarray(indices)
centers = np.asarray(centers)
rotations = np.asarray(rotations)

order = np.argsort(indices)
indices = indices[order]
centers = centers[order]
rotations = rotations[order]

gt_pos, gt_rot = interpolate_gt(
    indices, rgb_ts, gt_ts, gt_positions, gt_rotations
)

scale, R_align, translation = umeyama_alignment(
    centers, gt_pos
)

# Map camera poses expressed in the GT world frame.
map_rot_gt = np.asarray([
    R_align @ R for R in rotations
])

# Hypothesis A: supplied GT is already RGB cam0.
gt0_A = gt_rot

# Hypothesis B: supplied GT is event cam1.
# Convert event camera pose to RGB camera pose:
# T_world_cam0 = T_world_cam1 * T_cam1_cam0.
gt0_B = np.asarray([
    R @ R_10 for R in gt_rot
])

def errors(reference_rotations):
    return np.degrees([
        Rotation.from_matrix(R_ref.T @ R_map).magnitude()
        for R_ref, R_map in zip(reference_rotations, map_rot_gt)
    ])

def report(label, values):
    print("\n" + label)
    print(f"  Median: {np.median(values):.4f} deg")
    print(f"  Mean:   {np.mean(values):.4f} deg")
    print(f"  P90:    {np.percentile(values, 90):.4f} deg")
    print(f"  P95:    {np.percentile(values, 95):.4f} deg")
    print(f"  Min:    {np.min(values):.4f} deg")
    print(f"  Max:    {np.max(values):.4f} deg")

print("=" * 65)
print("GROUND-TRUTH CAMERA-FRAME DIAGNOSTIC")
print("=" * 65)
print(f"Registered images: {len(indices)}")
print(f"Map-to-GT scale: {scale:.9f}")
print(f"Calibration rotation magnitude: "
      f"{np.degrees(Rotation.from_matrix(R_10).magnitude()):.4f} deg")

report("HYPOTHESIS A: GT IS RGB CAM0", errors(gt0_A))
report("HYPOTHESIS B: GT IS EVENT CAM1", errors(gt0_B))

print("\nFirst 15 per-frame errors:")
a = errors(gt0_A)
b = errors(gt0_B)

print(f"{'Frame':>8} {'GT=cam0':>12} {'GT=cam1':>12}")
for i, ea, eb in zip(indices[:15], a[:15], b[:15]):
    print(f"{i:8d} {ea:11.4f}° {eb:11.4f}°")
