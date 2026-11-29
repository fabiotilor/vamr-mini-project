from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation, Slerp

from evaluate_deduplicated_pnp import (
    frame_index,
    interpolate_gt,
    umeyama_alignment,
)

ROOT = Path("data/01_peanuts_light")
MAP_ROOT = ROOT / "reconstruction_superpoint_common"
RESULTS = (
    ROOT / "event_feature_test/localization_common/"
    "event_localization_results.txt"
)

RGB_TIMESTAMPS = ROOT / "images_timestamps.txt"
GROUND_TRUTH = ROOT / "stamped_groundtruth.txt"

# T_cam1_cam0: transforms coordinates from RGB camera 0
# into event camera 1.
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


def find_reconstruction_path(root):
    candidates = [root, root / "sparse" / "0", root / "0"]
    for path in candidates:
        if path.is_dir() and (
            (path / "images.bin").exists()
            or (path / "images.txt").exists()
        ):
            return path
    raise FileNotFoundError(
        f"Could not find COLMAP reconstruction under {root}"
    )


def camera_center_and_rotation(image):
    pose = image.cam_from_world()
    R_cw = pose.rotation.matrix()
    t_cw = np.asarray(pose.translation, dtype=float)
    R_wc = R_cw.T
    C = -R_wc @ t_cw
    return C, R_wc


def rotation_error_deg(R_a, R_b):
    return np.degrees(
        Rotation.from_matrix(R_a.T @ R_b).magnitude()
    )


print("=" * 78)
print("EVENT LOCALIZATION: GROUND-TRUTH POSE EVALUATION")
print("=" * 78)

# ---------------------------------------------------------------------
# Load common RGB map and its registered camera centres.
# ---------------------------------------------------------------------

map_path = find_reconstruction_path(MAP_ROOT)
print(f"\nLoading common map: {map_path}")
rec = pycolmap.Reconstruction(str(map_path))

map_indices = []
map_centers = []
map_rotations = []

for image in rec.images.values():
    C, R_wc = camera_center_and_rotation(image)
    map_indices.append(frame_index(image.name))
    map_centers.append(C)
    map_rotations.append(R_wc)

map_indices = np.asarray(map_indices, dtype=int)
map_centers = np.asarray(map_centers, dtype=float)
map_rotations = np.asarray(map_rotations, dtype=float)

print(f"Registered RGB images: {len(map_indices)}")
print(f"Map 3D points: {len(rec.points3D)}")

# ---------------------------------------------------------------------
# Load RGB timestamps and ground truth.
# The existing RGB map alignment treats the supplied GT trajectory
# as the pose trajectory of camera 0.
# ---------------------------------------------------------------------

rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
gt = np.loadtxt(GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

gt_map_positions, gt_map_rotations = interpolate_gt(
    map_indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

scale, R_align, translation = umeyama_alignment(
    map_centers,
    gt_map_positions,
)

print(f"\nMap-to-GT Sim(3) scale: {scale:.9f}")
print(
    "Map-to-GT alignment translation:",
    np.round(translation, 6),
)

# ---------------------------------------------------------------------
# Load event localization poses.
# HLoc format: image qw qx qy qz tx ty tz
# These are camera-from-world poses in COLMAP map coordinates.
# ---------------------------------------------------------------------

poses = {}
for line in RESULTS.read_text().splitlines():
    fields = line.split()
    if len(fields) != 8:
        continue

    name = fields[0]
    qw, qx, qy, qz, tx, ty, tz = map(float, fields[1:])

    R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    t_cw = np.array([tx, ty, tz], dtype=float)

    R_wc_map = R_cw.T
    C_map = -R_wc_map @ t_cw

    poses[name] = (C_map, R_wc_map)

# ---------------------------------------------------------------------
# Evaluate each event frame.
# Assumption A: supplied GT is camera 0, so transform it to camera 1.
# Assumption B: supplied GT already represents camera 1.
# ---------------------------------------------------------------------

queries = [
    ("count_0500.png", 500),
    ("time_0500.png", 500),
    ("count_1770.png", 1770),
    ("time_1770.png", 1770),
]

R_01 = R_10.T

print("\n" + "=" * 78)
print("POSE ERRORS")
print("=" * 78)
print(
    f"{'Query':<18} {'Inliers':>7} "
    f"{'cam1 pos':>11} {'cam1 rot':>11} "
    f"{'raw-GT pos':>12} {'raw-GT rot':>12}"
)
print("-" * 78)

for name, index in queries:
    if name not in poses:
        print(f"{name:<18} NOT LOCALIZED")
        continue

    # Interpolate the supplied GT pose at the RGB frame timestamp.
    gt_position, gt_rotation = interpolate_gt(
        np.array([index]),
        rgb_ts,
        gt_ts,
        gt_positions,
        gt_rotations,
    )

    C_gt0 = gt_position[0]
    R_gt0_wc = gt_rotation[0]

    # Convert the supplied camera-0 pose to camera-1 pose:
    # T_world_cam1 = T_world_cam0 * inverse(T_cam1_cam0).
    R_gt1_wc = R_gt0_wc @ R_01
    C_gt1 = C_gt0 - R_gt0_wc @ R_01 @ t_10

    # Transform event PnP pose from map coordinates into GT coordinates.
    C_pnp_map, R_pnp_wc_map = poses[name]
    C_pnp_gt = scale * (R_align @ C_pnp_map) + translation
    R_pnp_gt = R_align @ R_pnp_wc_map

    # Position errors in metric coordinates.
    err_cam1_mm = np.linalg.norm(C_pnp_gt - C_gt1) * 1000.0
    err_raw_mm = np.linalg.norm(C_pnp_gt - C_gt0) * 1000.0

    # Orientation errors.
    rot_cam1_deg = rotation_error_deg(R_gt1_wc, R_pnp_gt)
    rot_raw_deg = rotation_error_deg(R_gt0_wc, R_pnp_gt)

    print(
        f"{name:<18} "
        f"{'n/a':>7} "
        f"{err_cam1_mm:>10.2f}mm "
        f"{rot_cam1_deg:>10.3f}° "
        f"{err_raw_mm:>11.2f}mm "
        f"{rot_raw_deg:>11.3f}°"
    )

print("\nInterpretation:")
print("  cam1 columns: GT interpreted as RGB camera 0, then transformed")
print("                into event camera 1 using the calibrated extrinsic.")
print("  raw-GT columns: GT interpreted directly as event camera 1.")
print("  The correct convention should also be consistent with the")
print("  existing RGB-map alignment and reference-pose validation.")
