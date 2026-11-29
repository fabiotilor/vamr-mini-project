from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path("data/01_peanuts_light")
COLMAP_IMAGES = ROOT / "reconstruction/calibrated/txt/images.txt"
RGB_TIMESTAMPS = ROOT / "images_timestamps.txt"
GROUND_TRUTH = ROOT / "stamped_groundtruth.txt"


def load_colmap_poses(path):
    centers = []
    rotations_cw = []
    frame_indices = []

    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) < 10:
            continue

        try:
            int(fields[0])
            int(fields[8])
        except ValueError:
            continue

        qw, qx, qy, qz = map(float, fields[1:5])
        t = np.array(list(map(float, fields[5:8])))

        R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        center = -R_cw.T @ t

        rotations_cw.append(R_cw)
        centers.append(center)

        name = fields[9]
        frame_indices.append(
            int(name.split("_")[-1].split(".")[0])
        )

    return (
        np.asarray(centers),
        np.asarray(rotations_cw),
        np.asarray(frame_indices),
    )


def umeyama_alignment(source, target):
    """
    Find scale, rotation, translation such that:
        target ~= scale * (rotation @ source) + translation
    """
    mu_s = source.mean(axis=0)
    mu_t = target.mean(axis=0)

    src = source - mu_s
    tgt = target - mu_t

    covariance = src.T @ tgt / len(source)
    U, singular_values, Vt = np.linalg.svd(covariance)

    correction = np.eye(3)
    if np.linalg.det(Vt.T @ U.T) < 0:
        correction[-1, -1] = -1

    R = Vt.T @ correction @ U.T
    variance = np.mean(np.sum(src ** 2, axis=1))

    scale = np.sum(singular_values * np.diag(correction)) / variance
    translation = mu_t - scale * R @ mu_s

    return scale, R, translation


def rotation_errors(R_pred, R_gt):
    relative = np.einsum(
        "nij,njk->nik", R_gt.transpose(0, 2, 1), R_pred
    )
    angles = Rotation.from_matrix(relative).magnitude()
    return np.degrees(angles)


def report_errors(name, errors):
    print(f"\n{name}")
    print(f"  Mean:   {errors.mean():.3f}")
    print(f"  Median: {np.median(errors):.3f}")
    print(f"  P90:    {np.percentile(errors, 90):.3f}")
    print(f"  P95:    {np.percentile(errors, 95):.3f}")
    print(f"  Max:    {errors.max():.3f}")


# Load RGB timestamps and GT.
rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
gt = np.loadtxt(GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_quaternions = gt[:, 4:8]

# Load COLMAP.
colmap_centers, rotations_cw, frame_indices = load_colmap_poses(
    COLMAP_IMAGES
)

# Associate registered images with exact timestamps.
query_ts = rgb_ts[frame_indices]

# Interpolate GT positions.
gt_interp_positions = np.column_stack([
    np.interp(query_ts, gt_ts, gt_positions[:, axis])
    for axis in range(3)
])

# Interpolate GT orientations using quaternion SLERP.
gt_rotations = Rotation.from_quat(gt_quaternions)
gt_slerp = Slerp(gt_ts, gt_rotations)
gt_interp_rotations = gt_slerp(query_ts).as_matrix()

# COLMAP stores world-to-camera rotations.
# Convert them to camera-to-world rotations.
colmap_rotations_wc = rotations_cw.transpose(0, 2, 1)

# Fit Sim(3) using camera centers.
scale, R_align, translation = umeyama_alignment(
    colmap_centers,
    gt_interp_positions,
)

aligned_centers = (
    scale * (R_align @ colmap_centers.T)
).T + translation

position_errors = np.linalg.norm(
    aligned_centers - gt_interp_positions,
    axis=1,
)

print("========== SIM(3) ALIGNMENT ==========")
print(f"Number of poses: {len(colmap_centers)}")
print(f"Scale: {scale:.6f}")
print("Rotation determinant:", np.linalg.det(R_align))
print("Translation:", np.round(translation, 6))

report_errors("Position error (meters)", position_errors)

# Compare both possible GT quaternion conventions.
# Convention A: GT quaternion represents camera-to-world.
predicted_wc = np.einsum(
    "ij,njk->nik", R_align, colmap_rotations_wc
)

errors_direct = rotation_errors(
    predicted_wc,
    gt_interp_rotations,
)

# Convention B: GT quaternion represents world-to-camera.
errors_inverse = rotation_errors(
    predicted_wc,
    gt_interp_rotations.transpose(0, 2, 1),
)

report_errors(
    "Rotation error if GT quaternion is camera-to-world (degrees)",
    errors_direct,
)

report_errors(
    "Rotation error if GT quaternion is world-to-camera (degrees)",
    errors_inverse,
)

print("\n========== INTERPRETATION ==========")
print("Lower rotation error indicates the more likely convention.")
print("This remains a diagnostic, not definitive proof of the")
print("ground-truth sensor-frame convention.")




# Relative rotation from aligned COLMAP camera orientation to GT.
relative_rotations = np.einsum(
    "nij,njk->nik",
    gt_interp_rotations.transpose(0, 2, 1),
    predicted_wc,
)

relative_rotation_objects = Rotation.from_matrix(relative_rotations)

# Mean residual rotation and deviations from that mean.
mean_residual_rotation = relative_rotation_objects.mean()
deviations = (
    mean_residual_rotation.inv() * relative_rotation_objects
).magnitude()

print("\n========== ROTATION OFFSET ANALYSIS ==========")
print(
    "Mean residual rotation (rotvec, degrees):",
    np.round(np.degrees(mean_residual_rotation.as_rotvec()), 4),
)
print(
    "Residual variation around mean (degrees):",
    f"median={np.degrees(np.median(deviations)):.3f},",
    f"p95={np.degrees(np.percentile(deviations, 95)):.3f}",
)



# RGB-to-event rotation from the Kalibr camchain.
R_10 = np.array([
    [0.9998964430808897, -0.0020335804041023736, -0.014246672065022661],
    [0.001703024953250547, 0.9997299470300008, -0.023176123864880376],
    [0.014289955220253567, 0.02314946137886844, 0.9996298813149167],
])

R_01 = R_10.T

def rotation_distance_deg(A, B):
    relative = A.T @ B
    return np.degrees(Rotation.from_matrix(relative).magnitude())

print("\n========== EXTRINSIC ROTATION CHECK ==========")

print("Calibrated cam0 -> cam1 rotvec (degrees):",
      np.round(np.degrees(Rotation.from_matrix(R_10).as_rotvec()), 4))

print("Inverse cam1 -> cam0 rotvec (degrees):",
      np.round(np.degrees(Rotation.from_matrix(R_01).as_rotvec()), 4))

print("\nDistance from measured mean residual:")
print(f"  To identity: {rotation_distance_deg(np.eye(3), mean_residual_rotation.as_matrix()):.4f} deg")
print(f"  To R_10:     {rotation_distance_deg(R_10, mean_residual_rotation.as_matrix()):.4f} deg")
print(f"  To R_01:     {rotation_distance_deg(R_01, mean_residual_rotation.as_matrix()):.4f} deg")


# Full extrinsic from cam0 to cam1.
R_10 = np.array([
    [0.9998964430808897, -0.0020335804041023736, -0.014246672065022661],
    [0.001703024953250547, 0.9997299470300008, -0.023176123864880376],
    [0.014289955220253567, 0.02314946137886844, 0.9996298813149167],
])

t_10 = np.array([
    -0.00011238613157578769,
    -0.0005981481496958399,
    -0.004416681577516066,
])

# Inverse transform: cam1 -> cam0.
R_01 = R_10.T
t_01 = -R_10.T @ t_10


def evaluate_hypothesis(name, centers, rotations_wc):
    scale, R_align, translation = umeyama_alignment(
        centers, gt_interp_positions
    )

    aligned_centers = (
        scale * (R_align @ centers.T)
    ).T + translation

    position_errors = np.linalg.norm(
        aligned_centers - gt_interp_positions, axis=1
    )

    predicted_rotations = np.einsum(
        "ij,njk->nik", R_align, rotations_wc
    )

    errors = rotation_errors(
        predicted_rotations, gt_interp_rotations
    )

    relative = np.einsum(
        "nij,njk->nik",
        gt_interp_rotations.transpose(0, 2, 1),
        predicted_rotations,
    )

    mean_residual = Rotation.from_matrix(relative).mean()
    deviations = (
        mean_residual.inv() * Rotation.from_matrix(relative)
    ).magnitude()

    print(f"\n========== {name} ==========")
    print(f"Scale: {scale:.6f}")
    print(f"Position median: {np.median(position_errors)*1000:.2f} mm")
    print(f"Position P95: {np.percentile(position_errors, 95)*1000:.2f} mm")
    print(f"Rotation median: {np.median(errors):.4f} deg")
    print(f"Rotation P95: {np.percentile(errors, 95):.4f} deg")
    print(
        "Mean residual rotvec:",
        np.round(np.degrees(mean_residual.as_rotvec()), 4),
    )
    print(
        "Residual variation P95:",
        f"{np.degrees(np.percentile(deviations, 95)):.4f} deg",
    )


# Hypothesis 1: COLMAP cam0 is directly compared with GT.
evaluate_hypothesis(
    "GT REPRESENTS CAM0",
    colmap_centers,
    colmap_rotations_wc,
)

# Hypothesis 2: Transform COLMAP cam0 poses into cam1.
centers_cam1 = colmap_centers + np.einsum(
    "nij,j->ni", colmap_rotations_wc, t_01
)

rotations_cam1_wc = np.einsum(
    "nij,jk->nik", colmap_rotations_wc, R_01
)

evaluate_hypothesis(
    "GT REPRESENTS CAM1",
    centers_cam1,
    rotations_cam1_wc,
)
