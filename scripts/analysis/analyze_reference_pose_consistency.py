import csv
from pathlib import Path

import numpy as np
import pycolmap
import matplotlib.pyplot as plt

from scipy.spatial.transform import Rotation

from evaluate_deduplicated_pnp import (
    MAP,
    RGB_TIMESTAMPS,
    GROUND_TRUTH,
    frame_index,
    interpolate_gt,
    umeyama_alignment,
)

OUTPUT = Path("data/01_peanuts_light/hloc/reference_pose_consistency")
OUTPUT.mkdir(parents=True, exist_ok=True)

MIN_COMMON_POINTS = 20


def camera_center_and_rotation(image):
    """Return camera centre and camera-to-world rotation."""
    pose = image.cam_from_world()
    R_cw = pose.rotation.matrix()
    t_cw = np.asarray(pose.translation, dtype=np.float64)

    R_wc = R_cw.T
    C = -R_wc @ t_cw

    return C, R_wc


def project_points(camera, R_wc, C, points3D):
    """Project map-coordinate 3D points using a camera-to-world pose."""
    R_cw = R_wc.T
    t_cw = -R_cw @ C

    points_camera = (
        R_cw @ points3D.T
    ).T + t_cw

    depths = points_camera[:, 2]
    valid = depths > 1e-8

    projected = np.full((len(points3D), 2), np.nan)

    if np.any(valid):
        projected[valid] = camera.img_from_cam(
            np.ascontiguousarray(
                points_camera[valid],
                dtype=np.float64,
            )
        )

    return projected, valid


def vector_coherence(vectors):
    """Magnitude of the mean unit vector, between 0 and 1."""
    vectors = np.asarray(vectors, dtype=np.float64)
    magnitudes = np.linalg.norm(vectors, axis=1)

    valid = magnitudes > 1e-10
    if not np.any(valid):
        return np.nan

    unit = vectors[valid] / magnitudes[valid, None]
    return float(np.linalg.norm(unit.mean(axis=0)))


def percentile(values, p):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return float(np.percentile(values, p)) if len(values) else np.nan


print("Loading SuperPoint reconstruction...")
rec = pycolmap.Reconstruction(str(MAP))

print("Loading ground truth...")
rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
gt = np.loadtxt(GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

# ------------------------------------------------------------
# Collect all registered reference camera poses.
# ------------------------------------------------------------

names = []
indices = []
map_centers = []
map_rotations = []

for image in rec.images.values():
    C, R_wc = camera_center_and_rotation(image)

    names.append(image.name)
    indices.append(frame_index(image.name))
    map_centers.append(C)
    map_rotations.append(R_wc)

indices = np.asarray(indices, dtype=int)
map_centers = np.asarray(map_centers, dtype=np.float64)
map_rotations = np.asarray(map_rotations, dtype=np.float64)

order = np.argsort(indices)

names = np.asarray(names)[order]
indices = indices[order]
map_centers = map_centers[order]
map_rotations = map_rotations[order]

print(f"Registered images: {len(names)}")
print(f"3D points: {len(rec.points3D)}")

# ------------------------------------------------------------
# Interpolate GT poses and estimate global Sim(3).
# ------------------------------------------------------------

gt_positions_at_map, gt_rotations_at_map = interpolate_gt(
    indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

scale, R_align, translation = umeyama_alignment(
    map_centers,
    gt_positions_at_map,
)

print(f"\nGlobal Sim(3) scale: {scale:.9f}")
print("Global Sim(3) rotation:")
print(np.round(R_align, 6))
print("Global Sim(3) translation:")
print(np.round(translation, 6))

# GT positions and orientations expressed in map coordinates.
gt_centers_map = (
    R_align.T @ (gt_positions_at_map - translation).T
).T / scale

gt_rotations_map = np.asarray([
    R_align.T @ R for R in gt_rotations_at_map
])

# ------------------------------------------------------------
# Per-reference pose and reprojection analysis.
# ------------------------------------------------------------

rows = []

for image_name, index, C_map, R_map_wc, C_gt, R_gt_wc in zip(
    names,
    indices,
    map_centers,
    map_rotations,
    gt_centers_map,
    gt_rotations_map,
):
    image = rec.find_image_with_name(image_name)
    camera = rec.cameras[image.camera_id]

    # Camera-frame relative rotation.
    # If there is a consistent camera extrinsic offset, this
    # representation is useful for detecting it across frames.
    R_relative_camera = R_map_wc.T @ R_gt_wc

    relative_rotation = Rotation.from_matrix(R_relative_camera)
    relative_rotvec = relative_rotation.as_rotvec()

    angle_deg = np.degrees(relative_rotation.magnitude())

    # Relative rotation expressed in map/world coordinates.
    R_relative_world = R_gt_wc @ R_map_wc.T
    relative_world_rotvec = Rotation.from_matrix(
        R_relative_world
    ).as_rotvec()

    # Position difference in map units and approximate metric units.
    position_delta_map = C_gt - C_map
    position_error_mm = np.linalg.norm(position_delta_map) * scale * 1000

    # --------------------------------------------------------
    # Retrieve observed 2D points and their corresponding 3D points.
    # --------------------------------------------------------

    observed_xy = []
    points3D_xyz = []

    for point2D in image.points2D:
        point3D_id = point2D.point3D_id

        if point3D_id not in rec.points3D:
            continue

        point3D = rec.points3D[point3D_id]

        observed_xy.append(np.asarray(point2D.xy, dtype=np.float64))
        points3D_xyz.append(np.asarray(point3D.xyz, dtype=np.float64))

    observed_xy = np.asarray(observed_xy, dtype=np.float64)
    points3D_xyz = np.asarray(points3D_xyz, dtype=np.float64)

    if len(observed_xy) < MIN_COMMON_POINTS:
        print(f"Skipping {image_name}: too few 3D observations")
        continue

    # Project the same 3D points using both poses.
    projected_map, valid_map = project_points(
        camera, R_map_wc, C_map, points3D_xyz
    )

    projected_gt, valid_gt = project_points(
        camera, R_gt_wc, C_gt, points3D_xyz
    )

    common = valid_map & valid_gt

    if np.count_nonzero(common) < MIN_COMMON_POINTS:
        print(f"Skipping {image_name}: too few points in front of both cameras")
        continue

    observed = observed_xy[common]
    proj_map = projected_map[common]
    proj_gt = projected_gt[common]

    # Residual convention: observed minus projected.
    residual_map = observed - proj_map
    residual_gt = observed - proj_gt

    # Projection displacement convention: GT projection minus map projection.
    projection_shift = proj_gt - proj_map

    map_error = np.linalg.norm(residual_map, axis=1)
    gt_error = np.linalg.norm(residual_gt, axis=1)
    shift_magnitude = np.linalg.norm(projection_shift, axis=1)

    median_shift = np.median(projection_shift, axis=0)
    median_map_residual = np.median(residual_map, axis=0)
    median_gt_residual = np.median(residual_gt, axis=0)

    # Spatial variation of projection shift.
    shift_std = np.std(projection_shift, axis=0)

    # Directional coherence of individual projection shifts.
    coherence = vector_coherence(projection_shift)

    # Difference between median GT and map reprojection residuals.
    residual_difference = residual_gt - residual_map

    rows.append({
        "image": image_name,
        "frame_index": int(index),
        "num_3d_observations": int(len(observed_xy)),
        "num_common_front_points": int(np.count_nonzero(common)),

        "position_error_mm": float(position_error_mm),

        "rotation_error_deg": float(angle_deg),
        "relative_camera_rotvec_x": float(relative_rotvec[0]),
        "relative_camera_rotvec_y": float(relative_rotvec[1]),
        "relative_camera_rotvec_z": float(relative_rotvec[2]),

        "relative_world_rotvec_x": float(relative_world_rotvec[0]),
        "relative_world_rotvec_y": float(relative_world_rotvec[1]),
        "relative_world_rotvec_z": float(relative_world_rotvec[2]),

        "map_reproj_median_px": float(np.median(map_error)),
        "map_reproj_mean_px": float(np.mean(map_error)),
        "map_reproj_p90_px": percentile(map_error, 90),

        "gt_reproj_median_px": float(np.median(gt_error)),
        "gt_reproj_mean_px": float(np.mean(gt_error)),
        "gt_reproj_p90_px": percentile(gt_error, 90),

        "projection_shift_x_px": float(median_shift[0]),
        "projection_shift_y_px": float(median_shift[1]),
        "projection_shift_magnitude_px": float(
            np.linalg.norm(median_shift)
        ),

        "projection_shift_std_x_px": float(shift_std[0]),
        "projection_shift_std_y_px": float(shift_std[1]),
        "projection_shift_directional_coherence": float(coherence),

        "map_residual_median_x_px": float(median_map_residual[0]),
        "map_residual_median_y_px": float(median_map_residual[1]),
        "gt_residual_median_x_px": float(median_gt_residual[0]),
        "gt_residual_median_y_px": float(median_gt_residual[1]),

        "median_residual_difference_x_px": float(
            np.median(residual_difference[:, 0])
        ),
        "median_residual_difference_y_px": float(
            np.median(residual_difference[:, 1])
        ),
    })

    if len(rows) % 50 == 0:
        print(f"Processed {len(rows)} reference images...")

if not rows:
    raise RuntimeError("No reference images were successfully analyzed.")

# ------------------------------------------------------------
# Save CSV.
# ------------------------------------------------------------

csv_path = OUTPUT / "reference_pose_consistency.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved: {csv_path}")

# ------------------------------------------------------------
# Summary statistics.
# ------------------------------------------------------------

def values(key):
    return np.asarray([row[key] for row in rows], dtype=np.float64)


rotation_errors = values("rotation_error_deg")
position_errors = values("position_error_mm")
shift_x = values("projection_shift_x_px")
shift_y = values("projection_shift_y_px")
shift_mag = values("projection_shift_magnitude_px")
shift_coherence = values("projection_shift_directional_coherence")

print("\n" + "=" * 72)
print("REFERENCE POSE CONSISTENCY SUMMARY")
print("=" * 72)
print(f"Analyzed reference images: {len(rows)}")

for key, data, unit in [
    ("Position error", position_errors, "mm"),
    ("Relative rotation", rotation_errors, "deg"),
    ("Median projection shift magnitude", shift_mag, "px"),
]:
    print(f"\n{key}:")
    print(f"  Median: {np.median(data):.4f} {unit}")
    print(f"  Mean:   {np.mean(data):.4f} {unit}")
    print(f"  P90:    {percentile(data, 90):.4f} {unit}")
    print(f"  P95:    {percentile(data, 95):.4f} {unit}")
    print(f"  Max:    {np.max(data):.4f} {unit}")

print("\nMedian projection displacement across reference images:")
print(f"  X: {np.median(shift_x):.4f} px")
print(f"  Y: {np.median(shift_y):.4f} px")
print(f"  Median magnitude: {np.median(shift_mag):.4f} px")
print(
    "  Median directional coherence: "
    f"{np.median(shift_coherence):.4f}"
)

print("\nReprojection errors:")
for key in [
    "map_reproj_median_px",
    "map_reproj_p90_px",
    "gt_reproj_median_px",
    "gt_reproj_p90_px",
]:
    data = values(key)
    print(f"  {key}: median across images = {np.median(data):.4f} px")

# ------------------------------------------------------------
# Save plots.
# ------------------------------------------------------------

frame = values("frame_index")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(frame, rotation_errors, marker=".", linewidth=1)
ax.set_xlabel("Frame index")
ax.set_ylabel("Relative rotation (degrees)")
ax.set_title("GT vs COLMAP reference camera orientation discrepancy")
ax.grid(True)
fig.tight_layout()
fig.savefig(OUTPUT / "rotation_error_over_time.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(frame, shift_mag, marker=".", linewidth=1)
ax.set_xlabel("Frame index")
ax.set_ylabel("Median projection shift (pixels)")
ax.set_title("GT vs COLMAP median projection displacement")
ax.grid(True)
fig.tight_layout()
fig.savefig(OUTPUT / "projection_shift_magnitude_over_time.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(shift_x, shift_y, c=frame, cmap="viridis", s=28)
ax.axhline(0, linewidth=0.8)
ax.axvline(0, linewidth=0.8)
ax.set_xlabel("Median GT projection minus map projection, X (px)")
ax.set_ylabel("Median GT projection minus map projection, Y (px)")
ax.set_title("Reference-image projection displacement vectors")
ax.set_aspect("equal", adjustable="datalim")
ax.grid(True)
fig.colorbar(ax.collections[0], ax=ax, label="Frame index")
fig.tight_layout()
fig.savefig(OUTPUT / "projection_shift_vectors.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(rotation_errors, shift_mag, c=frame, cmap="viridis", s=28)
ax.set_xlabel("Relative rotation error (degrees)")
ax.set_ylabel("Median projection shift magnitude (pixels)")
ax.set_title("Rotation discrepancy vs image displacement")
ax.grid(True)
fig.colorbar(ax.collections[0], ax=ax, label="Frame index")
fig.tight_layout()
fig.savefig(OUTPUT / "rotation_vs_projection_shift.png", dpi=180)
plt.close(fig)

print("\nSaved plots in:")
print(OUTPUT)
