import pickle
from pathlib import Path

import numpy as np
import pycolmap
import matplotlib.pyplot as plt

from scipy.spatial.transform import Rotation

from evaluate_deduplicated_pnp import (
    MAP,
    LOGS_PATH,
    RGB_TIMESTAMPS,
    GROUND_TRUTH,
    frame_index,
    interpolate_gt,
    umeyama_alignment,
    build_candidates,
    select_correspondences,
    make_estimation_options,
)

QUERY = "frame_0000001527.png"
OUTPUT = Path("data/01_peanuts_light/hloc/visualizations")
OUTPUT.mkdir(parents=True, exist_ok=True)


def camera_center_and_rotation(image):
    pose = image.cam_from_world()
    R_wc = pose.rotation.matrix().T
    C = -R_wc @ np.asarray(pose.translation)
    return C, R_wc


def draw_camera(ax, center, R_wc, length=0.12, label=None):
    """Draw camera axes in world/map coordinates."""
    axes = [
        (R_wc[:, 0], "red"),
        (R_wc[:, 1], "green"),
        (R_wc[:, 2], "blue"),
    ]

    for direction, color in axes:
        ax.quiver(
            center[0], center[1], center[2],
            direction[0], direction[1], direction[2],
            length=length,
            normalize=True,
            color=color,
            linewidth=1.8,
        )

    # Optical viewing direction.
    viewing = R_wc[:, 2]
    ax.quiver(
        center[0], center[1], center[2],
        viewing[0], viewing[1], viewing[2],
        length=length * 2,
        normalize=True,
        color="black",
        linewidth=2.0,
    )

    if label:
        ax.text(*center, label, fontsize=9)


def set_equal_axes(ax, points):
    points = np.asarray(points)
    mins = points.min(axis=0)
    maxs = points.max(axis=0)

    center = (mins + maxs) / 2
    radius = np.max(maxs - mins) / 2
    radius = max(radius, 0.1)

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))


print("Loading reconstruction and localization logs...")

with LOGS_PATH.open("rb") as f:
    logs = pickle.load(f)

rec = pycolmap.Reconstruction(str(MAP))

# ---------------------------------------------------------
# Load map camera poses.
# ---------------------------------------------------------

map_names = []
map_indices = []
map_centers = []
map_rotations = []

for image in rec.images.values():
    C, R_wc = camera_center_and_rotation(image)

    map_names.append(image.name)
    map_indices.append(frame_index(image.name))
    map_centers.append(C)
    map_rotations.append(R_wc)

map_indices = np.asarray(map_indices)
map_centers = np.asarray(map_centers)
map_rotations = np.asarray(map_rotations)

# ---------------------------------------------------------
# Fit map-to-GT Sim(3).
# ---------------------------------------------------------

rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
gt = np.loadtxt(GROUND_TRUTH, comments="#")

gt_ts = gt[:, 0]
gt_positions = gt[:, 1:4]
gt_rotations = Rotation.from_quat(gt[:, 4:8])

map_gt_positions, _ = interpolate_gt(
    map_indices,
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

scale, R_align, translation = umeyama_alignment(
    map_centers,
    map_gt_positions,
)

print(f"Map-to-GT scale: {scale:.9f}")

# ---------------------------------------------------------
# Query GT pose, transformed into map coordinates.
# ---------------------------------------------------------

query_index = frame_index(QUERY)

gt_position, gt_rotation = interpolate_gt(
    np.array([query_index]),
    rgb_ts,
    gt_ts,
    gt_positions,
    gt_rotations,
)

C_gt_world = gt_position[0]
R_gt_world = gt_rotation[0]

C_gt_map = R_align.T @ (C_gt_world - translation) / scale
R_gt_map = R_align.T @ R_gt_world

# ---------------------------------------------------------
# Deduplicated PnP pose.
# ---------------------------------------------------------

entry = logs["loc"][QUERY]
cluster = entry["log_clusters"][entry["best_cluster"]]

candidates, keypoint_xy = build_candidates(cluster)

points2D, points3D, support, tied = select_correspondences(
    candidates,
    keypoint_xy,
    rec,
    min_support=1,
)

ret = pycolmap.estimate_and_refine_absolute_pose(
    np.asarray(points2D, dtype=np.float64),
    np.asarray(points3D, dtype=np.float64),
    cluster["PnP_ret"]["camera"],
    estimation_options=make_estimation_options(),
)

if ret is None:
    raise RuntimeError("PnP estimation failed.")

pose = ret["cam_from_world"]
R_pnp_map = pose.rotation.matrix().T
C_pnp_map = -R_pnp_map @ np.asarray(pose.translation)

print(f"PnP inliers: {ret['num_inliers']}/{len(points2D)}")

# ---------------------------------------------------------
# Relative pose analysis.
# ---------------------------------------------------------

position_delta = C_pnp_map - C_gt_map
position_error = np.linalg.norm(position_delta) * scale

# Relative rotation expressed in the GT camera coordinate frame.
R_relative = R_gt_map.T @ R_pnp_map
relative_rotation = Rotation.from_matrix(R_relative)

angle_deg = np.degrees(relative_rotation.magnitude())
axis = relative_rotation.as_rotvec()
axis /= np.linalg.norm(axis) + 1e-12

print("\nRELATIVE QUERY POSE")
print("GT centre (map): ", np.round(C_gt_map, 6))
print("PnP centre (map):", np.round(C_pnp_map, 6))
print("PnP - GT (map):  ", np.round(position_delta, 6))
print(f"Position difference: {position_error * 1000:.3f} mm")
print(f"Rotation difference: {angle_deg:.4f} degrees")
print("Relative rotation matrix:")
print(np.round(R_relative, 6))
print("Relative rotation axis (GT camera coordinates):")
print(np.round(axis, 6))

# ---------------------------------------------------------
# Select nearby reference cameras.
# ---------------------------------------------------------

nearby = np.abs(map_indices - query_index) <= 200

nearby_centers = map_centers[nearby]
nearby_indices = map_indices[nearby]

# ---------------------------------------------------------
# Plot 1: Full trajectory and query poses.
# ---------------------------------------------------------

fig = plt.figure(figsize=(13, 10))
ax = fig.add_subplot(111, projection="3d")

ax.plot(
    map_centers[:, 0],
    map_centers[:, 1],
    map_centers[:, 2],
    color="gray",
    linewidth=1.0,
    label="SuperPoint map trajectory",
)

ax.scatter(
    nearby_centers[:, 0],
    nearby_centers[:, 1],
    nearby_centers[:, 2],
    color="orange",
    s=18,
    label="Nearby reference cameras",
)

ax.scatter(
    *C_gt_map,
    color="green",
    s=100,
    marker="o",
    label="GT query centre",
)

ax.scatter(
    *C_pnp_map,
    color="red",
    s=100,
    marker="^",
    label="PnP query centre",
)

draw_camera(ax, C_gt_map, R_gt_map, length=0.12, label="GT")
draw_camera(ax, C_pnp_map, R_pnp_map, length=0.12, label="PnP")

ax.set_title(f"Camera trajectory and query poses: {QUERY}")
ax.set_xlabel("Map X")
ax.set_ylabel("Map Y")
ax.set_zlabel("Map Z")
ax.legend()

set_equal_axes(
    ax,
    np.vstack([map_centers, C_gt_map, C_pnp_map]),
)

fig.tight_layout()
fig.savefig(
    OUTPUT / "frame_1527_trajectory_3d.png",
    dpi=180,
)
plt.close(fig)

# ---------------------------------------------------------
# Plot 2: Close-up of query and nearby reference cameras.
# ---------------------------------------------------------

fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection="3d")

ax.plot(
    nearby_centers[:, 0],
    nearby_centers[:, 1],
    nearby_centers[:, 2],
    color="gray",
    linewidth=1.5,
    label="Nearby map trajectory",
)

ax.scatter(
    nearby_centers[:, 0],
    nearby_centers[:, 1],
    nearby_centers[:, 2],
    color="orange",
    s=30,
    label="Reference cameras",
)

for i, index in enumerate(nearby_indices):
    if index % 25 == 0:
        ax.text(
            *nearby_centers[i],
            str(index),
            fontsize=7,
        )

ax.scatter(
    *C_gt_map,
    color="green",
    s=130,
    marker="o",
    label="GT query",
)

ax.scatter(
    *C_pnp_map,
    color="red",
    s=130,
    marker="^",
    label="PnP query",
)

draw_camera(ax, C_gt_map, R_gt_map, length=0.18, label="GT")
draw_camera(ax, C_pnp_map, R_pnp_map, length=0.18, label="PnP")

ax.set_title("Close-up: query camera poses and reference trajectory")
ax.set_xlabel("Map X")
ax.set_ylabel("Map Y")
ax.set_zlabel("Map Z")
ax.legend()

set_equal_axes(
    ax,
    np.vstack([nearby_centers, C_gt_map, C_pnp_map]),
)

fig.tight_layout()
fig.savefig(
    OUTPUT / "frame_1527_trajectory_closeup.png",
    dpi=180,
)
plt.close(fig)

print("\nSaved:")
print(OUTPUT / "frame_1527_trajectory_3d.png")
print(OUTPUT / "frame_1527_trajectory_closeup.png")
