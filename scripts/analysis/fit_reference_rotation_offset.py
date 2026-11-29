import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

ROOT = Path("data/01_peanuts_light/hloc/reference_pose_consistency")
INPUT = ROOT / "reference_pose_consistency.csv"
OUTPUT = ROOT

# Robust Huber threshold. We will also report sensitivity to
# different thresholds.
HUBER_DEG = 1.0
MAX_ITERATIONS = 100
TOLERANCE_RAD = 1e-10


def load_data():
    with INPUT.open() as f:
        rows = list(csv.DictReader(f))

    indices = np.array(
        [int(row["frame_index"]) for row in rows]
    )

    rotvecs = np.array([
        [
            float(row["relative_camera_rotvec_x"]),
            float(row["relative_camera_rotvec_y"]),
            float(row["relative_camera_rotvec_z"]),
        ]
        for row in rows
    ])

    rotations = Rotation.from_rotvec(rotvecs)
    return rows, indices, rotations


def geodesic_distance(R1, R2):
    return (R1.inv() * R2).magnitude()


def find_medoid(rotations):
    """Find the observed rotation minimizing total geodesic distance."""
    n = len(rotations)
    distances = np.zeros((n, n))

    for i in range(n):
        distances[i] = geodesic_distance(rotations[i], rotations)

    return int(np.argmin(distances.sum(axis=1)))


def robust_rotation_mean(rotations, huber_threshold_deg):
    """Iteratively fit a Huber-weighted geodesic rotation mean."""
    threshold = np.deg2rad(huber_threshold_deg)

    center = rotations[find_medoid(rotations)]

    for iteration in range(MAX_ITERATIONS):
        residuals = (center.inv() * rotations).as_rotvec()
        angles = np.linalg.norm(residuals, axis=1)

        weights = np.ones_like(angles)
        mask = angles > threshold
        weights[mask] = threshold / angles[mask]

        update = np.average(residuals, axis=0, weights=weights)
        update_norm = np.linalg.norm(update)

        center = center * Rotation.from_rotvec(update)

        if update_norm < TOLERANCE_RAD:
            break

    return center, iteration + 1


def summarize(name, angles):
    angles_deg = np.rad2deg(angles)

    print(f"\n{name}")
    print(f"  Median: {np.median(angles_deg):.4f} deg")
    print(f"  Mean:   {np.mean(angles_deg):.4f} deg")
    print(f"  P90:    {np.percentile(angles_deg, 90):.4f} deg")
    print(f"  P95:    {np.percentile(angles_deg, 95):.4f} deg")
    print(f"  Max:    {np.max(angles_deg):.4f} deg")


rows, indices, rotations = load_data()

print(f"Loaded {len(rotations)} relative rotations.")

# ---------------------------------------------------------
# 1. Rotation medoid.
# ---------------------------------------------------------

medoid_index = find_medoid(rotations)
medoid = rotations[medoid_index]

print("\nROTATION MEDOID")
print(f"  Frame: {indices[medoid_index]}")
print("  Rotation matrix:")
print(np.round(medoid.as_matrix(), 8))
print("  Rotation vector (degrees):")
print(np.round(np.rad2deg(medoid.as_rotvec()), 6))

medoid_residuals = (medoid.inv() * rotations).magnitude()
summarize("Deviation from rotation medoid", medoid_residuals)

# ---------------------------------------------------------
# 2. Robust geodesic means at multiple Huber thresholds.
# ---------------------------------------------------------

results = {}

for threshold in [0.5, 1.0, 1.5, 2.0]:
    center, iterations = robust_rotation_mean(
        rotations,
        threshold,
    )

    residual_rotations = center.inv() * rotations
    residual_rotvecs = residual_rotations.as_rotvec()
    residual_angles = residual_rotations.magnitude()

    results[threshold] = (
        center,
        residual_rotvecs,
        residual_angles,
    )

    print("\n" + "=" * 65)
    print(f"ROBUST ROTATION MEAN, HUBER THRESHOLD {threshold:.1f} DEG")
    print("=" * 65)
    print(f"Iterations: {iterations}")

    print("Estimated common rotation matrix:")
    print(np.round(center.as_matrix(), 8))

    print("Estimated common rotation vector (degrees):")
    print(np.round(np.rad2deg(center.as_rotvec()), 6))

    summarize("Residual angular deviation", residual_angles)

    print("Residual rotation-vector component statistics (degrees):")
    for axis, values in zip(
        ["X", "Y", "Z"],
        np.rad2deg(residual_rotvecs).T,
    ):
        print(
            f"  {axis}: mean={np.mean(values):.5f}, "
            f"std={np.std(values):.5f}, "
            f"median={np.median(values):.5f}"
        )

# Use the requested 1-degree fit for the main output.
center, residual_rotvecs, residual_angles = results[HUBER_DEG]

# ---------------------------------------------------------
# 3. Save per-frame residuals.
# ---------------------------------------------------------

csv_path = OUTPUT / "reference_rotation_offset_residuals.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "frame_index",
        "residual_angle_deg",
        "residual_rotvec_x_deg",
        "residual_rotvec_y_deg",
        "residual_rotvec_z_deg",
    ])

    for index, angle, rotvec in zip(
        indices,
        np.rad2deg(residual_angles),
        np.rad2deg(residual_rotvecs),
    ):
        writer.writerow([
            int(index),
            float(angle),
            *[float(x) for x in rotvec],
        ])

print(f"\nSaved: {csv_path}")

# ---------------------------------------------------------
# 4. Plot residual angle over time.
# ---------------------------------------------------------

residual_deg = np.rad2deg(residual_angles)

fig, ax = plt.subplots(figsize=(13, 5))
ax.scatter(indices, residual_deg, s=20)
ax.axhline(
    np.median(residual_deg),
    linestyle="--",
    label=f"Median: {np.median(residual_deg):.3f} deg",
)
ax.set_xlabel("Frame index")
ax.set_ylabel("Angular deviation from common rotation (degrees)")
ax.set_title("Residual rotation after robust common-offset fit")
ax.grid(True)
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT / "rotation_offset_residual_over_time.png", dpi=180)
plt.close(fig)

# ---------------------------------------------------------
# 5. Plot residual rotation-vector components.
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 6))

for i, label in enumerate(["X", "Y", "Z"]):
    ax.plot(
        indices,
        np.rad2deg(residual_rotvecs[:, i]),
        ".",
        label=f"{label} component",
    )

ax.axhline(0, linewidth=0.8)
ax.set_xlabel("Frame index")
ax.set_ylabel("Residual rotation component (degrees)")
ax.set_title("Residual rotation-vector components over time")
ax.grid(True)
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT / "rotation_offset_residual_components.png", dpi=180)
plt.close(fig)

# ---------------------------------------------------------
# 6. Plot distribution of angular residuals.
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(residual_deg, bins=30)
ax.set_xlabel("Angular deviation from common rotation (degrees)")
ax.set_ylabel("Number of reference images")
ax.set_title("Distribution of residual rotation errors")
ax.grid(True)
fig.tight_layout()
fig.savefig(OUTPUT / "rotation_offset_residual_histogram.png", dpi=180)
plt.close(fig)

# ---------------------------------------------------------
# 7. Print the largest deviations.
# ---------------------------------------------------------

print("\nLARGEST DEVIATIONS FROM COMMON ROTATION")

order = np.argsort(residual_deg)[::-1]

for i in order[:15]:
    print(
        f"  frame {indices[i]:4d}: "
        f"{residual_deg[i]:.4f} deg"
    )

print("\nSaved plots and CSV in:")
print(OUTPUT)
