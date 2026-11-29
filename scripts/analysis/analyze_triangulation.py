from pathlib import Path
from collections import defaultdict
from itertools import combinations
import numpy as np

BASE = Path("data/01_peanuts_light/reconstruction/calibrated/txt")
IMAGES_FILE = BASE / "images.txt"
POINTS_FILE = BASE / "points3D.txt"


def quaternion_to_rotation(q):
    """COLMAP quaternion (qw, qx, qy, qz) to rotation matrix."""
    qw, qx, qy, qz = q

    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
    ])


def load_camera_centers(path):
    centers = {}

    with path.open() as f:
        while True:
            line = f.readline()
            if not line:
                break

            line = line.strip()
            if not line or line.startswith("#"):
                continue

            values = line.split()
            if len(values) < 10:
                raise ValueError(f"Unexpected image line: {line[:100]}")

            image_id = int(values[0])
            q = np.array([float(x) for x in values[1:5]])
            t = np.array([float(x) for x in values[5:8]])

            R = quaternion_to_rotation(q)
            centers[image_id] = -R.T @ t

            # Skip the corresponding POINTS2D line.
            f.readline()

    return centers


def load_points(path):
    points = {}

    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            values = line.split()
            point_id = int(values[0])
            xyz = np.array([float(x) for x in values[1:4]])
            error = float(values[7])

            track_values = values[8:]
            image_ids = [
                int(track_values[i])
                for i in range(0, len(track_values), 2)
            ]

            points[point_id] = (xyz, error, image_ids)

    return points


def calculate_max_angle(point, image_ids, centers):
    rays = []

    for image_id in image_ids:
        if image_id not in centers:
            continue

        direction = point - centers[image_id]
        norm = np.linalg.norm(direction)

        if norm > 1e-12:
            rays.append(direction / norm)

    if len(rays) < 2:
        return np.nan

    rays = np.array(rays)
    max_angle = 0.0

    for i, j in combinations(range(len(rays)), 2):
        dot = np.clip(np.dot(rays[i], rays[j]), -1.0, 1.0)
        angle = np.degrees(np.arccos(dot))
        max_angle = max(max_angle, angle)

    return max_angle


def describe(name, values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        print(f"{name}: no valid values")
        return

    percentiles = np.percentile(values, [0, 10, 25, 50, 75, 90, 95, 99, 100])

    print(f"\n{name} (n={len(values):,})")
    print("  min / p10 / p25 / median / p75 / p90 / p95 / p99 / max")
    print("  " + " / ".join(f"{v:.3f}" for v in percentiles))


def main():
    print("Loading camera poses...")
    centers = load_camera_centers(IMAGES_FILE)
    print(f"Loaded {len(centers)} camera centers.")

    print("Loading 3D points...")
    points = load_points(POINTS_FILE)
    print(f"Loaded {len(points):,} 3D points.")

    angles = []
    errors = []
    tracks = []
    records = []

    print("Calculating maximum triangulation angles...")

    for point_id, (xyz, error, image_ids) in points.items():
        angle = calculate_max_angle(xyz, image_ids, centers)

        if not np.isfinite(angle):
            continue

        angles.append(angle)
        errors.append(error)
        tracks.append(len(image_ids))
        records.append((point_id, angle, error, len(image_ids), xyz))

    angles = np.array(angles)
    errors = np.array(errors)
    tracks = np.array(tracks)

    print("\n========== OVERALL STATISTICS ==========")
    describe("Maximum triangulation angle (degrees)", angles)
    describe("Reprojection error (pixels)", errors)
    describe("Track length (images)", tracks)

    print("\n========== ANGLE THRESHOLDS ==========")
    for threshold in [0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 20]:
        count = np.sum(angles < threshold)
        print(
            f"Below {threshold:5.2f} degrees: "
            f"{count:6,} points ({100*count/len(angles):5.2f}%)"
        )

    print("\n========== ANGLE VS REPROJECTION ERROR ==========")
    bins = [
        (0, 0.5),
        (0.5, 1),
        (1, 2),
        (2, 5),
        (5, 10),
        (10, 20),
        (20, 180),
    ]

    for low, high in bins:
        mask = (angles >= low) & (angles < high)
        if np.any(mask):
            print(
                f"{low:5.1f}-{high:5.1f} degrees: "
                f"{mask.sum():6,} points | "
                f"median error {np.median(errors[mask]):.3f}px | "
                f"median track {np.median(tracks[mask]):.0f}"
            )

    print("\n========== LOW-ANGLE POINTS ==========")
    print("Showing up to 20 points with the weakest triangulation:")
    for point_id, angle, error, track, xyz in sorted(
        records, key=lambda x: x[1]
    )[:20]:
        print(
            f"ID {point_id:8d} | angle {angle:7.3f} deg | "
            f"error {error:6.3f}px | track {track:3d} | "
            f"XYZ {xyz}"
        )

    print("\n========== CORRELATIONS ==========")
    print(
        "Angle vs reprojection error: "
        f"{np.corrcoef(angles, errors)[0, 1]:.4f}"
    )
    print(
        "Angle vs track length: "
        f"{np.corrcoef(angles, tracks)[0, 1]:.4f}"
    )


if __name__ == "__main__":
    main()
