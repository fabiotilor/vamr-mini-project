#!/usr/bin/env python3

from pathlib import Path

import cv2
import h5py
import numpy as np

from hloc.utils.parsers import names_to_pair


ROOT = Path("data/01_peanuts_light/event_feature_test")

FEATURES = ROOT / "features.h5"
MATCHES = ROOT / "matches.h5"

# Camera 0: RGB
K0 = np.array([
    [766.536025127154, 0.0, 291.0503512057777],
    [0.0, 767.5749459126396, 227.4060484950132],
    [0.0, 0.0, 1.0],
])

D0 = np.array([
    -0.36965913545735024,
    0.17414034009883844,
    0.003915245015812422,
    0.003666687416655559,
])

# Camera 1: Event
K1 = np.array([
    [560.8520948927032, 0.0, 313.00733235019237],
    [0.0, 560.6295819972383, 217.32858679842997],
    [0.0, 0.0, 1.0],
])

D1 = np.array([
    -0.09776467241921379,
    0.2143738428636279,
    -0.004710710105172864,
    -0.004215916089401789,
])

# T_cam1_cam0: transforms RGB-camera coordinates into event-camera coordinates.
R = np.array([
    [0.9998964430808897, -0.0020335804041023736, -0.014246672065022661],
    [0.001703024953250547, 0.9997299470300024, -0.023176123864880376],
    [0.014289955220253567, 0.02314946137886846, 0.9996298813149167],
])

t = np.array([
    -0.00011238613157578769,
    -0.0005981481496958399,
    -0.004416681577516066,
])

# Essential matrix for x_event.T @ E @ x_RGB = 0.
tx = np.array([
    [0.0, -t[2], t[1]],
    [t[2], 0.0, -t[0]],
    [-t[1], t[0], 0.0],
])

E = tx @ R

FOCAL_EQUIV = np.sqrt(
    np.sqrt(K0[0, 0] * K0[1, 1])
    * np.sqrt(K1[0, 0] * K1[1, 1])
)


def calibrated_errors(rgb_points, event_points):
    """Return calibrated Sampson errors in approximate pixel units."""

    rgb_norm = cv2.undistortPoints(
        rgb_points.reshape(-1, 1, 2).astype(np.float64),
        K0,
        D0,
    ).reshape(-1, 2)

    event_norm = cv2.undistortPoints(
        event_points.reshape(-1, 1, 2).astype(np.float64),
        K1,
        D1,
    ).reshape(-1, 2)

    p = np.column_stack([rgb_norm, np.ones(len(rgb_norm))])
    q = np.column_stack([event_norm, np.ones(len(event_norm))])

    Ep = (E @ p.T).T
    Etq = (E.T @ q.T).T

    numerator = np.sum(q * Ep, axis=1) ** 2

    denominator = (
        Ep[:, 0] ** 2
        + Ep[:, 1] ** 2
        + Etq[:, 0] ** 2
        + Etq[:, 1] ** 2
    )

    errors_normalized = np.sqrt(
        numerator / np.maximum(denominator, 1e-15)
    )

    return errors_normalized * FOCAL_EQUIV


def main():
    print("Calibrated RGB-to-event epipolar evaluation")
    print("=" * 76)
    print(f"Baseline: {np.linalg.norm(t) * 1000:.3f} mm")
    print(f"Equivalent focal length: {FOCAL_EQUIV:.1f} px")

    pairs = [
        ("rgb_0500.png", "count_0500.png"),
        ("rgb_0500.png", "time_0500.png"),
        ("rgb_1770.png", "count_1770.png"),
        ("rgb_1770.png", "time_1770.png"),
    ]

    with h5py.File(FEATURES, "r") as features, \
         h5py.File(MATCHES, "r") as matches:

        for rgb_name, event_name in pairs:
            pair_key = names_to_pair(rgb_name, event_name)

            match_indices = matches[pair_key]["matches0"][:]
            valid = match_indices >= 0

            idx_rgb = np.where(valid)[0]
            idx_event = match_indices[valid]

            rgb_points = features[rgb_name]["keypoints"][:][idx_rgb]
            event_points = features[event_name]["keypoints"][:][idx_event]

            errors = calibrated_errors(rgb_points, event_points)

            print(f"\n{rgb_name} -> {event_name}")
            print(f"  LightGlue matches: {len(errors)}")

            if len(errors) == 0:
                continue

            print(f"  Median calibrated error: {np.median(errors):.2f} px")
            print(f"  P90 calibrated error:    {np.percentile(errors, 90):.2f} px")
            print(f"  P95 calibrated error:    {np.percentile(errors, 95):.2f} px")

            for threshold in [1.0, 2.0, 3.0, 5.0, 10.0]:
                inliers = int(np.count_nonzero(errors < threshold))
                ratio = inliers / len(errors)

                print(
                    f"  Inliers < {threshold:4.1f} px: "
                    f"{inliers:4d} ({ratio:.1%})"
                )


if __name__ == "__main__":
    main()
