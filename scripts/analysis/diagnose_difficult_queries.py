import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pycolmap

from evaluate_deduplicated_pnp import (
    build_candidates,
    select_correspondences,
    make_estimation_options,
)

ROOT = Path("data/01_peanuts_light")
MAP = ROOT / "reconstruction_superpoint"
LOGS = ROOT / "hloc/localization_superpoint_results.txt_logs.pkl"

TARGETS = [
    "frame_0000001527.png",
    "frame_0000001587.png",
]

with LOGS.open("rb") as f:
    logs = pickle.load(f)

reconstruction = pycolmap.Reconstruction(str(MAP))
options = make_estimation_options()

for name in TARGETS:
    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)

    entry = logs["loc"][name]
    cluster = entry["log_clusters"][entry["best_cluster"]]

    candidates, keypoint_xy = build_candidates(cluster)

    points2D, points3D, support, tied = select_correspondences(
        candidates,
        keypoint_xy,
        reconstruction,
        min_support=1,
    )

    ret = pycolmap.estimate_and_refine_absolute_pose(
        points2D,
        points3D,
        cluster["PnP_ret"]["camera"],
        estimation_options=options,
    )

    print(f"Candidate query keypoints: {len(candidates)}")
    print(f"Selected correspondences: {len(points2D)}")
    print(f"Rejected ties: {tied}")
    print(f"Candidates with support >= 2: {np.sum(support >= 2)}")

    if ret is None:
        print("PnP FAILED")
        continue

    mask = np.asarray(ret["inlier_mask"], dtype=bool)
    inlier_2D = points2D[mask]
    inlier_3D = points3D[mask]
    inlier_support = support[mask]

    print(f"\nPnP inliers: {mask.sum()}")
    print(f"Inlier ratio: {mask.mean():.3f}")
    print(f"Unique inlier 2D points: {len(np.unique(inlier_2D, axis=0))}")
    print(f"Inliers with support >= 2: {np.sum(inlier_support >= 2)}")

    if len(inlier_2D) == 0:
        continue

    print("\n2D inlier distribution:")
    print("  X range:", np.round(
        [inlier_2D[:, 0].min(), inlier_2D[:, 0].max()], 2
    ))
    print("  Y range:", np.round(
        [inlier_2D[:, 1].min(), inlier_2D[:, 1].max()], 2
    ))
    print("  XY std:", np.round(inlier_2D.std(axis=0), 2))

    centered_3D = inlier_3D - inlier_3D.mean(axis=0)
    singular_values = np.linalg.svd(
        centered_3D, compute_uv=False
    )

    print("\n3D inlier distribution:")
    print("  XYZ range:")
    print(np.round(
        np.column_stack([
            inlier_3D.min(axis=0),
            inlier_3D.max(axis=0),
        ]),
        3,
    ))
    print("  Singular values:", np.round(singular_values, 4))

    print("\nReference support distribution:")
    unique, counts = np.unique(inlier_support, return_counts=True)
    for value, count in zip(unique, counts):
        print(f"  {value} reference image(s): {count} inliers")

    pose = ret["cam_from_world"]
    print("\nEstimated camera centre in map coordinates:")
    print(np.round(
        -pose.rotation.matrix().T @ np.asarray(pose.translation),
        5,
    ))

    print("Estimated rotation matrix (camera-to-world):")
    print(np.round(pose.rotation.matrix().T, 5))

