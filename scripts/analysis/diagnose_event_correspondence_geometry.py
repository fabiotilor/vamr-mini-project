import pickle
import numpy as np
import pycolmap
from pathlib import Path

ROOT = Path("data/01_peanuts_light")
OUTPUT = ROOT / "event_feature_test/localization_common"

rec = pycolmap.Reconstruction(
    str(ROOT / "reconstruction_superpoint_common")
)

with open(OUTPUT / "event_localization_results.txt_logs.pkl", "rb") as f:
    logs = pickle.load(f)

def image_coverage(points, width=640, height=480, grid=4):
    points = np.asarray(points, dtype=np.float64)

    if len(points) == 0:
        return "none"

    cells_x = np.clip(
        (points[:, 0] / width * grid).astype(int), 0, grid - 1
    )
    cells_y = np.clip(
        (points[:, 1] / height * grid).astype(int), 0, grid - 1
    )

    occupied = len(set(zip(cells_x, cells_y)))

    return (
        f"x={points[:, 0].min():.1f}..{points[:, 0].max():.1f}, "
        f"y={points[:, 1].min():.1f}..{points[:, 1].max():.1f}, "
        f"std=({points[:, 0].std():.1f},"
        f"{points[:, 1].std():.1f}), "
        f"grid={occupied}/{grid*grid}"
    )

for name, entry in logs["loc"].items():
    cluster = entry["log_clusters"][entry["best_cluster"]]

    kp = np.asarray(
        cluster["keypoints_query"], dtype=np.float64
    )
    ids = np.asarray(
        cluster["points3D_ids"], dtype=np.uint64
    )
    mask = np.asarray(
        cluster["PnP_ret"]["inlier_mask"], dtype=bool
    )

    assert len(kp) == len(ids) == len(mask)

    xyz = np.asarray([
        rec.points3D[int(pid)].xyz for pid in ids
    ], dtype=np.float64)

    inlier_xyz = xyz[mask]
    unique_ids = np.unique(ids)
    unique_inlier_ids = np.unique(ids[mask])

    # PCA-based spatial distribution diagnostic.
    centered = inlier_xyz - inlier_xyz.mean(axis=0)
    eigenvalues = np.linalg.eigvalsh(
        centered.T @ centered / max(len(centered), 1)
    )
    eigenvalues = np.maximum(eigenvalues, 0)
    eigenvalues = np.sort(eigenvalues)[::-1]

    planarity = (
        eigenvalues[2] / eigenvalues[0]
        if eigenvalues[0] > 0 else np.nan
    )

    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)
    print(f"Raw reference-image matches: {cluster['num_matches']}")
    print(f"PnP correspondences:         {len(kp)}")
    print(f"Unique 3D points:            {len(unique_ids)}")
    print(f"PnP inliers:                 {mask.sum()}")
    print(f"Unique inlier 3D points:     {len(unique_inlier_ids)}")
    print(f"Inlier ratio:                {mask.mean():.4f}")

    print("\n2D image coverage:")
    print("  All:    ", image_coverage(kp))
    print("  Inliers:", image_coverage(kp[mask]))

    print("\n3D inlier distribution:")
    print("  Extent (map units):", np.round(np.ptp(inlier_xyz, axis=0), 4))
    print("  PCA eigenvalues:   ", np.round(eigenvalues, 8))
    print(f"  Planarity ratio:    {planarity:.6f}")

