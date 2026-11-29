#!/usr/bin/env python3

import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import pycolmap

sys.path.insert(0, str(Path.cwd() / "hloc"))
from hloc import localize_sfm


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
OUTPUT = DATA / "hloc"

REFERENCE_SFM = DATA / "reconstruction_superpoint"

QUERIES = OUTPUT / "queries_with_intrinsics.txt"
RETRIEVAL = OUTPUT / "pairs_top20.txt"
FEATURES = OUTPUT / "query_superpoint.h5"
MATCHES = OUTPUT / "matches_superpoint_lightglue.h5"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ransac-thresh", type=float, default=12.0)
    args = parser.parse_args()

    required = [
        REFERENCE_SFM / "cameras.bin",
        REFERENCE_SFM / "images.bin",
        REFERENCE_SFM / "points3D.bin",
        QUERIES,
        RETRIEVAL,
        FEATURES,
        MATCHES,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    print("=" * 70)
    print("SUPERPOINT MAP LOCALIZATION")
    print("=" * 70)

    reconstruction = pycolmap.Reconstruction(str(REFERENCE_SFM))

    print(f"Reference reconstruction: {REFERENCE_SFM}")
    print(f"Registered reference images: {len(reconstruction.images)}")
    print(f"Reference 3D points: {reconstruction.num_points3D()}")
    print(f"Query feature file: {FEATURES}")
    print(f"Matches: {MATCHES}")
    print(f"Retrieval pairs: {RETRIEVAL}")

    results = OUTPUT / "localization_superpoint_results.txt"

    print(f"\nRunning localization with RANSAC threshold {args.ransac_thresh}px")

    localize_sfm.main(
        REFERENCE_SFM,
        QUERIES,
        RETRIEVAL,
        FEATURES,
        MATCHES,
        results,
        ransac_thresh=args.ransac_thresh,
        covisibility_clustering=True,
    )

    logs_path = Path(str(results) + "_logs.pkl")

    with logs_path.open("rb") as f:
        logs = pickle.load(f)

    rows = []

    for line in QUERIES.read_text().splitlines():
        if not line.strip():
            continue

        name = line.split()[0]
        entry = logs["loc"].get(name)

        localized = False
        inliers = 0
        num_matches = 0
        best_cluster = None

        if entry is not None:
            best_cluster = entry.get("best_cluster")

            if best_cluster is not None:
                cluster_log = entry["log_clusters"][best_cluster]
                pnp = cluster_log["PnP_ret"]

                if pnp is not None:
                    localized = True
                    inliers = int(pnp["num_inliers"])

                num_matches = int(cluster_log["num_matches"])

        rows.append({
            "image": name,
            "localized": localized,
            "num_inliers": inliers,
            "num_matches": num_matches,
            "inlier_ratio": (
                inliers / num_matches if num_matches else 0.0
            ),
            "best_cluster": best_cluster,
        })

    summary_path = OUTPUT / "localization_superpoint_summary.csv"

    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    successes = sum(row["localized"] for row in rows)
    inliers = [
        row["num_inliers"] for row in rows if row["localized"]
    ]

    print("\n" + "=" * 70)
    print("LOCALIZATION SUMMARY")
    print("=" * 70)
    print(f"Queries: {len(rows)}")
    print(f"Successfully localized: {successes}/{len(rows)}")
    print(f"Localization rate: {100 * successes / len(rows):.2f}%")

    if inliers:
        print(f"Inliers median: {np.median(inliers):.1f}")
        print(f"Inliers minimum: {np.min(inliers)}")
        print(f"Inliers maximum: {np.max(inliers)}")

    print(f"\nPose results: {results}")
    print(f"Logs: {logs_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
