#!/usr/bin/env python3

import sys
import csv
import pickle
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "hloc"))

import pycolmap
from hloc import localize_sfm


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
OUTPUT = DATA / "hloc"

REFERENCE_SFM = DATA / "reconstruction/calibrated/sparse/1"

QUERIES = OUTPUT / "queries_with_intrinsics.txt"
RETRIEVAL = OUTPUT / "pairs_top20.txt"
FEATURES = OUTPUT / "query_superpoint.h5"
MATCHES = OUTPUT / "matches_superpoint_lightglue.h5"

THRESHOLDS = [12, 6, 4]


def main():
    required = [
        REFERENCE_SFM,
        QUERIES,
        RETRIEVAL,
        FEATURES,
        MATCHES,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    print("Loading reference reconstruction...")
    reconstruction = pycolmap.Reconstruction(REFERENCE_SFM)

    print(f"Reference images: {len(reconstruction.images)}")
    print(f"Queries: {sum(1 for _ in open(QUERIES))}")
    print(f"Retrieval pairs file: {RETRIEVAL}")
    print(f"Local features: {FEATURES}")
    print(f"Matches: {MATCHES}")

    for threshold in THRESHOLDS:
        results = OUTPUT / f"localization_ransac_{threshold}px.txt"
        logs_path = Path(str(results) + "_logs.pkl")
        summary_path = OUTPUT / f"localization_ransac_{threshold}px.csv"

        print("\n" + "=" * 70)
        print(f"Running PnP with RANSAC threshold = {threshold} px")
        print("=" * 70)

        localize_sfm.main(
            reconstruction,
            QUERIES,
            RETRIEVAL,
            FEATURES,
            MATCHES,
            results,
            ransac_thresh=threshold,
            covisibility_clustering=True,
        )

        with open(logs_path, "rb") as f:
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

        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        successes = sum(row["localized"] for row in rows)
        total_inliers = sum(row["num_inliers"] for row in rows)

        print(f"\nResults: {results}")
        print(f"Logs: {logs_path}")
        print(f"Summary: {summary_path}")
        print(f"Localized: {successes}/{len(rows)}")
        print(f"Total PnP inliers: {total_inliers}")

        print("\nPer-query inliers:")
        for row in rows:
            print(
                f"{row['image']}: "
                f"{row['num_inliers']}/{row['num_matches']} "
                f"({'OK' if row['localized'] else 'FAILED'})"
            )

    print("\nAll PnP experiments completed.")


if __name__ == "__main__":
    main()
