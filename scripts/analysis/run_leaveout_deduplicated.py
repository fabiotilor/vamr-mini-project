#!/usr/bin/env python3

import pickle
from pathlib import Path

import numpy as np

import run_leaveout_localization as runner


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = runner.EXPERIMENT_ROOT

OUTPUT_NAME = "deduplicated_retrieval"


def deduplicate_retrieval(source, destination, query_names, retained_names):
    """
    Remove repeated query-reference pairs while preserving their
    original order and the first occurrence of each pair.
    """

    query_set = set(query_names)
    retained_set = set(retained_names)

    seen = set()
    output_lines = []

    original_count = 0
    duplicate_count = 0

    for line in source.read_text().splitlines():
        fields = line.split()

        if len(fields) < 2:
            continue

        query, reference = fields[:2]

        if query not in query_set:
            raise RuntimeError(
                f"Unexpected query in retrieval file: {query}"
            )

        if reference not in retained_set:
            raise RuntimeError(
                f"Reference is not in retained map: {reference}"
            )

        original_count += 1
        pair = (query, reference)

        if pair in seen:
            duplicate_count += 1
            continue

        seen.add(pair)
        output_lines.append(line)

    counts = {name: 0 for name in query_names}

    for query, reference in seen:
        counts[query] += 1

    missing = [
        name for name, count in counts.items()
        if count == 0
    ]

    if missing:
        raise RuntimeError(
            f"Queries without retained references: {missing}"
        )

    destination.write_text(
        "\n".join(output_lines) + "\n"
    )

    print(f"Original retrieval entries: {original_count}")
    print(f"Duplicate entries removed:  {duplicate_count}")
    print(f"Unique retrieval entries:   {len(output_lines)}")
    print(
        "Unique references per query: "
        f"min={min(counts.values())}, "
        f"median={np.median(list(counts.values())):.1f}, "
        f"max={max(counts.values())}"
    )

    return counts


def main():
    print("Loading ground truth...")

    rgb_ts = np.loadtxt(
        runner.RGB_TIMESTAMPS,
        dtype=np.int64,
    ) / 1e6

    gt = np.loadtxt(
        runner.GROUND_TRUTH,
        comments="#",
    )

    gt_ts = gt[:, 0]
    gt_positions = gt[:, 1:4]
    gt_rotations = runner.Rotation.from_quat(gt[:, 4:8])

    for label in runner.EXPERIMENTS:
        print("\n" + "=" * 75)
        print(f"DEDUPLICATED EXPERIMENT: {label}")
        print("=" * 75)

        original_dir = EXPERIMENT_ROOT / label
        output_dir = original_dir / OUTPUT_NAME

        map_dir = original_dir / "reconstruction"
        heldout_file = original_dir / "heldout_images.txt"
        retained_file = original_dir / "retained_images.txt"
        original_retrieval = original_dir / "query_pairs.txt"

        for path in [
            map_dir / "cameras.bin",
            map_dir / "images.bin",
            map_dir / "points3D.bin",
            heldout_file,
            retained_file,
            original_retrieval,
        ]:
            if not path.exists():
                raise FileNotFoundError(path)

        # Never overwrite an earlier experiment.
        if output_dir.exists():
            raise FileExistsError(
                f"Output directory already exists: {output_dir}\n"
                "Move or rename it before rerunning."
            )

        query_names = runner.read_query_names(heldout_file)
        retained_names = runner.read_query_names(retained_file)

        output_dir.mkdir(parents=True)

        # Reuse the exact same map without copying or modifying it.
        (output_dir / "reconstruction").symlink_to(
            map_dir.resolve(),
            target_is_directory=True,
        )

        retrieval = output_dir / "query_pairs.txt"

        print("\nDeduplicating retrieval file...")

        deduplicate_retrieval(
            original_retrieval,
            retrieval,
            query_names,
            retained_names,
        )

        query_file = output_dir / "queries_with_intrinsics.txt"

        runner.create_query_file(
            query_names,
            query_file,
        )

        results_path = output_dir / "localization_results.txt"
        logs_path = Path(str(results_path) + "_logs.pkl")
        summary_path = output_dir / "localization_summary.csv"

        print("\nLoading existing map...")

        import pycolmap

        reconstruction = pycolmap.Reconstruction(
            str(output_dir / "reconstruction")
        )

        print(f"Registered reference images: {len(reconstruction.images)}")
        print(f"Reference 3D points: {reconstruction.num_points3D()}")

        print(
            f"\nRunning HLoc localization "
            f"(RANSAC threshold {runner.RANSAC_THRESHOLD}px)..."
        )

        runner.localize_sfm.main(
            output_dir / "reconstruction",
            query_file,
            retrieval,
            runner.FEATURES,
            runner.MATCHES,
            results_path,
            ransac_thresh=runner.RANSAC_THRESHOLD,
            covisibility_clustering=True,
        )

        if not logs_path.exists():
            raise RuntimeError(
                f"HLoc did not produce expected logs: {logs_path}"
            )

        with logs_path.open("rb") as f:
            logs = pickle.load(f)

        summary_rows = runner.create_summary(
            logs,
            query_names,
            summary_path,
        )

        successes = sum(
            row["localized"] for row in summary_rows
        )

        print("\nLocalization summary:")
        print(f"  Queries: {len(query_names)}")
        print(f"  Successful PnP: {successes}/{len(query_names)}")
        print(
            f"  Localization rate: "
            f"{100 * successes / len(query_names):.2f}%"
        )

        runner.evaluate_experiment(
            output_dir,
            query_names,
            summary_rows,
            rgb_ts,
            gt_ts,
            gt_positions,
            gt_rotations,
        )

        print("\nOutput files:")
        print(f"  {results_path}")
        print(f"  {logs_path}")
        print(f"  {summary_path}")
        print(f"  {output_dir / 'localization_pose_errors.csv'}")

    print("\nAll deduplicated experiments completed.")


if __name__ == "__main__":
    main()
