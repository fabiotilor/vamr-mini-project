#!/usr/bin/env python3
"""Audit sequence-independent hybrid initialization from fresh map artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import pycolmap
import h5py
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "hloc"))
from hloc.utils.io import find_pair

from audit_hybrid_v2_map import (find_initial_pair_log, load_and_verify_isolation_snapshot,
                                 open_database_without_mutation,
                                 two_view_geometry_configuration_name)


def audit_hybrid_auto_map(run_root: Path, output: Path | None = None) -> dict:
    run_root = run_root.resolve()
    metadata = json.loads((run_root / "run_metadata.json").read_text())
    config = metadata["config"]
    if config.get("initial_pair_strategy") != "automatic_verified_geometry":
        raise RuntimeError("Run config does not select automatic verified-geometry initialization")
    selection = json.loads((run_root / "map/initialization_selection.json").read_text())
    record = json.loads((run_root / "map/initialization_options.json").read_text())
    if (selection.get("baseline_results_used") is not False
            or selection.get("baseline_matches_or_geometry_used") is not False
            or selection.get("selection_source") != "hybrid_candidate_graph_and_fresh_verified_database"):
        raise RuntimeError("Automatic initialization provenance claims exhaustive-baseline input")
    names = tuple(selection.get("selected_pair", {}).get("image_names", []))
    if len(names) != 2 or names[0] == names[1]:
        raise RuntimeError("Automatic initialization did not record a distinct image pair")
    pair_rows = [tuple(line.split()) for line in
                 (run_root / "map/map_pairs.txt").read_text().splitlines() if line.strip()]
    reference_names = [row["image"] for row in csv.DictReader(
        (run_root / "reference_selection.csv").open())]
    refs = set(reference_names)
    order = {name: index for index, name in enumerate(reference_names)}
    canonical = tuple(names) if order.get(names[0], -1) < order.get(names[1], -1) else tuple(names[::-1])
    if canonical not in set(pair_rows) or not set(names) <= refs:
        raise RuntimeError("Selected automatic initialization pair is absent from the hybrid graph")
    if len(pair_rows) != len(set(pair_rows)) or any(order.get(a, -1) >= order.get(b, -1) for a, b in pair_rows):
        raise RuntimeError("Hybrid candidate graph contains duplicate or noncanonical pair rows")
    pair_stats = json.loads((run_root / "map/pair_generation_statistics.json").read_text())
    possible = len(reference_names) * (len(reference_names) - 1) // 2
    reduction = 100.0 * (1.0 - len(pair_rows) / possible) if possible else 0.0
    if (pair_stats.get("final_unique_pairs") != len(pair_rows)
            or pair_stats.get("exhaustive_possible_pairs") != possible
            or not np.isclose(pair_stats.get("candidate_reduction_percent", -1), reduction, atol=1e-9)
            or selection.get("candidate_count") != len(pair_rows)):
        raise RuntimeError("Automatic initialization pair count/reduction disagrees with saved pair graph")
    feature_path = run_root / "map/map_superpoint.h5"
    matches_path = run_root / "map/map_matches_lightglue.h5"
    with h5py.File(feature_path, "r") as features, h5py.File(matches_path, "r") as matches:
        key, reverse = find_pair(matches, *names)
        if key not in matches or "matches0" not in matches[key]:
            raise RuntimeError("Selected pair lacks its LightGlue matches group")
        match0 = matches[key]["matches0"][:]
        valid = np.flatnonzero(match0 >= 0)
        if not len(valid):
            raise RuntimeError("Selected pair has no actual LightGlue matches")
        if reverse:
            indices = np.column_stack((match0[valid], valid))
            bounds = (features[names[0]]["keypoints"].shape[0],
                      features[names[1]]["keypoints"].shape[0])
        else:
            indices = np.column_stack((valid, match0[valid]))
            bounds = (features[names[0]]["keypoints"].shape[0],
                      features[names[1]]["keypoints"].shape[0])
        if (indices[:, 0].max() >= bounds[0] or indices[:, 1].max() >= bounds[1]
                or len(np.unique(indices, axis=0)) != len(indices)):
            raise RuntimeError("Selected LightGlue match indices are invalid for saved SuperPoint features")
        lightglue_pair_set = {tuple(map(int, row)) for row in indices}
    attempts = selection.get("attempts", [])
    ranked_candidates = selection.get("ranked_candidates", [])
    if (not attempts or not attempts[-1].get("success")
            or attempts[-1].get("image_names") != list(names)
            or selection.get("selected_rank") != len(attempts)
            or len(attempts) > len(ranked_candidates)
            or [attempt.get("rank") for attempt in attempts] != list(range(1, len(attempts) + 1))
            or any(attempt.get("image_names") != ranked_candidates[index].get("image_names")
                   for index, attempt in enumerate(attempts))
            or any(attempt.get("success") for attempt in attempts[:-1])):
        raise RuntimeError("Initialization fallback record does not end with the selected successful pair")
    ids = record.get("database_image_ids", {})
    options = record.get("pipeline_options", {})
    database_path = run_root / "map/reconstruction/database.db"
    with open_database_without_mutation(database_path) as database:
        by_name = {image.name: int(image.image_id) for image in database.read_all_images()}
        if not set(names) <= set(by_name) or {name: by_name[name] for name in names} != ids:
            raise RuntimeError("Initialization filename-to-database-ID mapping is invalid")
        geometry = database.read_two_view_geometry(ids[names[0]], ids[names[1]])
        inliers = len(geometry.inlier_matches)
        fresh_verified_pairs = {tuple(map(int, row)) for row in np.asarray(geometry.inlier_matches)}
        geometry_name = two_view_geometry_configuration_name(geometry.config)
    if not fresh_verified_pairs <= lightglue_pair_set:
        raise RuntimeError("Fresh COLMAP verified geometry contains correspondences absent from LightGlue matches")
    expected_mapper = {"num_threads": 8, "min_num_matches": 15,
        "multiple_models": False, "max_num_models": 1,
        "random_seed": int(config.get("mapper_seed", 42)),
        "ba_refine_focal_length": False, "ba_refine_principal_point": False,
        "ba_refine_extra_params": False}
    if (record.get("option_container") != "pycolmap.IncrementalPipelineOptions"
            or record.get("database_created_fresh_and_pair_reverified") is not True
            or record.get("initial_pair", {}).get("database_image_ids") != ids
            or options.get("init_image_id1") != ids[names[0]]
            or options.get("init_image_id2") != ids[names[1]]
            or any(options.get(key) != value for key, value in expected_mapper.items())
            or geometry_name != "CALIBRATED"
            or inliers < int(options.get("mapper_init_min_num_inliers", 100))):
        raise RuntimeError("Selected pair's fresh COLMAP geometry or initialization options are invalid")
    if int(options.get("mapper_init_min_num_inliers", -1)) != int(
            pycolmap.IncrementalMapperOptions().init_min_num_inliers):
        raise RuntimeError("Saved initialization threshold differs from active PyCOLMAP default")
    selected_quality = selection.get("selected_pair", {})
    if (selected_quality.get("image_names") != list(names)
            or selected_quality.get("verified_inliers") != inliers
            or selected_quality.get("raw_lightglue_matches") != len(valid)):
        raise RuntimeError("Selected pair quality record disagrees with fresh matches or database geometry")
    if inliers < int(options.get("mapper_init_min_num_inliers", 0)):
        raise RuntimeError("Freshly verified initialization geometry is below COLMAP's configured threshold")

    log_rows = []
    pattern = re.compile(r"Registering initial image pair #(\d+) and #(\d+)")
    for path in (run_root / "map/reconstruction").glob("colmap.LOG.*"):
        for line in path.read_text(errors="replace").splitlines():
            found = pattern.search(line)
            if found:
                log_rows.append((int(found.group(1)), int(found.group(2)), str(path)))
    expected_ids = (ids[names[0]], ids[names[1]])
    logged = find_initial_pair_log(log_rows, expected_ids)
    if logged is None:
        raise RuntimeError("COLMAP log does not show the automatically selected initial pair")
    rec = pycolmap.Reconstruction(str(run_root / "map/reconstruction"))
    registered = {image.name for image in rec.images.values()}
    if not set(names) <= registered:
        raise RuntimeError("One or both automatically selected initial images are absent from the map")
    stats = json.loads((run_root / "map/map_statistics.json").read_text())
    if (stats.get("registered_reference_images") != len(registered)
            or stats.get("points3D") != rec.num_points3D()):
        raise RuntimeError("Map statistics disagree with the reconstruction")
    map_quality = stats.get("map_quality")
    if not isinstance(map_quality, dict):
        raise RuntimeError("Map statistics omit COLMAP reconstruction quality metrics")
    track_lengths = [int(point.track.length()) for point in rec.points3D.values()]
    point_errors = [float(point.error) for point in rec.points3D.values()
                    if point.has_error() and np.isfinite(float(point.error))]
    actual_quality = {"observations": int(rec.compute_num_observations()),
        "mean_track_length": float(rec.compute_mean_track_length()),
        "mean_observations_per_registered_image": float(rec.compute_mean_observations_per_reg_image()),
        "mean_reprojection_error_px": float(rec.compute_mean_reprojection_error()),
        "track_length_min_median_p95_max": ([int(min(track_lengths)), float(np.median(track_lengths)),
            float(np.percentile(track_lengths, 95)), int(max(track_lengths))] if track_lengths else []),
        "point_reprojection_error_px_median_p95": ([float(np.median(point_errors)),
            float(np.percentile(point_errors, 95))] if point_errors else [])}
    if (map_quality.get("observations") != actual_quality["observations"]
            or any(not np.isclose(map_quality.get(key, float("nan")), actual_quality[key], rtol=1e-8, atol=1e-8)
                   for key in ("mean_track_length", "mean_observations_per_registered_image",
                               "mean_reprojection_error_px"))
            or map_quality.get("track_length_min_median_p95_max") != actual_quality["track_length_min_median_p95_max"]
            or not np.allclose(map_quality.get("point_reprojection_error_px_median_p95", []),
                               actual_quality["point_reprojection_error_px_median_p95"], rtol=1e-8, atol=1e-8)):
        raise RuntimeError("Saved map-quality statistics disagree with the COLMAP reconstruction")
    minimum = int(config.get("map_min_registered_images", 30))
    if (len(registered) < minimum or rec.num_points3D() == 0
            or stats.get("minimum_registered_images") != minimum
            or stats.get("minimum_registration_passed") is not True):
        raise RuntimeError("Automatic-initialized map fails minimum registration/points")
    protected = load_and_verify_isolation_snapshot(run_root / "isolation_snapshot.json",
        config.get("isolation_roots", {}), run_root)
    report = {"status": "passed", "initialization_strategy": "automatic_verified_geometry",
        "selected_pair": {"image_names": list(names), "database_image_ids": ids,
            "geometry_configuration": geometry_name, "verified_inliers": inliers,
            "lightglue_matches": len(valid), "quality_metrics": selection["selected_pair"],
            "colmap_log": logged[2]},
        "ranked_candidate_count": selection.get("eligible_candidate_count"),
        "candidate_pairs": len(pair_rows), "exhaustive_possible_pairs": possible,
        "candidate_reduction_percent": reduction,
        "attempts": attempts, "baseline_results_used": False,
        "baseline_matches_or_geometry_used": False,
        "registered_reference_images": len(registered), "reference_count": len(refs),
        "registered_percentage": 100.0 * len(registered) / len(refs),
        "points3D": rec.num_points3D(), "minimum_registration_passed": True,
        "map_quality": actual_quality,
        "protected_runs_unchanged": protected}
    output = output or run_root / "map/hybrid_auto_initialization_audit.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_hybrid_auto_map(args.run_root, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
