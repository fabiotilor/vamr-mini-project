#!/usr/bin/env python3
"""Independently validate one completed shared-map WP1/WP2 run."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import sys

import h5py
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "hloc"))
from hloc.utils.io import find_pair

METHODS = ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")
REPRESENTATIONS = {
    "WP1_RGB": ("rgb", None),
    "WP2_count": ("count", "count_"),
    "WP2_time_surface": ("time_surface", "time_"),
    "WP2_E2VID": ("e2vid", "e2vid_"),
}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _scoped_map_statistics(reconstruction, selected_reference_count: int) -> dict:
    """Summarize values directly from the validated saved COLMAP reconstruction."""
    registered = reconstruction.num_reg_images()
    points = reconstruction.num_points3D()
    if selected_reference_count < registered or registered < 1 or points < 1:
        raise ValueError("Cannot report map statistics for an invalid reconstruction cardinality")
    return {
        "input_reference_images": int(selected_reference_count),
        "registered_reference_images": int(registered),
        "points3D": int(points),
        "observations": int(reconstruction.compute_num_observations()),
        "mean_track_length": float(reconstruction.compute_mean_track_length()),
        "mean_reprojection_error_px": float(reconstruction.compute_mean_reprojection_error()),
    }


def _validate_legacy_refresh_target(path: Path, sequence: str) -> dict:
    """Allow replacing only a passed legacy full audit missing scoped map stats."""
    existing = json.loads(path.read_text())
    pair_stats = existing.get("map_pair_generation")
    if (existing.get("status") != "passed"
            or existing.get("audit_scope") != "full_protocol"
            or existing.get("sequence") != sequence
            or "map_statistics" in existing
            or not isinstance(pair_stats, dict)
            or pair_stats.get("strategy") != "exhaustive"
            or not isinstance(pair_stats.get("final_unique_pairs"), int)
            or pair_stats["final_unique_pairs"] < 1
            or existing.get("map_pairs_validated") != pair_stats["final_unique_pairs"]
            or not isinstance(existing.get("registered_reference_count"), int)
            or not isinstance(existing.get("selected_reference_count"), int)
            or not isinstance(existing.get("map_points3D"), int)):
        raise ValueError("Existing output is not the passed legacy full audit missing scoped map statistics")
    return existing


def _parse_pose_lines(lines: list[str], method: str) -> dict[str, np.ndarray]:
    """Parse and validate the saved COLMAP pose lines for one method."""
    pose_rows = {}
    for line in lines:
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 8:
            raise ValueError(f"Malformed pose in {method}: {line}")
        name = fields[0]
        values = np.asarray([float(value) for value in fields[1:]], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite pose values in {method}/{name}")
        qw, qx, qy, qz = values[:4]
        if abs(np.linalg.norm([qw, qx, qy, qz]) - 1) > 1e-6:
            raise ValueError(f"Non-normalized pose quaternion in {method}/{name}")
        Rotation.from_quat([qx, qy, qz, qw])
        if name in pose_rows:
            raise ValueError(f"Duplicate pose row in {method}: {name}")
        pose_rows[name] = values
    return pose_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--prepare-only", action="store_true",
                    help="Audit split, source integrity, calibration, and prepare manifest only")
    ap.add_argument("--refresh-legacy-full-audit", action="store_true",
                    help="Atomically replace only a passed legacy full audit lacking map_statistics")
    args = ap.parse_args()
    root = args.run_root.resolve()
    output = (args.output or (root / "protocol_validation.json")).resolve()
    if args.prepare_only and output.exists():
        raise FileExistsError(f"Preserving existing prepare-split report: {output}")
    if output.exists() and not args.refresh_legacy_full_audit:
        raise FileExistsError(f"Preserving existing protocol report: {output}")
    if args.refresh_legacy_full_audit and not output.is_file():
        raise FileNotFoundError("--refresh-legacy-full-audit requires an existing report file")

    prepared = json.loads((root / "prepared_sequence.json").read_text())
    config = json.loads((root / "run_metadata.json").read_text())["config"]
    if args.refresh_legacy_full_audit:
        _validate_legacy_refresh_target(output, config["sequence"])
    calibration = json.loads((root / "camera_calibration_resolved.json").read_text())
    expected_queries = prepared["query_windows"]
    frames = [int(q["frame"]) for q in expected_queries]
    timestamps = [int(q["timestamp_us"]) for q in expected_queries]
    q_names = [q["query"] for q in expected_queries]
    if len(set(frames)) != len(frames) or len(set(timestamps)) != len(timestamps):
        raise ValueError("Prepared query frames/timestamps are not unique")

    if args.prepare_only:
        if output.exists():
            raise FileExistsError(f"Preserving existing prepare-split report: {output}")
        state = json.loads((root / "stage_state/prepare.json").read_text())
        metadata = json.loads((root / "run_metadata.json").read_text())
        if (state.get("stage") != "prepare" or state.get("config_sha256") != metadata.get("config_sha256")
                or not state.get("outputs")):
            raise ValueError("Missing or mismatched prepare stage manifest")
        for item in state["outputs"]:
            artifact = root / item["path"]
            if not artifact.is_file() or artifact.stat().st_size != item["size_bytes"]:
                raise ValueError(f"Prepare artifact missing or changed: {item['path']}")
        ref_rows = rows(root / "reference_selection.csv")
        ref_names = [row["image"] for row in ref_rows]
        if (config.get("pair_generation", "exhaustive") != "exhaustive"
                or len(q_names) != int(config.get("query_count", 0))
                or len(ref_names) < int(config.get("map_min_registered_images", 30))
                or set(q_names) & set(ref_names)):
            raise ValueError("Prepared exhaustive split has invalid query count, references, or overlap")
        from run_sequence_wp1_wp2 import _eligible_frames, _read_gt, _validate_events
        data_root = Path(config["data_root"])
        rgb_ts = np.loadtxt(data_root / "images_timestamps.txt", dtype=np.int64)
        gt_ts, _, _ = _read_gt(data_root / "stamped_groundtruth.txt")
        _, event_start, event_last = _validate_events(data_root / "events.h5")
        _, event_frames = _eligible_frames(data_root, rgb_ts, gt_ts, event_start, event_last)
        stride = int(config["map_stride"])
        candidates = [i for i in event_frames if i not in set(range(0, len(rgb_ts), stride))]
        picks = np.linspace(0, len(candidates) - 1, int(config["query_count"])).round().astype(int)
        expected_frames = sorted({candidates[i] for i in picks})
        if frames != expected_frames:
            raise ValueError("Prepared 22-query selection does not match deterministic evenly spaced protocol")
        expected_refs = sorted((set(range(0, len(rgb_ts), stride)) &
                                set(np.flatnonzero((rgb_ts >= gt_ts[0]) & (rgb_ts <= gt_ts[-1]))))
                               - set(expected_frames))
        if [int(row["frame"]) for row in ref_rows] != expected_refs:
            raise ValueError("Prepared references do not match deterministic stride-5 protocol")
        source = prepared.get("source_integrity", {})
        import hashlib
        checks = {"camera_calibration_sha256": hashlib.sha256(Path(config["camera_calibration_zip"]).read_bytes()).hexdigest(),
            "events_h5_bytes": (data_root / "events.h5").stat().st_size,
            "rgb_timestamps_sha256": hashlib.sha256((data_root / "images_timestamps.txt").read_bytes()).hexdigest(),
            "groundtruth_sha256": hashlib.sha256((data_root / "stamped_groundtruth.txt").read_bytes()).hexdigest()}
        if source != checks:
            raise ValueError("Prepared split source-integrity hashes do not match configured inputs")
        report = {"status": "passed", "audit_scope": "prepare_split", "sequence": config["sequence"],
            "query_count": len(q_names), "reference_count": len(ref_names),
            "query_timestamps_us": timestamps,
            "deterministic_seed": 42, "selection_rule": "evenly spaced over event/GT-eligible non-reference frames",
            "query_selection_sha256": hashlib.sha256((root / "query_selection.csv").read_bytes()).hexdigest(),
            "reference_selection_sha256": hashlib.sha256((root / "reference_selection.csv").read_bytes()).hexdigest(),
            "camera_calibration": "resolved and source hash verified", "map_stage_started": False}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps(report, indent=2))
        return

    reference_rows = rows(root / "reference_selection.csv")
    names = [r["image"] for r in reference_rows]
    candidate_refs = set(names)
    registered_file = root / "map/registered_reference_images.txt"
    registered_refs = {x.strip() for x in registered_file.read_text().splitlines() if x.strip()}
    rec = pycolmap.Reconstruction(str(root / "map/reconstruction"))
    map_refs = {im.name for im in rec.images.values()}
    if not registered_refs or registered_refs != map_refs:
        raise ValueError("Registered-reference list disagrees with the saved reconstruction")
    if not registered_refs <= candidate_refs:
        raise ValueError("Reconstruction registered an image outside the selected reference list")
    if set(q_names) & candidate_refs or set(q_names) & registered_refs:
        raise ValueError("Held-out RGB query appears in selected/registered map references")
    if rec.num_points3D() < 1:
        raise ValueError("Shared map has no 3D points")

    pair_path = root / "map/map_pairs.txt"
    pair_rows = [tuple(line.split()) for line in pair_path.read_text().splitlines() if line.strip()]
    pair_stats_path = root / "map/pair_generation_statistics.json"
    pair_stats = json.loads(pair_stats_path.read_text()) if pair_stats_path.is_file() else {
        "strategy": "exhaustive", "final_unique_pairs": len(candidate_refs) * (len(candidate_refs) - 1) // 2}
    if (any(len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= candidate_refs for pair in pair_rows)
            or len(pair_rows) != len(set(pair_rows))
            or len(pair_rows) != pair_stats.get("final_unique_pairs")):
        raise ValueError("Map-building pair list has invalid, duplicate, out-of-set, or unexpected pair rows")
    if pair_stats.get("strategy") == "exhaustive":
        expected_exhaustive = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
        if pair_rows != expected_exhaustive:
            raise ValueError("Exhaustive map pair list differs from selected reference order")
    elif pair_stats.get("strategy") == "hybrid":
        if set(q_names) & candidate_refs:
            raise ValueError("Held-out query is in the selected map references")
        order = {name: i for i, name in enumerate(names)}
        expected_order = sorted(pair_rows, key=lambda pair: (order[pair[0]], order[pair[1]]))
        if pair_rows != expected_order or any(order[a] >= order[b] for a, b in pair_rows):
            raise ValueError("Hybrid pairs are not in canonical selected-reference order")
    else:
        raise ValueError(f"Unknown map pair strategy: {pair_stats.get('strategy')}")
    with h5py.File(root / "map/map_matches_lightglue.h5", "r") as map_matches:
        for a, b in pair_rows:
            key, _ = find_pair(map_matches, a, b)
            if key not in map_matches or "matches0" not in map_matches[key]:
                raise ValueError(f"Missing LightGlue match group for map pair {a}, {b}")

    alignment_path = root / "frame_alignment_hypotheses.json"
    alignment = json.loads(alignment_path.read_text()) if alignment_path.is_file() else None
    if alignment and alignment.get("alignment_available") is False and (root / "stage_state/evaluate.json").exists():
        raise ValueError("GT evaluation stage exists despite unavailable reference-only alignment")

    expected_stages = ["prepare", "map", "event_images", "e2vid_images"] + [f"localize_{m}" for m in METHODS]
    stage_integrity = {}
    for stage in expected_stages:
        state_path = root / "stage_state" / f"{stage}.json"
        state = json.loads(state_path.read_text())
        if state.get("stage") != stage or not state.get("outputs"):
            raise ValueError(f"Missing/invalid stage record: {stage}")
        for item in state["outputs"]:
            artifact = root / item["path"]
            if not artifact.is_file() or artifact.stat().st_size != item["size_bytes"]:
                raise ValueError(f"Stage artifact missing/size mismatch: {stage}: {item['path']}")
        stage_integrity[stage] = {"artifact_count": len(state["outputs"]), "size_checks_passed": True}

    method_reports = {}
    common_pair_sets = None
    common_queries = None
    for method in METHODS:
        rows_path = root / "localization" / method / "localization_per_query.csv"
        result_rows = rows(rows_path)
        if len(result_rows) != len(frames):
            raise ValueError(f"{method} has {len(result_rows)} rows for {len(frames)} queries")
        if [int(r["frame"]) for r in result_rows] != frames:
            raise ValueError(f"{method} query frames/order differ from the prepared split")

        camera_params = calibration["cam0_opencv" if method == "WP1_RGB" else "cam1_opencv"]
        subdir, prefix = REPRESENTATIONS[method]
        pose_file = root / "localization" / method / "localization_results.txt"
        pose_rows = _parse_pose_lines(pose_file.read_text().splitlines(), method)

        per_query_pairs = {}
        inliers, runtimes = [], []
        returned_names = set()
        for row in result_rows:
            frame = int(row["frame"])
            rgb_name = f"frame_{frame:010d}.png"
            qname = rgb_name if method == "WP1_RGB" else f"{prefix}{frame:04d}.png"
            if row["query_image"] != qname:
                raise ValueError(f"Unexpected query name in {method}: {row['query_image']} != {qname}")
            qdir = root / "localization" / method / f"query_{frame:010d}"
            pair_lines = [x.split() for x in (qdir / "query_to_map_pairs.txt").read_text().splitlines() if x.strip()]
            if any(len(x) != 2 or x[0] != qname for x in pair_lines):
                raise ValueError(f"Malformed query/reference pair list for {method}/{qname}")
            refs = [x[1] for x in pair_lines]
            expected_candidates = min(10, len(registered_refs))
            if (len(refs) != expected_candidates
                    or len(set(refs)) != len(refs)
                    or not set(refs).issubset(registered_refs)):
                raise ValueError(
                    f"{method}/{qname} must contain exactly {expected_candidates} "
                    "unique NetVLAD candidates from the registered reference set; "
                    f"found {len(refs)} candidates"
                )
            per_query_pairs[frame] = set(refs)

            with h5py.File(qdir / "query_superpoint.h5", "r") as features:
                if qname not in features or "keypoints" not in features[qname] or len(features[qname]["keypoints"]) < 1:
                    raise ValueError(f"Missing/empty query feature group: {method}/{qname}")
            with h5py.File(qdir / "query_to_map_matches.h5", "r") as matches:
                for ref in refs:
                    key, reverse = find_pair(matches, qname, ref)
                    if key not in matches or "matches0" not in matches[key]:
                        raise ValueError(f"Missing saved match group for {method}/{qname}/{ref}")

            camera_fields = (qdir / "query_camera.txt").read_text().split()
            expected_camera = np.asarray(camera_params, dtype=float)
            got_camera = np.asarray([float(v) for v in camera_fields[4:]], dtype=float)
            if (len(camera_fields) != 12 or camera_fields[:4] != [qname, "OPENCV", "640", "480"]
                    or got_camera.shape != expected_camera.shape
                    or not np.allclose(got_camera, expected_camera, rtol=0, atol=1e-9)):
                raise ValueError(f"Wrong modality intrinsics or camera model in {method}/{qname}")

            returned = row["localization_returned"].strip().lower() == "true"
            if returned != (qname in pose_rows):
                raise ValueError(f"Returned indicator disagrees with saved pose file: {method}/{qname}")
            if not returned and not row.get("failure_reason"):
                raise ValueError(f"Unreported localization skip/failure: {method}/{qname}")
            if returned:
                returned_names.add(qname)
                if int(row["pnp_inliers"]) < 1:
                    raise ValueError(f"Returned pose has zero saved inliers: {method}/{qname}")

            with (qdir / "localization_results.txt_logs.pkl").open("rb") as f:
                logs = pickle.load(f)
            entry = logs.get("loc", {}).get(qname, {})
            clusters = entry.get("log_clusters", [])
            best = entry.get("best_cluster")
            selected = (clusters[best] if best is not None and 0 <= best < len(clusters)
                        else (max(clusters, key=lambda c: c.get("num_matches", 0)) if clusters else None))
            pnp = selected.get("PnP_ret") if selected and isinstance(selected.get("PnP_ret"), dict) else None
            mask = np.asarray(pnp.get("inlier_mask", []), dtype=bool) if pnp else np.empty(0, bool)
            if int(mask.sum()) != int(row["pnp_inliers"]):
                raise ValueError(f"PnP inlier count disagrees with saved HLoc log: {method}/{qname}")

            if returned:
                inliers.append(int(row["pnp_inliers"]))
            for key in ("feature_seconds", "matching_seconds", "localization_seconds", "runtime_seconds"):
                value = float(row[key])
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {key} timing: {method}/{qname}")
            runtimes.append(float(row["runtime_seconds"]))

        if common_queries is None:
            common_queries = set(per_query_pairs)
        elif set(per_query_pairs) != common_queries:
            raise ValueError(f"Query frames differ across methods for {method}")

        method_reports[method] = {
            "queries": len(result_rows), "poses_returned": len(returned_names),
            "return_rate": len(returned_names) / len(result_rows),
            "query_retrieval": "NetVLAD top-10, independently per modality",
            "per_query_reference_pair_count": min(10, len(registered_refs)),
            "retrieved_query_reference_pairs_validated": sum(
                len(refs) for refs in per_query_pairs.values()
            ),
            "feature_groups_validated": len(result_rows),
            "match_groups_validated": sum(
                len(refs) for refs in per_query_pairs.values()
            ),
            "inliers_returned_pose_min_median_mean_max": ([int(min(inliers)), float(np.median(inliers)),
                float(np.mean(inliers)), int(max(inliers))] if inliers else []),
            "localization_runtime_per_query_seconds_median_p95": ([float(np.median(runtimes)),
                float(np.percentile(runtimes, 95))] if runtimes else []),
            "camera_intrinsics": "cam0/RGB" if method == "WP1_RGB" else "cam1/event-derived",
        }

    report = {
        "audit_scope": "full_protocol",
        "sequence": prepared["sequence"], "status": "passed",
        "query_count": len(frames), "query_frames": frames, "query_timestamps_us": timestamps,
        "selected_reference_count": len(candidate_refs), "registered_reference_count": len(registered_refs),
        "registered_reference_images": sorted(registered_refs),
        "map_points3D": rec.num_points3D(), "registered_query_overlap": 0,
        # Structured map evidence is computed from the already validated
        # reconstruction, while retaining the legacy flat fields above.
        "map_statistics": _scoped_map_statistics(rec, len(candidate_refs)),
        "reference_registration_failures": sorted(candidate_refs - registered_refs),
        "query_timestamps_identical_across_methods": True,
        "registered_reference_set_identical_across_methods": True,
        "map_pair_generation": pair_stats,
        "map_pairs_validated": len(pair_rows),
        "query_retrieval_policy": "independent_netvlad_top_k",
        "query_retrieval_top_k": 10,
        "all_query_candidates_in_registered_reference_set": True,
        "query_candidate_sets_may_differ_across_methods": True,
        "intrinsics_validated_by_modality": True,
        "finite_poses_and_normalized_quaternions": True,
        "pnp_inliers_match_saved_logs": True,
        "no_queries_silently_skipped": True,
        "stage_artifact_integrity": stage_integrity,
        "reference_gt_alignment": ({"status": alignment.get("status"),
                                     "alignment_available": alignment.get("alignment_available"),
                                     "reason_code": alignment.get("reason_code"),
                                     "reason": alignment.get("reason")}
                                    if alignment else {"status": "not_recorded", "alignment_available": None}),
        "methods": method_reports,
        "gt_accuracy_and_recall": "withheld; released GT camera-frame convention unresolved",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
