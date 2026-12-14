#!/usr/bin/env python3
"""Evaluate saved VAMR WP1/WP2 localizations without running the pipeline.

Usage::

  python scripts/analysis/evaluate_dataset_localization.py --data DATA/SEQ \
      --run RUN_ROOT --output results/SEQ_eval

The run must contain query_selection.csv, a map reconstruction, resolved
calibration, and four localization method folders. Optional --map and
--localization-root are available for nonstandard layouts. Pose accuracy is
withheld unless the reference-only event-GT alignment passes the quality gate.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from ground_truth import GroundTruth, GroundTruthError, rgb_pose_to_event


METHODS = ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")


def frame_index(name: str) -> int:
    match = re.search(r"(\d+)(?=\.[^.]+$)", Path(name).name)
    if not match:
        raise ValueError(f"Cannot extract frame number from image name {name!r}")
    return int(match.group(1))


def read_gt(path: Path):
    trajectory = GroundTruth.from_file(path)
    return trajectory.timestamps_us, trajectory.centers_W_R, trajectory.rotations_W_R.as_quat()


def interpolate_gt(timestamp_us: int, gt_ts, gt_pos, gt_q):
    trajectory = GroundTruth.from_arrays(gt_ts, gt_pos, gt_q)
    p, R = trajectory.interpolate_rgb(int(timestamp_us))
    return p, R.as_matrix()


def sim3(source, target):
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError("Sim(3) needs at least three paired 3D centers")
    ms, mt = source.mean(0), target.mean(0)
    x, y = source - ms, target - mt
    u, s, vt = np.linalg.svd(x.T @ y / len(source))
    corr = np.eye(3)
    if np.linalg.det(vt.T @ u.T) < 0:
        corr[-1, -1] = -1
    R = vt.T @ corr @ u.T
    var = np.mean(np.sum(x*x, axis=1))
    if var < 1e-12:
        raise ValueError("Degenerate reference camera centers")
    scale = float(np.sum(s * np.diag(corr)) / var)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid Sim(3) scale")
    return scale, R, mt - scale * R @ ms


def map_camera_pose(image):
    pose = image.cam_from_world()
    R_wc = pose.rotation.matrix().T
    return -R_wc @ np.asarray(pose.translation, float), R_wc


def invert_hloc_pose(fields):
    if len(fields) != 7:
        raise ValueError("Expected qw qx qy qz tx ty tz")
    qw, qx, qy, qz, tx, ty, tz = map(float, fields)
    R_camera_map = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    R_map_camera = R_camera_map.T
    center_map = -R_map_camera @ np.array([tx, ty, tz])
    return center_map, R_map_camera


def apply_alignment(center_map, rotation_map_camera, scale, rotation, translation):
    center = scale * rotation @ np.asarray(center_map, float) + np.asarray(translation, float)
    orientation = rotation @ np.asarray(rotation_map_camera, float)
    return center, orientation


def pose_accuracy(pose_map, gt_center, gt_rotation, alignment):
    scale, rotation, translation = alignment
    center, orientation = apply_alignment(pose_map[0], pose_map[1], scale, rotation, translation)
    position_error = float(np.linalg.norm(center - gt_center))
    rotation_error = float(np.degrees(Rotation.from_matrix(gt_rotation.T @ orientation).magnitude()))
    return position_error, rotation_error


def event_to_rgb_pose(center_event, rotation_world_event, T_event_rgb):
    T = np.asarray(T_event_rgb, float)
    R = np.asarray(rotation_world_event, float)
    return np.asarray(center_event, float) + R @ T[:3, 3], R @ T[:3, :3]


def load_poses(path):
    poses = {}
    if not path.is_file():
        return poses
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) == 8:
            poses[f[0]] = invert_hloc_pose(f[1:])
    return poses


def find_reconstruction(run: Path, override: Path | None):
    if override:
        p = override
        if p.is_file():
            p = p.parent
        if any((p / n).is_file() for n in ("images.bin", "images.txt")):
            return p.resolve()
        raise FileNotFoundError(f"No COLMAP reconstruction at --map {override}")
    candidates = [p for p in (run / "map/reconstruction", run / "map/reconstruction/sparse/0",
                              run / "map/sparse/0", run / "reconstruction")
                  if any((p / n).is_file() for n in ("images.bin", "images.txt"))]
    if len(candidates) != 1:
        raise ValueError(f"Expected one map reconstruction under {run}, found {candidates}; pass --map")
    return candidates[0]


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(row, *keys):
    for key in keys:
        if key in row and row[key] not in (None, ""):
            try:
                return float(row[key])
            except ValueError:
                return None
    return None


def truth(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def check_query_map_overlap(query_names, registered_names):
    overlap = sorted(set(query_names) & set(registered_names))
    if overlap:
        raise ValueError(f"Held-out query images are registered in map: {overlap[:8]}")
    return overlap


def alignment_quality_passed(event_hypothesis, position_max=.20, rotation_max=10.):
    if (not isinstance(event_hypothesis, dict) or
            "position_residual_median_p95" not in event_hypothesis or
            "rotation_residual_deg_median_p95" not in event_hypothesis):
        return False
    return (event_hypothesis["position_residual_median_p95"][1] <= position_max and
            event_hypothesis["rotation_residual_deg_median_p95"][1] <= rotation_max)


def gt_camera_frame(method):
    return "rgb" if method == "WP1_RGB" else "event"


def evaluate(data: Path, run: Path, output: Path, map_override=None,
             localization_override=None, position_gate=.2, rotation_gate=10.,
             position_threshold=.1, rotation_threshold=5., method_dirs=None,
             query_selection_override=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty evaluation output directory: {output}")
    # Lazy import keeps math tests independent of pycolmap.
    try:
        import pycolmap
    except ImportError as exc:
        raise RuntimeError("pycolmap is required to read the saved COLMAP map") from exc
    query_path = query_selection_override or run / "query_selection.csv"
    query_rows = read_csv(query_path)
    queries = []
    for row in query_rows:
        name = row.get("query") or row.get("query_image")
        frame = int(row.get("frame") or frame_index(name))
        ts = int(row.get("timestamp_us") or "")
        queries.append({"name": name, "frame": frame, "timestamp_us": ts})
    if len({q["name"] for q in queries}) != len(queries):
        raise ValueError("query_selection.csv contains duplicate query names")
    map_path = find_reconstruction(run, map_override)
    rec = pycolmap.Reconstruction(str(map_path))
    ref_path = run / "reference_selection.csv"
    if not ref_path.is_file():
        raise FileNotFoundError(f"Missing reference split needed to verify map membership: {ref_path}")
    references = {r.get("image") for r in read_csv(ref_path)}
    if not references:
        raise ValueError(f"Reference split is empty: {ref_path}")
    query_names = {q["name"] for q in queries}
    registered = {im.name: im for im in rec.images.values()}
    check_query_map_overlap(query_names, set(registered))
    unexpected = sorted(set(registered) - references) if references else []
    if unexpected:
        raise ValueError(f"Registered map images are outside reference_selection.csv: {unexpected[:8]}")
    calibration_path = run / "camera_calibration_resolved.json"
    if not calibration_path.is_file():
        raise FileNotFoundError(f"Missing resolved official calibration: {calibration_path}")
    calibration = json.loads(calibration_path.read_text())
    T_event_rgb = np.asarray(calibration["T_event_rgb"], float)
    gt_ts, gt_pos, gt_q = read_gt(data / "stamped_groundtruth.txt")
    rgb_ts_path = data / "images_timestamps.txt"
    if not rgb_ts_path.is_file():
        rgb_ts_path = data / "images/timestamps.txt"
    rgb_ts = np.loadtxt(rgb_ts_path, dtype=np.int64)
    names = sorted(registered)
    hypotheses, alignments = {}, {}
    alignment_failure = None
    trajectory = GroundTruth.from_arrays(gt_ts, gt_pos, gt_q)
    try:
        map_centers, map_rots, rgb_centers, rgb_rots, valid_names = [], [], [], [], []
        for name in names:
            frame = frame_index(name)
            if frame >= len(rgb_ts):
                raise ValueError(f"Map frame {frame} exceeds timestamp list")
            try:
                rgb_c, rgb_R = trajectory.interpolate_rgb(int(rgb_ts[frame]))
            except GroundTruthError:
                continue
            mc, mR = map_camera_pose(registered[name])
            map_centers.append(mc); map_rots.append(mR)
            rgb_centers.append(rgb_c); rgb_rots.append(rgb_R.as_matrix())
            valid_names.append(name)
        if len(valid_names) < 3:
            raise ValueError("Fewer than three valid reference GT poses for alignment")
        map_centers = np.asarray(map_centers); map_rots = np.asarray(map_rots)
        rgb_centers = np.asarray(rgb_centers); rgb_rots = np.asarray(rgb_rots)
        scale, R, t = sim3(map_centers, rgb_centers)
        aligned_c = (scale * (R @ map_centers.T)).T + t
        aligned_R = np.einsum("ij,njk->nik", R, map_rots)
        pe = np.linalg.norm(aligned_c - rgb_centers, axis=1)
        re = np.degrees([Rotation.from_matrix(a.T @ b).magnitude() for a, b in zip(rgb_rots, aligned_R)])
        rgb_hypothesis = {"map_registered_reference_cameras": len(valid_names),
                          "excluded_reference_cameras_invalid_gt": len(names) - len(valid_names),
                          "sim3_scale": scale, "sim3_rotation": R.tolist(),
                          "sim3_translation_m": t.tolist(),
                          "position_residual_median_p95": [float(np.median(pe)), float(np.percentile(pe,95))],
                          "rotation_residual_deg_median_p95": [float(np.median(re)), float(np.percentile(re,95))]}
        hypotheses["rgb"] = rgb_hypothesis
        alignments["rgb"] = (scale, R, t)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        alignment_failure = f"{type(exc).__name__}: {exc}"
        hypotheses = {"rgb": {"status": "unavailable", "map_registered_reference_cameras": len(names),
                              "reason": alignment_failure}}
        alignments = {}
    rgb_alignment = hypotheses["rgb"]
    passed = (alignment_failure is None and
              alignment_quality_passed(rgb_alignment, position_gate, rotation_gate))
    saved_hypotheses_path = run / "frame_alignment_hypotheses.json"
    saved_hypotheses = json.loads(saved_hypotheses_path.read_text()) if saved_hypotheses_path.is_file() else None

    localization_root = localization_override or run / "localization"
    method_dirs = method_dirs or {}
    all_rows, summaries = [], []
    method_sources = {}
    for method in METHODS:
        mdir = Path(method_dirs[method]) if method in method_dirs else localization_root / method
        # The local Subject 01 historic WP2 artifacts use legacy folders and
        # are handled by the --legacy-subject-01 helper below.
        csv_path, pose_path = mdir / "localization_per_query.csv", mdir / "localization_results.txt"
        if not csv_path.is_file():
            candidates = sorted(mdir.glob("*localization_per_query.csv"))
            if not candidates:
                candidates = sorted(mdir.glob("*per_query.csv"))
            if not candidates:
                candidates = sorted(mdir.glob("*localization_summary.csv"))
            if not candidates:
                candidates = sorted(mdir.glob("query_diagnostics.csv"))
            candidates = list(dict.fromkeys(candidates))
            if len(candidates) == 1:
                csv_path = candidates[0]
            else:
                raise FileNotFoundError(f"Expected one per-query localization CSV in {mdir}; found {candidates}")
        if not pose_path.is_file():
            candidates = sorted(mdir.glob("*localization_results.txt"))
            if len(candidates) == 1:
                pose_path = candidates[0]
            else:
                raise FileNotFoundError(f"Expected one localization_results.txt in {mdir}; found {candidates}")
        method_sources[method] = {"directory": str(mdir.resolve()),
                                  "per_query_csv": str(csv_path.resolve()),
                                  "pose_file": str(pose_path.resolve())}
        diagnostic_rows = read_csv(csv_path)
        # Legacy runs split status and geometric diagnostics across two files.
        related = [p for p in (mdir / "event_localization_summary.csv", mdir / "query_diagnostics.csv",
                               mdir.parent / "wp26_diagnostics/query_diagnostics.csv")
                   if p.is_file() and p != csv_path]
        for extra in related:
            diagnostic_rows.extend(read_csv(extra))
        diagnostics = {}
        for row in diagnostic_rows:
            name = row.get("query_image") or row.get("query") or row.get("image")
            if name:
                diagnostics[name] = row
        poses = load_poses(pose_path)
        returned_count = accurate_count = 0
        pos_values, rot_values = [], []
        runtime_values = []
        for q in queries:
            name, frame, ts = q["name"], q["frame"], q["timestamp_us"]
            diag = diagnostics.get(name, {})
            # Runner WP1 emits frame_..., WP2 writes count_/time_/e2vid_ names.
            pose_name = name
            if method == "WP2_count":
                pose_name = f"count_{frame:04d}.png"
            elif method == "WP2_time_surface":
                pose_name = f"time_{frame:04d}.png"
            elif method == "WP2_E2VID":
                pose_name = f"e2vid_{frame:04d}.png"
            diag = diagnostics.get(pose_name, diag)
            runtime = number(diag, "runtime_seconds", "runtime_s", "localization_stage_wall_runtime_seconds_total")
            if runtime is not None:
                runtime_values.append(runtime)
            returned_value = diag.get("localization_returned", diag.get("pose_returned", diag.get("localized")))
            returned = (truth(returned_value) if returned_value not in (None, "") else pose is not None)
            pose = poses.get(pose_name)
            returned = returned and pose is not None
            if returned:
                returned_count += 1
            accuracy_available = passed
            pe = re = success = None
            rejection_reason = ""
            try:
                gt_center, gt_rotation_obj = trajectory.interpolate_event(ts, T_event_rgb)
                gt_rotation = gt_rotation_obj.as_matrix()
            except GroundTruthError as exc:
                gt_center = gt_rotation = None
                rejection_reason = str(exc)
            if returned and accuracy_available and not rejection_reason:
                if method == "WP1_RGB":
                    # HLoc WP1 returns T_M_R; after alignment convert to T_W_E.
                    scale, R_align, translation = alignments["rgb"]
                    c_W_R = scale * (R_align @ pose[0]) + translation
                    R_W_R = R_align @ pose[1]
                    c_W_E, R_W_E = rgb_pose_to_event(c_W_R, Rotation.from_matrix(R_W_R), T_event_rgb)
                    pose_event = (c_W_E, R_W_E.as_matrix())
                    pe, re = pose_accuracy(pose_event, gt_center, gt_rotation, (1., np.eye(3), np.zeros(3)))
                else:
                    pe, re = pose_accuracy(pose, gt_center, gt_rotation, alignments["rgb"])
                pos_values.append(pe); rot_values.append(re)
                success = pe <= position_threshold and re <= rotation_threshold
                accurate_count += int(success)
            elif not returned:
                success = False if passed else None
            all_rows.append({"sequence": data.name, "method": method, "query_filename": name,
                "frame_index": frame, "timestamp_us": ts, "localization_returned": returned,
                "failure_reason": diag.get("failure_reason", ""),
                "feature_count": number(diag,"feature_count"),
                "raw_matches": number(diag,"raw_lightglue_matches","raw_reference_matches","raw_matches","raw_matches_in_selected_cluster","num_matches"),
                "pnp_inliers": number(diag,"pnp_inliers","localization_inliers","num_inliers"), "inlier_ratio": number(diag,"inlier_ratio"),
                "inlier_grid_coverage": number(diag,"inlier_grid_cells_4x4"),
                "inlier_bbox_fraction": number(diag,"inlier_bbox_fraction"),
                "runtime_seconds": runtime,
                "position_error_m": pe, "rotation_error_deg": re,
                "success_at_thresholds": success,
                "groundtruth_valid": not bool(rejection_reason),
                "groundtruth_rejection_reason": rejection_reason,
                "comparison_camera_frame": "event_cam1",
                "accuracy_status": ("available" if passed and not rejection_reason else
                                    "rejected_invalid_groundtruth" if rejection_reason else
                                    "withheld_alignment_quality")})
        total = len(queries)
        summaries.append({"sequence": data.name,"method":method,"selected_query_count":total,
            "returned_pose_count":returned_count,"pose_return_rate":returned_count/total if total else None,
            "accurate_successful_pose_count":accurate_count if passed else None,
            "valid_evaluated_queries":len(pos_values),
            "rejected_queries":sum(not r["groundtruth_valid"] for r in all_rows if r["method"] == method),
            "accuracy_based_recall_all_selected":accurate_count/total if passed and total else None,
            "accuracy_success_rate_among_returned":accurate_count/returned_count if passed and returned_count else None,
            "median_position_error_m":float(np.median(pos_values)) if passed and pos_values else None,
            "mean_position_error_m":float(np.mean(pos_values)) if passed and pos_values else None,
            "rmse_position_error_m":float(np.sqrt(np.mean(np.square(pos_values)))) if passed and pos_values else None,
            "p95_position_error_m":percentile(pos_values,95) if passed else None,
            "median_position_error_cm":float(np.median(pos_values)*100) if passed and pos_values else None,
            "mean_position_error_cm":float(np.mean(pos_values)*100) if passed and pos_values else None,
            "rmse_position_error_cm":float(np.sqrt(np.mean(np.square(pos_values)))*100) if passed and pos_values else None,
            "p95_position_error_cm":percentile(pos_values,95)*100 if passed and pos_values else None,
            "median_rotation_error_deg":float(np.median(rot_values)) if passed and rot_values else None,
            "mean_rotation_error_deg":float(np.mean(rot_values)) if passed and rot_values else None,
            "rmse_rotation_error_deg":float(np.sqrt(np.mean(np.square(rot_values)))) if passed and rot_values else None,
            "p95_rotation_error_deg":percentile(rot_values,95) if passed else None,
            "median_runtime_seconds":float(np.median(runtime_values)) if runtime_values else None,
            "runtime_timing_scope":"recorded per-query diagnostics; do not compare across sequences unless scopes match",
            "accuracy_status":"available" if passed else "withheld_alignment_quality"})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_query_results.csv", all_rows)
    write_csv(output / "method_summary.csv", summaries)
    (output / "alignment_diagnostics.json").write_text(json.dumps({"selected_hypothesis":"released_rgb_cam0_assumption",
        "quality_gate_passed":passed,"thresholds":{"position_residual_p95_max_m":position_gate,
        "rotation_residual_p95_max_deg":rotation_gate},"hypotheses":hypotheses,
        "computation_failure":alignment_failure,
        "saved_runner_hypotheses":saved_hypotheses},indent=2)+"\n")
    (output / "evaluation_metadata.json").write_text(json.dumps({"sequence":data.name,"run":str(run.resolve()),
        "data":str(data.resolve()),"output":str(output.resolve()),"query_selection":str(query_path.resolve()),
        "map_reconstruction":str(map_path.resolve()),"calibration":str(calibration_path.resolve()),
        "ground_truth":str((data/"stamped_groundtruth.txt").resolve()),"rgb_timestamps":str(rgb_ts_path.resolve()),
        "localization_root":str(localization_root.resolve()),"query_count":len(queries),
        "method_sources":method_sources,"reference_selection":str(ref_path.resolve()),
        "alignment_hypothesis_source":str((run/"frame_alignment_hypotheses.json").resolve()),
        "alignment_status":"passed" if passed else "unavailable_alignment_quality",
        "released_ground_truth_frame_assumption":"rgb_cam0",
        "target_pose_frame":"event_cam1",
        "source_provenance_status":"explicit evaluation assumption; not independently verified by EDS publication",
        "T_E_R":T_event_rgb.tolist(),
        "site_hand_eye_policy":"already applied to released trajectory; not reapplied",
        "valid_reference_poses_used_for_alignment":rgb_alignment.get("map_registered_reference_cameras",0),
        "position_threshold_m":position_threshold,"rotation_threshold_deg":rotation_threshold,
        "pose_conventions":{"released_trajectory":"T_W_R assumption","calibration":"T_E_R maps RGB coordinates into event coordinates",
        "wp1":"aligned RGB estimate converted once to event cam1",
        "wp2":"localized event cam1 estimate compared directly",
        "alignment":"reference-only RGB map-to-world Sim(3) using released RGB GT assumption"}},indent=2)+"\n")


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--query-selection", type=Path,
                   help="Optional alternate selected query CSV for a focused regression subset")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--map", type=Path)
    p.add_argument("--localization-root", type=Path)
    p.add_argument("--method-dir", action="append", default=[], metavar="METHOD=PATH",
                   help="Explicit per-method directory; repeat for nonstandard layouts")
    p.add_argument("--alignment-position-p95-max", type=float, default=.20)
    p.add_argument("--alignment-rotation-p95-max", type=float, default=10.)
    p.add_argument("--position-threshold", type=float, default=.10)
    p.add_argument("--rotation-threshold", type=float, default=5.)
    args = p.parse_args(argv)
    method_dirs = {}
    for item in args.method_dir:
        if "=" not in item:
            p.error("--method-dir must be METHOD=PATH")
        method, path = item.split("=", 1)
        if method not in METHODS or method in method_dirs:
            p.error(f"Unknown or duplicate method directory: {method}")
        method_dirs[method] = path
    evaluate(args.data, args.run, args.output, args.map, args.localization_root,
             args.alignment_position_p95_max, args.alignment_rotation_p95_max,
             args.position_threshold, args.rotation_threshold, method_dirs, args.query_selection)


if __name__ == "__main__":
    main()
