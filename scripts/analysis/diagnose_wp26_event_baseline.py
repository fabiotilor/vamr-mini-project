import cv2
#!/usr/bin/env python3
"""Audit saved WP2 event-localization results without modifying them.

Writes a compact CSV and text report under
data/01_peanuts_light/event_feature_test/wp26_diagnostics/.
"""

import csv
import argparse
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pycolmap
import torch
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
RESULTS = DATA / "event_feature_test/localization_common"
OUT = DATA / "event_feature_test/wp26_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

MAP = DATA / "reconstruction_superpoint_common"
FULL_MAP = DATA / "reconstruction_superpoint"
EVENT_FEATURES = DATA / "event_feature_test/features.h5"
EVENT_IMAGES = DATA / "event_feature_test/images"
RGB_TIMESTAMPS = DATA / "images_timestamps.txt"
GROUND_TRUTH = DATA / "stamped_groundtruth.txt"
LOG_PATH = RESULTS / "event_localization_results.txt_logs.pkl"
POSE_PATH = RESULTS / "event_localization_results.txt"

R_10 = np.array([
    [0.9998964430808897, -0.0020335804041023736, -0.014246672065022661],
    [0.001703024953250547, 0.9997299470300024, -0.023176123864880376],
    [0.014289955220253567, 0.02314946137886846, 0.9996298813149167],
])
t_10 = np.array([-0.00011238613157578769, -0.0005981481496958399,
                 -0.004416681577516066])


def frame_index(name):
    return int(Path(name).stem.split("_")[-1])


def pose_components(pose):
    R_cw = np.asarray(pose.rotation.matrix(), dtype=float)
    t_cw = np.asarray(pose.translation, dtype=float).reshape(3)
    return -R_cw.T @ t_cw, R_cw.T


def interpolate_gt(indices, rgb_ts, gt_ts, positions, rotations):
    ts = rgb_ts[indices]
    out_p = np.column_stack([
        np.interp(ts, gt_ts, positions[:, i]) for i in range(3)
    ])
    slerp = Slerp(gt_ts, rotations)
    return out_p, slerp(ts)


def umeyama(src, dst):
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    x, y = src - src_mean, dst - dst_mean
    u, singular, vt = np.linalg.svd(x.T @ y / len(src))
    sign = np.ones(3)
    if np.linalg.det(vt.T @ u.T) < 0:
        sign[-1] = -1
    R = vt.T @ np.diag(sign) @ u.T
    var = np.sum(x * x) / len(src)
    scale = np.sum(singular * sign) / var
    trans = dst_mean - scale * (R @ src_mean)
    return scale, R, trans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--relocalize-rgb", action="store_true",
                        help="Run RGB control queries into a fresh subdirectory.")
    parser.add_argument("--rgb-control-summary-only", action="store_true",
                        help="Summarize the existing RGB control logs without rerunning.")
    args = parser.parse_args()

    rec = pycolmap.Reconstruction(str(MAP))
    full = pycolmap.Reconstruction(str(FULL_MAP))
    with LOG_PATH.open("rb") as f:
        logs = pickle.load(f)

    rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
    gt = np.loadtxt(GROUND_TRUTH, comments="#")
    gt_ts, gt_pos = gt[:, 0], gt[:, 1:4]
    gt_rot = Rotation.from_quat(gt[:, 4:8])

    # Align the common map trajectory to GT using map image names as frame indices.
    centers, gt_centers = [], []
    map_pose_by_name = {}
    for im in rec.images.values():
        C, R_wc = pose_components(im.cam_from_world())
        map_pose_by_name[im.name] = (C, R_wc)
        centers.append(C)
    map_indices = np.array([frame_index(im.name) for im in rec.images.values()])
    map_gt_pos, _ = interpolate_gt(map_indices, rgb_ts, gt_ts, gt_pos, gt_rot)
    scale, R_align, trans = umeyama(np.asarray(centers), map_gt_pos)

    # Common-map support/coverage relationship to the full RGB map.
    common_names = set(map_pose_by_name)
    full_registered = {im.name for im in full.images.values()}
    full_frames = np.array([frame_index(n) for n in full_registered])
    common_frames = np.array([frame_index(n) for n in common_names])

    with h5py.File(EVENT_FEATURES, "r") as f:
        feat_names = set(f.keys())

    query_rows = []
    pose_rows = []
    out_lines = []
    out_lines.append("WP2.6 SAVED EVENT LOCALIZATION AUDIT")
    out_lines.append(f"Common map: {len(rec.images)} registered images, {len(rec.points3D)} 3D points")
    out_lines.append(f"Full SuperPoint map: {len(full.images)} images, {len(full.points3D)} 3D points")
    common_only = len(set(im.name for im in full.images.values()) - set(im.name for im in rec.images.values()))
    out_lines.append(f"Full-map images omitted from common map: {common_only}")
    out_lines.append(f"Event feature groups: {len(feat_names)}")
    out_lines.append(f"Map-to-GT Sim(3): scale={scale:.9f}, translation={np.round(trans, 6).tolist()}")
    out_lines.append("")

    for name, entry in logs["loc"].items():
        candidates = [c for c in entry.get("log_clusters", [])
                      if isinstance(c.get("PnP_ret"), dict)]
        if not candidates:
            continue
        cluster = max(candidates, key=lambda c: c["PnP_ret"].get("num_inliers", 0))
        pnp = cluster["PnP_ret"]
        mask = np.asarray(pnp["inlier_mask"], dtype=bool)
        qidx = np.asarray(cluster["keypoint_index_to_db"][0], dtype=int)
        ids = np.asarray(cluster["points3D_ids"], dtype=np.uint64)
        pixels = np.asarray(cluster["keypoints_query"], dtype=float)
        xyz = np.asarray([rec.points3D[int(pid)].xyz for pid in ids])
        C_map, R_wc_map = pose_components(pnp["cam_from_world"])
        C_gt_est = scale * (R_align @ C_map) + trans
        R_gt_est = R_align @ R_wc_map

        qframe = frame_index(name)
        gt_p, gt_r = interpolate_gt(np.array([qframe]), rgb_ts, gt_ts, gt_pos, gt_rot)
        # GT is camera 0. T_cam1_cam0 maps camera-0 coordinates into event cam 1.
        R_gt1 = gt_r.as_matrix()[0] @ R_10.T
        C_gt1 = gt_p[0] - gt_r.as_matrix()[0] @ R_10.T @ t_10
        pos_err_mm = 1000 * np.linalg.norm(C_gt_est - C_gt1)
        rot_err_deg = np.degrees(Rotation.from_matrix(R_gt1.T @ R_gt_est).magnitude())

        inlier_xyz = xyz[mask]
        if len(inlier_xyz) >= 3:
            eig = np.linalg.eigvalsh(np.cov(inlier_xyz.T))[::-1]
            planarity = eig[-1] / eig[0] if eig[0] > 0 else np.nan
        else:
            planarity = np.nan
        inlier_xy = pixels[mask]
        if len(inlier_xy):
            gx = np.clip((inlier_xy[:, 0] / 640 * 4).astype(int), 0, 3)
            gy = np.clip((inlier_xy[:, 1] / 480 * 4).astype(int), 0, 3)
            occupied = len(set(zip(gx, gy)))
            bbox = (np.ptp(inlier_xy[:, 0]) * np.ptp(inlier_xy[:, 1])) / (640 * 480)
            hull = cv2.convexHull(inlier_xy.astype(np.float32))
            hull_fraction = float(cv2.contourArea(hull) / (640 * 480))
        else:
            occupied, bbox, hull_fraction = 0, 0.0, 0.0

        unique_kp = len(np.unique(qidx[mask]))
        unique_3d = len(np.unique(ids[mask]))
        db_ids = list(cluster.get("db", []))
        db_frames = np.array([frame_index(rec.images[int(i)].name) for i in db_ids])
        nearest_frame = float(np.min(np.abs(db_frames - qframe))) if len(db_frames) else np.nan
        n_support = [len(set(s[1])) for s in cluster["keypoint_index_to_db"][1]]
        inlier_support = np.asarray(n_support)[mask]

        row = {
            "query": name,
            "query_frame": qframe,
            "map_images": len(rec.images),
            "retrieved_references": len(db_ids),
            "raw_reference_matches": int(cluster.get("num_matches", 0)),
            "pnp_correspondences": len(mask),
            "pnp_inliers": int(mask.sum()),
            "inlier_ratio": float(mask.mean()),
            "unique_inlier_query_keypoints": unique_kp,
            "unique_inlier_3d_points": unique_3d,
            "inlier_grid_cells_4x4": occupied,
            "inlier_bbox_fraction": float(bbox),
            "inlier_convex_hull_fraction": hull_fraction,
            "inlier_3d_planarity_ratio": float(planarity),
            "median_inlier_reference_support": float(np.median(inlier_support)) if len(inlier_support) else 0,
            "nearest_retrieved_frame_distance": nearest_frame,
            "nearest_common_map_frame_distance": float(np.min(np.abs(common_frames-qframe))),
            "nearest_full_map_frame_distance": float(np.min(np.abs(full_frames-qframe))),
            "position_error_mm": float(pos_err_mm),
            "rotation_error_deg": float(rot_err_deg),
            "pnp_center_map": np.array2string(C_map, precision=5),
            "pnp_center_gt": np.array2string(C_gt_est, precision=5),
        }
        query_rows.append(row)
        out_lines.append(
            f"{name}: {row['pnp_inliers']}/{row['pnp_correspondences']} PnP inliers "
            f"({row['inlier_ratio']:.3%}); {unique_kp} unique query points, "
            f"{unique_3d} unique map points; GT error {pos_err_mm:.1f} mm / {rot_err_deg:.2f} deg; "
            f"inlier coverage {occupied}/16 cells, bbox={bbox:.3f}, hull={hull_fraction:.3f}; "
            f"nearest mapped frame delta={row['nearest_common_map_frame_distance']:.0f}."
        )

        pose_rows.append({
            "query": name, "frame": qframe,
            "estimated_x": C_gt_est[0], "estimated_y": C_gt_est[1], "estimated_z": C_gt_est[2],
            "gt_event_x": C_gt1[0], "gt_event_y": C_gt1[1], "gt_event_z": C_gt1[2],
            "position_error_mm": pos_err_mm, "rotation_error_deg": rot_err_deg,
        })

    with (OUT / "query_diagnostics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(query_rows[0]))
        w.writeheader(); w.writerows(query_rows)
    with (OUT / "pose_errors_recomputed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pose_rows[0]))
        w.writeheader(); w.writerows(pose_rows)

    # Event-window data quality from current representation images and source event stream.
    with h5py.File(DATA / "events.h5", "r") as f:
        tds, xds, yds = f["t"], f["x"], f["y"]
        timestamps = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64)
        rep_rows = []
        for frame in sorted({r["query_frame"] for r in query_rows}):
            center = int(timestamps[frame]); lo, hi = center - 5000, center + 5000
            a = int(np.searchsorted(tds, lo)); b = int(np.searchsorted(tds, hi))
            xx = np.asarray(xds[a:b], dtype=np.int64); yy = np.asarray(yds[a:b], dtype=np.int64)
            counts = np.zeros((480, 640), dtype=np.uint32)
            if len(xx): np.add.at(counts, (yy, xx), 1)
            rep_rows.append({"frame": frame, "timestamp_us": center, "window_ms": 10,
                             "event_count": len(xx), "active_pixels": int(np.count_nonzero(counts)),
                             "active_fraction": float(np.count_nonzero(counts)/(640*480)),
                             "max_events_per_pixel": int(counts.max())})
    with (OUT / "window_quality.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rep_rows[0])); w.writeheader(); w.writerows(rep_rows)

    out_lines += ["", "Window quality (existing +/-5 ms representation interval):"]
    for r in rep_rows:
        out_lines.append(f"frame {r['frame']}: {r['event_count']} events, {r['active_pixels']} active pixels ({r['active_fraction']:.1%} of image).")
    (OUT / "report.txt").write_text("\n".join(out_lines) + "\n")
    print("\n".join(out_lines))
    print(f"\nWrote diagnostics to {OUT}")

    if args.rgb_control_summary_only:
        summarize_existing_rgb_control(OUT, scale, R_align, trans,
                                       rgb_ts, gt_ts, gt_pos, gt_rot)
    elif args.relocalize_rgb:
        run_rgb_control(rec, OUT, scale, R_align, trans,
                        rgb_ts, gt_ts, gt_pos, gt_rot)


def summarize_existing_rgb_control(out_dir, scale, R_align, trans,
                                   rgb_ts, gt_ts, gt_pos, gt_rot):
    out = out_dir / "rgb_control"
    log_path = out / "rgb_localization_results.txt_logs.pkl"
    if not log_path.exists():
        raise FileNotFoundError(log_path)
    with log_path.open("rb") as f:
        logs = pickle.load(f)
    with (out / "rgb_control_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query", "frame", "references_retrieved", "raw_reference_matches",
                         "pnp_correspondences", "pnp_inliers", "inlier_ratio",
                         "unique_inlier_query_keypoints", "unique_inlier_3d_points",
                         "grid_cells_4x4", "bbox_fraction", "convex_hull_fraction",
                         "position_error_mm", "rotation_error_deg"])
        for name, entry in logs["loc"].items():
            cluster = entry["log_clusters"][entry["best_cluster"]]
            pnp = cluster["PnP_ret"]
            n_corr = len(cluster["points3D_ids"])
            mask = np.asarray(pnp["inlier_mask"], dtype=bool)
            pixels = np.asarray(cluster["keypoints_query"], dtype=float)[mask]
            qidx = np.asarray(cluster["keypoint_index_to_db"][0], dtype=int)[mask]
            point_ids = np.asarray(cluster["points3D_ids"], dtype=np.uint64)[mask]
            if len(pixels):
                gx = np.clip((pixels[:, 0] / 640 * 4).astype(int), 0, 3)
                gy = np.clip((pixels[:, 1] / 480 * 4).astype(int), 0, 3)
                grid = len(set(zip(gx, gy)))
                bbox = float(np.ptp(pixels[:, 0]) * np.ptp(pixels[:, 1]) / (640 * 480))
                hull = float(cv2.contourArea(cv2.convexHull(pixels.astype(np.float32))) / (640 * 480))
            else:
                grid, bbox, hull = 0, 0.0, 0.0
            qframe = frame_index(name)
            gt_p, gt_r = interpolate_gt(np.array([qframe]), rgb_ts, gt_ts, gt_pos, gt_rot)
            C_map, R_wc_map = pose_components(pnp["cam_from_world"])
            C_est = scale * (R_align @ C_map) + trans
            R_est = R_align @ R_wc_map
            # RGB controls are camera 0 poses; GT and calibration are handled exactly
            # as in evaluate_event_localization.py (RGB GT -> event cam1).
            R_gt1 = gt_r.as_matrix()[0] @ R_10.T
            C_gt1 = gt_p[0] - gt_r.as_matrix()[0] @ R_10.T @ t_10
            pos_mm = 1000 * np.linalg.norm(C_est - C_gt1)
            rot_deg = np.degrees(Rotation.from_matrix(R_gt1.T @ R_est).magnitude())
            writer.writerow([name, qframe, len(entry["db"]), cluster["num_matches"],
                             n_corr, pnp["num_inliers"], pnp["num_inliers"] / n_corr,
                             len(np.unique(qidx)), len(np.unique(point_ids)), grid, bbox, hull,
                             pos_mm, rot_deg])
    print(f"RGB control summary written to {out / 'rgb_control_summary.csv'}")


def run_rgb_control(reconstruction, out_dir, scale, R_align, trans,
                    rgb_ts, gt_ts, gt_pos, gt_rot):
    """Localize corresponding RGB frames into an isolated output folder."""
    sys.path.insert(0, str(ROOT / "hloc"))
    from hloc import extract_features, match_features, localize_sfm

    # This workspace runs under a restricted process namespace; force HLoc's
    # worker queues to stay in-process for these tiny control inputs.
    torch.utils.data.DataLoader = lambda dataset, **kwargs: _SingleProcessLoader(dataset, **kwargs)

    out = out_dir / "rgb_control"
    out.mkdir(parents=True, exist_ok=True)
    frames = [500, 1770]
    names = [f"frame_{i:010d}.png" for i in frames]
    image_dir = DATA / "images"
    query_list = out / "rgb_queries.txt"
    features_path = out / "rgb_features.h5"
    pairs_path = out / "rgb_map_pairs.txt"
    matches_path = out / "rgb_to_map_matches.h5"
    query_path = out / "rgb_queries_with_intrinsics.txt"
    pose_path = out / "rgb_localization_results.txt"

    if any(p.exists() for p in [features_path, pairs_path, matches_path,
                                query_path, pose_path,
                                Path(str(pose_path) + "_logs.pkl")]):
        raise FileExistsError(f"RGB control outputs already exist in {out}")

    query_list.write_text("".join(f"{n}\n" for n in names))
    extract_features.main(
        extract_features.confs["superpoint_aachen"],
        image_dir,
        image_list=names,
        feature_path=features_path,
        overwrite=False,
    )

    ref_names = sorted(im.name for im in reconstruction.images.values())
    with pairs_path.open("w") as f:
        for query in names:
            for ref in ref_names:
                f.write(f"{query} {ref}\n")

    params = "766.536025127154 767.5749459126396 291.0503512057777 227.4060484950132 -0.36965913545735024 0.17414034009883844 0.003915245015812422 0.003666687416655559"
    query_path.write_text("".join(
        f"{n} OPENCV 640 480 {params}\n" for n in names
    ))
    match_features.main(
        match_features.confs["superpoint+lightglue"], pairs_path,
        features_path, matches=matches_path,
        features_ref=DATA / "hloc/map_superpoint.h5", overwrite=False,
    )
    localize_sfm.main(
        MAP, query_path, pairs_path, features_path, matches_path, pose_path,
        ransac_thresh=12.0, covisibility_clustering=True,
    )
    summarize_existing_rgb_control(out_dir, scale, R_align, trans,
                                   rgb_ts, gt_ts, gt_pos, gt_rot)
    print(f"RGB frame controls written to {out}")


class _SingleProcessLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False, **kwargs):
        self.dataset = dataset
        self.batch_size = batch_size
        self.indices = list(range(len(dataset)))
        if shuffle:
            np.random.shuffle(self.indices)

    def __iter__(self):
        for start in range(0, len(self.indices), self.batch_size):
            values = [self.dataset[i] for i in self.indices[start:start + self.batch_size]]
            if self.batch_size == 1:
                yield {k: torch.as_tensor(v).unsqueeze(0)
                       for k, v in values[0].items()}
            else:
                yield {k: torch.stack([torch.as_tensor(v) for v in vals])
                       for k, vals in ((key, [v[key] for v in values])
                                       for key in values[0])}

    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size


if __name__ == "__main__":
    main()
