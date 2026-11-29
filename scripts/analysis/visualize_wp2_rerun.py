#!/usr/bin/env python3
"""Create a report-oriented Rerun view of the saved WP2 event localizations.

All pose conventions and error values are taken from the existing evaluator
and its saved audit products. This script does not rerun localization.
"""

from pathlib import Path
import csv
import pickle
import shutil
import struct

import numpy as np
from PIL import Image, ImageDraw
import rerun as rr
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
OUT_DIR = DATA / "event_feature_test/wp26_diagnostics"
OUT = OUT_DIR / "wp2_queries.rrd"
BACKUP = OUT_DIR / "wp2_queries.previous.rrd"
MAP = DATA / "reconstruction_superpoint_common"
IMAGE_DIR = DATA / "event_feature_test/images"
POSES = DATA / "event_feature_test/localization_common/event_localization_results.txt"
RGB_POSES = OUT_DIR / "rgb_control/rgb_localization_results.txt"
ERRORS = OUT_DIR / "pose_errors_recomputed.csv"
DIAGNOSTICS = OUT_DIR / "query_diagnostics.csv"
LOGS = DATA / "event_feature_test/localization_common/event_localization_results.txt_logs.pkl"
RGB_TIMESTAMPS = DATA / "images_timestamps.txt"
GROUND_TRUTH = DATA / "stamped_groundtruth.txt"

GREEN = [0, 200, 83]
ORANGE = [255, 145, 0]
RGB_BLUE = [115, 145, 175]
GT_LINE = [80, 220, 130]
COUNT_COLOR = [255, 145, 0]
TIME_COLOR = [255, 190, 90]
FRUSTUM_SCALE = 0.13
R_10 = np.array([
    [0.9998964430808897, -0.0020335804041023736, -0.014246672065022661],
    [0.001703024953250547, 0.9997299470300024, -0.023176123864880376],
    [0.014289955220253567, 0.02314946137886846, 0.9996298813149167],
])
t_10 = np.array([-0.00011238613157578769, -0.0005981481496958399,
                 -0.004416681577516066])
QUERIES = [
    ("count_0500", "count_0500.png", "COUNT IMAGE", 500),
    ("time_0500", "time_0500.png", "TIME SURFACE", 500),
    ("count_1770", "count_1770.png", "COUNT IMAGE", 1770),
    ("time_1770", "time_1770.png", "TIME SURFACE", 1770),
]


def read_colmap_images(path):
    images = {}
    with path.open("rb") as f:
        count, = struct.unpack("<Q", f.read(8))
        for _ in range(count):
            image_id, = struct.unpack("<i", f.read(4))
            qvec = np.array(struct.unpack("<4d", f.read(32)))
            tvec = np.array(struct.unpack("<3d", f.read(24)))
            f.read(4)
            name = bytearray()
            while True:
                c = f.read(1)
                if c == b"\0":
                    break
                name.extend(c)
            n_points, = struct.unpack("<Q", f.read(8))
            f.seek(n_points * 24, 1)
            images[image_id] = (qvec, tvec, name.decode())
    return images


def read_colmap_points(path):
    xyzs, colors = [], []
    with path.open("rb") as f:
        count, = struct.unpack("<Q", f.read(8))
        for _ in range(count):
            f.read(8)
            xyzs.append(struct.unpack("<3d", f.read(24)))
            colors.append(struct.unpack("<3B", f.read(3)))
            f.read(8)
            n_track, = struct.unpack("<Q", f.read(8))
            f.seek(n_track * 8, 1)
    return np.asarray(xyzs), np.asarray(colors, dtype=np.uint8)


def colmap_pose(qvec, tvec):
    # COLMAP stores camera-from-world: qvec rotates world into camera.
    R_cw = Rotation.from_quat([qvec[1], qvec[2], qvec[3], qvec[0]]).as_matrix()
    R_wc = R_cw.T
    return -R_wc @ tvec, R_wc


def read_pose_file(path):
    result = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) != 8:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, fields[1:])
        R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        R_wc = R_cw.T
        result[fields[0]] = (-R_wc @ np.array([tx, ty, tz]), R_wc)
    return result


def frame_index(name):
    return int(Path(name).stem.split("_")[-1])


def evaluator_alignment(images):
    # Same map-only Umeyama inputs and helper as evaluate_deduplicated_pnp.py.
    from evaluate_deduplicated_pnp import interpolate_gt, umeyama_alignment

    rgb_ts = np.loadtxt(RGB_TIMESTAMPS, dtype=np.int64) / 1e6
    gt = np.loadtxt(GROUND_TRUTH, comments="#")
    gt_rotations = Rotation.from_quat(gt[:, 4:8])
    centers, indices = [], []
    for qvec, tvec, name in images.values():
        center, _ = colmap_pose(qvec, tvec)
        centers.append(center)
        indices.append(frame_index(name))
    positions, _ = interpolate_gt(np.asarray(indices), rgb_ts, gt[:, 0],
                                  gt[:, 1:4], gt_rotations)
    return umeyama_alignment(np.asarray(centers), positions), (rgb_ts, gt)


def aligned_pose(pose, sim3):
    center, R_wc = pose
    scale, R_align, translation = sim3
    return scale * (R_align @ center) + translation, R_align @ R_wc


def event_ground_truth(frame, time_data, sim3):
    rgb_ts, gt = time_data
    timestamp = rgb_ts[frame]
    gt_rotation = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))([timestamp]).as_matrix()[0]
    gt_position = np.array([np.interp(timestamp, gt[:, 0], gt[:, axis])
                            for axis in range(1, 4)])
    # Evaluator convention: supplied GT is camera 0; T_cam1_cam0 maps cam 0
    # coordinates into event camera 1. T_world_cam1=T_world_cam0*inverse(T_cam1_cam0).
    R_wc = gt_rotation @ R_10.T
    center = gt_position - gt_rotation @ R_10.T @ t_10
    # Ground truth is already expressed in the evaluator's aligned world frame.
    # The map Sim(3) applies to COLMAP poses, not to this interpolated GT pose.
    return center, R_wc


def log_camera(path, pose, color, label, radius, scale=FRUSTUM_SCALE):
    center, R_wc = pose
    # Pinhole generates a real frustum. Camera axes use local +X right, +Y down,
    # +Z forward, matching COLMAP/Rerun's pinhole convention.
    rr.log(path + "/camera", rr.Transform3D(translation=center, mat3x3=R_wc))
    rr.log(path + "/camera", rr.Pinhole(focal_length=(500.0, 500.0),
                                         resolution=(640.0, 480.0),
                                         image_plane_distance=scale,
                                         camera_xyz=rr.ViewCoordinates.RDF))
    rr.log(path + "/camera", rr.ViewCoordinates.RDF)
    rr.log(path + "/camera_center", rr.Points3D([center], colors=[color], radii=radius))
    rr.log(path + "/orientation", rr.Arrows3D(
        origins=np.repeat(center[None, :], 3, axis=0),
        vectors=(R_wc @ np.eye(3)).T * (scale * 0.48),
        colors=[[235, 70, 70], [80, 210, 100], [90, 140, 255]], radii=scale * 0.025))
    rr.log(path, rr.TextDocument(label, media_type="text/markdown"))


def csv_rows(path, key):
    with path.open(newline="") as f:
        return {row[key]: row for row in csv.DictReader(f)}


def log_correspondence_diagnostic(stem, image, row, saved_logs):
    base = f"world/diagnostics/{stem}"
    rendered = Image.open(image).convert("RGB")
    draw = ImageDraw.Draw(rendered, "RGBA")
    entry = saved_logs["loc"][image.name]
    candidates = [c for c in entry.get("log_clusters", [])
                  if isinstance(c.get("PnP_ret"), dict)]
    if not candidates:
        raise AssertionError(f"No saved PnP candidate data for {image.name}")
    cluster = max(candidates, key=lambda c: c["PnP_ret"].get("num_inliers", 0))
    pixels = np.asarray(cluster["keypoints_query"], dtype=float)
    inlier_mask = np.asarray(cluster["PnP_ret"]["inlier_mask"], dtype=bool)
    if len(pixels) != len(inlier_mask):
        raise AssertionError(f"PnP pixel/mask mismatch for {image.name}")
    width, height = rendered.size
    for x in range(1, 4):
        draw.line((width * x / 4, 0, width * x / 4, height), fill=(235, 235, 235, 125), width=1)
    for y in range(1, 4):
        draw.line((0, height * y / 4, width, height * y / 4), fill=(235, 235, 235, 125), width=1)
    for (x, y), is_inlier in zip(pixels, inlier_mask):
        x, y = int(round(x)), int(round(y))
        color = (0, 235, 100, 230) if is_inlier else (255, 70, 50, 210)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color, outline=(255, 255, 255, 200))
        rr.log(base + "/event_representation_with_pnp", rr.Image(np.asarray(rendered)))

        n = int(inlier_mask.sum())
        candidate_count = len(inlier_mask)
        inlier_ratio = n / candidate_count if candidate_count else 0.0

        text = (
            f"**{stem}**  |  {row['representation']}  |  frame {row['query_frame']}\n\n"
            f"PnP candidates: {candidate_count}  ·  RANSAC inliers: {n}  ·  "
            f"inlier ratio: {inlier_ratio:.1%}\n\n"
            f"4×4 occupied cells: {row['inlier_grid_cells_4x4']}/16  ·  "
            f"bbox coverage: {float(row['inlier_bbox_fraction']):.1%}  ·  "
            f"hull coverage: {float(row['inlier_convex_hull_fraction']):.1%}"
        )
        rr.log(base + "/statistics", rr.TextDocument(text, media_type="text/markdown"))
        rr.log(base + "/statistics", rr.TextDocument(text, media_type="text/markdown"))


def main():
    for path in (MAP / "images.bin", MAP / "points3D.bin", POSES, RGB_POSES,
                 ERRORS, DIAGNOSTICS, RGB_TIMESTAMPS, GROUND_TRUTH):
        if not path.exists():
            raise FileNotFoundError(path)
    images = read_colmap_images(MAP / "images.bin")
    point_xyz, point_rgb = read_colmap_points(MAP / "points3D.bin")
    sim3, time_data = evaluator_alignment(images)
    scale, R_align, translation = sim3
    map_xyz = scale * (point_xyz @ R_align.T) + translation
    event_poses = read_pose_file(POSES)
    rgb_poses = read_pose_file(RGB_POSES)
    errors = csv_rows(ERRORS, "query")
    diagnostics = csv_rows(DIAGNOSTICS, "query")
    with LOGS.open("rb") as f:
        saved_logs = pickle.load(f)
    required = [q[1] for q in QUERIES]
    assert set(required) == set(errors) == set(diagnostics), "Saved query records incomplete"

    gt_by_frame = {frame: event_ground_truth(frame, time_data, sim3) for frame in (500, 1770)}
    estimated = {}
    for _, filename, _, frame in QUERIES:
        if filename not in event_poses:
            raise AssertionError(f"Saved localization failed or missing: {filename}")
        estimated[Path(filename).stem] = aligned_pose(event_poses[filename], sim3)
        row = errors[filename]
        gt_center, gt_R = gt_by_frame[frame]
        center, R_wc = estimated[Path(filename).stem]
        pos_mm = np.linalg.norm(center - gt_center) * 1000
        rot_deg = np.degrees(Rotation.from_matrix(gt_R.T @ R_wc).magnitude())
        assert abs(pos_mm - float(row["position_error_mm"])) < 0.08, (filename, pos_mm, row)
        assert abs(rot_deg - float(row["rotation_error_deg"])) < 0.02, (filename, rot_deg, row)

    temp_out = OUT.with_suffix(".tmp.rrd")
    stream = rr.RecordingStream("VAMR WP2 event-camera localization")
    rr.save(temp_out, recording=stream)
    with stream:
        rr.log("world/map/point_cloud", rr.Points3D(map_xyz, colors=point_rgb, radii=0.008))
        rgb_centers = []
        for name, pose in rgb_poses.items():
            pose = aligned_pose(pose, sim3)
            rgb_centers.append(pose[0])
            log_camera("world/map/rgb_reference_cameras/" + Path(name).stem,
                       pose, RGB_BLUE, "RGB REFERENCE", 0.012, FRUSTUM_SCALE * 0.65)
        if len(rgb_centers) > 1:
            rr.log("world/map/rgb_reference_trajectory", rr.LineStrips3D(
                [np.asarray(rgb_centers)], colors=[RGB_BLUE], radii=0.004))

        # Static full-scene overview: each ground-truth pose appears once.
        for frame, pose in gt_by_frame.items():
            log_camera(f"world/event_localization/ground_truth/frame_{frame:04d}",
                       pose, GREEN, f"GROUND TRUTH · FRAME {frame}", 0.028)
        for _, filename, representation, frame in QUERIES:
            stem = Path(filename).stem
            label = (f"ESTIMATE: {representation} · FRAME {frame}\n"
                     f"position error {float(errors[filename]['position_error_mm']):.1f} mm · "
                     f"rotation error {float(errors[filename]['rotation_error_deg']):.2f}°")
            log_camera(f"world/event_localization/estimated/{stem}", estimated[stem],
                       ORANGE, label, 0.022)
            gt_center = gt_by_frame[frame][0]
            rr.log(f"world/event_localization/pose_comparisons/frame_{frame:04d}/{stem}",
                   rr.LineStrips3D([[gt_center, estimated[stem][0]]], colors=[GT_LINE], radii=0.006))
            diag = diagnostics[filename]
            diag["representation"] = representation
            log_correspondence_diagnostic(stem, IMAGE_DIR / filename, diag, saved_logs)

        # Two sequence timestamps. Static entities above preserve overview;
        # temporal diagnostics and query markers are selectable by frame.
        for frame in (500, 1770):
            rr.set_time("query_frame", sequence=frame)
            rr.log(f"world/timeline/frame_{frame:04d}/ground_truth_center",
                   rr.Points3D([gt_by_frame[frame][0]], colors=[GREEN], radii=0.028))
            for _, filename, _, query_frame in QUERIES:
                if query_frame != frame:
                    continue
                stem = Path(filename).stem
                rr.log(f"world/timeline/frame_{frame:04d}/estimates/{stem}",
                       rr.Points3D([estimated[stem][0]], colors=[ORANGE], radii=0.022))
                rr.log(f"world/timeline/frame_{frame:04d}/diagnostics/{stem}/image",
                       rr.Image(np.asarray(Image.open(IMAGE_DIR / filename))))
    # Preserve original recording only after the replacement has been emitted.
    if not temp_out.exists() or temp_out.stat().st_size == 0:
        raise RuntimeError("Rerun did not produce a recording")
    if OUT.exists():
        shutil.copy2(OUT, BACKUP)
    temp_out.replace(OUT)
    print(f"Saved {OUT}")
    print(f"Map-to-GT Sim(3): scale={scale:.9f}, translation={translation.tolist()}")
    print(f"Previous recording backup: {BACKUP if BACKUP.exists() else 'not present'}")
    print(f"Open with: rerun {OUT}")


if __name__ == "__main__":
    main()
