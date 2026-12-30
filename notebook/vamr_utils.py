"""Helpers shared by the VAMR mini-project notebooks.

Conventions (same as the team repo):
- EDS sequence folder: images/frame_XXXXXXXXXX.png, images_timestamps.txt (µs),
  events.h5 (datasets x, y, t, p at the root, t in µs), stamped_groundtruth.txt
  (t tx ty tz qx qy qz qw; t in s), and a Kalibr calibration YAML
  (cam0 = RGB camera, cam1 = event camera).
- Ground truth is treated as the pose of the RGB camera (cam0), camera-to-world.
- All times inside these helpers are in SECONDS.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


# ----------------------------------------------------------------------------
# Time
# ----------------------------------------------------------------------------

def to_seconds(t) -> np.ndarray:
    """Convert a timestamp array to seconds, guessing the unit from its span.

    A sequence lasts at most a few minutes: a span above 1e4 means µs (or ns).
    """
    t = np.asarray(t, dtype=np.float64)
    span = float(t.max() - t.min()) if t.size > 1 else 0.0
    if span > 1e10:
        return t / 1e9
    if span > 1e4:
        return t / 1e6
    return t


def frame_index(name: str) -> int:
    """'frame_0000000500.png' -> 500"""
    return int(re.findall(r"\d+", Path(name).stem)[-1])


# ----------------------------------------------------------------------------
# Loading EDS files
# ----------------------------------------------------------------------------

def find_calib_yaml(seq_dir: Path) -> Path | None:
    cands = sorted(Path(seq_dir).rglob("*.yaml")) + sorted(Path(seq_dir).rglob("*.yml"))
    for c in cands:
        if "cam0" in c.read_text(errors="ignore"):
            return c
    return None


def load_kalibr_calib(path: Path) -> dict:
    """Read a Kalibr camchain YAML into {'cam0': {...}, 'cam1': {...}}.

    Each camera gets: K (3x3), dist (k1,k2,p1,p2), size (w,h),
    colmap_opencv (fx,fy,cx,cy,k1,k2,p1,p2) and, if present, T_cn_cnm1 (4x4).
    """
    import yaml

    raw = yaml.safe_load(Path(path).read_text())
    out = {}
    for cam, c in raw.items():
        if not str(cam).startswith("cam"):
            continue
        fx, fy, cx, cy = c["intrinsics"]
        dist = list(c.get("distortion_coeffs", [0, 0, 0, 0]))[:4]
        dist += [0.0] * (4 - len(dist))
        d = {
            "K": np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float),
            "dist": np.array(dist, dtype=float),
            "size": tuple(int(v) for v in c["resolution"]),
            "camera_model": c.get("camera_model"),
            "distortion_model": c.get("distortion_model"),
            "colmap_opencv": [fx, fy, cx, cy, *dist],
        }
        if "T_cn_cnm1" in c:
            d["T_cn_cnm1"] = np.array(c["T_cn_cnm1"], dtype=float)
        out[cam] = d
    return out


def load_ground_truth(path: Path):
    """Returns (t [s], positions Nx3, Rotation) of the RGB camera, camera-to-world."""
    gt = np.loadtxt(path, comments="#")
    t = to_seconds(gt[:, 0])
    order = np.argsort(t)
    gt, t = gt[order], t[order]
    return t, gt[:, 1:4], Rotation.from_quat(gt[:, 4:8])  # scipy order: x, y, z, w


def interpolate_pose(t_query, t_gt, pos_gt, rot_gt: Rotation):
    """Linear (position) / SLERP (rotation) interpolation. Queries outside the GT
    time range return NaN positions and are flagged in the returned mask."""
    t_query = np.atleast_1d(np.asarray(t_query, dtype=float))
    valid = (t_query >= t_gt[0]) & (t_query <= t_gt[-1])
    pos = np.full((len(t_query), 3), np.nan)
    quat = np.full((len(t_query), 4), np.nan)
    if valid.any():
        tq = t_query[valid]
        pos[valid] = np.stack([np.interp(tq, t_gt, pos_gt[:, k]) for k in range(3)], 1)
        quat[valid] = Slerp(t_gt, rot_gt)(tq).as_quat()
    return pos, quat, valid


# ----------------------------------------------------------------------------
# Events
# ----------------------------------------------------------------------------

class EventFile:
    """Lazy access to an EDS events.h5 (x, y, t, p at the root; t sorted)."""

    def __init__(self, path: Path):
        import h5py

        self.f = h5py.File(path, "r")
        g = self.f["events"] if "events" in self.f else self.f
        self.x, self.y, self.t, self.p = (g[k] for k in ("x", "y", "t", "p"))
        self.n = self.t.shape[0]
        # time unit of the raw file, from the span of the first/last event
        span = float(self.t[self.n - 1]) - float(self.t[0])
        self.to_s = 1e-9 if span > 1e10 else (1e-6 if span > 1e4 else 1.0)

    def index_at(self, t_s: float) -> int:
        """First event index with time >= t_s (binary search on disk)."""
        lo, hi, target = 0, self.n, t_s / self.to_s
        while lo < hi:
            mid = (lo + hi) // 2
            if self.t[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def window(self, t0_s: float, t1_s: float):
        """Events with t in [t0, t1) as arrays (t in seconds)."""
        a, b = self.index_at(t0_s), self.index_at(t1_s)
        return (np.asarray(self.t[a:b], np.float64) * self.to_s,
                np.asarray(self.x[a:b]), np.asarray(self.y[a:b]), np.asarray(self.p[a:b]))


def event_count_image(x, y, p, size=(640, 480), signed=False):
    w, h = size
    img = np.zeros((h, w), np.float32)
    val = np.where(np.asarray(p) > 0, 1.0, -1.0) if signed else 1.0
    np.add.at(img, (np.asarray(y, int), np.asarray(x, int)), val)
    return img


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------

def umeyama_sim3(src: np.ndarray, dst: np.ndarray):
    """Least-squares s, R, t with dst ≈ s * R @ src + t (Umeyama 1991)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = np.trace(np.diag(D) @ S) / var_s
    t = mu_d - s * R @ mu_s
    return s, R, t


def colmap_camera_to_world(image):
    """pycolmap Image -> (camera centre C, rotation R_wc) in map coordinates."""
    pose = image.cam_from_world()
    pose = pose() if callable(pose) else pose
    R_cw = pose.rotation.matrix()
    t_cw = np.asarray(pose.translation, float)
    R_wc = R_cw.T
    return -R_wc @ t_cw, R_wc


def event_query_camera(calibration: dict) -> dict:
    """Return query-side event camera model from parsed or notebook cam1 data."""
    cam = calibration.get("cam1", calibration)
    params = cam.get("colmap_opencv", cam.get("params"))
    if params is None and "cam1_opencv" in calibration:
        params = calibration["cam1_opencv"]
    if params is None:
        raise ValueError("cam1 OpenCV parameters are missing")
    params = list(params)
    if len(params) != 8:
        raise ValueError(f"cam1 OpenCV model requires 8 parameters, got {len(params)}")
    width, height = cam["size"]
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("cam1 image dimensions must be positive")
    fx, fy, cx, cy, *dist = params
    K = cam.get("K", [[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    distortion = cam.get("dist", dist)
    return {"camera_name": "cam1", "width": int(width), "height": int(height),
            "K": np.asarray(K, dtype=float).copy(),
            "dist": np.asarray(distortion, dtype=float).copy(),
            "colmap_opencv": params}


def rgb_world_pose_to_event(center_W_rgb, rotation_W_rgb: Rotation, T_event_rgb):
    """Convert T_W_cam0 to T_W_cam1 once, using T_cam1_cam0 calibration."""
    from ground_truth import rgb_pose_to_event
    return rgb_pose_to_event(center_W_rgb, rotation_W_rgb, T_event_rgb)


def event_pnp_pose_to_world(cam_from_world):
    """Invert COLMAP's T_cam1_world result to T_world_cam1 (camera-to-world)."""
    rotation_event_world = cam_from_world.rotation
    translation_event_world = np.asarray(cam_from_world.translation, dtype=float)
    rotation_world_event = rotation_event_world.inv()
    center_world_event = -rotation_world_event.apply(translation_event_world)
    return center_world_event, rotation_world_event


def pose_from_hloc_line(qw, qx, qy, qz, tx, ty, tz):
    """hloc results line (world-to-camera, COLMAP quaternion w,x,y,z) -> (C, R_wc)."""
    R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    t_cw = np.array([tx, ty, tz], float)
    R_wc = R_cw.T
    return -R_wc @ t_cw, R_wc


def read_hloc_results(path: Path) -> dict:
    """{query name: (C, R_wc)} from an hloc localize_sfm results file."""
    out = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 8:
            out[parts[0]] = pose_from_hloc_line(*map(float, parts[1:]))
    return out


def rotation_error_deg(R_a, R_b) -> float:
    return float(np.degrees(Rotation.from_matrix(R_a.T @ R_b).magnitude()))


def recall_table(pos_err_m, rot_err_deg, thresholds=((0.05, 2), (0.10, 5), (0.25, 10))):
    """Fraction of queries with position AND rotation error below each threshold.
    Failed localizations should be passed as inf so they count as misses."""
    pos_err_m, rot_err_deg = np.asarray(pos_err_m, float), np.asarray(rot_err_deg, float)
    return {f"{int(m * 100)} cm / {d}°": float(np.mean((pos_err_m <= m) & (rot_err_deg <= d)))
            for m, d in thresholds}


def write_query_list(path: Path, names, colmap_opencv, size):
    """hloc query file: 'name OPENCV w h fx fy cx cy k1 k2 p1 p2' per line."""
    w, h = size
    params = " ".join(f"{v:.10g}" for v in colmap_opencv)
    Path(path).write_text("".join(f"{n} OPENCV {w} {h} {params}\n" for n in names))


# ----------------------------------------------------------------------------
# E2VID (in-process, no text files)
# ----------------------------------------------------------------------------

class E2VID:
    """Run the pretrained E2VID network on event windows we cut ourselves.

    Usage:
        net = E2VID(e2vid_repo_dir, weights_path, size=(640, 480))
        img = net.reconstruct([win1, win2, ...])   # list of (t, x, y, p) arrays
    The network is recurrent: every call starts from an empty state, feeds the
    windows in order and returns the image after the LAST window (uint8, HxW).
    """

    def __init__(self, repo_dir, weights, size=(640, 480), auto_hdr=True):
        import argparse
        import sys
        import tempfile

        repo_dir = str(repo_dir)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        import torch
        from image_reconstructor import ImageReconstructor
        from options.inference_options import set_inference_options
        from utils.inference_utils import events_to_voxel_grid_pytorch
        from utils.loading_utils import load_model

        parser = argparse.ArgumentParser()
        set_inference_options(parser)
        self.opts = parser.parse_args([])
        self.opts.auto_hdr = auto_hdr
        self.opts.display = False
        self.opts.show_events = False
        self.opts.output_folder = tempfile.mkdtemp(prefix="e2vid_")
        self.opts.dataset_name = "tmp"
        self.torch = torch
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = load_model(str(weights)).to(self.device).eval()
        self.w, self.h = size
        self._Reconstructor = ImageReconstructor
        self._voxel = events_to_voxel_grid_pytorch

    def reconstruct(self, windows):
        import cv2
        from pathlib import Path

        rec = self._Reconstructor(self.model, self.h, self.w, self.model.num_bins, self.opts)
        out_dir = Path(self.opts.output_folder) / self.opts.dataset_name
        last_id = None
        for k, (t, x, y, p) in enumerate(windows):
            if len(t) < 10:
                continue
            ev = np.stack([t, x, y, (np.asarray(p) > 0)], 1).astype(np.float64)
            tensor = self._voxel(ev, num_bins=self.model.num_bins, width=self.w,
                                 height=self.h, device=self.device)
            rec.update_reconstruction(tensor, k, float(t[-1]))
            last_id = k
        if last_id is None:
            return None
        img = cv2.imread(str(out_dir / f"frame_{last_id:010d}.png"), cv2.IMREAD_GRAYSCALE)
        for f in out_dir.glob("frame_*.png"):
            f.unlink()
        return img


def split_windows(t, x, y, p, mode="duration", size=0.05):
    """Split an event slice into consecutive windows.
    mode='duration': size in seconds; mode='count': size = events per window."""
    if mode == "duration":
        edges = np.arange(t[0], t[-1] + size, size)
        idx = np.searchsorted(t, edges)
    else:
        idx = np.arange(0, len(t) + int(size), int(size))
        idx[-1] = min(idx[-1], len(t))
    return [(t[a:b], x[a:b], y[a:b], p[a:b]) for a, b in zip(idx[:-1], idx[1:]) if b > a]
