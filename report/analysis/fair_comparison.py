"""Fair WP1/WP2/WP3 comparison (report Section "Toward a fair comparison").

Every method gets, per query,
  * the SAME map candidates: NetVLAD top-K registered map images, retrieved once from the
    run4 count image of the centred 10 ms window (run4 normalisation),
  * the SAME pose solver: all 2D-3D pairs of the K candidates pooled into one
    pycolmap.estimate_and_refine_absolute_pose (12 px), no covisibility clustering,
    repeated for several RANSAC seeds,
  * the SAME event windows: centred 10 ms [t-5, t+5) and trailing 20 ms [t-20, t),
  * the SAME per-step timers (CUDA-synchronised, after a warm-up) on one GPU.

Frame methods (RGB, count, time surface, E2VID): SuperPoint (superpoint_aachen) + LightGlue
against the map's own SuperPoint features; a match inherits the 3D point of the map keypoint
(as hloc localize_sfm). Query features are rounded to float16 as hloc stores them.
EI-Nexus: event voxel grid vs. grayscale map image; a map-side keypoint is lifted to the 3D
point of the nearest SfM keypoint within 3 px (as WP3).

Writes only poses + diagnostics + timings; evaluation is done by fair_evaluate.py.
"""
import argparse
import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import pandas as pd
import pycolmap
import torch
from scipy.spatial import cKDTree

import os
_here = Path(__file__).resolve().parents[2]
REPO = Path(os.environ.get("VAMR_REPO", _here if (_here / "hloc/hloc").is_dir() else Path.home() / "vamr-mini-project"))
sys.path.insert(0, str(REPO / "hloc"))
from hloc import extract_features, extractors, match_features, matchers  # noqa: E402
from hloc.utils.base_model import dynamic_load  # noqa: E402

W, H = 640, 480
TAU_US = 5_000
WINDOWS = {"c10": (-5_000, 5_000), "t20": (-20_000, 0)}
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
MAXQ = None
CHUNK = None


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    elif DEV.type == "mps":
        torch.mps.synchronize()


class Timer:
    def __init__(self):
        self.t = defaultdict(float)

    def __call__(self, key):
        timer = self

        class _C:
            def __enter__(self_):
                sync(); self_.t0 = time.perf_counter()

            def __exit__(self_, *a):
                sync(); timer.t[key] += time.perf_counter() - self_.t0
        return _C()


def lower_bound(ds, value):
    lo, hi = 0, len(ds)
    while lo < hi:
        mid = (lo + hi) // 2
        if int(ds[mid]) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def read_events(h5, a, b):
    i, j = lower_bound(h5["t"], a), lower_bound(h5["t"], b)
    return (np.asarray(h5["t"][i:j], np.int64), np.asarray(h5["x"][i:j], np.int64),
            np.asarray(h5["y"][i:j], np.int64), np.asarray(h5["p"][i:j], np.int64))


def count_image(x, y):  # run4 _make_event_images
    counts = np.zeros((H, W), np.uint32)
    np.add.at(counts, (y, x), 1)
    nz = counts[counts > 0]
    scale = max(float(np.percentile(nz, 99.5)), 1.0) if len(nz) else 1.0
    return (np.clip(np.sqrt(counts.astype(np.float32) / scale), 0, 1) * 255).astype(np.uint8)


def time_surface(ts, x, y, end):  # run4 _make_event_images, tau = 5 ms
    last = np.full((H, W), -1, np.int64)
    np.maximum.at(last, (y, x), ts)
    out = np.zeros((H, W), np.uint8)
    act = last >= 0
    out[act] = (np.exp(-(end - last[act]).astype(np.float32) / TAU_US) * 255).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------- models
class Models:
    def __init__(self, data_root):
        self.sp = dynamic_load(extractors, "superpoint")(
            extract_features.confs["superpoint_aachen"]["model"]).eval().to(DEV)
        self.lg = dynamic_load(matchers, "lightglue")(
            match_features.confs["superpoint+lightglue"]["model"]).eval().to(DEV)
        self.nv = dynamic_load(extractors, "netvlad")(
            extract_features.confs["netvlad"]["model"]).eval().to(DEV)
        # E2VID (run4 assets and helpers)
        sys.path.insert(0, str(REPO / "scripts/analysis"))
        from run_e2vid_wp2_pilot import build_model, make_voxel, read_events as e2_read
        repo = (data_root / "assets/rpg_e2vid").resolve()
        sys.path.insert(0, str(repo))
        if DEV.type != "cuda":  # rpg_e2vid's CudaTimer needs CUDA events; use its CPU timer instead
            import utils.timers as e2_timers
            e2_timers.CudaTimer = e2_timers.Timer
            import utils.inference_utils as e2_iu
            e2_iu.CudaTimer = e2_timers.Timer
        from utils.inference_utils import CropParameters, EventPreprocessor
        self.e2_repo = repo
        self.e2, _ = build_model(repo, (data_root / "assets/E2VID_lightweight.pth.tar").resolve(), DEV)
        self.e2_pre = EventPreprocessor(SimpleNamespace(no_normalize=False, hot_pixels_file=None, flip=False))
        self.e2_crop = CropParameters(W, H, self.e2.num_encoders)
        self.e2_voxel, self.e2_read = make_voxel, e2_read
        # EI-Nexus (as notebook WP3)
        from omegaconf import OmegaConf
        ein_dir = REPO / "data/ei-nexus"
        sys.path.insert(0, str(ein_dir))
        from core.modules.EIM import EIM
        spec = importlib.util.spec_from_file_location("ein_rep", ein_dir / "datasets/representations.py")
        self.ein_rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.ein_rep)
        self.ein = EIM(OmegaConf.load(ein_dir / "configs/model/SP_LG.yaml"), DEV.type)
        ckpt = Path(torch.hub.get_dir()) / "ei-nexus/MVSEC_EI_SP_LG_ft_Stage2.pth"
        self.ein.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
        self.ein = self.ein.to(DEV).eval()

    @torch.no_grad()
    def superpoint(self, gray_u8):
        img = torch.from_numpy(gray_u8.astype(np.float32) / 255.0)[None, None].to(DEV)
        p = self.sp({"image": img})
        # hloc stores features as float16 (extract_features.main, as_half=True)
        return {k: p[k][0].half().float() for k in ("keypoints", "scores", "descriptors")}

    @torch.no_grad()
    def lightglue(self, q, ref):
        data = {"keypoints0": q["keypoints"][None], "descriptors0": q["descriptors"][None],
                "scores0": q["scores"][None], "image0": torch.empty((1, 1, H, W)),
                "keypoints1": ref["keypoints"][None], "descriptors1": ref["descriptors"][None],
                "scores1": ref["scores"][None], "image1": torch.empty((1, 1, H, W))}
        return self.lg(data)["matches0"][0].cpu().numpy()

    @torch.no_grad()
    def netvlad(self, gray_u8):
        rgb = np.repeat(gray_u8[..., None], 3, axis=2).astype(np.float32) / 255.0
        img = torch.from_numpy(rgb.transpose(2, 0, 1))[None].to(DEV)
        return self.nv({"image": img})["global_descriptor"][0]

    @torch.no_grad()
    def e2vid(self, h5, t0_src, a, b):
        state = None
        start = max(t0_src, a - 1_000_000)
        for s in range(start, a, 10_000):
            ev = self.e2_read(h5, s, min(s + 10_000, a))
            if not len(ev):
                continue
            vox = self.e2_pre(self.e2_voxel(ev, self.e2.num_bins, self.e2_repo, DEV).unsqueeze(0))
            _, state = self.e2(self.e2_crop.pad(vox), state)
        ev = self.e2_read(h5, a, b)
        vox = self.e2_pre(self.e2_voxel(ev, self.e2.num_bins, self.e2_repo, DEV).unsqueeze(0))
        pred, _ = self.e2(self.e2_crop.pad(vox), state)
        img = pred[0, 0, self.e2_crop.iy0:self.e2_crop.iy1, self.e2_crop.ix0:self.e2_crop.ix1].clamp(0, 1)
        return np.round(img.cpu().numpy() * 255).astype(np.uint8)

    @torch.no_grad()
    def ein_match(self, ts, x, y, p, map_gray_u8):
        t = (ts - ts[0]).astype(np.float64) / 1e6
        vox = self.ein_rep.events_to_voxel_grid({"x": x, "y": y, "t": t, "p": p.astype(np.float32)}, (16, H, W))
        mask = np.zeros((H, W), bool); mask[y, x] = True
        img = torch.from_numpy(map_gray_u8.astype(np.float32))[None, None].to(DEV)
        try:
            _, _, m = self.ein(vox[None].to(DEV), img, torch.from_numpy(mask)[None, None].to(DEV))
        except RuntimeError:  # their LightGlue wrapper crashes on zero matches
            return np.zeros((0, 2)), np.zeros((0, 2))
        k0, k1 = m["matched_kpts0"][0], m["matched_kpts1"][0]   # (y, x)
        return k0[:, [1, 0]].cpu().numpy(), k1[:, [1, 0]].cpu().numpy()


# ----------------------------------------------------------------------------- per sequence
def pnp(p2d, p3d, cam, seed):
    if len(p2d) < 4:
        return None
    return pycolmap.estimate_and_refine_absolute_pose(
        np.asarray(p2d, np.float64), np.asarray(p3d, np.float64), cam,
        estimation_options={"ransac": {"max_error": 12.0, "random_seed": int(seed)}})


def run_sequence(M, seq, run, data, out, K, seeds, methods, windows, query_run=None, map_data=None):
    """Map from `run`; queries (timestamps, events, RGB frames) from `query_run`/`data` (default: same)."""
    out.mkdir(parents=True, exist_ok=True)
    query_run = query_run or run
    map_data = map_data or data          # map images come from the map sequence
    prepared = json.loads((query_run / "prepared_sequence.json").read_text())
    cal = json.loads((query_run / "camera_calibration_resolved.json").read_text())
    cams = {"cam0": pycolmap.Camera(model="OPENCV", width=W, height=H, params=list(cal["cam0_opencv"])),
            "cam1": pycolmap.Camera(model="OPENCV", width=W, height=H, params=list(cal["cam1_opencv"]))}
    rec = pycolmap.Reconstruction(str(run / "map/reconstruction"))
    registered = {im.name: im for im in rec.images.values() if im.has_pose}
    names = sorted(registered)
    p3d_ids = {n: np.array([p.point3D_id if p.has_point3D() else -1 for p in registered[n].points2D])
               for n in names}
    with h5py.File(run / "map/map_netvlad.h5", "r") as f:
        db = torch.from_numpy(np.stack([f[n]["global_descriptor"][()] for n in names]).astype(np.float32)).to(DEV)
    map_feats, map_imgs, trees = {}, {}, {}

    def mfeat(n):
        if n not in map_feats:
            with h5py.File(run / "map/map_superpoint.h5", "r") as f:
                map_feats[n] = {k: torch.from_numpy(f[n][k][()].astype(np.float32)).to(DEV)
                                for k in ("keypoints", "scores", "descriptors")}
                map_feats[n]["descriptors"] = map_feats[n]["descriptors"]
        return map_feats[n]

    def mimg(n):
        if n not in map_imgs:
            map_imgs[n] = cv2.imread(str(map_data / "images" / n), cv2.IMREAD_GRAYSCALE)
        return map_imgs[n]

    def tree(n):
        if n not in trees:
            ok = p3d_ids[n] >= 0
            xy = np.array([p.xy for p in registered[n].points2D])
            trees[n] = (cKDTree(xy[ok]), p3d_ids[n][ok]) if ok.any() else None
        return trees[n]

    rgb_ts = np.loadtxt(data / "images_timestamps.txt", dtype=np.int64)
    rows, cand_rows = [], []
    if (out / "fair_poses.partial.csv").is_file() and (out / "fair_candidates.partial.csv").is_file():
        rows = pd.read_csv(out / "fair_poses.partial.csv").to_dict("records")       # resume
        cand_rows = pd.read_csv(out / "fair_candidates.partial.csv").to_dict("records")
    done = {int(r["frame"]) for r in cand_rows}
    new = 0
    h5 = h5py.File(data / "events.h5", "r")
    t0_src = int(h5["t"][0])

    def warmup():
        g = mimg(names[0])
        f = M.superpoint(g); M.lightglue(f, mfeat(names[0])); M.netvlad(g)
        ts, x, y, p = read_events(h5, int(rgb_ts[len(rgb_ts) // 2]) - 5000, int(rgb_ts[len(rgb_ts) // 2]) + 5000)
        if len(ts) >= 2:
            M.ein_match(ts, x, y, p, g)
    warmup()

    for q in prepared["query_windows"][:MAXQ]:
        frame, t = int(q["frame"]), int(rgb_ts[int(q["frame"])])
        if frame in done:
            continue
        if CHUNK is not None and new >= CHUNK:
            h5.close()
            return False          # more queries left; caller restarts the process
        new += 1
        # ---- shared retrieval: run4 count image of the centred 10 ms window -> NetVLAD top-K
        T = Timer()
        with T("retrieval"):
            ts, x, y, p = read_events(h5, t - 5000, t + 5000)
            d = M.netvlad(count_image(x, y))
            cands = [names[i] for i in torch.topk(db @ d, min(K, len(names))).indices.cpu().numpy()]
        cand_rows.append({"sequence": seq, "frame": frame, "candidates": " ".join(cands),
                          "retrieval_seconds": T.t["retrieval"]})
        jobs = []
        if "RGB" in methods:
            jobs.append(("RGB", "none"))
        for m in methods:
            if m != "RGB":
                jobs += [(m, w) for w in windows]
        for method, wname in jobs:
            T = Timer()
            p2d, p3d, raw = [], [], 0
            n_events = 0
            if method == "EINexus":
                a, b = t + WINDOWS[wname][0], t + WINDOWS[wname][1]
                with T("events"):
                    ts, x, y, p = read_events(h5, a, b)
                n_events = len(ts)
                if n_events >= 2:
                    for n in cands:
                        with T("matching"):
                            ke, ki = M.ein_match(ts, x, y, p, mimg(n))
                        raw += len(ke)
                        with T("lifting"):
                            tr = tree(n)
                            if tr is not None and len(ki):
                                dist, j = tr[0].query(ki + 0.5, distance_upper_bound=3.0)
                                ok = np.isfinite(dist)
                                p2d += list(ke[ok] + 0.5); p3d += [rec.points3D[int(i)].xyz for i in tr[1][j[ok]]]
                cam = cams["cam1"]
            else:
                if method == "RGB":
                    with T("representation"):
                        img = cv2.imread(str(data / "images" / q["query"]), cv2.IMREAD_GRAYSCALE)
                    cam = cams["cam0"]
                else:
                    a, b = t + WINDOWS[wname][0], t + WINDOWS[wname][1]
                    if method == "E2VID":
                        with T("representation"):   # includes its own event reads + 1 s warm-up
                            img = M.e2vid(h5, t0_src, a, b)
                        n_events = -1
                    else:
                        with T("events"):
                            ts, x, y, p = read_events(h5, a, b)
                        n_events = len(ts)
                        with T("representation"):
                            img = count_image(x, y) if method == "count" else time_surface(ts, x, y, b)
                    cam = cams["cam1"]
                with T("features"):
                    qf = M.superpoint(img)
                kq = qf["keypoints"].cpu().numpy() + 0.5
                kp_to_3d = defaultdict(list)
                for n in cands:
                    with T("matching"):
                        m0 = M.lightglue(qf, mfeat(n))
                    with T("lifting"):
                        idx = np.where(m0 > -1)[0]
                        ids = p3d_ids[n][m0[idx]]
                        raw += len(idx)
                        for i, j3 in zip(idx[ids >= 0], ids[ids >= 0]):
                            if j3 not in kp_to_3d[i]:
                                kp_to_3d[i].append(j3)
                with T("lifting"):
                    for i, js in kp_to_3d.items():
                        for j3 in js:
                            p2d.append(kq[i]); p3d.append(rec.points3D[int(j3)].xyz)
            for k, seed in enumerate(seeds):
                tp = time.perf_counter()
                ret = pnp(p2d, p3d, cam, seed)
                tp = time.perf_counter() - tp
                if k == 0:
                    T.t["pnp"] = tp
                row = {"sequence": seq, "method": method, "window": wname, "frame": frame,
                       "query": q["query"], "timestamp_us": t, "seed": seed, "event_count": n_events,
                       "raw_matches": raw, "correspondences_2d3d": len(p2d),
                       "returned": ret is not None, "inliers": int(np.sum(ret["inlier_mask"])) if ret else 0}
                if ret is not None:
                    pose = ret["cam_from_world"]
                    qx, qy, qz, qw = np.asarray(pose.rotation.quat, float)
                    row.update(qw=qw, qx=qx, qy=qy, qz=qz,
                               **dict(zip(("tx", "ty", "tz"), np.asarray(pose.translation, float))))
                for key in ("events", "representation", "features", "matching", "lifting", "pnp"):
                    row[f"t_{key}"] = T.t.get(key, 0.0)
                rows.append(row)
            if DEV.type == "mps":   # MPS keeps cached blocks across calls; release them per method
                torch.mps.empty_cache()
        pd.DataFrame(rows).to_csv(out / "fair_poses.partial.csv", index=False)
        pd.DataFrame(cand_rows).to_csv(out / "fair_candidates.partial.csv", index=False)
        print(f"{seq} frame {frame}: done", flush=True)
    h5.close()
    pd.DataFrame(rows).to_csv(out / "fair_poses.csv", index=False)
    pd.DataFrame(cand_rows).to_csv(out / "fair_candidates.csv", index=False)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path.home() / "vamr_data/own_run4/runs")
    ap.add_argument("--run-subdir", default="hybrid_auto_v1")
    ap.add_argument("--data", type=Path, default=Path.home() / "vamr_data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--methods", nargs="+", default=["RGB", "count", "time_surface", "E2VID", "EINexus"])
    ap.add_argument("--windows", nargs="+", default=["c10", "t20"])
    ap.add_argument("--max-queries", type=int)
    ap.add_argument("--chunk", type=int, help="process at most N new queries, then exit with code 3 (resume later)")
    ap.add_argument("--seq-root", type=Path, help="folder with <seq>/events.h5 (default DATA/sequences)")
    ap.add_argument("--query-seq", help="cross-condition: queries from this sequence, map from --seqs")
    a = ap.parse_args()
    global MAXQ, CHUNK
    MAXQ, CHUNK = a.max_queries, a.chunk
    a.seq_root = a.seq_root or a.data / "sequences"
    torch.manual_seed(0)
    M = Models(a.data)
    for seq in a.seqs:
        out = a.out / seq
        if (out / "fair_poses.csv").is_file():
            print(seq, "done; skipped"); continue
        qseq = a.query_seq or seq
        finished = run_sequence(M, qseq, a.runs / seq / a.run_subdir, a.seq_root / qseq, out,
                     a.k, a.seeds, a.methods, a.windows,
                     query_run=a.runs / qseq / a.run_subdir if a.query_seq else None,
                     map_data=a.seq_root / seq)
        if not finished:
            sys.exit(3)


if __name__ == "__main__":
    main()
