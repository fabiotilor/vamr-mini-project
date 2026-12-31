"""Score the cross-sequence runs: map of the light sequence, queries (RGB frames, events) of the dark/HDR one.

Input (copied from the GPU machine): data/cross_light_dark_v1/{wp2,wp3}/<light>__<dark>/...
Map alignment: reference-only Sim(3), gate and rotation offset of the LIGHT map (from its own reference images and
GT); queries are scored against the DARK GT. This is valid because both recordings of a scene share one
motion-capture frame: after each map is aligned to its own GT with reference images only, the scene points of the
two maps agree to ~2 cm (written to out/cross_world_alignment.csv). Released poses are read as cam1, as elsewhere.
Also writes the distance and angle of every query to the nearest map camera, for cross and same-sequence queries.
Outputs: out/cross_queries.csv, out/cross_summary.csv, out/cross_world_alignment.csv, out/cross_viewpoints.csv
Run from the repo root.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import einexus_full_evaluate as ev  # noqa: E402  (sets fe.RUNS to the harmonized maps)
import fair_evaluate as fe          # noqa: E402

X = fe.ROOT / "data/cross_light_dark_v1"
OUT = HERE / "out"
PAIRS = [("01_peanuts_light", "00_peanuts_dark"), ("02_rocket_earth_light", "03_rocket_earth_dark"),
         ("06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr")]
W = [5, 10, 20, 50, 100]
NAME = {"WP1_RGB": "RGB", "WP2_E2VID": "E2VID", "WP2_count": "Count", "WP2_time_surface": "TS"}


def rec_dir(s):
    return fe.RUNS / s / "hybrid_auto_v1/map/reconstruction"


def rows_of(light, dark):
    stamps = np.loadtxt(fe.GT / dark / "images_timestamps.txt", dtype=np.int64)
    base = X / "wp2" / f"{light}__{dark}" / "localization" / dark
    jobs = [("RGB", base / "WP1_RGB/fixed_baseline", "WP1_RGB")]
    jobs += [(f"{NAME[m]} t{w}", base / m / f"trailing_{w}ms", m) for m in ("WP2_E2VID", "WP2_count", "WP2_time_surface") for w in W]
    out = []
    for label, d, m in jobs:
        if not (d / "localization_per_query.csv").is_file():
            print("missing", d); continue
        pq = pd.read_csv(d / "localization_per_query.csv")
        pq["timestamp_us"] = [int(stamps[int(f)]) for f in pq.frame]
        tmp = OUT / "_tmp_cross.csv"; pq.to_csv(tmp, index=False)
        rr = ev.load_rows(dark, m, tmp, d / "context/localization" / m / "localization_results.txt"); tmp.unlink()
        for r in rr:
            r["label"] = label
        out += rr
    for w in W:
        d = X / "wp3" / f"{light}__{dark}" / f"t{w}ms"
        rr = ev.load_rows(dark, "EI", d / "per_query_results.csv", d / "localization_results.txt")
        for r in rr:
            r["label"] = f"EI t{w}"
        out += rr
    return out


def centres(m, rec):
    """Map cameras (RGB) in the GT world: centre and world-from-camera rotation."""
    c, Rw = [], []
    for im in rec.images.values():
        P = im.cam_from_world(); Rwc = P.rotation.matrix().T
        c.append(m.s * (m.R @ (-Rwc @ P.translation)) + m.t); Rw.append(m.R @ Rwc)
    return np.array(c), np.array(Rw)


def viewpoints(m, rec, query_seq):
    """Nearest map camera (distance, viewing-direction angle) of every GT-valid query of query_seq."""
    c, Rw = centres(m, rec)
    gt = fe.GroundTruth.from_file(fe.GT / query_seq / "stamped_groundtruth.txt")
    stamps = np.loadtxt(fe.GT / query_seq / "images_timestamps.txt", dtype=np.int64)
    frames = pd.read_csv(fe.RUNS / query_seq / "hybrid_auto_v1/query_selection.csv").frame.astype(int)
    rows = []
    for f in frames:
        try:
            qc, qR = gt.interpolate_rgb(int(stamps[f]))
        except fe.GroundTruthError:
            continue
        i = int(np.argmin(np.linalg.norm(c - qc, axis=1)))
        z = qR.as_matrix()[:, 2]
        ang = np.degrees(np.arccos(np.clip(Rw[:, :, 2] @ z, -1, 1)))
        rows.append({"frame": f, "nearest_cam_m": float(np.linalg.norm(c[i] - qc)), "nearest_cam_angle_deg": float(ang[i]),
                     "min_angle_within_0p5m_deg": float(ang[np.linalg.norm(c - qc, axis=1) <= 0.5].min()) if (np.linalg.norm(c - qc, axis=1) <= 0.5).any() else np.nan})
    return rows


def table():
    """Table 5 from out/cross_queries.csv."""
    q = pd.read_csv(OUT / "cross_queries.csv")
    v = q[q.gt_valid & q.label.isin(["RGB", "E2VID t5", "Count t20", "TS t10", "EI t20"])]
    print(v.assign(ok=v.success.astype(bool)).pivot_table(index="label", columns="sequence", values="ok", aggfunc="sum", margins=True).to_string())


def main():
    if not X.is_dir():
        print("data/cross_light_dark_v1 not found: table from the compact CSV"); return table()
    ev.use_cam1_ground_truth()
    q, world, vp = [], [], []
    for light, dark in PAIRS:
        m = fe.MapEval(light, rec_dir(light), query_seq=dark)
        md = fe.MapEval(dark, rec_dir(dark))
        print(f"{light} map: gate {'ok' if m.gate else 'FAILED'} p95 {m.p95[0]:.3f} m {m.p95[1]:.2f} deg")
        for r in rows_of(light, dark):
            res = m.score(type("R", (), r))
            base = {k: r[k] for k in ("sequence", "label", "frame", "timestamp_us", "returned", "event_count", "pnp_inliers")}
            if res is None:
                q.append({**base, "map_sequence": light, "gt_valid": False}); continue
            pe, rr, rc = res
            q.append({**base, "map_sequence": light, "gt_valid": True, "pos_err_m": pe, "rot_err_corr": rc,
                      "success": bool(pe <= 0.10 and rc <= 5)})
        # shared world frame: scene points of both maps, each aligned to its own GT with reference images only
        pts = {}
        for s, mm in ((light, m), (dark, md)):
            rec = pycolmap.Reconstruction(str(rec_dir(s)))
            Xs = np.array([p.xyz for p in rec.points3D.values() if p.track.length() >= 4])
            pts[s] = (mm.s * (mm.R @ Xs.T)).T + mm.t
        dd = cKDTree(pts[light]).query(pts[dark])[0]
        self_d = cKDTree(pts[light]).query(pts[light], k=2)[0][:, 1]
        world.append({"map": light, "queries": dark, "median_nn_dark_to_light_m": np.median(dd),
                      "median_nn_light_self_m": np.median(self_d), "frac_within_5cm": (dd < 0.05).mean(),
                      "light_sim3_p95_m": m.p95[0], "dark_sim3_p95_m": md.p95[0]})
        rec_l = pycolmap.Reconstruction(str(rec_dir(light)))
        vp += [{"map": light, "queries": dark, "kind": "cross", **v} for v in viewpoints(m, rec_l, dark)]
        vp += [{"map": light, "queries": light, "kind": "same", **v} for v in viewpoints(fe.MapEval(light, rec_dir(light)), rec_l, light)]
    q = pd.DataFrame(q); q.to_csv(OUT / "cross_queries.csv", index=False)
    pd.DataFrame(world).round(4).to_csv(OUT / "cross_world_alignment.csv", index=False)
    vp = pd.DataFrame(vp); vp.to_csv(OUT / "cross_viewpoints.csv", index=False)
    print(pd.DataFrame(world).round(3).to_string(index=False))
    print(vp.groupby(["kind", "queries"])[["nearest_cam_m", "nearest_cam_angle_deg"]].median().round(3).to_string())
    v = q[q.gt_valid]
    s = v.pivot_table(index="label", columns="sequence", values="success", aggfunc="sum")
    s["total"] = s.sum(axis=1); s["n"] = v.groupby("label").size()
    s.to_csv(OUT / "cross_summary.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
