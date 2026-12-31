"""Evaluate fair_comparison.py outputs (accuracy, seeds, McNemar, leave-one-sequence-out window, timing).

Inputs (copied back from the GPU server):
  out/fair/main/<seq>/fair_poses.csv            seed-42 maps (own run4), RANSAC seeds 42/43/44
  out/fair/mapseed<s>/<seq>/fair_poses.csv      maps rebuilt with mapper seed s (01, 03)
  out/fair/mapseed<s>/<seq>/reconstruction/     those maps
  out/fair/timing/<seq>/fair_poses.csv          timing pass on an otherwise idle GPU
Ground truth: data/gt_only/<seq>/stamped_groundtruth.txt, run4 conventions
(released = rgb_cam0, T_W_E = T_W_R inv(T_E_R), gap rule 3x median, reference-only Sim(3), gate).
The constant camera-frame rotation offset R_off is estimated from REFERENCE images of each map
(as rotation_offset.py) and removed from every query rotation ("corrected").
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap
from scipy.spatial.transform import Rotation
from scipy.stats import binomtest, beta

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from ground_truth import GroundTruth, GroundTruthError, rgb_pose_to_event  # noqa: E402

RUNS = ROOT / "data/own_run4/runs"
GT = ROOT / "data/gt_only"
FAIR = Path(__file__).resolve().parent / "out/fair"
OUT = Path(__file__).resolve().parent / "out"
FULL = ["00_peanuts_dark", "01_peanuts_light", "02_rocket_earth_light", "03_rocket_earth_dark",
        "06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr", "08_peanuts_running"]
LABEL = {("RGB", "none"): "RGB"}
for m, n in (("count", "Count"), ("time_surface", "Time surface"), ("E2VID", "E2VID"), ("EINexus", "EI-Nexus")):
    for w in ("c10", "t20"):
        LABEL[(m, w)] = f"{n} {w}"


def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def sim3(source, target):  # = run_sequence_wp1_wp2._sim3
    ms, mt = source.mean(0), target.mean(0)
    x, y = source - ms, target - mt
    u, s, vt = np.linalg.svd(x.T @ y / len(source))
    corr = np.eye(3)
    if np.linalg.det(vt.T @ u.T) < 0:
        corr[-1, -1] = -1
    rot = vt.T @ corr @ u.T
    scale = float(np.sum(s * np.diag(corr)) / np.mean(np.sum(x * x, 1)))
    return scale, rot, mt - scale * rot @ ms


def chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, 0))
    M = U @ Vt
    if np.linalg.det(M) < 0:
        U[:, -1] *= -1; M = U @ Vt
    return M


class MapEval:
    """Sim(3), gate and rotation offset of one map, from its registered reference images only."""

    def __init__(self, seq, rec_dir, query_seq=None):
        """Sim(3), gate and offset from the map of `seq`; GT for scoring from `query_seq` (default: same)."""
        run = RUNS / seq / "hybrid_auto_v1"
        self.T_E_R = np.asarray(json.loads((run / "prepared_sequence.json").read_text())
                                ["camera_calibration"]["T_event_rgb"], float)
        self.R_ER = self.T_E_R[:3, :3]
        self.gt = GroundTruth.from_file(GT / seq / "stamped_groundtruth.txt")
        stamps = np.loadtxt(GT / seq / "images_timestamps.txt", dtype=np.int64)
        rec = pycolmap.Reconstruction(str(rec_dir))
        src, tgt, Rm, Rg = [], [], [], []
        for im in rec.images.values():
            if not im.has_pose:
                continue
            p = im.cam_from_world()
            try:
                c, R = self.gt.interpolate_rgb(int(stamps[int(Path(im.name).stem.split("_")[-1])]))
            except GroundTruthError:
                continue
            Rwc = p.rotation.matrix().T
            src.append(-Rwc @ np.asarray(p.translation)); tgt.append(c); Rm.append(Rwc); Rg.append(R.as_matrix())
        src, tgt, Rm, Rg = map(np.asarray, (src, tgt, Rm, Rg))
        self.s, self.R, self.t = sim3(src, tgt)
        pos = np.linalg.norm((self.s * (self.R @ src.T)).T + self.t - tgt, axis=1)
        Ra = np.einsum("ij,njk->nik", self.R, Rm)
        rot = np.array([angle(a.T @ b) for a, b in zip(Ra, Rg)])
        self.p95 = (float(np.percentile(pos, 95)), float(np.percentile(rot, 95)))
        self.ref_rot_median = float(np.median(rot))
        self.gate = self.p95[0] <= 0.20 and self.p95[1] <= 10.0
        self.R_off = chordal_mean(np.einsum("nji,njk->nik", Ra, Rg))
        if query_seq and query_seq != seq:  # cross-sequence queries: same mocap world, GT of the query sequence
            self.gt = GroundTruth.from_file(GT / query_seq / "stamped_groundtruth.txt")
        self.ref_rot_median_corr = float(np.median([angle((a @ self.R_off).T @ b) for a, b in zip(Ra, Rg)]))

    def score(self, r):
        try:
            gc, gR = self.gt.interpolate_event(int(r.timestamp_us), self.T_E_R)
        except GroundTruthError:
            return None
        if not self.gate:
            return None
        if not r.returned:
            return np.nan, np.nan, np.nan
        Rcw = Rotation.from_quat([r.qx, r.qy, r.qz, r.qw]).as_matrix()
        c = self.s * (self.R @ (-Rcw.T @ np.array([r.tx, r.ty, r.tz]))) + self.t
        Rw = self.R @ Rcw.T
        if r.method == "RGB":
            c, Rw = rgb_pose_to_event(c, Rotation.from_matrix(Rw), self.T_E_R)
            Rw = Rw.as_matrix()
        Rcorr = Rw @ self.R_ER @ self.R_off @ self.R_ER.T
        G = gR.as_matrix()
        return float(np.linalg.norm(c - gc)), angle(Rw.T @ G), angle(Rcorr.T @ G)


def evaluate(poses, maps):
    rows = []
    for r in poses.itertuples():
        res = maps[r.sequence].score(r)
        if res is None:
            continue
        pe, rr, rc = res
        rows.append({**r._asdict(), "pos_err_m": pe, "rot_err_raw": rr, "rot_err_corr": rc,
                     "success_raw": bool(pe <= 0.10 and rr <= 5), "success_corr": bool(pe <= 0.10 and rc <= 5)})
    d = pd.DataFrame(rows).drop(columns="Index")
    d["label"] = [LABEL[(m, w)] for m, w in zip(d.method, d.window)]
    return d


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mcnemar(a, b):
    b01, b10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    return b01, b10, (binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0)


def main():
    seqs = sorted(p.name for p in (FAIR / "main").iterdir() if (p / "fair_poses.csv").is_file())
    maps = {s: MapEval(s, RUNS / s / "hybrid_auto_v1/map/reconstruction") for s in seqs}
    for s, m in maps.items():  # must reproduce run4's own Sim(3) diagnostic
        hyp = json.loads((RUNS / s / "hybrid_auto_v1/frame_alignment_hypotheses.json").read_text())["rgb_gt_hypothesis"]
        assert abs(m.s - hyp["sim3_scale"]) < 1e-6 and np.allclose(m.R, hyp["sim3_rotation"], atol=1e-6), s
        assert abs(m.ref_rot_median - hyp["rotation_residual_deg_median_p95"][0]) < 1e-6, s
    poses = pd.concat([pd.read_csv(FAIR / "main" / s / "fair_poses.csv") for s in seqs])
    d = evaluate(poses, maps)
    d.to_csv(OUT / "fair_queries.csv", index=False)
    order = list(LABEL.values())

    # ---- 1/2: accuracy per method x window, seed 42, full GT; seed spread ------------------------
    full = d[d.sequence.isin(FULL)]
    s42 = full[full.seed == 42]
    summ = []
    for lab in order:
        g = s42[s42.label == lab]
        k, n = int(g.success_corr.sum()), len(g)
        lo, hi = wilson(k, n)
        per_seed = full[full.label == lab].groupby("seed").success_corr.sum()
        ok = g[g.returned]
        summ.append({"label": lab, "n": n, "success_corr": k, "ci_lo": lo, "ci_hi": hi,
                     "success_raw": int(g.success_raw.sum()),
                     "seed_min": int(per_seed.min()), "seed_max": int(per_seed.max()),
                     "med_pos_cm": 100 * ok.pos_err_m.median(), "med_rot_corr": ok.rot_err_corr.median(),
                     "p90_rot_corr": ok.rot_err_corr.quantile(0.9),
                     "partial_04_05": f"{int(d[(~d.sequence.isin(FULL)) & (d.seed == 42) & (d.label == lab)].success_corr.sum())}"
                                      f"/{len(d[(~d.sequence.isin(FULL)) & (d.seed == 42) & (d.label == lab)])}"})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "fair_summary.csv", index=False)
    print(summ.round(2).to_string(index=False))

    per = s42.pivot_table(index="sequence", columns="label", values="success_corr", aggfunc="sum")[order]
    per.to_csv(OUT / "fair_per_sequence.csv")
    print(per.to_string())

    # ---- 2: leave-one-sequence-out window choice --------------------------------------------------
    loso = []
    for m in ("count", "time_surface", "E2VID", "EINexus"):
        tot, picks = 0, []
        for held in FULL:
            train = s42[(s42.method == m) & (s42.sequence != held)].groupby("window").success_corr.sum()
            w = "t20" if train.get("t20", 0) > train.get("c10", 0) else "c10"
            picks.append(w)
            tot += int(s42[(s42.method == m) & (s42.sequence == held) & (s42.window == w)].success_corr.sum())
        loso.append({"method": m, "loso_success": tot, "picks": ",".join(sorted(set(picks))),
                     "c10": int(s42[(s42.method == m) & (s42.window == "c10")].success_corr.sum()),
                     "t20": int(s42[(s42.method == m) & (s42.window == "t20")].success_corr.sum())})
    loso = pd.DataFrame(loso)
    loso.to_csv(OUT / "fair_loso_window.csv", index=False)
    print(loso.to_string(index=False))

    # ---- 4: paired McNemar (exact), seed 42, full GT ---------------------------------------------
    key = s42.set_index(["sequence", "frame", "label"]).success_corr.unstack("label")[order]
    tests = []
    for a, b in combinations(order, 2):
        b01, b10, p = mcnemar(key[a].values.astype(bool), key[b].values.astype(bool))
        tests.append({"a": a, "b": b, "a_only": b01, "b_only": b10, "p": p})
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "fair_mcnemar.csv", index=False)
    print(tests[tests.p < 0.2].round(4).to_string(index=False))

    # motion strata: fast = query time inside a profiled fast window [a, b) s after the first frame
    # (docs/eds_sequence_profiles.csv, 1 s windows with median gyro rate > 100 deg/s); no margin.
    prof = pd.read_csv(ROOT / "docs/eds_sequence_profiles.csv").set_index("sequence").fast_windows_s.fillna("")
    t0 = {s: int(np.loadtxt(GT / s / "images_timestamps.txt", dtype=np.int64)[0]) for s in seqs}

    def is_fast(seq, ts):
        x = (ts - t0[seq]) / 1e6
        return any(float(a) <= x < float(b) for w in prof[seq].split() for a, b in [w.split("-")])
    s42all = d[d.seed == 42].copy()
    s42all["fast"] = [is_fast(a, b) for a, b in zip(s42all.sequence, s42all.timestamp_us)]
    s42all.to_csv(OUT / "fair_queries_seed42_motion.csv", index=False)
    mot = []
    for lab in order:
        g = s42all[s42all.label == lab]
        r = {"label": lab}
        for name, sub in (("calm", g[~g.fast]), ("fast", g[g.fast])):
            k, n = int(sub.success_corr.sum()), len(sub)
            r.update({f"{name}_k": k, f"{name}_n": n, f"{name}_lo": wilson(k, n)[0], f"{name}_hi": wilson(k, n)[1]})
        from scipy.stats import fisher_exact
        r["p_fisher"] = fisher_exact([[r["calm_k"], r["calm_n"] - r["calm_k"]], [r["fast_k"], r["fast_n"] - r["fast_k"]]])[1]
        mot.append(r)
    mot = pd.DataFrame(mot)
    mot.to_csv(OUT / "fair_motion.csv", index=False)
    print(mot.round(3).to_string(index=False))

    # ---- 4: mapper seeds ------------------------------------------------------------------------
    ms_rows = []
    for msd in sorted(FAIR.glob("mapseed*")):
        seed = int(msd.name.replace("mapseed", ""))
        for sd in sorted(p for p in msd.iterdir() if (p / "fair_poses.csv").is_file()):
            me = MapEval(sd.name, sd / "reconstruction")
            dd = evaluate(pd.read_csv(sd / "fair_poses.csv"), {sd.name: me})
            dd = dd[dd.seed == 42]
            for lab, g in dd.groupby("label"):
                ms_rows.append({"sequence": sd.name, "mapper_seed": seed, "label": lab,
                                "success_corr": int(g.success_corr.sum()), "n": len(g),
                                "registered": None, "ref_rot_med": me.ref_rot_median})
    for s in sorted({r["sequence"] for r in ms_rows}):
        for lab, g in s42[s42.sequence == s].groupby("label"):
            ms_rows.append({"sequence": s, "mapper_seed": 42, "label": lab,
                            "success_corr": int(g.success_corr.sum()), "n": len(g),
                            "ref_rot_med": maps[s].ref_rot_median})
    if ms_rows:
        ms = pd.DataFrame(ms_rows).pivot_table(index=["sequence", "label"], columns="mapper_seed",
                                               values="success_corr").reindex(order, level="label")
        ms.to_csv(OUT / "fair_mapper_seeds.csv")
        print(ms.to_string())

    # ---- cross-condition runs: out/fair/cross/<map>__<queries>/<map>/fair_poses.csv ---------------------
    cross = []
    for cd in sorted((FAIR / "cross").glob("*__*")) if (FAIR / "cross").is_dir() else []:
        map_seq, q_seq = cd.name.split("__")
        f = cd / map_seq / "fair_poses.csv"
        if not f.is_file():
            continue
        me = MapEval(map_seq, RUNS / map_seq / "hybrid_auto_v1/map/reconstruction", q_seq)
        dd = evaluate(pd.read_csv(f).assign(sequence=map_seq), {map_seq: me})
        dd = dd[dd.seed == 42].assign(map=map_seq, queries=q_seq)
        cross.append(dd)
    if cross:
        cr = pd.concat(cross)
        cr.to_csv(OUT / "fair_cross_queries.csv", index=False)
        same = s42.assign(map=s42.sequence, queries=s42.sequence)
        rows = []
        for (m, q), g in cr.groupby(["map", "queries"]):
            for lab in order:
                gg = g[g.label == lab]
                if not len(gg):
                    continue
                base = same[(same.sequence == q) & (same.label == lab)]
                rows.append({"map": m, "queries": q, "label": lab, "cross_success": int(gg.success_corr.sum()),
                             "n": len(gg), "same_map_success": int(base.success_corr.sum()),
                             "cross_med_pos_cm": 100 * gg.pos_err_m.median()})
        cx = pd.DataFrame(rows)
        cx.to_csv(OUT / "fair_cross_summary.csv", index=False)
        print(cx.to_string(index=False))

    # ---- 3: timing -------------------------------------------------------------------------------
    tdir = FAIR / "timing"
    if not tdir.is_dir():  # clean timing pass missing: fall back to the main run (GPU shared with map builds)
        print("TIMING FROM MAIN RUN (shared GPU)")
        tdir = FAIR / "main"
    if tdir.is_dir():
        t = pd.concat([pd.read_csv(p / "fair_poses.csv") for p in tdir.iterdir() if (p / "fair_poses.csv").is_file()])
        t = t[t.seed == 42]
        t["label"] = [LABEL[(m, w)] for m, w in zip(t.method, t.window)]
        cand = pd.concat([pd.read_csv(p / "fair_candidates.csv") for p in tdir.iterdir() if (p / "fair_candidates.csv").is_file()])
        steps = ["t_events", "t_representation", "t_features", "t_matching", "t_lifting", "t_pnp"]
        t["total_excl_retrieval"] = t[steps].sum(1)
        tm = t.groupby("label")[steps + ["total_excl_retrieval"]].median().loc[order]
        tm["retrieval_shared"] = cand.retrieval_seconds.median()
        tm["total"] = tm.total_excl_retrieval + tm.retrieval_shared
        tm.to_csv(OUT / "fair_timing.csv")
        print((tm * 1000).round(0).to_string())


if __name__ == "__main__":
    main()
