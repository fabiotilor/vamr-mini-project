"""Evaluate the EI-Nexus (WP3) run on all EDS sequences 00-15 and its window sweep.

The run (~/vamr_jobs/einexus_00_15.sh + einexus_sweep.sh on the GPU server) used the repository's WP3
notebook code (run4 protocol: NetVLAD top-10 from a count image of each window, 3 px lifting, pooled
PnP 12 px, seed 42) on our own run4-identical maps. Its archives, unpacked:
  results/wp3_einexus_00_15/primary/<seq>/<window>/{per_query_results.csv,localization_results.txt}   (in git)
  data/einexus_00_15/maps/runs/<seq>/hybrid_auto_v1/   maps, alignment and run4 WP1/WP2 results (same maps)
Ground truth: data/gt_only/<seq>/.
Scored exactly as fair_evaluate.py (reference-only Sim(3), gate, rotation offset R_off from reference
images, success 10 cm / 5 deg after correction). WP1/WP2 rows (run4 protocol, same maps) are scored
the same way for context only.
The released EDS poses are treated as event-camera (cam1) poses, as in Fabio's run5: the map is aligned to
the RGB reference poses T_W_R = T_W_E T_E_R and queries are scored against the released pose itself.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
from scipy.stats import binomtest, fisher_exact

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fair_evaluate as fe  # noqa: E402

ROOT = fe.ROOT
RUN = ROOT / "data/einexus_00_15"
fe.RUNS = RUN / "maps/runs"
# EI-Nexus results: the copy committed under results/ (falls back to the unpacked archive)
EIN = ROOT / "results/wp3_einexus_00_15"
if not (EIN / "primary").is_dir():
    EIN = RUN / "wp3_einexus_00_15"
OUT = HERE / "out"
FIG = HERE.parent / "figures"
WINDOWS = ["t5ms", "t10ms", "t20ms", "t50ms", "t100ms", "c10ms"]
WP2 = ["WP1_RGB", "WP2_E2VID", "WP2_count", "WP2_time_surface"]
FULL = ["00_peanuts_dark", "01_peanuts_light", "02_rocket_earth_light", "03_rocket_earth_dark",
        "06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr", "08_peanuts_running", "09_ziggy_flying_pieces",
        "11_all_characters", "13_airplane", "14_ziggy_in_the_arena"]


def use_cam1_ground_truth():
    """Released pose = T_W_E. fair_evaluate assumes cam0, so convert its RGB pose: T_W_R = T_W_E T_E_R.

    interpolate_event() multiplies by T_E_R^-1 again and therefore returns the released pose.
    """
    prep = json.loads((fe.RUNS / "00_peanuts_dark/hybrid_auto_v1/prepared_sequence.json").read_text())
    T_E_R = np.array(prep["camera_calibration"]["T_event_rgb"])
    released = fe.GroundTruth.interpolate_rgb

    def interpolate_rgb(self, t):
        c, q = released(self, t)
        M = q.as_matrix()
        return c + M @ T_E_R[:3, 3], R.from_matrix(M @ T_E_R[:3, :3])
    fe.GroundTruth.interpolate_rgb = interpolate_rgb


def read_hloc(path):
    poses = {}
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) == 8:
            poses[int(Path(f[0]).stem.split("_")[-1])] = [float(v) for v in f[1:]]   # key: frame number
    return poses


def load_rows(seq, method, per_query, loc):
    """One row per planned query; pose from localization_results.txt (map coordinates)."""
    pq = pd.read_csv(per_query)
    poses = read_hloc(loc) if loc.is_file() else {}
    rows = []
    for r in pq.to_dict("records"):
        r = type("R", (), r)
        p = poses.get(int(r.frame))
        row = {"sequence": seq, "method": "RGB" if method == "WP1_RGB" else method, "label": method,
               "frame": int(r.frame), "timestamp_us": int(r.timestamp_us), "returned": p is not None,
               "event_count": getattr(r, "event_count", np.nan),
               "pnp_inliers": getattr(r, "pnp_inliers", np.nan)}
        if p is not None:
            row.update(qw=p[0], qx=p[1], qy=p[2], qz=p[3], tx=p[4], ty=p[5], tz=p[6])
        rows.append(row)
    return rows


def main():
    use_cam1_ground_truth()
    seqs = sorted(p.name for p in (EIN / "primary").iterdir())
    rows = []
    for s in seqs:
        for w in WINDOWS:
            d = EIN / "primary" / s / w
            rows += load_rows(s, f"EI-Nexus {w}", d / "per_query_results.csv", d / "localization_results.txt")
        run = fe.RUNS / s / "hybrid_auto_v1"
        pq = pd.read_csv(run / "absolute_pose_evaluation_v1/per_query_results.csv")
        if "frame" not in pq.columns:      # 10, 15: no GT, run4 wrote a reduced file
            continue
        for m in WP2:
            sub = pq[pq.method == m]
            if len(sub):
                tmp = OUT / "_tmp_pq.csv"; sub.to_csv(tmp, index=False)
                rows += load_rows(s, m, tmp, run / "localization" / m / "localization_results.txt")
                tmp.unlink()
    poses = pd.DataFrame(rows)

    maps = {}
    for s in seqs:
        try:
            maps[s] = fe.MapEval(s, fe.RUNS / s / "hybrid_auto_v1/map/reconstruction")
        except Exception as exc:  # no GT at reference times (10, 15)
            print(f"{s}: no alignment ({type(exc).__name__}: {exc})")
    out = []
    for r in poses.itertuples():
        m = maps.get(r.sequence)
        res = m.score(r) if m is not None else None
        base = {k: getattr(r, k) for k in ("sequence", "label", "frame", "timestamp_us", "returned", "event_count", "pnp_inliers")}
        if res is None:
            out.append({**base, "gt_valid": False}); continue
        pe, rr, rc = res
        out.append({**base, "gt_valid": True, "pos_err_m": pe, "rot_err_raw": rr, "rot_err_corr": rc,
                    "success_raw": bool(pe <= 0.10 and rr <= 5), "success_corr": bool(pe <= 0.10 and rc <= 5)})
    q = pd.DataFrame(out)
    for c in ("success_raw", "success_corr"):
        q[c] = q[c].fillna(False).astype(bool)
    q.to_csv(OUT / "einexus_full_queries.csv", index=False)
    for s, m in maps.items():
        print(f"{s}: gate {'ok' if m.gate else 'FAILED'} p95 {m.p95[0]:.3f} m {m.p95[1]:.2f} deg; "
              f"ref rot median {m.ref_rot_median:.2f} -> {m.ref_rot_median_corr:.2f} deg")

    v = q[q.gt_valid]
    labels = [f"EI-Nexus {w}" for w in WINDOWS] + WP2
    per = v.pivot_table(index="sequence", columns="label", values="success_corr", aggfunc="sum")[labels]
    per["gt_valid"] = v[v.label == "EI-Nexus t20ms"].groupby("sequence").size()
    per = per.reindex(seqs)
    per.to_csv(OUT / "einexus_full_per_sequence.csv")
    print(per.fillna(-1).astype(int).to_string())

    full = v[v.sequence.isin(FULL)]
    summ = []
    for lab in labels:
        g = full[full.label == lab]
        k, n = int(g.success_corr.sum()), len(g)
        lo, hi = fe.wilson(k, n)
        ok = g[g.returned]
        summ.append({"label": lab, "n": n, "success_corr": k, "pct": 100 * k / n, "ci_lo": lo, "ci_hi": hi,
                     "success_raw": int(g.success_raw.sum()),
                     "partial_04_05_12": f"{int(v[(v.label == lab) & ~v.sequence.isin(FULL)].success_corr.sum())}"
                                         f"/{len(v[(v.label == lab) & ~v.sequence.isin(FULL)])}",
                     "med_pos_cm": 100 * ok.pos_err_m.median(), "med_rot_corr": ok.rot_err_corr.median(),
                     "p90_rot_corr": ok.rot_err_corr.quantile(0.9)})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "einexus_full_summary.csv", index=False)
    print(summ.round(2).to_string(index=False))

    # paired tests between windows (full-GT queries)
    def paired(a, b, seqset):
        A = full[(full.label == a) & full.sequence.isin(seqset)].set_index(["sequence", "frame"]).success_corr
        B = full[(full.label == b) & full.sequence.isin(seqset)].set_index(["sequence", "frame"]).success_corr
        x, y = int((A & ~B).sum()), int((~A & B).sum())
        return {"a": a, "b": b, "seqs": len(seqset), "a_succ": int(A.sum()), "b_succ": int(B.sum()),
                "a_only": x, "b_only": y, "p": binomtest(x, x + y).pvalue if x + y else 1.0}
    tests = [paired("EI-Nexus t20ms", f"EI-Nexus {w}", FULL) for w in WINDOWS if w != "t20ms"]
    tests += [paired("EI-Nexus t10ms", "EI-Nexus c10ms", FULL)]
    tests += [paired("EI-Nexus t20ms", m, FULL) for m in WP2]
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "einexus_full_mcnemar.csv", index=False)
    print(tests.round(4).to_string(index=False))

    # leave-one-sequence-out window choice (trailing windows + c10) over the full-GT sequences
    loso = []
    for held in FULL:
        train = full[(full.sequence != held) & full.label.str.startswith("EI-Nexus")]
        best = train.groupby("label").success_corr.sum().idxmax()
        loso.append({"held_out": held, "chosen": best,
                     "held_out_success": int(full[(full.sequence == held) & (full.label == best)].success_corr.sum())})
    loso = pd.DataFrame(loso)
    loso.to_csv(OUT / "einexus_full_loso.csv", index=False)
    print(loso.to_string(index=False), "\nLOSO total", loso.held_out_success.sum())

    # condition pairs (t20 and best window), event counts
    def pair(s1, s2, lab="EI-Nexus t20ms"):
        a = full[(full.sequence == s1) & (full.label == lab)].success_corr
        b = full[(full.sequence == s2) & (full.label == lab)].success_corr
        return int(a.sum()), int(b.sum()), fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
    cond = []
    for name, s1, s2 in (("light vs dark (01/00)", "01_peanuts_light", "00_peanuts_dark"),
                         ("light vs dark (02/03)", "02_rocket_earth_light", "03_rocket_earth_dark"),
                         ("normal vs HDR (06/07)", "06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr"),
                         ("slow vs fast translation (01/08)", "01_peanuts_light", "08_peanuts_running")):
        for lab in ("EI-Nexus c10ms", "EI-Nexus t20ms", "WP2_E2VID", "WP2_count", "WP1_RGB"):
            a, b, p = pair(s1, s2, lab)
            cond.append({"pair": name, "label": lab, "first": a, "second": b, "fisher_p": p})
    cond = pd.DataFrame(cond)
    cond.to_csv(OUT / "einexus_full_conditions.csv", index=False)
    print(cond.round(3).to_string(index=False))

    ev = []
    for lab in [f"EI-Nexus {w}" for w in WINDOWS]:
        g = v[v.label == lab]
        ev.append({"label": lab, "med_events_success": g[g.success_corr].event_count.median(),
                   "med_events_fail": g[~g.success_corr].event_count.median(),
                   "below_20k": int((g.event_count < 20000).sum()),
                   "below_20k_success": int(((g.event_count < 20000) & g.success_corr).sum()),
                   "med_events_all": g.event_count.median()})
    ev = pd.DataFrame(ev)
    ev.to_csv(OUT / "einexus_full_events.csv", index=False)
    print(ev.to_string(index=False))
    figure(full, summ)


def figure(full, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    L = [5, 10, 20, 50, 100]
    tw = [f"EI-Nexus t{l}ms" for l in L]
    fig, ax = plt.subplots(figsize=(3.3, 1.65))
    per = full.pivot_table(index="sequence", columns="label", values="success_corr", aggfunc="mean")
    for s in FULL:
        ax.plot(L, 100 * per.loc[s, tw].values, color="0.75", lw=0.7, zorder=1)
    sm = summ.set_index("label")
    y, lo, hi = (100 * sm.loc[tw, "pct"].values / 100, 100 * sm.loc[tw, "ci_lo"].values, 100 * sm.loc[tw, "ci_hi"].values)
    ax.fill_between(L, lo, hi, color="C0", alpha=0.2, lw=0, zorder=2)
    ax.plot(L, y, "o-", color="C0", lw=1.5, ms=3, zorder=3, label="11 full-GT seq. pooled")
    c = sm.loc["EI-Nexus c10ms"]
    ax.errorbar([10], [c.pct], yerr=[[c.pct - 100 * c.ci_lo], [100 * c.ci_hi - c.pct]], fmt="s", color="C3",
                ms=3, capsize=2, lw=1, zorder=4, label="centred 10 ms")
    ax.plot([], [], color="0.75", lw=0.7, label="one sequence")
    r5 = OUT / "run5_queries.csv"   # final WP1/WP2 run (Fabio's run5, c10): pooled reference lines
    if r5.is_file():
        r = pd.read_csv(r5)
        r = r[r.groundtruth_valid.astype(bool) & r.sequence.isin(FULL)]
        for m, name in (("WP1_RGB", "RGB"), ("WP2_E2VID", "E2VID"), ("WP2_count", "count"), ("WP2_time_surface", "TS")):
            v = 100 * r[r.method == m].success_0p10m_5deg.astype(bool).mean()
            ax.axhline(v, color="0.35", ls=":", lw=0.7, zorder=0)
            ax.text(118, v, name, fontsize=5.5, va="center", ha="left", color="0.25")
    ax.set_xscale("log"); ax.set_xticks(L); ax.set_xticklabels([str(l) for l in L])
    ax.set_xlabel("trailing window length (ms)"); ax.set_ylabel("success at 10 cm / 5$^\\circ$ (%)")
    ax.set_ylim(0, 102); ax.grid(alpha=0.3, lw=0.4); ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3,
              handlelength=1.5, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "einexus_window_sweep.pdf", bbox_inches="tight", pad_inches=0.02)
    print("wrote", FIG / "einexus_window_sweep.pdf")


if __name__ == "__main__":
    main()
