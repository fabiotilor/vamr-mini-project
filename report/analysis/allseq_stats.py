"""Statistics quoted in report.tex, from out/wp2_sweep_queries.csv + out/einexus_full_queries.csv (same maps, same queries).

Main comparison: each method at its best trailing window (BEST). Run from the repo root.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, spearmanr

O = Path("report/analysis/out")
W = [5, 10, 20, 50, 100]
NAME = {"WP1_RGB": "RGB", "WP2_E2VID": "E2VID", "WP2_count": "Count", "WP2_time_surface": "TS"}
BEST = {"RGB": "RGB", "E2VID": "E2VID t5", "Count": "Count t20", "TS": "TS t10", "EI": "EI t20"}
FULL = ["00", "01", "02", "03", "06", "07", "08", "09", "11", "13", "14"]


def load():
    r = pd.read_csv(O / "wp2_sweep_queries.csv")
    r["label"] = [NAME[m] + (f" t{w}" if w else "") for m, w in zip(r.method, r.window_ms)]
    r = r.rename(columns={"localization_returned": "ret", "event_count": "ev", "pnp_inliers": "inl", "position_error_m": "pe",
                          "rotation_error_deg": "re", "success": "ok", "nearest_candidate_gap": "gap"})
    e = pd.read_csv(O / "einexus_full_queries.csv")
    e = e[e.label.str.startswith("EI-Nexus")].rename(columns={"returned": "ret", "event_count": "ev", "pnp_inliers": "inl",
                                                             "pos_err_m": "pe", "rot_err_corr": "re", "success_corr": "ok"})
    gap = {}
    for (s, l) in e[["sequence", "label"]].drop_duplicates().itertuples(index=False):
        for line in open(f"results/wp3_einexus_00_15/primary/{s}/{l.split()[1]}/retrieval_pairs.txt"):
            q, m = [int(re.findall(r"(\d+)\.", x)[-1]) for x in line.split()]
            gap[s, l, q] = min(abs(m - q), gap.get((s, l, q), 10**9))
    e["gap"] = [gap[k] for k in zip(e.sequence, e.label, e.frame)]
    e["label"] = e.label.str.replace("EI-Nexus", "EI").str.replace("ms", "")
    c = ["sequence", "frame", "timestamp_us", "label", "gt_valid", "ret", "ev", "inl", "pe", "re", "ok", "gap"]
    d = pd.concat([r[c], e[c]], ignore_index=True)
    d = d[d.gt_valid.astype(bool)].copy()
    d["ok"], d["ret"] = d.ok.astype(bool), d.ret.astype(bool)
    d["s"] = d.sequence.str[:2]
    d["full"] = d.s.isin(FULL)
    return d


def wilson(k, n, z=1.96):
    p = k / n
    c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def fisher(a, b):
    return fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]


def main():
    d = load()
    f = d[d.full]
    piv = f.pivot_table(index=["sequence", "frame"], columns="label", values="ok", aggfunc="first").astype(bool)

    def mc(a, b):
        x, y = int((piv[a] & ~piv[b]).sum()), int((~piv[a] & piv[b]).sum())
        return f"{a} vs {b}: {piv[a].sum()} vs {piv[b].sum()}; {x} vs {y} p={binomtest(x, x + y).pvalue if x + y else 1:.2g}"
    ev = [m for m in BEST if m != "RGB"]
    B = list(BEST.values())

    print("== aggregate")
    for l in ["RGB"] + [f"{m} t{w}" for m in ev for w in W] + ["EI c10"]:
        g, p = f[f.label == l], d[(d.label == l) & ~d.full]
        k, r = g.ok.sum(), g[g.ret]
        th = [int(((g.pe <= a) & (g.re <= b)).sum()) for a, b in ((.02, 1), (.05, 2), (.1, 5), (.25, 10), (1, 10))]
        print(f"{'*' if l in B else ' '}{l:10s} {k}/{len(g)} CI {wilson(k, len(g))[0]:.0f}-{wilson(k, len(g))[1]:.0f} partial {p.ok.sum()}/{len(p)} "
              f"ret {g.ret.sum()} pos {100*r.pe.median():.2f} rot {r.re.median():.2f} p90rot {r.re.quantile(.9):.1f} thr {th}")
    print("== main McNemar")
    for i, a in enumerate(B):
        for b in B[i + 1:]:
            print(mc(a, b))
    print("== window: best vs others, same window, LOSO")
    for m in ev:
        for w in W:
            if f"{m} t{w}" != BEST[m]:
                print(mc(BEST[m], f"{m} t{w}"))
        cols, tot, pick = [f"{m} t{w}" for w in W], 0, []
        for s in sorted(f.sequence.unique()):
            c = piv.drop(index=s, level=0)[cols].sum().idxmax()
            pick.append(c.split()[1]); tot += piv.loc[s][c].sum()
        print(m, "LOSO", tot, pick)
    for w in W:
        for m in ("E2VID", "Count", "TS"):
            print(mc(f"EI t{w}", f"{m} t{w}"))
    print(mc("EI t10", "EI c10")); print(mc("EI t20", "EI c10"))
    print("== per sequence")
    per = d.pivot_table(index="s", columns="label", values="ok", aggfunc="sum").astype(int)
    per["n"] = d[d.label == "RGB"].groupby("s").size()
    for s in per.index:
        print(s, per.n[s], "RGB", per.RGB[s], *[m + " " + "/".join(str(per[f"{m} t{w}"][s]) for w in W) for m in ev], "c10", per["EI c10"][s])
    print("== retrieval (candidate within 5 frames)")
    for l in B + ["EI t10", "E2VID t20", "TS t20"]:
        g = d[d.label == l]; a, n = g[g.gap <= 5].ok, g[g.gap > 5].ok
        print(f"{l:9s} hit {len(a)}/{len(g)} ok|hit {a.sum()} ({100*a.mean():.0f}%) ok|miss {n.sum()}/{len(n)} ({100*n.mean() if len(n) else 0:.0f}%) p={fisher(a, n) if len(n) else 1:.1g}")
    h = d[d.label.isin(["EI t20", "Count t20"])].pivot_table(index=["sequence", "frame"], columns="label", values="gap") <= 5
    print("EI/Count retrieval hits:", pd.crosstab(h["EI t20"], h["Count t20"]).to_dict())
    print("== events, success/fail medians; <20k")
    for l in [f"{m} t{w}" for m in ev for w in W]:
        g = d[d.label == l]; lo = g[g.ev < 20000]
        print(f"{l:10s} {g[g.ok].ev.median():.0f} / {g[~g.ok].ev.median():.0f}  <20k {lo.ok.sum()}/{len(lo)}")
    for l in B[1:]:
        g = d[d.label == l].groupby("s").ev.median(); print(l, "05 events", g["05"], "others", g.drop("05").min(), g.drop("05").max())
    print("== failures")
    for l in B:
        g = d[d.label == l]; x = g[~g.ok & g.ret]; s = g[g.ok]
        print(f"{l:9s} fails {(~g.ok).sum()} unret {(~g.ret).sum()} both {((x.pe > .1) & (x.re > 5)).sum()} >1m {(x.pe > 1).sum()} inl {s.inl.median()} / {x.inl.median()}")
    print("== light")
    L, D = ["01", "02", "06"], ["00", "03", "07"]
    for l in B + ["EI c10"]:
        g = f[f.label == l]; k = lambda q: g[g.s.isin(q)].ok
        print(f"{l:9s} light {k(L).sum()} dark {k(D).sum()} p={fisher(k(L), k(D)):.2g} | " + " ".join(f"{a}->{b}: {k([a]).sum()}->{k([b]).sum()} p={fisher(k([a]), k([b])):.2g}" for a, b in (("01", "00"), ("02", "03"), ("06", "07"))))
    print("== motion")
    prof = pd.read_csv("docs/eds_sequence_profiles.csv").set_index("sequence")
    t0 = {s: int(open(f"data/gt_only/{s}/images_timestamps.txt").readline().split()[0]) for s in d.sequence.unique()}
    win = {s: [tuple(map(float, w.split("-"))) for w in str(prof.fast_windows_s[s] if pd.notna(prof.fast_windows_s[s]) else "").split()] for s in t0}
    d["fast"] = [any(a <= (t - t0[s]) / 1e6 < b for a, b in win[s]) for s, t in zip(d.sequence, d.timestamp_us)]
    for l in B + [f"{m} t{w}" for m in ev for w in W]:
        g = d[d.label == l]; a, b = g[~g.fast].ok, g[g.fast].ok
        print(f"{l:10s} calm {a.sum()}/{len(a)} {100*a.mean():.0f}% fast {b.sum()}/{len(b)} {100*b.mean():.0f}% p={fisher(a, b):.2g}")
    print("== 13_airplane")
    for l in B:
        g = d[(d.label == l) & (d.s == "13")]; x = g[~g.ok & g.ret]
        print(f"{l:9s} ok {g.ok.sum()} 25cm5deg {((g.pe <= .25) & (g.re <= 5)).sum()} fails pe {100*x.pe.min() if len(x) else 0:.1f}-{100*x.pe.max() if len(x) else 0:.1f} cm, re max {x.re.max() if len(x) else 0:.2f}")
    print("== Spearman over the 11 full-GT sequences")
    prof.index = prof.index.str[:2]
    props = ["brightness_median", "sift_keypoints", "flow_median_px_s", "gyro_median_dps", "gyro_p95_dps", "speed_median_mps", "speed_p95_mps", "event_rate_M_s"]
    for l in B[1:]:
        for c in props:
            r, p = spearmanr(per.loc[FULL, l], prof.loc[FULL, c]); no = [s for s in FULL if s != "13"]
            r2, p2 = spearmanr(per.loc[no, l], prof.loc[no, c])
            print(f"{l:9s} {c:18s} rho {r:+.2f} p={p:.3f} | without 13 {r2:+.2f} p={p2:.3f}")
    print("brightness vs event rate", spearmanr(prof.loc[FULL, "brightness_median"], prof.loc[FULL, "event_rate_M_s"]))
    print("== examples")
    for s, q in (("01", 343), ("05", 537), ("01", 514), ("01", 1713)):
        print(d[(d.s == s) & (d.frame == q) & d.label.isin(B)][["s", "frame", "label", "ok", "pe", "re", "ev", "gap"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
