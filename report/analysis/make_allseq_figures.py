"""All-sequence figures: harmonized WP1/WP2 sweep + EI-Nexus on the same maps and queries.

Inputs:  out/wp2_sweep_queries.csv, out/einexus_full_queries.csv (read by allseq_stats.load)
         docs/eds_sequence_profiles.csv (fast windows)
Outputs: figures/allseq_success_matrix.pdf, figures/allseq_robustness.pdf, figures/allseq_window_sweep.pdf
Run from the repo root.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import allseq_stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = HERE.parent / "figures"
plt.rcParams.update({"font.size": 8, "font.family": "serif"})

# each method at its best trailing window
MAIN = {"RGB": "RGB", "E2VID t5": "E2VID t5", "Count t20": "Count t20", "TS t10": "Time surface t10", "EI t20": "EI-Nexus t20"}
ORDER = list(MAIN.values())


def load():
    d = allseq_stats.load()
    d = d[d.label.isin(MAIN)].copy()
    d["label"] = d.label.map(MAIN)
    prof = pd.read_csv(ROOT / "docs/eds_sequence_profiles.csv").set_index("sequence").fast_windows_s.fillna("")
    t0 = {s: int(np.loadtxt(ROOT / "data/gt_only" / s / "images_timestamps.txt", dtype=np.int64)[0])
          for s in d.sequence.unique()}

    def fast(s, t):
        x = (t - t0[s]) / 1e6
        return any(float(a) <= x < float(b) for w in prof[s].split() for a, b in [w.split("-")])
    d["fast"] = [fast(s, t) for s, t in zip(d.sequence, d.timestamp_us)]
    return d


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def matrix(d):
    cols = d[d.label == "RGB"][["sequence", "frame", "fast"]].sort_values(["sequence", "frame"]).reset_index(drop=True)
    piv = d.pivot_table(index=["sequence", "frame"], columns="label", values="ok", aggfunc="first")
    M = np.array([[piv.loc[(r.sequence, r.frame), lab] for r in cols.itertuples()] for lab in ORDER], float)
    fig, ax = plt.subplots(figsize=(7.0, 1.25))
    ax.imshow(M, cmap=matplotlib.colors.ListedColormap(["#d73027", "#1a9850"]), aspect="auto", interpolation="none")
    ax.set_yticks(range(len(ORDER)), ORDER)
    for b in np.flatnonzero(cols.sequence.values[1:] != cols.sequence.values[:-1]) + 0.5:
        ax.axvline(b, color="white", lw=1.5)
    seqs = cols.sequence.unique()
    n = cols.sequence.value_counts()
    labels = [("\n" if q == "05_rpg_building" else "") + q[:2] for q in seqs]   # 04/05 are 4+5 queries wide
    ax.set_xticks([np.mean(np.flatnonzero(cols.sequence == q)) for q in seqs], labels)
    f = np.flatnonzero(cols.fast.values)
    ax.scatter(f, np.full(len(f), -0.9), marker="v", s=6, color="k", clip_on=False)
    ax.set_ylim(len(ORDER) - 0.5, -1.3)
    ax.set_xlabel("query (grouped by sequence; 04/05/12: GT-valid only)")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "allseq_success_matrix.pdf")


def robustness(d):
    short = {"RGB": "RGB", "E2VID t5": "E2VID t5", "Count t20": "Count t20", "Time surface t10": "TS t10",
             "EI-Nexus t20": "EI t20"}
    light = ["01_peanuts_light", "02_rocket_earth_light", "06_ziggy_and_fuzz"]
    dark = ["00_peanuts_dark", "03_rocket_earth_dark", "07_ziggy_and_fuzz_hdr"]
    panels = [("Illumination, same scenes (66 queries each)",
               [("light (01, 02, 06)", d[d.sequence.isin(light)], "#f2c14e"),
                ("dark / HDR (00, 03, 07)", d[d.sequence.isin(dark)], "#3b4a6b")]),
              (f"Motion ({int((~d[d.label == 'RGB'].fast).sum())} calm / {int(d[d.label == 'RGB'].fast.sum())} fast queries)",
               [("calm", d[~d.fast], "#9ecae1"), ("fast", d[d.fast], "#de2d26")])]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True)
    x = np.arange(len(ORDER))
    for ax, (title, groups) in zip(axs, panels):
        for j, (name, g, col) in enumerate(groups):
            kn = [(int(g[g.label == l].ok.sum()), int((g.label == l).sum())) for l in ORDER]
            p = np.array([k / n for k, n in kn])
            lo, hi = np.array([wilson(k, n) for k, n in kn]).T
            xs = x + (j - 0.5) * 0.38
            ax.bar(xs, 100 * p, width=0.36, color=col, label=name)
            ax.errorbar(xs, 100 * p, yerr=[100 * (p - lo), 100 * (hi - p)], fmt="none", ecolor="k", lw=0.7, capsize=1.5)
            print(title, name, kn)
        ax.set_xticks(x, [short[l] for l in ORDER], fontsize=6.5)
        ax.set_title(title, fontsize=7.5)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=6.5, loc="lower left", frameon=True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axs[0].set_ylabel("success (%)")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "allseq_robustness.pdf")


def sweep():
    """Success against trailing window length, all event methods, 11 full-GT sequences."""
    d = allseq_stats.load()
    d = d[d.full]
    W = allseq_stats.W
    style = {"E2VID": ("E2VID", "#1b7837", "o"), "EI": ("EI-Nexus", "#2166ac", "s"),
             "Count": ("count image", "#b2182b", "^"), "TS": ("time surface", "#e08214", "D")}
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    ax.axhline(100 * d[d.label == "RGB"].ok.mean(), color="0.35", ls=":", lw=1, label="RGB (no window)")
    for m, (name, col, mk) in style.items():
        kn = [(int(g.ok.sum()), len(g)) for g in (d[d.label == f"{m} t{w}"] for w in W)]
        y = np.array([100 * k / n for k, n in kn])
        lo, hi = 100 * np.array([wilson(k, n) for k, n in kn]).T
        ax.fill_between(W, lo, hi, color=col, alpha=0.13, lw=0)
        ax.plot(W, y, marker=mk, color=col, lw=1.3, ms=3, label=name)
        i = W.index(int(allseq_stats.BEST[m].split(" t")[1]))
        ax.plot(W[i], y[i], marker=mk, color=col, ms=6, mfc="none", mew=1)
    ax.set_xscale("log"); ax.set_xticks(W, [str(w) for w in W]); ax.minorticks_off()
    ax.set_xlabel("trailing window length (ms)"); ax.set_ylabel("success (%)")
    ax.set_ylim(25, 103); ax.grid(alpha=0.3, lw=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.36), ncol=3, handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "allseq_window_sweep.pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    d = load()
    matrix(d)
    robustness(d)
    sweep()
    print("written")
