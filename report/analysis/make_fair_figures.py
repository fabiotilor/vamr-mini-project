"""Figures of the fair comparison (00-05, RANSAC seed 42) for report.tex."""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = HERE.parent / "figures"
ORDER = ["RGB", "E2VID c10", "E2VID t20", "Count c10", "Count t20",
         "Time surface c10", "Time surface t20", "EI-Nexus c10", "EI-Nexus t20"]
COL = {"RGB": "#444444", "E2VID": "#1f77b4", "Count": "#d62728", "Time surface": "#ff7f0e", "EI-Nexus": "#2ca02c"}
plt.rcParams.update({"font.size": 8, "font.family": "serif"})

d = pd.read_csv(OUT / "fair_queries.csv")
s = d[d.seed == 42].copy()
cand = pd.concat([pd.read_csv(f) for f in glob.glob(str(OUT / "fair/main/*/fair_candidates.csv"))])
cand["adjacent"] = [min(abs(int(n.split("_")[-1].split(".")[0]) - f) for n in c.split()) <= 5
                    for c, f in zip(cand.candidates, cand.frame)]
s = s.merge(cand[["sequence", "frame", "adjacent"]], on=["sequence", "frame"])

# ---- success matrix ------------------------------------------------------------------------
s = s.sort_values(["sequence", "frame"])
cols = s[s.label == "RGB"][["sequence", "frame", "adjacent"]].reset_index(drop=True)
M = np.array([[s[(s.label == lab) & (s.sequence == r.sequence) & (s.frame == r.frame)].success_corr.iloc[0]
               for r in cols.itertuples()] for lab in ORDER], float)
fig, ax = plt.subplots(figsize=(7.0, 1.95))
ax.imshow(M, cmap=matplotlib.colors.ListedColormap(["#d73027", "#1a9850"]), aspect="auto", interpolation="none")
ax.set_yticks(range(len(ORDER)), ORDER)
bounds = np.flatnonzero(cols.sequence.values[1:] != cols.sequence.values[:-1]) + 0.5
for b in bounds:
    ax.axvline(b, color="white", lw=2)
centers = [np.mean(np.flatnonzero(cols.sequence == q)) for q in cols.sequence.unique()]
ax.set_xticks(centers, [q[:2] for q in cols.sequence.unique()])
miss = np.flatnonzero(~cols.adjacent.values)
ax.scatter(miss, np.full(len(miss), -0.9), marker="v", s=6, color="k", clip_on=False)
ax.set_ylim(len(ORDER) - 0.5, -1.3)
ax.set_xlabel("query (grouped by sequence; 04/05: GT-valid only)")
fig.tight_layout()
fig.savefig(FIG / "fair_success_matrix.pdf")

# ---- error CDFs ------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
for lab in ORDER:
    g = s[s.label == lab]
    meth = lab.rsplit(" ", 1)[0] if lab != "RGB" else "RGB"
    ls = "--" if lab.endswith("t20") else "-"
    for ax, col, scale in ((axs[0], "pos_err_m", 100), (axs[1], "rot_err_corr", 1)):
        v = np.sort(g[col].values * scale)
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COL[meth], ls=ls, lw=1, label=lab)
axs[0].set_xscale("log"); axs[0].axvline(10, color="k", ls=":", lw=0.8); axs[0].set_xlabel("position error (cm)")
axs[1].set_xscale("log"); axs[1].axvline(5, color="k", ls=":", lw=0.8); axs[1].set_xlabel("rotation error, corrected (deg)")
axs[0].set_ylabel("fraction of queries")
axs[1].legend(fontsize=6, loc="lower right", ncol=1)
fig.tight_layout()
fig.savefig(FIG / "fair_error_cdf.pdf")
print("written")

# ---- robustness: illumination pairs and calm vs fast, with 95 % Wilson intervals -------------------
def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


SHOW = ["RGB", "E2VID c10", "Count c10", "Time surface t20", "EI-Nexus c10", "EI-Nexus t20"]
SHORT = {"RGB": "RGB", "E2VID c10": "E2VID", "Count c10": "Count", "Time surface t20": "TS t20",
         "EI-Nexus c10": "EI c10", "EI-Nexus t20": "EI t20"}
mot = pd.read_csv(OUT / "fair_motion.csv").set_index("label")
groups = [("light (01+02)", s[s.sequence.isin(["01_peanuts_light", "02_rocket_earth_light"])], "#f2c14e"),
          ("dark (00+03)", s[s.sequence.isin(["00_peanuts_dark", "03_rocket_earth_dark"])], "#3b4a6b")]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
x = np.arange(len(SHOW))
for ax, series, title in (
        (axs[0], [(name, [(int(g[g.label == l].success_corr.sum()), int((g.label == l).sum())) for l in SHOW], col)
                  for name, g, col in groups], "Illumination (44 queries each)"),
        (axs[1], [("calm", [(int(mot.loc[l, "calm_k"]), int(mot.loc[l, "calm_n"])) for l in SHOW], "#9ecae1"),
                  ("fast", [(int(mot.loc[l, "fast_k"]), int(mot.loc[l, "fast_n"])) for l in SHOW], "#de2d26")],
         "Motion (84 calm / 13 fast queries)")):
    for j, (name, kn, col) in enumerate(series):
        p = np.array([k / n for k, n in kn])
        lo, hi = np.array([wilson(k, n) for k, n in kn]).T
        xs = x + (j - 0.5) * 0.38
        ax.bar(xs, 100 * p, width=0.36, color=col, label=name)
        ax.errorbar(xs, 100 * p, yerr=[100 * (p - lo), 100 * (hi - p)], fmt="none", ecolor="k", lw=0.7, capsize=1.5)
    ax.set_xticks(x, [SHORT[l] for l in SHOW], rotation=0, fontsize=6.5)
    ax.set_title(title, fontsize=7.5)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=6.5, loc="lower left", frameon=True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axs[0].set_ylabel("success (%)")
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "fair_robustness.pdf")
print("written robustness")
