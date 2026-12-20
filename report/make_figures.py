"""Generate the figures used in report.tex.

Run from anywhere:  python report/make_figures.py
Values of the window sweep come from docs/WP4_FAILURE_ANALYSIS.md
(01_peanuts_light, 22 queries per window, success = 10 cm / 5 deg).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

windows_ms = [5, 10, 20, 50, 100, 200, 500, 1000, 2000]
count = [22, 22, 17, 7, 5, 1, 0, 0, 0]
time_surface = [21, 20, 19, 18, 14, 7, 0, 0, 0]

plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.3, 2.1))
ax.plot(windows_ms, count, "o-", color="#1f6fd1", ms=3.5, lw=1.5, label="Count image")
ax.plot(windows_ms, time_surface, "o-", color="#8a8a8a", ms=3.5, lw=1.5, label="Time surface")
ax.axhline(22, color="#bbbbbb", ls="--", lw=0.8)
ax.set_xscale("log")
ax.set_xticks(windows_ms)
ax.set_xticklabels(["5", "10", "20", "50", "100", "200", "500", "1k", "2k"])
ax.set_xlabel("Event window (ms, log scale)")
ax.set_ylabel("Successful queries (of 22)")
ax.set_ylim(-1, 23.5)
ax.set_yticks([0, 11, 22])
ax.grid(axis="x", color="#eeeeee")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "window_sweep.pdf")
print("wrote", OUT / "window_sweep.pdf")


# ---------------------------------------------------------------------------
# Representations: the exact query images of the harmonized sweep, each at the
# best window of its method, for a calm and a fast query of 01_peanuts_light,
# next to the RGB frame. Needs data/01_peanuts_light/images and
# data/wp2_sweep_00_15 (not in git).
# The other figures (error_cdf, diagnostics_success_vs_failure,
# query_success_matrix, wp3_event_count_vs_error) are copied from
# data/wp4_own_half/ (made by wp4_own_half.py).
DATA = Path(__file__).resolve().parents[1] / "data"
REPR = DATA / "wp2_sweep_00_15/sequences/01_peanuts_light/representations/01_peanuts_light"
RGB = DATA / "01_peanuts_light/images"

if REPR.exists() and RGB.exists():
    rows = {"calm, frame 514": 514, "fast, frame 1713": 1713}
    cols = [("RGB frame", lambda f: RGB / f"frame_{f:010d}.png"),
            ("E2VID (5 ms)", lambda f: REPR / "trailing_5ms/e2vid" / f"frame_{f:010d}.png"),
            ("Count image (20 ms)", lambda f: REPR / "trailing_20ms/count" / f"frame_{f:010d}.png"),
            ("Time surface (10 ms)", lambda f: REPR / "trailing_10ms/time_surface" / f"frame_{f:010d}.png")]
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 2.75))
    for r, (label, fr) in enumerate(rows.items()):
        for c, (title, path) in enumerate(cols):
            img = plt.imread(path(fr))
            ax = axes[r, c]
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=8)
            if c == 0:
                ax.set_ylabel(label, fontsize=8)
    fig.tight_layout(pad=0.2, w_pad=0.2, h_pad=0.2)
    fig.savefig(OUT / "representations.pdf", dpi=200)
    print("wrote", OUT / "representations.pdf")
else:
    print("skipped representations.pdf: sweep representations or RGB images missing")

