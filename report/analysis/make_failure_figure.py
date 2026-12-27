"""Failure examples for report.tex (harmonized sweep + EI-Nexus, each method at its best trailing window).

Row 1: retrieval miss on 01/257 -- none of the 10 candidates of the t20 count image is within 5 frames.
Row 2: sparse events on 05/10737.
Event images are the exact query images of the sweep (data/wp2_sweep_00_15/sequences, not in git). Run from the repo root.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import allseq_stats  # noqa: E402

FIG = ROOT / "report/figures"
I01 = ROOT / "data/01_peanuts_light/images"
d = allseq_stats.load()
q = pd.read_csv(allseq_stats.O / "wp2_sweep_queries.csv")
S1, F1, S5, F5 = "01_peanuts_light", 257, "05_rpg_building", 10737
TOP1 = int(q[(q.sequence == S1) & (q.frame == F1) & (q.method == "WP2_count") & (q.window_ms == 20)].top1_map_frame.iloc[0])
names = [int(l.split("_")[-1].split(".")[0]) for l in
         open(ROOT / f"data/einexus_00_15/maps/runs/{S1}/hybrid_auto_v1/map/registered_reference_images.txt") if l.strip()]
ADJ = min(names, key=lambda f: abs(f - F1))


def row(seq, frame, label):
    return d[(d.sequence == seq) & (d.frame == frame) & (d.label == label)].iloc[0]


def err(seq, frame, label):
    r = row(seq, frame, label)
    size = f"{r.pe:.1f} m" if r.pe >= 1 else f"{100 * r.pe:.0f} cm"
    return f"{'success' if r.ok else 'fail'}: {size}, {r.re:.1f}$^\\circ$"


def rep(seq, kind, w, f):
    return ROOT / f"data/wp2_sweep_00_15/sequences/{seq}/representations/{seq}/trailing_{w}ms/{kind}/frame_{f:010d}.png"


panels = [
    [(I01 / f"frame_{F1:010d}.png", f"(a) RGB query 01/{F1}\n{err(S1, F1, 'RGB')}"),
     (rep(S1, "count", 20, F1), f"(b) count t20\n{err(S1, F1, 'Count t20')}"),
     (I01 / f"frame_{TOP1:010d}.png", f"(c) top-1 retrieved\nmap image {TOP1}"),
     (I01 / f"frame_{ADJ:010d}.png", f"(d) adjacent map image {ADJ}\n(not among the 10)")],
    [(rep(S5, "count", 20, F5), f"(e) 05/{F5} count t20, {row(S5, F5, 'Count t20').ev / 1000:.1f}k ev.\n{err(S5, F5, 'Count t20')}"),
     (rep(S5, "time_surface", 10, F5), f"(f) time surface t10\n{err(S5, F5, 'TS t10')}"),
     (rep(S5, "e2vid", 5, F5), f"(g) E2VID t5\n{err(S5, F5, 'E2VID t5')}"),
     None],
]
plt.rcParams.update({"font.size": 6.5, "font.family": "serif"})
fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.5))
for r, line in enumerate(panels):
    for c, p in enumerate(line):
        axs[r, c].axis("off")
        if p is None:
            continue
        axs[r, c].imshow(np.asarray(Image.open(p[0]).convert("RGB")))
        axs[r, c].set_title(p[1], fontsize=6.5)
        print(p[1].replace("\n", " | "))
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "failure_examples.pdf", dpi=200)
print(d[((d.sequence == S1) & (d.frame == F1) | (d.sequence == S5) & (d.frame == F5)) & d.label.isin(allseq_stats.BEST.values())]
      [["s", "frame", "label", "ok", "pe", "re", "ev", "gap"]].round(3).to_string(index=False))
