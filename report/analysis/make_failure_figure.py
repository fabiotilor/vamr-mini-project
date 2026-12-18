"""Failure examples for report.tex (all-sequence data: final WP1/WP2 run "run5" + EI-Nexus run).

Row 1: retrieval miss on 01/343 -- none of the 10 candidates that NetVLAD retrieves from the c10 count
image (EI-Nexus c10 retrieval_pairs.txt, the same retrieval as the run5 count image) is within 5 frames.
Row 2: sparse events on 05/537 (9.3k events in the centred 10 ms window).
Event images are the run4 c10 images, which use the same formulas as run5.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "report/figures"
RUNS = ROOT / "data/own_run4/runs"
I01 = ROOT / "data/01_peanuts_light/images"
OUT = Path(__file__).resolve().parent / "out"
_r = pd.read_csv(OUT / "run5_queries.csv")
_r = pd.DataFrame({"sequence": _r.sequence, "frame": _r.frame, "pos_err_m": _r.position_error_m,
                   "rot_err_corr": _r.rotation_error_deg, "success_corr": _r.success_0p10m_5deg,
                   "label": _r.method.map({"WP1_RGB": "RGB", "WP2_E2VID": "E2VID c10", "WP2_count": "Count c10",
                                           "WP2_time_surface": "Time surface c10"})})
d = _r.dropna(subset=["frame"])
d["frame"] = d.frame.astype(int)
TOP1 = open(ROOT / "results/wp3_einexus_00_15/primary/01_peanuts_light/c10ms/retrieval_pairs.txt").read()
TOP1 = int([l for l in TOP1.splitlines() if l.startswith("count_0000000343")][0].split()[1].split("_")[-1].split(".")[0])


def err(seq, frame, label):
    r = d[(d.sequence == seq) & (d.frame == frame) & (d.label == label)].iloc[0]
    tag = "success" if r.success_corr else "fail"
    return f"{tag}: {100 * r.pos_err_m:.0f} cm, {r.rot_err_corr:.1f}$^\\circ$"


def rep(seq, kind, f):
    name = {"count": "count", "time_surface": "time", "e2vid": "e2vid"}[kind]
    return RUNS / seq / "hybrid_auto_v1/representations" / kind / f"{name}_{f:04d}.png"


S1, S5 = "01_peanuts_light", "05_rpg_building"
panels = [
    [(I01 / "frame_0000000343.png", f"(a) RGB query 01/343\n{err(S1, 343, 'RGB')}"),
     (rep(S1, "count", 343), f"(b) count c10\n{err(S1, 343, 'Count c10')}"),
     (I01 / f"frame_{TOP1:010d}.png", f"(c) top-1 retrieved\nmap image {TOP1}"),
     (I01 / "frame_0000000345.png", "(d) adjacent map image 345\n(not among the 10)")],
    [(rep(S5, "count", 537), f"(e) 05/537 count c10, 9.3k ev.\n{err(S5, 537, 'Count c10')}"),
     (rep(S5, "time_surface", 537), f"(f) time surface c10\n{err(S5, 537, 'Time surface c10')}"),
     (rep(S5, "e2vid", 537), f"(g) E2VID c10\n{err(S5, 537, 'E2VID c10')}"),
     None],
]
plt.rcParams.update({"font.size": 6.5, "font.family": "serif"})
fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.5))
for r, row in enumerate(panels):
    for c, p in enumerate(row):
        ax = axs[r, c]
        ax.axis("off")
        if p is None:
            continue
        path, title = p
        img = np.asarray(Image.open(path).convert("RGB"))
        ax.imshow(img)
        ax.set_title(title, fontsize=6.5)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "failure_examples.pdf", dpi=200)
print("written", FIG / "failure_examples.pdf")
