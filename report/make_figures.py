"""Fig. 1 (figures/representations.pdf): the query images of a calm and a fast query of 01_peanuts_light, each at the
best window of its method, next to the RGB frame. Inputs: analysis/figure_inputs/.

Run from anywhere:  python report/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 8, "font.family": "serif"})

IN = Path(__file__).resolve().parent / "analysis/figure_inputs"

if IN.exists():
    rows = {"calm, frame 514": 514, "fast, frame 1713": 1713}
    cols = [("RGB frame", lambda f: IN / f"01_rgb_{f}.png"),
            ("E2VID (5 ms)", lambda f: IN / f"01_e2vid_{f}.png"),
            ("Count image (20 ms)", lambda f: IN / f"01_count_{f}.png"),
            ("Time surface (10 ms)", lambda f: IN / f"01_time_surface_{f}.png")]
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

