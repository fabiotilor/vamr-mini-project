"""Median scene depth (m) and reference rotation residual per map, with the released poses read as cam0 and cam1.

Quoted in report.tex (Sec. 3.1 ground truth, Sec. 5.2 depth of 13_airplane). Run from the repo root.
Depth: median over every 10th map image of the median depth of its 3D points, in metres after the Sim(3).
"""
import numpy as np
import pandas as pd
import pycolmap

import einexus_full_evaluate as ev
import fair_evaluate as fe

SEQS = sorted(ev.FULL + ["04_floor_loop", "05_rpg_building", "12_floor_eight_loop"])
rec_dir = {s: fe.RUNS / s / "hybrid_auto_v1/map/reconstruction" for s in SEQS}
cam0 = {s: fe.MapEval(s, rec_dir[s]) for s in SEQS}
ev.use_cam1_ground_truth()
rows = []
for s in SEQS:
    m = fe.MapEval(s, rec_dir[s])
    rec = pycolmap.Reconstruction(str(rec_dir[s]))
    depth = []
    for im in list(rec.images.values())[::10]:
        P = im.cam_from_world()
        X = np.array([rec.points3D[p.point3D_id].xyz for p in im.points2D if p.has_point3D()])
        if len(X):
            depth.append(np.median((X @ P.rotation.matrix().T + P.translation)[:, 2]) * m.s)
    rows.append({"sequence": s, "depth_m": np.median(depth), "rot_residual_cam0_deg": cam0[s].ref_rot_median,
                 "rot_residual_cam1_deg": m.ref_rot_median, "rot_residual_cam1_corrected_deg": m.ref_rot_median_corr})
out = pd.DataFrame(rows).round(2)
out.to_csv(ev.OUT / "scene_depth.csv", index=False)
print(out.to_string(index=False))
