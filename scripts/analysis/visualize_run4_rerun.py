#!/usr/bin/env python3
"""Write rerun recordings from saved run4 maps, GT evaluation and diagnostics.

The script never creates a pose when localization_returned is false. Missing
map/query assets are reported and that recording is skipped.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from ground_truth import GroundTruth, rgb_pose_to_event

METHODS={"WP1_RGB":"RGB", "WP2_count":"Count", "WP2_time_surface":"Time surface", "WP2_E2VID":"E2VID"}

def read_rows(p):
    with Path(p).open(newline="") as f:return list(csv.DictReader(f))

def pose_from_text(p):
    a=np.loadtxt(p); a=np.asarray(a,dtype=float)
    if a.shape==(4,4): return a
    if a.size==16:return a.reshape(4,4)
    raise ValueError(f"unsupported pose format: {p}")

def hloc_pose(fields):
    qw,qx,qy,qz,tx,ty,tz=map(float,fields)
    R_camera_world=Rotation.from_quat([qx,qy,qz,qw]).as_matrix()
    R_world_camera=R_camera_world.T
    center_world=-R_world_camera@np.array([tx,ty,tz])
    return center_world,R_world_camera

def run(root:Path,out:Path,sequence:str,frame:int,representation:str):
    import rerun as rr
    root=root.resolve();out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    supplementary=root/"supplementary_queries_v1"/sequence
    run=root/"runs"/sequence/"hybrid_auto_v1"
    eval_csv=supplementary/"absolute_pose_evaluation_v1/per_query_results.csv"
    if not eval_csv.is_file(): raise FileNotFoundError(f"saved supplementary evaluation missing: {eval_csv}")
    rows=read_rows(eval_csv); key=f"frame_{frame:010d}.png"
    match=next((r for r in rows if r.get("frame_index")==str(frame) and r.get("method")==representation),None)
    if match is None: raise FileNotFoundError(f"no saved evaluation row for {sequence} frame {frame} {representation}")
    returned=match.get("localization_returned","false").lower()=="true"
    recdir=run/"map/reconstruction"
    points=recdir/"points3D.bin"
    if not points.exists(): raise FileNotFoundError(f"saved map point cloud missing: {points}")
    # pycolmap is used only to read the saved reconstruction.
    import pycolmap
    reconstruction=pycolmap.Reconstruction(str(recdir))
    pts=np.asarray([p.xyz for p in reconstruction.points3D.values()])
    stem=f"{sequence}_{frame:06d}_{representation}"
    rec=rr.RecordingStream(application_id="VAMR WP1/WP2 run4")
    rec.save(str(out/f"{stem}.rrd"))
    rr.set_time("frame",sequence=frame,recording=rec)
    rr.log("map/points",rr.Points3D(pts,colors=[130,145,160],radii=0.012),recording=rec)
    ref_poses=[]
    for image in reconstruction.images.values():
        if not image.has_pose: continue
        T=image.cam_from_world().inverse().matrix()
        ref_poses.append(T)
    if ref_poses:
        rr.log("trajectory/reference",rr.LineStrips3D([np.asarray([T[:3,3] for T in ref_poses])],colors=[40,100,190],radii=0.008),recording=rec)
    label=f"{sequence} frame {frame} · {METHODS.get(representation,representation)}"
    rr.log("case",rr.TextDocument(label),recording=rec)
    if returned:
        query_dir=supplementary/f"localization/{representation}/query_{frame:010d}"
        result=json.loads((query_dir/"query_result.json").read_text())
        pose_line=result.get("pose_line")
        if not pose_line:
            pose_file=query_dir/"localization_results.txt"
            pose_line=next((line for line in pose_file.read_text().splitlines() if line.split() and line.split()[0]==key),None)
        if not pose_line:
            raise FileNotFoundError(f"saved returned pose is missing for {sequence} frame {frame} {representation}")
        fields=pose_line.split()
        est_center,est_rotation=hloc_pose(fields[1:])
        alignment=json.loads((supplementary/"absolute_pose_evaluation_v1/alignment_diagnostics.json").read_text())
        hypothesis=alignment["hypotheses"]["rgb"]
        scale=float(hypothesis["sim3_scale"]); R_align=np.asarray(hypothesis["sim3_rotation"],float)
        translation=np.asarray(hypothesis["sim3_translation_m"],float)
        est_center=scale*R_align@est_center+translation
        est_rotation=R_align@est_rotation
        metadata=json.loads((supplementary/"absolute_pose_evaluation_v1/evaluation_metadata.json").read_text())
        calibration=json.loads((supplementary/"camera_calibration_resolved.json").read_text())
        if representation=="WP1_RGB":
            est_center,est_rot_obj=rgb_pose_to_event(est_center,Rotation.from_matrix(est_rotation),np.asarray(calibration["T_event_rgb"],float))
            est_rotation=est_rot_obj.as_matrix()
        query=next(r for r in read_rows(supplementary/"query_selection.csv") if int(r["frame"])==frame)
        gt_path=Path(metadata["ground_truth"])
        gt_center,gt_rot_obj=GroundTruth.from_file(gt_path).interpolate_event(int(query["timestamp_us"]),np.asarray(metadata["T_E_R"],float))
        gt_rotation=gt_rot_obj.as_matrix()
        if match.get("groundtruth_valid","").lower()!="true":
            raise ValueError("saved supplementary evaluator marks ground truth invalid for this query")
        rr.log("query/estimated_camera",rr.Transform3D(translation=est_center,mat3x3=est_rotation),recording=rec)
        rr.log("query/ground_truth_camera",rr.Transform3D(translation=gt_center,mat3x3=gt_rotation),recording=rec)
        rr.log("query/estimated_position",rr.Points3D([est_center],colors=[240,70,50],radii=0.055),recording=rec)
        rr.log("query/ground_truth_position",rr.Points3D([gt_center],colors=[40,220,100],radii=0.055),recording=rec)
        rr.log("query/status",rr.TextDocument("SUCCESSFUL LOCALIZATION · saved estimated and ground-truth event-camera poses"),recording=rec)
        rr.log("query/diagnostics",rr.TextDocument(f"PnP inliers: {match.get('pnp_inliers')}; image support: {match.get('inlier_grid_coverage')} grid cells; bbox fraction: {match.get('inlier_bbox_fraction')}"),recording=rec)
        rr.log("query/accuracy",rr.TextDocument(f"Position error: {float(match['position_error_m']):.3f} m; rotation error: {float(match['rotation_error_deg']):.2f}°"),recording=rec)
    else:
        rr.log("query/status",rr.TextDocument("No pose returned"),recording=rec)
        rr.log("query/failure",rr.TextDocument(match.get("failure_reason") or "Localization returned no pose; error is not plotted."),recording=rec)
    print(f"Wrote {out/(stem+'.rrd')}; query pose {'returned' if returned else 'not returned'}; map points {len(pts)}")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--run-root",type=Path,required=True);ap.add_argument("--output-dir",type=Path,default=Path("results/rerun_run4"));ap.add_argument("--sequence",choices=("04_floor_loop","05_rpg_building","12_floor_eight_loop"),default="12_floor_eight_loop");ap.add_argument("--frame",type=int,default=679);ap.add_argument("--representation",choices=tuple(METHODS),default="WP2_count");a=ap.parse_args();run(a.run_root,a.output_dir,a.sequence,a.frame,a.representation)
