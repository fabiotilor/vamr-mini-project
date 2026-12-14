#!/usr/bin/env python3
"""Generate publication-ready WP1/WP2 plots from saved run4 result files only."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

METHODS = ["WP1_RGB", "WP2_E2VID", "WP2_time_surface", "WP2_count"]
LABELS = {"WP1_RGB":"RGB", "WP2_E2VID":"E2VID", "WP2_time_surface":"Time surface", "WP2_count":"Count"}
COLORS = {"WP1_RGB":"#243b53", "WP2_E2VID":"#188977", "WP2_time_surface":"#d9822b", "WP2_count":"#8e6cbb"}
FULL = [f"{i:02d}" for i in range(16) if i not in (4,5,12,10,15)]
PARTIAL = ["04_floor_loop", "05_rpg_building", "12_floor_eight_loop"]


def rows(path):
    with Path(path).open(newline="") as f: return list(csv.DictReader(f))

def write(fig, out, stem):
    fig.tight_layout(); fig.savefig(out/f"{stem}.png", dpi=320, bbox_inches="tight"); fig.savefig(out/f"{stem}.pdf", bbox_inches="tight"); plt.close(fig)

def run(root: Path, out: Path):
    root, out = root.resolve(), out.resolve(); out.mkdir(parents=True, exist_ok=True)
    suite = root/"orchestrator/hybrid_dataset_suite/pose_accuracy_all_sequences.csv"
    data = rows(suite)
    # Primary aggregate is unweighted across the 11 full-GT sequence means, from
    # per-sequence canonical evaluator summaries (not pooled query rows).
    seqvals = {m: [] for m in METHODS}; seq_recall = {}
    for seqdir in sorted((root/"runs").glob("*/hybrid_auto_v1")):
        seq=seqdir.parent.name
        if seq in PARTIAL or seq in ("10_office","15_apartment_day"): continue
        p=seqdir/"absolute_pose_evaluation_v1/method_summary.csv"
        if not p.exists(): continue
        for r in rows(p):
            m=r.get("method")
            if m not in METHODS: continue
            recall=r.get("recall_0p10m_5deg", "")
            if recall not in ("",None) and int(r.get("valid_evaluated_queries",0) or 0)==22:
                val=float(recall); seqvals[m].append(val); seq_recall[seq,m]=val
    means={m:float(np.mean(seqvals[m])) for m in METHODS if seqvals[m]}
    fig,ax=plt.subplots(figsize=(8,5))
    vals=[100*means[m] for m in METHODS]
    bars=ax.bar([LABELS[m] for m in METHODS],vals,color=[COLORS[m] for m in METHODS],width=.66)
    ax.set_ylim(0,105); ax.set_ylabel("Mean sequence recall (%) at 10 cm and 5°")
    ax.set_title("Primary evaluation · 11 full-GT sequences · 22 queries each")
    ax.grid(axis="y",alpha=.25); ax.bar_label(bars,fmt="%.2f%%",padding=4); write(fig,out,"primary_recall")
    seqs=sorted({s for s,m in seq_recall})
    fig,ax=plt.subplots(figsize=(13,6)); x=np.arange(len(seqs)); width=.19
    for i,m in enumerate(METHODS):
        ax.bar(x+(i-1.5)*width,[100*seq_recall.get((s,m),np.nan) for s in seqs],width,label=LABELS[m],color=COLORS[m])
    ax.set_xticks(x,seqs,rotation=45,ha="right"); ax.set_ylim(0,105); ax.set_ylabel("Recall (%) at 10 cm and 5°")
    ax.set_title("Per-sequence recall · primary 11-sequence cohort"); ax.legend(ncol=4); ax.grid(axis="y",alpha=.2); write(fig,out,"per_sequence_recall")
    pairs=[]
    for seqdir in sorted((root/"runs").glob("*/hybrid_auto_v1")):
        p=seqdir/"map/pair_generation_statistics.json"
        if not p.exists(): continue
        d=json.loads(p.read_text()); total=d.get("exhaustive_possible_pairs"); used=d.get("final_unique_pairs")
        if total and used: pairs.append((seqdir.parent.name,int(total),int(used),100*(1-used/total)))
    fig,ax=plt.subplots(figsize=(12,6)); names=[p[0] for p in pairs]
    ax.bar(names,[p[3] for p in pairs],color="#168aad"); ax.set_ylim(0,100); ax.set_ylabel("Reduction vs all possible pairs (%)")
    ax.set_title("Hybrid mapping pair generation · run4 saved statistics"); ax.tick_params(axis="x",rotation=50); ax.grid(axis="y",alpha=.2)
    for i,p in enumerate(pairs): ax.text(i,p[3]+1,f"{p[2]:,}/{p[1]:,}",ha="center",va="bottom",fontsize=7,rotation=90)
    write(fig,out,"hybrid_pair_reduction")
    # Map statistics are plotted per saved hybrid map; no exhaustive map is
    # asserted for sequences lacking a comparison report with both maps.
    maprows=[]
    for seqdir in sorted((root/"runs").glob("*/hybrid_auto_v1")):
        p=seqdir/"map/map_statistics.json"
        if p.exists():
            d=json.loads(p.read_text()); maprows.append((seqdir.parent.name,d.get("registered_reference_images"),d.get("points3D")))
    fig,ax=plt.subplots(figsize=(13,6)); x=np.arange(len(maprows)); w=.4
    ax.bar(x-w/2,[r[1] or 0 for r in maprows],w,label="Registered references",color="#4c78a8")
    ax.bar(x+w/2,[r[2] or 0 for r in maprows],w,label="Map points",color="#f2a541")
    ax.set_xticks(x,[r[0] for r in maprows],rotation=50,ha="right"); ax.set_ylabel("Count (different units; separate bars)")
    ax.set_title("Hybrid reconstruction statistics · saved run4 maps"); ax.legend(); ax.grid(axis="y",alpha=.2); write(fig,out,"hybrid_map_statistics")
    # Exhaustive comparisons are shown only where a saved comparison report has
    # explicit statistics for both maps. No map equivalence is implied.
    comparisons=[]
    for seqdir in sorted((root/"runs").glob("*/hybrid_auto_v1")):
        p=seqdir/"comparison_report.json"
        if not p.exists(): continue
        d=json.loads(p.read_text()); ex=d.get("map_quality",{}).get("exhaustive",{}); hy=d.get("map_quality",{}).get("hybrid",{})
        if ex.get("registered_references") is not None and hy.get("registered_references") is not None:
            comparisons.append((seqdir.parent.name,ex,hy))
    if comparisons:
        fig,ax=plt.subplots(figsize=(11,5)); x=np.arange(len(comparisons)); w=.36
        ax.bar(x-w/2,[c[1].get("points3D",0) for c in comparisons],w,label="Exhaustive map points",color="#9c755f")
        ax.bar(x+w/2,[c[2].get("points3D",0) for c in comparisons],w,label="Hybrid map points",color="#f2a541")
        ax.set_xticks(x,[c[0] for c in comparisons],rotation=40,ha="right"); ax.set_ylabel("3D points")
        ax.set_title("Saved exhaustive vs hybrid map counts · maps may differ in quality and coverage"); ax.legend(); ax.grid(axis="y",alpha=.2); write(fig,out,"exhaustive_vs_hybrid_map_points")
    # Fixed 22-query partial sequence accuracy, based only on eligible rows.
    primary=[]
    for s in PARTIAL:
        p=root/f"runs/{s}/hybrid_auto_v1/absolute_pose_evaluation_v1/per_query_results.csv"
        if not p.exists(): continue
        for r in rows(p):
            if r.get("groundtruth_valid","false").lower()=="true": primary.append(r)
    fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(3); w=.18
    counts={s:{m:sum(r.get("sequence")==s and r.get("method")==m and r.get("success_at_thresholds","false").lower()=="true" for r in primary) for m in METHODS} for s in PARTIAL}
    for i,m in enumerate(METHODS): ax.bar(x+(i-1.5)*w,[100*counts[s][m]/({'04_floor_loop':4,'05_rpg_building':5,'12_floor_eight_loop':5}[s]) for s in PARTIAL],w,label=LABELS[m],color=COLORS[m])
    ax.set_xticks(x,["04 floor loop\n4/22 GT-valid","05 RPG building\n5/22 GT-valid","12 floor eight loop\n5/22 GT-valid"]); ax.set_ylim(0,105); ax.set_ylabel("Accuracy among GT-valid queries (%)")
    ax.set_title("Fixed-query partial-GT sequences · separate from primary aggregate"); ax.legend(ncol=4); ax.grid(axis="y",alpha=.2); write(fig,out,"partial_coverage_fixed22")
    # The extension is supplementary and has its own 36-query denominator.
    supp=[]
    for s in PARTIAL:
        p=root/f"supplementary_queries_v1/{s}/absolute_pose_evaluation_v1/per_query_results.csv"
        if p.exists(): supp += rows(p)
    # Normalize the single-sequence WP1 name to the cross-sequence method label.
    for r in supp:
        if r.get("method")=="WP1_RGB": r["method"]="WP1_RGB"
    # Counts from raw rows are retained per representation and explicitly marked supplementary.
    fig,ax=plt.subplots(figsize=(8,5)); good=[sum(r.get("method")==m and r.get("groundtruth_valid","false").lower()=="true" and r.get("success_at_thresholds","false").lower()=="true" for r in supp) for m in METHODS]
    bars=ax.bar([LABELS[m] for m in METHODS],good,color=[COLORS[m] for m in METHODS],width=.66); ax.set_ylim(0,40); ax.set_ylabel("Accurate queries (of 36 GT-valid queries)")
    ax.set_title("Supplementary support-aware extension · 3 sequences · 36 queries"); ax.bar_label(bars,labels=[f"{v}/36" for v in good],padding=3); ax.grid(axis="y",alpha=.2); write(fig,out,"supplementary_36_queries")
    unavailable={s:[] for s in ("10_office","15_apartment_day")}
    for s in unavailable:
        p=root/f"runs/{s}/hybrid_auto_v1/absolute_pose_evaluation_v1/status.json"
        if p.exists():
            status=json.loads(p.read_text()); unavailable[s]=status.get("reason") or status.get("status_reason","")
        if not unavailable[s]:
            aggregate=next((r for r in data if r.get("sequence")==s),{})
            unavailable[s]=aggregate.get("status_reason") or "Absolute accuracy unavailable under GT coverage/frame/alignment checks."
    fig,ax=plt.subplots(figsize=(8,3.8)); ax.axis("off"); ax.set_title("Sequences excluded from absolute-accuracy aggregates",pad=14)
    for i,s in enumerate(unavailable): ax.text(.03,.72-i*.4,f"{s}",weight="bold",fontsize=12,transform=ax.transAxes); ax.text(.28,.72-i*.4,unavailable[s] or "Absolute accuracy unavailable under GT coverage/frame/alignment checks.",wrap=True,fontsize=10,transform=ax.transAxes)
    write(fig,out,"absolute_accuracy_unavailable")
    print(f"Primary unweighted means across {min(map(len,seqvals.values()))} sequence summaries:")
    for m in METHODS: print(f"  {LABELS[m]}: {100*means[m]:.3f}% ({len(seqvals[m])} sequences)")
    print(f"Saved PNG and PDF plots to {out}; supplementary accurate counts: {dict(zip(METHODS,good))}")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--run-root",type=Path,required=True); ap.add_argument("--output-dir",type=Path,default=Path("results/figures")); a=ap.parse_args(); run(a.run_root,a.output_dir)
