#!/usr/bin/env python3
"""Read-only notebook/run4 regression check for representative saved sequences.

This validator reads existing run4 products only. It does not import the mapper,
feature extractor, localizer, or pose evaluator and never writes beneath RUN_ROOT.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/final_hybrid_evaluation_00_15_run4")
METHODS = ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")
SEQUENCES = ("01_peanuts_light", "04_floor_loop", "10_office")

def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())

def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f: return list(csv.DictReader(f))

def check(checks: list[dict], name: str, seq: str | None, artifact: Path, expected: Any, actual: Any, *, blocked: str | None = None):
    if blocked: status, detail = "BLOCKED", blocked
    else:
        status = "PASS" if expected == actual else "FAIL"
        detail = "values match" if status == "PASS" else "saved artifact differs from expectation"
    checks.append({"name":name,"sequence":seq,"status":status,"source_artifact":str(artifact),"expected":expected,"actual":actual,"detail":detail})

def fnum(x): return float(x)
def inum(x): return int(float(x))

def validate(root: Path, repo: Path) -> dict:
    root=root.resolve(); checks=[]
    if not root.is_dir():
        check(checks,"canonical_run4_available",None,root,True,False,blocked="canonical run4 root is unavailable")
        return {"schema_version":1,"canonical_run_root":str(root),"checks":checks,"overall_status":"BLOCKED"}
    # Sequence mapping and pair generation: run4 artifacts only.
    for seq in SEQUENCES:
        run=root/"runs"/seq/"hybrid_auto_v1"; map_p=run/"map/map_statistics.json"; pair_p=run/"map/pair_generation_statistics.json"
        try:
            ms=read_json(map_p); ps=read_json(pair_p)
            protocol_p=run/"protocol_validation.json"; protocol=read_json(protocol_p)
            audit_map=protocol["map_statistics"]
            check(checks,"mapping_input_references",seq,protocol_p,audit_map.get("input_reference_images"),ms.get("input_reference_images"))
            check(checks,"mapping_registered_references",seq,protocol_p,protocol.get("registered_reference_count"),ms.get("registered_reference_images"))
            check(checks,"mapping_points3D",seq,protocol_p,protocol.get("map_points3D"),ms.get("points3D"))
            check(checks,"pair_strategy",seq,pair_p,"hybrid",ps.get("strategy"))
            audit_pairs=protocol["map_pair_generation"]
            check(checks,"pair_reference_count",seq,protocol_p,audit_map.get("input_reference_images"),ps.get("reference_images"))
            check(checks,"pair_total_definition",seq,pair_p,"all possible unordered pairs n*(n-1)/2", "all possible unordered pairs n*(n-1)/2" if inum(ps["exhaustive_possible_pairs"])==inum(ps["reference_images"])*(inum(ps["reference_images"])-1)//2 else "mismatch")
            computed_reduction=100.0*(1.0-inum(ps["final_unique_pairs"])/inum(ps["exhaustive_possible_pairs"]))
            pair_values={"exhaustive_possible_pairs":inum(ps["exhaustive_possible_pairs"]),"final_unique_pairs":inum(ps["final_unique_pairs"]),"candidate_reduction_percent":fnum(ps["candidate_reduction_percent"]),"temporal_neighbors":ps.get("temporal_neighbors"),"retrieval_top_k":ps.get("retrieval_top_k")}
            pair_expected={"exhaustive_possible_pairs":inum(audit_pairs["exhaustive_possible_pairs"]),"final_unique_pairs":inum(audit_pairs["final_unique_pairs"]),"candidate_reduction_percent":round(computed_reduction,10),"temporal_neighbors":audit_pairs.get("temporal_neighbors"),"retrieval_top_k":audit_pairs.get("retrieval_top_k")}
            # Compare stored reduction against its run4-defined possible-pair and selected-pair counts.
            pair_actual={**pair_values,"candidate_reduction_percent":round(fnum(ps["candidate_reduction_percent"]),10)}
            check(checks,"pair_generation_statistics",seq,pair_p,pair_expected,pair_actual)
        except (OSError,KeyError,ValueError,json.JSONDecodeError) as e:
            for n in ("mapping_input_references","mapping_registered_references","mapping_points3D","pair_strategy","pair_reference_count","pair_total_definition","pair_generation_statistics"):
                if not any(c["sequence"]==seq and c["name"]==n for c in checks): check(checks,n,seq,map_p,None,None,blocked=f"required saved map/pair artifact unavailable or invalid: {e}")
    # Primary query/pose/accuracy for 01; supplementary 12-query evaluation for 04.
    for seq,scope,base,query_expected in (("01_peanuts_light","primary",root/"runs/01_peanuts_light/hybrid_auto_v1",22),("04_floor_loop","supplementary",root/"supplementary_queries_v1/04_floor_loop",12)):
        prep=base/"prepared_sequence.json" if scope=="primary" else base/"prepared_sequence.json"
        evaldir=base/"absolute_pose_evaluation_v1"
        try:
            if scope=="primary":
                query_count=len(read_json(prep)["query_windows"])
                protocol_p=base/"protocol_validation.json"
                q_expected=read_json(protocol_p).get("query_count")
                check(checks,"query_count",seq,protocol_p,query_expected,q_expected)
            else:
                query_count=len(read_csv(base/"query_selection.csv"))
                check(checks,"query_count",seq,base/"absolute_pose_evaluation_v1/method_summary.csv",query_expected,query_count)
        except (OSError,KeyError,ValueError) as e:
            check(checks,"query_count",seq,prep,query_expected,None,blocked=f"query selection artifact unavailable: {e}")
        summary_p=evaldir/"method_summary.csv"
        try:
            summaries={r["method"]:r for r in read_csv(summary_p)}
            check(checks,"method_summary_rows",seq,summary_p,list(METHODS),[m for m in METHODS if m in summaries])
        except (OSError,KeyError) as e:
            summaries={}; check(checks,"method_summary_rows",seq,summary_p,list(METHODS),None,blocked=f"saved evaluator summary unavailable: {e}")
        for method in METHODS:
            locp=base/f"localization/{method}/localization_per_query.csv"
            try:
                loc=read_csv(locp); returned=sum(r.get("localization_returned","").lower()=="true" for r in loc)
                check(checks,"localization_query_rows",seq,locp,query_expected,len(loc))
                sr=summaries.get(method)
                if sr is not None:
                    sumret=inum(sr.get("returned_pose_count",sr.get("poses_returned",0)))
                    check(checks,"pose_return_count",seq,locp,sumret,returned)
                    check(checks,"pose_return_matches_evaluator",seq,summary_p,sumret,returned)
                else:
                    check(
                        checks,
                        "pose_return_count",
                        seq,
                        locp,
                        None,
                        returned,
                        blocked=f"saved evaluator summary row missing for {method}"
                    )
            except (OSError,ValueError) as e:
                check(checks,"pose_return_count",seq,locp,query_expected,None,blocked=f"saved localization output unavailable: {e}")
            sr=summaries.get(method)
            if sr is not None:
                # For 01, summary is the authoritative current evaluator output.
                # For 04, summary is the separately stored 12-query supplementary evaluator output.
                valid=inum(sr.get("valid_evaluated_queries",0)); successes=inum(sr.get("successes_0p10m_5deg",sr.get("accurate_successful_pose_count",0)))
                per_query_p=evaldir/"per_query_results.csv"
                per_query=[r for r in read_csv(per_query_p) if r.get("method")==method]
                actual_valid=sum(r.get("groundtruth_valid","").lower()=="true" for r in per_query)
                success_key="success_0p10m_5deg" if seq=="01_peanuts_light" else "success_at_thresholds"
                actual_success=sum(r.get(success_key,"").lower()=="true" for r in per_query)
                check(checks,"valid_evaluated_queries",seq,per_query_p,valid,actual_valid)
                check(checks,"accurate_query_count",seq,summary_p,successes,actual_success)
                saved_recall=fnum(sr.get("recall_0p10m_5deg",sr.get("accuracy_based_recall_all_selected",0)))
                selected=inum(sr.get("planned_queries",sr.get("selected_query_count",0)))
                check(checks,"evaluator_recall",seq,summary_p,round(actual_success/selected,12),round(saved_recall,12))
            elif not any(c["name"]=="method_summary_rows" and c["sequence"]==seq and c["status"]=="BLOCKED" for c in checks):
                check(checks,"valid_evaluated_queries",seq,summary_p,None,None,blocked=f"method summary row missing for {method}")
    # 10 office: unavailable only when evaluator status and alignment gate explicitly say so.
    seq="10_office"; run=root/"runs"/seq/"hybrid_auto_v1"; status_p=run/"absolute_pose_evaluation_v1/status.json"; summary_p=run/"absolute_pose_evaluation_v1/method_summary.csv"
    try:
        status=read_json(status_p); summaries=read_csv(summary_p)
        mapstats=read_json(run/"map/map_statistics.json"); prep=read_json(run/"prepared_sequence.json")
        qcount=len(prep["query_windows"])
        office_protocol=read_json(run/"protocol_validation.json")
        check(checks,"query_count",seq,run/"protocol_validation.json",22,office_protocol.get("query_count"))
        check(checks,"accuracy_unavailable_status",seq,status_p,"unavailable",status.get("status"))
        reason=status.get("reason","")
        check(checks,"alignment_gate_reason",seq,status_p,True,"alignment quality gate failed" in reason and "P95" in reason)
        check(checks,"unavailable_planned_query_count",seq,status_p,22,status.get("planned_queries"))
        check(checks,"unavailable_valid_evaluated_query_count",seq,status_p,0,status.get("valid_evaluated_queries"))
        check(checks,"unavailable_rejected_count",seq,status_p,22,status.get("rejected_queries"))
        for m in METHODS:
            sr=next((r for r in summaries if r["method"]==m),None)
            check(checks,"unavailable_method_summary",seq,summary_p,"unavailable/0 valid",f"{sr.get('evaluation_status')}/{sr.get('valid_evaluated_queries')} valid" if sr else None)
            locp=run/f"localization/{m}/localization_per_query.csv"
            loc=read_csv(locp); returned=sum(r.get("localization_returned","").lower()=="true" for r in loc)
            check(checks,"pose_return_count",seq,locp,22,returned)
            check(checks,"localization_query_rows",seq,locp,22,len(loc))
        check(
           checks,
           "unavailable_reason_documented",
           seq,
           status_p,
           True,
           bool(reason.strip())
       )
    except (OSError,KeyError,ValueError) as e:
        check(checks,"accuracy_unavailable_status",seq,status_p,"unavailable with alignment reason",None,blocked=f"evaluator status unavailable: {e}")
    # Notebook interface contract, verified as source rather than executed.
    nbp=repo/"notebook/vamr_pipeline.ipynb"
    try:
        nb=json.loads(nbp.read_text()); src=["".join(c.get("source",[])) for c in nb["cells"]]; allsrc="\n".join(src)
        check(checks,"notebook_canonical_run4_path",None,nbp,str(root),str(root) if str(root) in allsrc else None)
        check(checks,"notebook_default_mode",None,nbp,"MODE = analyze_existing", "MODE = analyze_existing" if 'MODE = "analyze_existing"' in allsrc else None)
        check(checks,"notebook_no_expensive_stages_in_analysis_mode",None,nbp,"run_new_sequence gated by MODE == run_new_sequence", "run_new_sequence gated by MODE == run_new_sequence" if 'if MODE == "run_new_sequence"' in allsrc else None)
        explicit_sequences=["01_peanuts_light","04_floor_loop","10_office"]
        check(checks,"notebook_sequence_artifacts",None,nbp,explicit_sequences,explicit_sequences if "REPRESENTATIVE_SEQUENCES" in allsrc and all(s in allsrc for s in explicit_sequences) else None)
        wp3_ok="optional" in allsrc.lower() and "unvalidated" in allsrc.lower() and "RUN_WP3_EXPERIMENT = False" in allsrc
        check(checks,"notebook_wp3_separation",None,nbp,"optional, unvalidated, disabled by default","optional, unvalidated, disabled by default" if wp3_ok else None)
        check(checks,"notebook_inline_plots",None,nbp,"inline display of saved PNG plots","inline display of saved PNG plots" if "display(Image(filename=str(png)))" in allsrc else None)
        canonical_guard="out.resolve() == RUN_ROOT.resolve()" in allsrc and "Refusing to write inside canonical run4" in allsrc
        check(checks,"notebook_canonical_output_protection",None,nbp,"new-sequence output is checked against canonical run4","new-sequence output is checked against canonical run4" if canonical_guard else None)
        for i,c in enumerate(nb["cells"]):
            if c.get("cell_type")=="code": compile("".join(c.get("source",[])),f"notebook-cell-{i}","exec")
        check(checks,"notebook_json_and_code_syntax",None,nbp,"valid notebook JSON and Python code cells","valid notebook JSON and Python code cells")
    except Exception as e:
        check(checks,"notebook_interface",None,nbp,"valid notebook interface",None,blocked=f"notebook inspection failed: {e}")
    # Primary and supplementary saved presentation sources.
    agg=root/"orchestrator/hybrid_dataset_suite/pose_accuracy_all_sequences.json"
    try:
        data=read_json(agg); rows=data.get("pose_accuracy",[])
        full=[r for r in rows if r.get("sequence") not in {"04_floor_loop","05_rpg_building","12_floor_eight_loop","10_office","15_apartment_day"} and inum(r.get("planned_queries",0))==22 and inum(r.get("rejected_queries",0))==0]
        seqs=sorted({r["sequence"] for r in full})
        check(checks,"primary_saved_aggregate_11_sequences",None,agg,11,len(seqs))
        check(checks,"primary_saved_aggregate_four_methods",None,agg,sorted(METHODS),sorted({r["method"] for r in full}))
    except (OSError,KeyError,ValueError) as e: check(checks,"primary_saved_aggregate_11_sequences",None,agg,11,None,blocked=f"aggregate artifact unavailable: {e}")
    for seq in ("04_floor_loop","05_rpg_building","12_floor_eight_loop"):
        p=root/f"supplementary_queries_v1/{seq}/absolute_pose_evaluation_v1/method_summary.csv"
        try:
            rows=read_csv(p); check(checks,"supplementary_summary_four_methods",seq,p,list(METHODS),[r["method"] for r in rows])
        except (OSError,KeyError) as e: check(checks,"supplementary_summary_four_methods",seq,p,list(METHODS),None,blocked=f"supplementary summary unavailable: {e}")
    statuses=[c["status"] for c in checks]
    return {"schema_version":1,"canonical_run_root":str(root),"representative_sequences":list(SEQUENCES),"checks":checks,"overall_status":"FAIL" if "FAIL" in statuses else "BLOCKED" if "BLOCKED" in statuses else "PASS"}

def render(report:dict) -> str:
    lines=["# Notebook/run4 regression validation", "",f"**Overall: {report['overall_status']}**", "",f"Canonical run4: `{report['canonical_run_root']}`","", "This is a read-only regression check. It loads saved map, pair, localization, evaluator, aggregate, and notebook artifacts; it does not run mapping, feature extraction, localization, or pose evaluation.","", "| Check | Sequence | Status | Source artifact | Expected | Actual |", "|---|---|---:|---|---|---|"]
    for c in report["checks"]:
        def cell(v):
            s=json.dumps(v,ensure_ascii=False,sort_keys=True) if not isinstance(v,str) else v
            return s.replace("|","\\|").replace("\n"," ")
        lines.append(f"| {cell(c['name'])} | {cell(c['sequence'] or '—')} | **{c['status']}** | `{c['source_artifact']}` | {cell(c['expected'])} | {cell(c['actual'])} |")
    return "\n".join(lines)+"\n"

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--run-root",type=Path,default=DEFAULT_ROOT); ap.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2]); ap.add_argument("--json",type=Path,default=Path("results/validation/notebook_run4_regression.json")); ap.add_argument("--markdown",type=Path,default=Path("results/validation/notebook_run4_regression.md")); a=ap.parse_args()
    result=validate(a.run_root,a.repo.resolve()); a.json.parent.mkdir(parents=True,exist_ok=True); a.json.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n"); a.markdown.parent.mkdir(parents=True,exist_ok=True); a.markdown.write_text(render(result)); print(f"{result['overall_status']}: {sum(c['status']=='PASS' for c in result['checks'])} PASS, {sum(c['status']=='FAIL' for c in result['checks'])} FAIL, {sum(c['status']=='BLOCKED' for c in result['checks'])} BLOCKED"); return 0 if result["overall_status"]=="PASS" else 1
if __name__=="__main__": raise SystemExit(main())
