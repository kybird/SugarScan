"""Verify actual synthetic training inputs and score every final pilot checkpoint.

No training is launched. Existing model/data/result files are never overwritten.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from audit_split_leakage import dhash,DHASH_NEAR
from freeze_synth_regression import guard_training_inputs,reviewed_records,pixels_hash,evaluate

HERE=Path(__file__).resolve().parent
ARMS=("upright","quarter_turn")


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def rows(p):return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]
def write_new(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x",encoding="utf-8") as f:json.dump(v,f,ensure_ascii=False,indent=2)


def rotated_box(box,width,height,turns):
    """Transform four continuous bbox edges independently of pilot helper."""
    if box is None:return None
    x0,y0,x1,y1=box
    points=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],dtype=float)
    if turns==1:points=np.column_stack((points[:,1],width-points[:,0]))
    elif turns==-1:points=np.column_stack((height-points[:,1],points[:,0]))
    elif turns!=0:raise ValueError("unsupported quarter turn")
    return [float(points[:,0].min()),float(points[:,1].min()),float(points[:,0].max()),float(points[:,1].max())]


def verify_update_pair(left,right,steps):
    """Require every scheduled attempt to execute, with the same actual LR sequence."""
    for updates in (left,right):
        rates=updates.get("learning_rates",[])
        if updates["executed"]!=steps or updates["attempts"]!=steps or len(rates)!=steps:
            raise ValueError("optimizer update budget differs")
        if any(not math.isfinite(x) or x<0 for x in rates):raise ValueError("invalid executed learning rate")
    if left!=right:raise ValueError("paired actual optimizer schedules differ")


def compare_rows(before_rows,after_rows):
    before={r["id"]:r for r in before_rows}
    if set(before)!={r["id"] for r in after_rows}:raise ValueError("evaluation ID coverage differs")
    transitions=[];new_errors=[];recoveries=[];new_error_types=[]
    bad={"wrong","false_confirm","unconfirmed"}
    fields=("outcome","text","stage")
    for row in after_rows:
        b=before[row["id"]]
        if (b["case"],b["expected_behavior"])!=(row["case"],row["expected_behavior"]):raise ValueError("evaluation target changed")
        if tuple(b[k] for k in fields)!=tuple(row[k] for k in fields):
            transitions.append(dict(id=row["id"],case=row["case"],expected_behavior=row["expected_behavior"],
                                    before={k:b[k] for k in fields},after={k:row[k] for k in fields}))
        if row["outcome"] in bad and b["outcome"] not in bad:new_errors.append(row["id"])
        if row["outcome"] in bad and b["outcome"]!=row["outcome"]:new_error_types.append(row["id"])
        if b["outcome"] in bad and row["outcome"] not in bad:recoveries.append(row["id"])
    return dict(transitions=transitions,new_error_ids=new_errors,recovered_ids=recoveries,
                newly_introduced_error_type_ids=new_error_types)


def guard(pilot,regression,result):
    config=read(pilot/"inputs.json")
    protected=reviewed_records(regression)
    if sha(regression/"manifest.jsonl")!=config["protected_sha256"]:raise ValueError("protected manifest binding changed")
    source_root=HERE/"synth_coco/GEN10B_TRAIN"
    if sha(source_root/"manifest.jsonl")!=config["manifest_sha256"]:raise ValueError("training source manifest changed")
    original={r["id"]:r for r in rows(source_root/"manifest.jsonl")}
    by_arm={arm:{r["id"]:r for r in rows(pilot/arm/"manifest.jsonl")} for arm in ARMS}
    if any(set(v)!={r["id"] for r in config["rows"]} for v in by_arm.values()):raise ValueError("arm manifest coverage differs")
    verified={arm:[] for arm in ARMS};group_turns={};failures=[]
    for record in config["rows"]:
        gid=record["group"];turn=record["turns_ccw"]
        if turn not in (0,1,-1):raise ValueError("invalid declared turns_ccw")
        if gid in group_turns and group_turns[gid]!=turn:raise ValueError("group members have different rotation plans")
        group_turns[gid]=turn
        src=source_root/"train2017"/(record["id"]+".png")
        if sha(src)!=record["source_sha256"]:raise ValueError("original synthetic source changed")
        image=cv2.imread(str(src),cv2.IMREAD_GRAYSCALE)
        original_box=original[record["id"]]["box"]
        for arm in ARMS:
            path=pilot/arm/"train2017"/(record["id"]+".png")
            if sha(path)!=record[arm]:raise ValueError("actual training file checksum differs")
            actual=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            k=0 if arm=="upright" else turn
            if not np.array_equal(actual,np.ascontiguousarray(np.rot90(image,k))):raise ValueError("actual pixels differ from lossless source rotation")
            row=by_arm[arm][record["id"]]
            if actual.shape!=(row["h"],row["w"]):raise ValueError("arm dimensions differ")
            expected_box=rotated_box(original_box,image.shape[1],image.shape[0],k)
            if (expected_box is None)!=(row["box"] is None) or expected_box is not None and not np.allclose(expected_box,row["box"],atol=1e-8):
                raise ValueError("arm bbox differs from declared edge rotation")
            bits=dhash(path)
            item=dict(id=row["id"],scene_group_id=row["scene_group_id"],split="train",file_sha256=sha(path),
                      pixel_sha256=pixels_hash(actual),dhash_bits=bits.tolist(),path=str(path),turns_ccw=k)
            try:guard_training_inputs([item],protected)
            except ValueError as e:failures.append(dict(arm=arm,id=row["id"],reason=str(e)))
            verified[arm].append(item)
    report=dict(status="FAIL" if failures else "PASS",inputs_sha256=sha(pilot/"inputs.json"),source_sha256=sha(__file__),
                guard_source_sha256=sha(HERE/"freeze_synth_regression.py"),
                protected_manifest_sha256=sha(regression/"manifest.jsonl"),protected_review_sha256=sha(regression/"visual-review.json"),
                protected_images=len(protected),training_rows={arm:len(v) for arm,v in verified.items()},
                scene_groups=len(group_turns),group_turn_distribution=dict(Counter(group_turns.values())),
                lossless_pixel_and_bbox_verification="PASS",near_threshold=DHASH_NEAR,failures=failures,actual_files=verified)
    write_new(result,report)
    print(json.dumps({k:v for k,v in report.items() if k!="actual_files"},ensure_ascii=False,indent=2))
    if failures:raise ValueError("training leakage guard failed; see saved report")


def score(pilot,regression,guard_report,out,baseline_path=None,reuse_scores=False):
    g=read(guard_report);config=read(pilot/"inputs.json")
    if g["status"]!="PASS" or g["inputs_sha256"]!=sha(pilot/"inputs.json"):raise ValueError("missing valid input guard")
    for arm,records in g["actual_files"].items():
        for r in records:
            if sha(r["path"])!=r["file_sha256"]:raise ValueError("training file changed after guard")
    paths=[pilot/f"{arm}_{seed}.pt" for seed in config["seeds"] for arm in ARMS]
    if any(not p.is_file() for p in paths):raise FileNotFoundError("not all final checkpoints exist")
    import torch
    for p in paths:
        ck=torch.load(p,map_location="cpu",weights_only=True)
        seed=int(p.stem.rsplit("_",1)[1])
        if ck["steps"]!=config["steps"] or ck["seed"]!=seed:raise ValueError("unexpected checkpoint final metadata")
    update_pairs={}
    for seed in config["seeds"]:
        logs=[read(pilot/f"{arm}_{seed}.updates.json") for arm in ARMS]
        verify_update_pair(*logs,config["steps"])
        update_pairs[str(seed)]=dict(executed=logs[0]["executed"],attempts=logs[0]["attempts"],
                                  identical_actual_learning_rates=True,
                                  update_file_sha256={arm:sha(pilot/f"{arm}_{seed}.updates.json") for arm in ARMS},
                                  schedule_sha256=sha(pilot/f"schedule_{seed}.json"))
    baseline_path=baseline_path or regression/"baseline_B640_Bbest_stages.json"
    baseline=read(baseline_path)
    if not reuse_scores:out.mkdir(parents=True,exist_ok=False)
    elif not out.is_dir():raise FileNotFoundError("reuse requires existing scores")
    results={}
    for p in paths:
        destination=out/(p.stem+".json")
        if not reuse_scores:evaluate(regression,p,HERE/"reader_out/ps10b_rdr/best.pt",destination,640)
        results[p.stem]=read(destination)
        if results[p.stem]["detector"]["sha256"]!=sha(p) or results[p.stem]["detector"]["inference_size"]!=640:
            raise ValueError("saved score checkpoint binding differs")
    old_baseline=read(regression/"baseline_B640_Bbest_stages.json")
    if old_baseline["rows"]!=baseline["rows"]:raise ValueError("current baseline rows differ from original frozen baseline")
    if old_baseline["detector"]!=baseline["detector"] or old_baseline["reader"]!=baseline["reader"]:
        raise ValueError("baseline model binding differs from frozen baseline")
    summaries={};pairs=[]
    for name,result in results.items():
        for key in ("manifest_sha256","review_sha256","thresholds","dependencies_sha256","source_sha256","reader"):
            if baseline[key]!=result[key]:raise ValueError(f"baseline comparison provenance differs: {key}")
        comparison=compare_rows(baseline["rows"],result["rows"])
        write_new(out/(name+"_vs_baseline.json"),comparison)
        summaries[name]=dict(counts=result["counts"],by_case=result["by_case"],stage_counts=result["stage_counts"],
                             new_error_ids=comparison["new_error_ids"],recovered_ids=comparison["recovered_ids"],
                             checkpoint_sha256=result["detector"]["sha256"])
    for seed in config["seeds"]:
        a=results[f"upright_{seed}"];b=results[f"quarter_turn_{seed}"]
        paired=dict(seed=seed,upright=a["counts"],quarter_turn=b["counts"],**compare_rows(a["rows"],b["rows"]))
        write_new(out/f"paired_{seed}.json",paired);pairs.append(paired)
    write_new(out/"summary.json",dict(baseline_counts=baseline["counts"],arms=summaries,pairs=pairs,
              optimizer_update_pairs=update_pairs,baseline_sha256=sha(baseline_path),
              frozen_baseline_sha256=sha(regression/"baseline_B640_Bbest_stages.json"),frozen_baseline_rows_exact_match=True,
              guard_sha256=sha(guard_report),source_sha256=sha(__file__),scope="72 paired procedural fixtures, not independent 432 images or real-photo accuracy"))


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument("action",choices=("guard","score"))
    ap.add_argument("--pilot",type=Path,required=True);ap.add_argument("--regression",type=Path,required=True)
    ap.add_argument("--result",type=Path,required=True);ap.add_argument("--guard",type=Path)
    ap.add_argument("--baseline",type=Path);ap.add_argument("--reuse-scores",action="store_true")
    a=ap.parse_args()
    if a.action=="guard":guard(a.pilot.resolve(),a.regression.resolve(),a.result.resolve())
    else:
        if not a.guard:ap.error("score requires --guard")
        score(a.pilot.resolve(),a.regression.resolve(),a.guard.resolve(),a.result.resolve(),
              a.baseline.resolve() if a.baseline else None,a.reuse_scores)


if __name__=="__main__":main()
