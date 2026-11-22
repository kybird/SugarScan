"""Prepare individually reviewed GEN9 reader candidates; never infer reader labels.

Public PNGs contain no IDs/expected values. Source values only stratify the sealed
selection plan and later detect a transcription conflict. No model inference runs.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from audit_split_leakage import dhash,DHASH_NEAR
from freeze_synth_regression import guard_training_inputs,reviewed_records,pixels_hash
from eval_real_judge import IMG,load_oriented

HERE=Path(__file__).resolve().parent
SEED="gen9-individual-blind-20261121-v1"
QUOTAS={"zero_three":16,"nine_three":16,"other_three":8,"other_two":8,"no_device":8,"off_lcd":8}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def rows(p):return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
def write(p,value):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(value,f,ensure_ascii=False,indent=2)
def rank(x):return hashlib.sha256((SEED+":"+x).encode()).hexdigest()
def array_dhash(a):
    # The canonical ruler's exact PIL L resize and left-to-right comparison.
    b=np.asarray(Image.fromarray(a).convert("L").resize((9,8)),dtype=np.int16)
    return (b[:,1:]>b[:,:-1]).flatten().astype(np.uint8).tolist()


def crop_actual(image,box):
    """Canonical eval_real_judge/diagnose truncation, clamp, resize; no fallback."""
    h,w=image.shape
    x0,y0,x1,y1=box
    edges=[max(0,int(x0)),max(0,int(y0)),min(w,int(x1)),min(h,int(y1))]
    a,b,c,d=edges
    if not (0<=a<c<=w and 0<=b<d<=h):raise ValueError("invalid detector crop; never substitute GT/full frame")
    return cv2.resize(image[b:d,a:c],(144,96)),edges


def features(rid,gid,image,file_hash):
    if file_hash=="not_a_file":file_hash="unserialized_array:"+pixels_hash(image)
    return dict(id=rid,scene_group_id=gid,split="candidate",file_sha256=file_hash,
                pixel_sha256=pixels_hash(image),dhash_bits=array_dhash(image))


def protected_inputs(regression,real_lock,cache):
    protected=[];bindings={}
    synth=reviewed_records(regression)
    baseline=read(regression/"baseline_B640_Bbest_stages.json")
    pred={r["id"]:r for r in baseline["rows"]}
    for r in synth:
        protected.append(r)
        image=cv2.imread(str(regression/r["image"]),cv2.IMREAD_GRAYSCALE)
        b=pred[r["id"]]["box"]
        try:crop,_=crop_actual(image,b)
        except ValueError:continue
        protected.append(features("synth_crop:"+r["id"],r["scene_group_id"],crop,"not_a_file"))
    photo=read(real_lock)
    npz=np.load(cache/"B640_reader_inputs.npz",allow_pickle=False)
    dcrops={str(rid):npz["pixels"][i] for i,rid in enumerate(npz["ids"]) if npz["valid"][i]}
    detector={r["id"]:r for r in read(cache/"B640_detector.json")}
    for r in photo["photos"]:
        stem=r["id"].removeprefix("datacluster/")
        path=IMG/(stem+".jpg")
        if sha(path)!=r["image_sha256"]:raise ValueError("protected DC238 source changed")
        image=load_oriented(stem)
        original=features("real:"+stem,"protected_dc238:"+stem,image,sha(path))
        original["dhash_bits"]=dhash(path).tolist()  # retain canonical JPEG draft decode
        protected.append(original)
        if stem in dcrops:
            crop=dcrops[stem]
            if hashlib.sha256(crop.tobytes()).hexdigest()!=detector[stem]["reader_input_sha256"]:
                raise ValueError("protected actual B crop changed")
            protected.append(features("real_crop:"+stem,"protected_dc238:"+stem,crop,"not_a_file"))
    for p in (real_lock,cache/"B640_reader_inputs.npz",cache/"B640_detector.json",regression/"manifest.jsonl",
              regression/"visual-review.json",regression/"baseline_B640_Bbest_stages.json"):
        bindings[str(p)]=sha(p)
    return protected,bindings


def stratum(row):
    if not row["has_band"]:return row["neg_reason"] if row["neg_reason"] in ("no_device","off_lcd") else None
    value=row.get("label") or ""
    if len(value)==3 and "9" in value:return "nine_three"
    if len(value)==3 and "0" in value:return "zero_three"
    if len(value)==3:return "other_three"
    if len(value)==2:return "other_two"
    return None


def prepare(out,regression,real_lock,cache,hard_reference=None,dref=None):
    out.mkdir(parents=True,exist_ok=False)
    public=out/"public";sealed=out/"sealed"
    public.mkdir();sealed.mkdir();(public/"images").mkdir();(sealed/"tensors").mkdir()
    (sealed/"prepare_source.py").write_bytes(Path(__file__).read_bytes())
    source=HERE/"synth_coco/GEN9_READER";pred_path=HERE/"band_out/ps10b_det_neg25_crops.jsonl"
    metadata={r["id"]+".png":r for r in rows(source/"manifest.jsonl")}
    predictions=rows(pred_path)
    if len({r["file_name"] for r in predictions})!=len(predictions):raise ValueError("duplicate cached detector rows")
    protected,bindings=protected_inputs(regression,real_lock,cache)
    hard_mode=hard_reference is not None
    quotas={"no_device":10,"off_lcd":10} if hard_mode else QUOTAS
    existing_gen9=[]
    existing_dref_val=[]
    if hard_mode:
        from audit_cross_model_split import detector_inventory
        if dref is None:
            raise ValueError("the hard crop probe needs the frozen Dref validation inventory")
        verify(hard_reference)
        for name in ("key.json","lock.json","guard.json"):
            path=hard_reference/"sealed"/name
            bindings[str(path)]=sha(path)
        for row in read(hard_reference/"sealed/key.json"):
            existing_gen9.extend([row["source_features"],row["crop_features"]])
        existing_dref_val=detector_inventory(dref,"val",bindings)
    eligible={k:[] for k in quotas};rejected=Counter();null_counts=Counter()
    for p in predictions:
        r=metadata[p["file_name"]];layer=stratum(r)
        if layer not in quotas:continue
        if p["pred"] is None:null_counts[layer]+=1;continue
        eligible[layer].append((r,p))
    # This is only candidate ordering, never a legibility/blank threshold.
    # Positives are hash ordered. Baseline negatives rank low spatial variation
    # first, while the hard probe starts at the opposite end of that ordering.
    for layer,items in eligible.items():
        if layer in ("no_device","off_lcd"):
            ranked=[]
            for r,p in items:
                image=cv2.imread(str(source/"train2017"/p["file_name"]),cv2.IMREAD_GRAYSCALE)
                try:crop,_=crop_actual(image,p["pred"])
                except ValueError:rejected["invalid_crop"]+=1;continue
                energy=float(np.abs(np.diff(crop.astype(float),axis=0)).mean()+np.abs(np.diff(crop.astype(float),axis=1)).mean())
                ranked.append((energy,rank(r["id"]),r,p))
            order = -1 if hard_mode else 1
            eligible[layer]=[(r,p,energy) for energy,_,r,p in sorted(ranked,key=lambda a:(order*a[0],a[1]))]
        else:eligible[layer]=sorted(items,key=lambda rp:rank(rp[0]["id"]))
    selected=[];assigned={};chosen_features={"train":[],"val":[]};counts=Counter();attempts=[]
    # Freeze split before inspection. Reject cross-split near aliases, do not move IDs.
    for split in (("train",) if hard_mode else ("val","train")):
        for layer,total in quotas.items():
            wanted=total if hard_mode else total//4 if split=="val" else total-total//4
            for candidate in eligible[layer]:
                r,p,*energy = candidate
                if counts[(split,layer)]>=wanted:break
                gid=r["scene_group_id"]
                planned="val" if not hard_mode and int(rank(gid)[:8],16)%4==0 else "train"
                if planned!=split or gid in assigned:continue
                path=source/"train2017"/p["file_name"]
                image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
                try:crop,edges=crop_actual(image,p["pred"])
                except ValueError:rejected["invalid_crop"]+=1;continue
                source_f=features(r["id"],gid,image,sha(path));source_f["dhash_bits"]=dhash(path).tolist()
                crop_f=features(r["id"]+":crop",gid,crop,"not_a_file")
                reason=None
                guards=[("protected",protected),("opposite_split",chosen_features["val" if split=="train" else "train"])]
                if hard_mode:
                    guards.extend([("gen9_reference",existing_gen9),("dref_val",existing_dref_val),
                                   ("hard_crops_within_probe",chosen_features["train"])])
                for target,guardset in guards:
                    try:guard_training_inputs([source_f,crop_f],guardset)
                    except ValueError as e:reason=target+":"+str(e);break
                if reason:
                    rejected[reason]+=1;attempts.append(dict(id=r["id"],reason=reason));continue
                assigned[gid]=split;chosen_features[split].extend([source_f,crop_f]);counts[(split,layer)]+=1
                namespace=SEED+":hard_probe" if hard_mode else SEED
                token=hashlib.sha256((namespace+":anonymous:"+r["id"]).encode()).hexdigest()[:20]
                png=public/"images"/(token+".png")
                if not cv2.imwrite(str(png),crop):raise ValueError("PNG write failed")
                tensor=(crop.astype(np.float32)/255-.5)[None,None]
                tensor_path=sealed/"tensors"/(token+".npy");np.save(tensor_path,tensor,allow_pickle=False)
                selected.append(dict(token=token,id=r["id"],scene_group_id=gid,split=split,candidate_stratum=layer,
                    source_value=r.get("label"),source_negative_name=r.get("neg_reason"),source_path=str(path),
                    source_sha256=sha(path),source_pixel_sha256=pixels_hash(image),source_features=source_f,crop_features=crop_f,
                    prediction=p,actual_pred_box=p["pred"],actual_crop_edges_xyxy=edges,
                    crop_rule="clamp int-truncate all four coordinates; cv2.INTER_LINEAR resize144x96; no fallback",
                    crop_path=str(png),crop_sha256=sha(png),crop_pixel_sha256=pixels_hash(crop),
                    tensor_path=str(tensor_path),tensor_file_sha256=sha(tensor_path),tensor_sha256=hashlib.sha256(tensor.tobytes()).hexdigest(),
                    reader_target_kind="ignore",reader_label=None,reason="pending_individual_blind_review"))
                if hard_mode:
                    selected[-1].update(spatial_edge_energy=energy[0], distractor_family=r.get("distractor_family"))
            if hard_mode and counts[(split,layer)]!=wanted:
                raise ValueError(f"insufficient guarded hard candidates in {layer}")
    public_rows=sorted([dict(token=r["token"],path="images/"+r["token"]+".png",sha256=r["crop_sha256"]) for r in selected],key=lambda r:r["token"])
    write(public/"manifest.json",public_rows)
    (public/"REVIEW.txt").write_text("Inspect only these anonymous PNGs. Do not read sealed files, source images, labels, model outputs, or filenames outside this public folder. Transcribe exactly visible digits as numeric; use ignore for ambiguity, missing/clipped digits, uncertainty, nonnumeric code/symbols, or a visible different numeric string. Use blank only for a clear absence of digit/code content and state a short visual absence reason. Low confidence or unreadability is not blank. Do not guess an expected number. Fill status numeric/blank/ignore, text only for numeric, and reason. Preserve token and sha256. Save your completed JSON outside this public folder; do not change these files.\n",encoding="utf-8")
    write(public/"review_template.json",[dict(token=r["token"],sha256=r["sha256"],status="pending",text=None,reason="") for r in public_rows])
    write(sealed/"key.json",selected)
    write(sealed/"guard.json",dict(status="PASS",protected_input_count=len(protected),
        protected_bindings=bindings,threshold=DHASH_NEAR,selected_count=len(selected),
        training_validation_groups_disjoint=True,cross_split_source_and_crop_near_guard="PASS",
        selection_rejections=dict(rejected),rejected_ids=attempts,selected_features=chosen_features,
        scope="chosen source files and actual crops only; no claim of semantic independence"))
    bindings.update({str(source/"manifest.jsonl"):sha(source/"manifest.jsonl"),str(pred_path):sha(pred_path),
                     str(HERE/"band_out/ps10b_det_neg25.pt"):sha(HERE/"band_out/ps10b_det_neg25.pt")})
    write(sealed/"lock.json",dict(source_sha256=sha(__file__),bindings=bindings,public_manifest_sha256=sha(public/"manifest.json"),
        key_sha256=sha(sealed/"key.json"),guard_sha256=sha(sealed/"guard.json"),
        quotas=quotas,selected_by_split_stratum={s+":"+l:n for (s,l),n in counts.items()},
        available_cached_predictions={k:len(v) for k,v in eligible.items()},null_prediction_counts=dict(null_counts),
        all_targets="ignore pending individual blind review",historical_training_input=True,
        model_inference="none; cached B actual prediction coordinates only; reader outputs unused",
        coordinate_precision="cached coordinates rounded to 0.1px; original higher precision unavailable",
        split_contract=("B hard probe train candidates only; guarded against reference train/val, Dref val, and protected evaluation"
                        if hard_mode else "scene hash preassigned 25% val; scene group and source/crop near duplicates forbidden across selected splits")))
    print(json.dumps(dict(root=str(out),selected=len(selected),counts={s+":"+l:n for (s,l),n in counts.items()},rejected=dict(rejected)),indent=2))


def verify(out):
    key=read(out/"sealed/key.json");lock=read(out/"sealed/lock.json")
    for name,expected in lock["bindings"].items():
        if sha(name)!=expected:raise ValueError("source/protected binding changed")
    if sha(out/"public/manifest.json")!=lock["public_manifest_sha256"] or sha(out/"sealed/key.json")!=lock["key_sha256"] or sha(out/"sealed/guard.json")!=lock["guard_sha256"]:
        raise ValueError("sealed/public binding changed")
    for r in key:
        image=cv2.imread(r["source_path"],cv2.IMREAD_GRAYSCALE);actual,edges=crop_actual(image,r["actual_pred_box"])
        if sha(r["source_path"])!=r["source_sha256"] or edges!=r["actual_crop_edges_xyxy"] or pixels_hash(actual)!=r["crop_pixel_sha256"]:
            raise ValueError("actual source/crop changed")
        if sha(r["crop_path"])!=r["crop_sha256"] or sha(r["tensor_path"])!=r["tensor_file_sha256"]:raise ValueError("review crop/tensor changed")
        tensor=np.load(r["tensor_path"],allow_pickle=False)
        if not np.array_equal(tensor,(actual.astype(np.float32)/255-.5)[None,None]):raise ValueError("actual training tensor differs")
    print(json.dumps(dict(status="PASS",n=len(key),public_manifest_sha256=lock["public_manifest_sha256"])))


def adjudicate(out,reviews,result):
    verify(out)
    if not reviews or len({p.resolve() for p in reviews})!=len(reviews):raise ValueError("at least one distinct independent reviewer file required")
    maps=[]
    for path in reviews:
        data=read(path)
        if len({r["token"] for r in data})!=len(data):raise ValueError("duplicate review token")
        maps.append({r["token"]:r for r in data})
    key=read(out/"sealed/key.json");tokens={r["token"] for r in key}
    if any(set(m)!=tokens for m in maps):raise ValueError("review coverage differs")
    targets=[]
    for r in key:
        evidence=[m[r["token"]] for m in maps]
        for review in evidence:
            if review["sha256"]!=r["crop_sha256"] or review["status"] not in ("numeric","blank","ignore"):
                raise ValueError("review crop binding/status invalid")
            text=review.get("text")
            if review["status"]=="numeric" and (not isinstance(text,str) or not text.isascii() or not text.isdigit()):raise ValueError("numeric transcription required")
            if review["status"]!="numeric" and text not in (None,""):raise ValueError("nonnumeric review cannot carry numeric target")
            if review["status"]=="blank" and not review.get("reason","").strip():raise ValueError("blank needs explicit visual absence evidence")
        kind="ignore";label=None;reason="reviewer_disagreement_or_uncertainty"
        if all(v["status"]=="numeric" and v["text"]==r["source_value"] for v in evidence):
            kind="numeric";label=evidence[0]["text"];reason="sealed_individual_transcriptions_match_source"
        elif all(v["status"]=="blank" for v in evidence) and r["source_value"] is None:
            kind="blank";label="";reason="sealed_individual_blank_review_with_visual_absence_evidence"
        targets.append(dict(**{k:v for k,v in r.items() if k not in ("reader_target_kind","reader_label","reason")},
                            reader_target_kind=kind,reader_label=label,reason=reason,individual_review=evidence))
    write(result,dict(scope="individual reviewed historical GEN9 candidates; not construction-certified clean tier or holdout",
        review_seals=[dict(path=str(p),sha256=sha(p)) for p in reviews],public_manifest_sha256=sha(out/"public/manifest.json"),
        counts=dict(Counter(r["reader_target_kind"] for r in targets)),targets=targets))


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument("action",choices=("prepare","verify","adjudicate"));ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--regression",type=Path,default=HERE/"_diag/synth_regression_20261121_final")
    ap.add_argument("--real-lock",type=Path,default=HERE/"_diag/frozen_dc238_20261121/photo-lock.json")
    ap.add_argument("--cache",type=Path,default=HERE/"_diag/stack_diagnosis_20261120_canonical")
    ap.add_argument("--reviews",type=Path,nargs="+");ap.add_argument("--result",type=Path)
    ap.add_argument("--hard-reference",type=Path,help="prepare a hard probe excluding this frozen baseline candidate cohort")
    ap.add_argument("--dref",type=Path,default=HERE/"_diag/dref_pool_20261122")
    a=ap.parse_args();out=a.out.resolve()
    if a.action=="prepare":prepare(out,a.regression.resolve(),a.real_lock.resolve(),a.cache.resolve(),a.hard_reference,a.dref)
    elif a.action=="verify":verify(out)
    else:
        if not a.reviews or not a.result:ap.error("adjudicate requires --reviews REVIEW [REVIEW...] and --result NEW_JSON")
        adjudicate(out,a.reviews,a.result)


if __name__=="__main__":main()
