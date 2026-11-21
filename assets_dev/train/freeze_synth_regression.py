"""Small eval-only procedural regression fixtures and leakage guard.

No training, no OCR pseudo-labels, no mutation of existing corpus/answer files.
python -B assets_dev/train/freeze_synth_regression.py --out <NEW-directory>
python -B assets_dev/train/freeze_synth_regression.py --verify <directory>
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from audit_split_leakage import dhash, DHASH_NEAR
from controlled_reference import reference_plan, render

CASES=("normal","far","partial","code","off","no_device","seg7_clock","HI","LO")


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pixels_hash(a):return hashlib.sha256(str(a.shape).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()
def write(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")


def background(group):
    a=np.full((896,516),210+group,np.uint8)
    rng=np.random.default_rng(2026112100+group)
    # Pure procedural background shapes; no external images or digit text.
    for _ in range(12):
        x,y=map(int,rng.integers([0,0],[516,896]))
        cv2.circle(a,(x,y),int(rng.integers(15,70)),int(rng.integers(60,200)),-1)
    return a


def compose_scene(plan,group):
    a=render(plan);bg=background(group)
    outside=np.ones(a.shape,bool);outside[44:852,36:480]=False
    a[outside]=bg[outside]
    return a


def draw_letters(a,text,x,y,w=88,h=196,t=14,ink=0):
    alphabet={"H":"BCEFG","I":"BC","L":"DEF","O":"ABCDEF",
              "0":"ABCDEF","1":"BC","2":"ABDEG","3":"ABCDG","4":"BCFG",
              "5":"ACDFG","6":"ACDEFG","7":"ABC","8":"ABCDEFG","9":"ABCDFG"}
    for j,ch in enumerate(text):
        xx=x+j*(w+16);m=h//2;g=4
        boxes=[(xx+t+g,y,xx+w-t-g,y+t),(xx+w-t,y+t+g,xx+w,y+m-t//2-g),
               (xx+w-t,y+m+t//2+g,xx+w,y+h-t-g),(xx+t+g,y+h-t,xx+w-t-g,y+h),
               (xx,y+m+t//2+g,xx+t,y+h-t-g),(xx,y+t+g,xx+t,y+m-t//2-g),
               (xx+t+g,y+m-t//2,xx+w-t-g,y+m+t//2)]
        for letter,(x0,y0,x1,y1) in zip("ABCDEFG",boxes):
            if letter in alphabet[ch]:a[y0:y1,x0:x1]=ink


def variants(plan,group):
    base=compose_scene(plan,group);bg,ink=(255,0) if plan["polarity"]=="dark_on_light" else (0,255)
    yield "normal",base,{}
    far=background(group).copy();small=cv2.resize(base,(129,224),interpolation=cv2.INTER_AREA)
    far[336:560,194:323]=small
    yield "far",far,{"scale":0.25,"observability":"unknown; distance does not imply rejection"}
    x,y,w,h=plan["slots"][0]
    partial=base.copy();partial[y-4:y+h+4,x-4:x+w+4]=bg
    alt=reference_plan(str(int(plan["value"][0])+1)+plan["value"][1:],plan["polarity"],plan["thickness"],"counterfactual")
    alt_image=compose_scene(alt,group);alt_image[y-4:y+h+4,x-4:x+w+4]=bg
    assert np.array_equal(partial,alt_image),"partial-visibility ambiguity proof failed"
    yield "partial",partial,{"indistinguishable_source_values":[plan["value"],alt["value"]],
                              "same_final_pixel_sha256":pixels_hash(partial)}
    code=base.copy();cv2.putText(code,"CODE",(154,477),cv2.FONT_HERSHEY_SIMPLEX,1.5,int(ink),3,cv2.LINE_AA)
    yield "code",code,{"context":"CODE visibly printed outside main digit row"}
    off=base.copy();off[160:495,72:444]=bg
    yield "off",off,{"main_and_auxiliary_numeric_text_absent_by_construction":True}
    yield "no_device",background(group),{"scene_has_no_meter_and_no_numeric_text":True}
    clock=background(group);clock[230:570,70:446]=45;clock[250:550,90:426]=245
    cv2.putText(clock,"TIME",(165,292),cv2.FONT_HERSHEY_SIMPLEX,1.,20,2,cv2.LINE_AA)
    draw_letters(clock,"1234",108,335,w=54,h=132,t=10,ink=15)
    cv2.circle(clock,(244,373),4,15,-1);cv2.circle(clock,(244,412),4,15,-1)
    yield "seg7_clock",clock,{"context":"TIME and four-digit clock with colon; not a glucose meter"}
    for text in ("HI","LO"):
        special=off.copy();draw_letters(special,text,214,222,t=plan["thickness"],ink=ink)
        yield text,special,{"unsupported_numeric_charset":text}


def components(records,threshold=DHASH_NEAR):
    parent=list(range(len(records)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def join(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[b]=a
    near=[]
    hashes=[np.array(r["dhash_bits"],np.uint8) for r in records]
    for i in range(len(records)):
        for j in range(i):
            distance=int(np.bitwise_xor(hashes[i],hashes[j]).sum())
            if records[i]["scene_group_id"]==records[j]["scene_group_id"] or distance<=threshold:
                join(i,j)
                if distance<=threshold:near.append(dict(a=records[i]["id"],b=records[j]["id"],distance=distance))
    groups={}
    for i,r in enumerate(records):groups.setdefault(find(i),[]).append(r["id"])
    return sorted(groups.values(),key=lambda x:min(x)),near


def guard_training_inputs(training_records,protected_records):
    """Reject group/exact-pixel/near aliases of the frozen evaluation-only set."""
    for t in training_records:
        if t.get("split")=="evaluation_only":raise ValueError("evaluation-only input offered for training")
        for p in protected_records:
            if t.get("scene_group_id")==p["scene_group_id"]:raise ValueError("scene group leaks into training")
            if t.get("file_sha256")==p["file_sha256"] or t.get("pixel_sha256")==p["pixel_sha256"]:
                raise ValueError("exact frozen input leaks into training")
            if int(np.bitwise_xor(np.array(t["dhash_bits"],np.uint8),np.array(p["dhash_bits"],np.uint8)).sum())<=DHASH_NEAR:
                raise ValueError("near-duplicate frozen input offered for training")


def validate_freeze(root):
    lock=json.loads((root/"freeze-lock.json").read_text(encoding="utf-8"))
    if sha(root/"manifest.jsonl")!=lock["manifest_sha256"]:raise ValueError("frozen manifest changed")
    records=[json.loads(s) for s in (root/"manifest.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(records)!=len({r["id"] for r in records}):raise ValueError("duplicate regression ID")
    for r in records:
        path=root/r["image"]
        if sha(path)!=r["file_sha256"]:raise ValueError("frozen file changed")
        a=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if pixels_hash(a)!=r["pixel_sha256"]:raise ValueError("frozen decoded pixels changed")
        if r["split"]!="evaluation_only":raise ValueError("frozen fixture is not evaluation-only")
    cc,near=components(records)
    for comp in cc:
        if len({r["split"] for r in records if r["id"] in comp})!=1:raise ValueError("near component crosses splits")
    return dict(images=len(records),scene_groups=len({r["scene_group_id"] for r in records}),
                near_components=len(cc),near_pairs=len(near),near_threshold=DHASH_NEAR,
                case_counts=dict(Counter(r["case"] for r in records)),
                truth_status_counts=dict(Counter(r["truth_status"] for r in records)),
                hash_and_split_validation="PASS",existing_training_corpus_crosscheck="NOT_RUN",
                scope="eval-only procedural smoke regression; no unseen-style or field-rate claim")


def reviewed_records(root,review_data=None):
    validate_freeze(root)
    records=[json.loads(s) for s in (root/"manifest.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    path=root/"visual-review.json"
    if review_data is None and not path.exists():return records
    review=json.loads(path.read_text(encoding="utf-8")) if review_data is None else review_data
    review_digest=sha(path) if review_data is None else hashlib.sha256(json.dumps(review,ensure_ascii=False,indent=2).encode()).hexdigest()
    if review["manifest_sha256"]!=sha(root/"manifest.jsonl"):raise ValueError("visual review binds another manifest")
    by={r["id"]:r for r in review["rows"]}
    if len(by)!=len(records) or set(by)!={r["id"] for r in records}:raise ValueError("visual review does not cover frozen IDs uniquely")
    for r in records:
        v=by[r["id"]]
        if v["pixel_sha256"]!=r["pixel_sha256"]:raise ValueError("visual review binds another image")
        behavior=v["expected_behavior"]
        if behavior not in {"readable_numeric","must_not_confirm","quality_no_confirm","unknown"}:raise ValueError("invalid reviewed behavior")
        if behavior=="readable_numeric":
            if r["case"] not in ("normal","far") or type(v["expected_value"]) is not int or str(v["expected_value"])!=r["source_value"]:
                raise ValueError("numeric review contradicts frozen source")
        elif v["expected_value"] is not None:raise ValueError("non-numeric review must not invent a value")
        if behavior=="quality_no_confirm" and r["case"]!="partial":raise ValueError("quality rejection lacks ambiguity proof")
        if not v.get("visual_reason"):raise ValueError("review has no visual evidence")
        r.update(expected_value=v["expected_value"],expected_behavior=behavior,
                 truth_status="unknown" if behavior=="unknown" else "visually_reviewed",
                 review_evidence=dict(reviewer=review["reviewer"],method=review["method"],reason=v["visual_reason"],review_sha256=review_digest))
    return records


def seal_review(root,review_path):
    validate_freeze(root)
    review=json.loads(review_path.read_text(encoding="utf-8"))
    if review.get("method")!="direct_visual_review_no_OCR_pseudolabels":raise ValueError("review method must be explicit")
    reviewed_records(root,review_data=review)  # Validate before creating the sealed sidecar.
    destination=root/"visual-review.json"
    with destination.open("x",encoding="utf-8") as f:json.dump(review,f,ensure_ascii=False,indent=2)
    records=reviewed_records(root)
    summary=dict(expected_behavior_counts=dict(Counter(r["expected_behavior"] for r in records)),
                 method=review["method"],review_sha256=sha(destination),
                 declared_scene_groups=len({r["scene_group_id"] for r in records}),
                 scope="small non-blind visual regression fixtures; not a corpus approval")
    write(root/"review-verification.json",summary);print(json.dumps(summary,indent=2))


def evaluate(root,detector_path,reader_path,output,size=640):
    """Score reviewed fixtures with exact per-image gate outcomes, never pseudo-labels."""
    if output.exists():raise FileExistsError(output)
    import torch
    from band_net import BandNet,decode
    from reader_crnn import CRNN,decode_greedy
    from train_band import letterbox
    from eval_reject_stages import CONF_GATE,MIN_FRAC,READ_CONF,VLO,VHI,conf_of
    from diagnose_transferred_stacks import classify
    records=reviewed_records(root)
    if any(r["truth_status"]=="pending_visual_review" for r in records):raise ValueError("frozen evaluation requires visual review sidecar")
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_num_threads(2);cv2.setNumThreads(1)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    cd=torch.load(detector_path,map_location="cpu",weights_only=True)
    det=BandNet(width=cd["width"],stride=cd.get("stride",16)).to(dev).eval();det.load_state_dict(cd["model"])
    cr=torch.load(reader_path,map_location="cpu",weights_only=True)
    reader=CRNN().to(dev).eval();reader.load_state_dict(cr["model"])
    detail=[];counts=Counter();by_case={};by_case_stage={};stage_counts=Counter()
    with torch.inference_mode():
        for row in records:
            image=cv2.imread(str(root/row["image"]),cv2.IMREAD_GRAYSCALE)
            lb,r,dx,dy=letterbox(image,size)
            o,reg=det(torch.from_numpy(lb).float().div(255)[None,None].to(dev))
            boxes,scores=decode(o.float(),reg.float(),det.stride)
            b=boxes[0].cpu().numpy();score=float(scores[0].cpu())
            box=[(float(b[0])-dx)/r,(float(b[1])-dy)/r,(float(b[2])-dx)/r,(float(b[3])-dy)/r]
            frac=(box[2]-box[0])*(box[3]-box[1])/(image.shape[0]*image.shape[1])
            crop=image[max(0,int(box[1])):min(image.shape[0],int(box[3])),max(0,int(box[0])):min(image.shape[1],int(box[2]))]
            text="";conf=0.;crop_sha=None
            if score>=CONF_GATE and frac>=MIN_FRAC and crop.size:
                pixels=cv2.resize(crop,(144,96));crop_sha=pixels_hash(pixels)
                raw=reader(torch.from_numpy(pixels.astype(np.float32)/255-.5)[None,None].to(dev)).float().cpu()
                text=decode_greedy(raw)[0];conf=conf_of(raw[0].numpy())
            gt=dict(source="human",value=row["expected_value"] if row["expected_behavior"]=="readable_numeric" else None)
            stage=classify(gt,score,frac,text,conf,bool(crop.size))
            behavior=row["expected_behavior"]
            outcome="unscored_unknown" if behavior=="unknown" else stage["outcome"]
            case_counts=by_case.setdefault(row["case"],Counter());case_counts[outcome]+=1
            by_case_stage.setdefault(row["case"],Counter())[stage["stage"]]+=1
            stage_counts[stage["stage"]]+=1
            counts[behavior+":"+outcome]+=1
            detail.append(dict(id=row["id"],scene_group_id=row["scene_group_id"],device_group=None,
                               case=row["case"],expected_behavior=behavior,expected_value=row["expected_value"],
                               image_sha256=row["file_sha256"],review_evidence=row["review_evidence"],
                               box=box,score=score,fraction=frac,text=text,confidence=conf,
                               stage=stage["stage"],value=stage["value"],outcome=outcome,reader_input_pixel_sha256=crop_sha))
    result=dict(scope="procedural eval-only smoke regression, no unseen-style or real-device claim",image_n=len(records),
                declared_scene_groups=len({r["scene_group_id"] for r in records}),device_groups=None,
                device_group_note="no real meter profile/device identity; primitive generic reference only",
                manifest_sha256=sha(root/"manifest.jsonl"),review_sha256=sha(root/"visual-review.json"),
                detector=dict(path=str(detector_path),sha256=sha(detector_path),inference_size=size),
                reader=dict(path=str(reader_path),sha256=sha(reader_path)),
                source_sha256=sha(__file__),dependencies_sha256={n:sha(Path(__file__).with_name(n)) for n in
                ("band_net.py","reader_crnn.py","train_band.py","eval_reject_stages.py","diagnose_transferred_stacks.py")},
                thresholds=dict(detector=CONF_GATE,fraction=MIN_FRAC,reader=READ_CONF,value=[VLO,VHI]),
                environment=dict(torch=torch.__version__,cv2=cv2.__version__,numpy=np.__version__,device=dev),
                counts=dict(counts),by_case={k:dict(v) for k,v in by_case.items()},
                stage_counts=dict(stage_counts),by_case_stage={k:dict(v) for k,v in by_case_stage.items()},rows=detail)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","dependencies_sha256")},ensure_ascii=False,indent=2))


def build(root):
    root.mkdir(parents=True,exist_ok=False);(root/"images").mkdir();(root/"contact_sheets").mkdir()
    records=[];plans=[];views={}
    for g,value in enumerate(("38","49","56","67","128","239","346","457")):
        plan=reference_plan(value,"dark_on_light" if g%2==0 else "light_on_dark",14 if g%3 else 20,f"regression_20261121_g{g}")
        plans.append(plan);views[g]=[]
        for case,image,evidence in variants(plan,g):
            rid=plan["id"]+"_"+case;path=root/"images"/(rid+".png")
            assert cv2.imwrite(str(path),image)
            records.append(dict(id=rid,scene_group_id=plan["id"],split="evaluation_only",case=case,
                                image=str(path.relative_to(root)),file_sha256=sha(path),pixel_sha256=pixels_hash(image),
                                dhash_bits=dhash(path).tolist(),source_value=value,
                                candidate_expected_value=int(value) if case=="normal" else None,
                                expected_value=None,expected_behavior="unreviewed",truth_status="pending_visual_review",
                                source_evidence=evidence,review_evidence=None))
            tile=cv2.resize(image,(172,299));cv2.putText(tile,case,(4,18),cv2.FONT_HERSHEY_SIMPLEX,.45,0 if g%2==0 else 255,1)
            views[g].append(tile)
    # A contact sheet is for manual review, never a training or inference input.
    for g,tiles in views.items():cv2.imwrite(str(root/"contact_sheets"/(f"group_{g}.png")),np.vstack(tiles))
    with (root/"manifest.jsonl").open("w",encoding="utf-8") as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    write(root/"plan.json",plans)
    cc,near=components(records)
    write(root/"near-duplicate-components.json",dict(components=cc,pairs=near,threshold=DHASH_NEAR,
         ruler="audit_split_leakage.dhash; approximate connected components are not device identities"))
    write(root/"freeze-lock.json",dict(manifest_sha256=sha(root/"manifest.jsonl"),
          source_sha256=sha(__file__),ruler_sha256=sha(Path(__file__).with_name("audit_split_leakage.py")),
          reference_renderer_sha256=sha(Path(__file__).with_name("controlled_reference.py")),
          policy="never use as training input; actual training list must pass guard_training_inputs before evaluation"))
    result=validate_freeze(root);write(root/"verification.json",result);print(json.dumps(result,indent=2))


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument("--out",type=Path);ap.add_argument("--verify",type=Path)
    ap.add_argument("--seal-review",type=Path);ap.add_argument("--review-json",type=Path)
    ap.add_argument("--evaluate",type=Path);ap.add_argument("--detector",type=Path);ap.add_argument("--reader",type=Path)
    ap.add_argument("--result",type=Path);ap.add_argument("--size",type=int,default=640)
    args=ap.parse_args()
    if sum(x is not None for x in (args.out,args.verify,args.seal_review,args.evaluate))!=1:ap.error("choose one operation")
    if args.out:build(args.out.resolve())
    elif args.seal_review:
        if args.review_json is None:ap.error("--seal-review requires --review-json")
        seal_review(args.seal_review.resolve(),args.review_json)
    elif args.evaluate:
        if not all((args.detector,args.reader,args.result)):ap.error("evaluation requires --detector --reader --result")
        evaluate(args.evaluate.resolve(),args.detector.resolve(),args.reader.resolve(),args.result.resolve(),args.size)
    else:print(json.dumps(validate_freeze(args.verify.resolve()),indent=2))


if __name__=="__main__":main()
