"""Generate a separate primitive-segment reference and frozen-detector crop QA.

python -B assets_dev/train/controlled_reference.py --out <NEW-directory>
All reader targets remain ignore until independent cohort adjudication.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from controlled_reference_check import certify, digest, pixel_crop_box

HERE=Path(__file__).resolve().parent
# Renderer semantic representation is deliberately separate from checker bits.
ON={"0":"ABCDEF","1":"BC","2":"ABDEG","3":"ABCDG","4":"BCFG",
    "5":"ACDFG","6":"ACDEFG","7":"ABC","8":"ABCDEFG","9":"ABCDFG"}


def reference_plan(value,polarity,thickness,identifier):
    """The same recipe can construct other values; QA does not transcribe them."""
    value=str(value)
    if not value.isascii() or not value.isdigit() or str(int(value))!=value or not 30<=int(value)<=599:
        raise ValueError("unsupported glucose integer")
    if polarity not in ("dark_on_light","light_on_dark") or thickness not in (14,20):
        raise ValueError("unsupported recipe layer")
    left=406-(len(value)*88+(len(value)-1)*16)
    return dict(id=identifier,recipe="controlled_reference_v1",value=value,polarity=polarity,thickness=thickness,
                slots=[[left+j*104,222,88,196] for j in range(len(value))],
                layer=f"{polarity}_t{thickness}_digits{len(value)}")


def plan_cohort():
    two=("30","41","52","63","74","85","96","99")
    three=("107","218","329","430","541","562","583","594")
    result=[]
    for i in range(64):
        polarity="light_on_dark" if i%2 else "dark_on_light"
        thickness=(14,20)[(i//2)%2]
        value=(two if (i//4)%2==0 else three)[i//8]
        result.append(reference_plan(value,polarity,thickness,f"reference_v1_{i:03d}"))
    return result


def render(plan):
    a=np.full((896,516),230,np.uint8)
    def rect(box,color):
        x0,y0,x1,y1=box;cv2.rectangle(a,(x0,y0),(x1-1,y1-1),color,-1)
    rect((36,44,480,852),170);rect((64,152,452,503),55)
    bg,ink=(255,0) if plan["polarity"]=="dark_on_light" else (0,255)
    rect((72,160,444,495),bg)
    for (x,y,w,h),ch in zip(plan["slots"],plan["value"]):
        t=plan["thickness"];g=4;mid=h//2
        boxes=[(x+t+g,y,x+w-t-g,y+t),(x+w-t,y+t+g,x+w,y+mid-t//2-g),
               (x+w-t,y+mid+t//2+g,x+w,y+h-t-g),(x+t+g,y+h-t,x+w-t-g,y+h),
               (x,y+mid+t//2+g,x+t,y+h-t-g),(x,y+t+g,x+t,y+mid-t//2-g),
               (x+t+g,y+mid-t//2,x+w-t-g,y+mid+t//2)]
        for name,box in zip("ABCDEFG",boxes):
            if name in ON[ch]:rect(box,ink)
    for cx in (142,258,374):rect((cx-30,635,cx+30,681),205)
    return a


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument("--out",required=True);args=ap.parse_args()
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    for d in ("images","reader_crops","certificates","blind_reader_crops"):(out/d).mkdir()
    plans=plan_cohort()
    (out/"plan.json").write_text(json.dumps(plans,indent=2),encoding="utf-8")
    import torch
    from band_net import BandNet,decode
    from train_band import letterbox
    from eval_reject_stages import CONF_GATE,MIN_FRAC
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    cv2.setNumThreads(1);torch.set_num_threads(2)
    ckpath=HERE/"band_out/ps10b_det_neg25.pt"
    ck=torch.load(ckpath,map_location="cpu",weights_only=True)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    model=BandNet(width=ck["width"],stride=ck.get("stride",16)).to(dev).eval();model.load_state_dict(ck["model"])
    detector_hash=sha(ckpath)
    source_hashes={n:sha(HERE/n) for n in ("controlled_reference.py","controlled_reference_check.py","band_net.py","train_band.py")}
    manifest=[];blind=[];key=[]
    for plan in plans:
        image=render(plan)
        imagepath=out/"images"/(plan["id"]+".png");assert cv2.imwrite(str(imagepath),image)
        lb,r,dx,dy=letterbox(image,640)
        with torch.inference_mode():
            o,reg=model(torch.from_numpy(lb).float().div(255)[None,None].to(dev))
            boxes,scores=decode(o.float(),reg.float(),model.stride)
        b=boxes[0].cpu().numpy();score=float(scores[0].cpu())
        box=[(float(b[0])-dx)/r,(float(b[1])-dy)/r,(float(b[2])-dx)/r,(float(b[3])-dy)/r]
        frac=(box[2]-box[0])*(box[3]-box[1])/(image.shape[0]*image.shape[1])
        x0,y0,x1,y1=pixel_crop_box(box,516,896)
        row=dict(id=plan["id"],scene_group_id=plan["id"],recipe=plan["recipe"],layer=plan["layer"],
                 source_value=plan["value"],content_kind="glucose",digit_band_present=True,
                 target_schema_version=2,detector_target="positive",reader_target_kind="ignore",
                 reader_label=None,legibility="unknown",w=516,h=896,
                 box=[plan["slots"][0][0],222,406,418],
                 construction_status="fail",cohort_status="pending",actual_pred_box=box,
                 detector=dict(checkpoint_sha256=detector_hash,inference_size=640,score=score,fraction=frac),
                 target_evidence=dict(method="controlled_reference_pending_cohort",reason="not_independently_reviewed",
                                      image_sha256=sha(imagepath),crop_state="not_selected",crop_sha256=None))
        failure=None
        if score<CONF_GATE or frac<MIN_FRAC:failure="detector_gate_rejected"
        elif x1<=x0 or y1<=y0:failure="empty_actual_detector_crop"
        else:
            crop=cv2.resize(image[y0:y1,x0:x1],(144,96))
            croppath=out/"reader_crops"/(plan["id"]+".png");assert cv2.imwrite(str(croppath),crop)
            row["target_evidence"].update(crop_state="selected",crop_sha256=sha(croppath))
            try:
                certificate=certify(plan,image,crop,box)
                certificate.update(source_hashes=source_hashes,recipe_plan_sha256=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest(),
                                   glyph_family="self_authored_axis_aligned_rectangular_7segment_v1",
                                   detector_checkpoint_sha256=detector_hash,actual_detector_box=box,
                                   image_file_sha256=sha(imagepath),crop_file_sha256=sha(croppath),cohort_status="pending")
                (out/"certificates"/(plan["id"]+".json")).write_text(json.dumps(certificate,indent=2),encoding="utf-8")
                row["construction_status"]="pass"
            except ValueError as e:failure=str(e)
            token=hashlib.sha256(("controlled-reference-blind-v1:"+plan["id"]).encode()).hexdigest()[:16]
            blindpath=out/"blind_reader_crops"/(token+".png");assert cv2.imwrite(str(blindpath),crop)
            blind.append(dict(token=token,path=str(blindpath),sha256=sha(blindpath)))
            key.append(dict(token=token,id=plan["id"],expected_text=plan["value"],layer=plan["layer"],construction_status=row["construction_status"]))
        row["construction_failure"]=failure
        manifest.append(row)
    with (out/"manifest.jsonl").open("w",encoding="utf-8") as f:
        for row in manifest:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    (out/"blind_manifest.json").write_text(json.dumps(sorted(blind,key=lambda x:x["token"]),indent=2),encoding="utf-8")
    (out/"blind_key.json").write_text(json.dumps(key,indent=2),encoding="utf-8")
    from collections import Counter
    summary=dict(planned=len(plans),construction_pass=sum(r["construction_status"]=="pass" for r in manifest),
                 construction_failures=dict(Counter(r["construction_failure"] for r in manifest if r["construction_failure"])),
                 ignored_reader_targets=len(manifest),blind_crops=len(blind),source_hashes=source_hashes,
                 detector_checkpoint_sha256=detector_hash,torch=torch.__version__,cv2=cv2.__version__,numpy=np.__version__,device=dev,
                 scope="separate controlled reference; no noisy renderer relabel; no readability or real-photo accuracy claim")
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8");print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
