"""Export novel numeric training crops under a frozen v2 layer approval."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from adjudicate_controlled_reference_v2 import adjudicate
from audit_cross_model_split import detector_inventory, reader_inventory
from band_net import BandNet, decode
from controlled_reference import render
from controlled_reference_v2 import CHECKPOINT, sha, sources
from controlled_reference_v2_check import certify
from eval_reject_stages import CONF_GATE, MIN_FRAC
from freeze_synth_regression import guard_training_inputs
from prepare_gen9_blind_reader import crop_actual, features, protected_inputs, read, rows, write
from train_band import letterbox

HERE = Path(__file__).resolve().parent
DIAG = HERE/"_diag"


def sample_plan(approved, used, per_layer):
    for layer in approved:
        polarity, width, category = layer.rsplit("_", 2)
        eligible = []
        for number in range(30, 600):
            value = str(number)
            if value in used or len(value) != int(width):
                continue
            if category == "distinct" and len(set(value)) != len(value):
                continue
            if category == "repeat" and sum(a==b for a,b in zip(value,value[1:])) != 1:
                continue
            eligible.append(value)
        order = sorted(eligible, key=lambda value:hashlib.sha256(f"v2-expansion:{layer}:{value}".encode()).digest())
        for value in order[:per_layer]:
            left = 406-80-105*(len(value)-1)
            yield dict(id=f"v2_expand_{layer}_{value}", recipe="controlled_reference_v2", layer=layer,
                       value=value, polarity=polarity, thickness=14,
                       slots=[[left+105*j,235,80,150] for j in range(len(value))])


def b640():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ck = torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
    model = BandNet(width=ck["width"],stride=ck.get("stride",16)).eval()
    model.load_state_dict(ck["model"])

    def infer(image):
        pixels, r, dx, dy = letterbox(image,640)
        with torch.inference_mode():
            obj, reg = model(torch.from_numpy(pixels).float().div(255)[None,None])
            boxes, scores = decode(obj.float(),reg.float(),model.stride)
        box = [(float(v)-off)/r for v,off in zip(boxes[0],(dx,dy,dx,dy))]
        return box,float(scores[0]),(box[2]-box[0])*(box[3]-box[1])/image.size
    return infer


def generate(args):
    approval = read(args.approval)
    verified = adjudicate(Path(approval["cohort"]),Path(approval["review_path"]),approval["review_sha256"])
    if approval != verified or not approval["approved_layers"]:
        raise ValueError("layer approval has changed or no layer is approved")
    protected, locks = protected_inputs(DIAG/"synth_regression_20261121_final",
        DIAG/"frozen_dc238_20261121/photo-lock.json",DIAG/"stack_diagnosis_20261120_canonical")
    protected.extend(reader_inventory(args.reader,"val",locks))
    protected.extend(detector_inventory(args.detector,"val",locks))
    used = {r["source_value"] for r in approval["targets"]}
    used.update(r["reader_label"] for r in rows(args.reader/"val/bound_targets_v2.jsonl")
                if r["reader_target_kind"] == "numeric")
    plans = list(sample_plan(approval["approved_layers"],used,args.per_layer))
    args.out.mkdir(parents=True,exist_ok=False)
    for directory in ("frames","crops","tensors"):
        (args.out/directory).mkdir()
    write(args.out/"plans.json",plans)
    approved_targets, attempts = [], []
    infer = b640()
    for plan in plans:
        image = render(plan)
        box, score, area = infer(image)
        group = "controlled_reference_v2_value_"+plan["value"]
        row = dict(plan_id=plan["id"],scene_group_id=group,layer=plan["layer"],
                   actual_box=box,score=score,area=area,reader_target_kind="ignore")
        attempts.append(row)
        if score < CONF_GATE or area < MIN_FRAC:
            row["failure"] = "detector_gate"
            continue
        try:
            crop,_ = crop_actual(image,box)
            proof = certify(plan,image,crop,box)
            guard_training_inputs([features(plan["id"],group,image,"not_a_file"),
                                   features(plan["id"]+"_crop",group,crop,"not_a_file")],protected)
        except ValueError as error:
            row["failure"] = str(error)
            continue
        frame_path = args.out/f"frames/{plan['id']}.png"
        crop_path = args.out/f"crops/{plan['id']}.png"
        tensor_path = args.out/f"tensors/{plan['id']}.npy"
        if not cv2.imwrite(str(frame_path),image) or not cv2.imwrite(str(crop_path),crop):
            raise OSError("could not write verified v2 images")
        np.save(tensor_path,(crop.astype(np.float32)/255.0-.5)[None,None],allow_pickle=False)
        evidence = dict(method="v2_layer_and_independent_exact_crop",reason="approved_layer_and_verified_actual_crop",
                        crop_state="selected",certificate_valid=True,certificate=proof,
                        image_path=str(frame_path),image_sha256=sha(frame_path),
                        crop_path=str(crop_path),crop_sha256=sha(crop_path),
                        tensor_path=str(tensor_path),tensor_file_sha256=sha(tensor_path),
                        tensor_sha256=proof["tensor_sha256"])
        approved_targets.append(dict(target_schema_version=2,id=plan["id"],scene_group_id=group,
            layer=plan["layer"],cohort_status="approved_layer",split="train",content_kind="glucose",
            digit_band_present=True,legibility="readable",detector_target="ignore",
            reader_target_kind="numeric",reader_label=plan["value"],actual_pred_box=box,
            target_evidence=evidence))
        row["reader_target_kind"]="numeric"
    manifest = args.out/"bound_targets_v2.jsonl"
    manifest.write_text("".join(json.dumps(target)+"\n" for target in approved_targets),encoding="utf-8")
    write(args.out/"attempts.json",attempts)
    summary = dict(rows=len(approved_targets),split="train",planned=len(plans),
                   unique_values=len({r["reader_label"] for r in approved_targets}),
                   approved_layers=approval["approved_layers"],approval_path=str(args.approval),
                   approval_sha256=sha(args.approval),checkpoint_sha256=sha(CHECKPOINT),source_sha256=sources(),
                   expansion_source_sha256=sha(Path(__file__)),bound_targets_sha256=sha(manifest),
                   protected_inputs=len(protected),protected_locks=locks,
                   rejected=dict(Counter(r["failure"] for r in attempts if "failure" in r)))
    write(args.out/"adjudication.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("protected_locks","source_sha256")},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--approval",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--reader",type=Path,default=DIAG/"gen9_certified_reader_20261122")
    parser.add_argument("--detector",type=Path,default=DIAG/"dref_pool_20261122")
    parser.add_argument("--per-layer",type=int,default=12)
    args = parser.parse_args()
    if args.per_layer < 1:
        parser.error("--per-layer must be positive")
    args.approval = args.approval.resolve()
    args.out = args.out.resolve()
    generate(args)
