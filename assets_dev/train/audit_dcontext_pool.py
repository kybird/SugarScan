"""Render and verify paired numeric/CODE full frames before a detector trial."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from audit_cross_model_split import detector_inventory, fingerprint, pair_hits, reader_inventory
from prepare_dref_pool import crop_box, review_tile
from prepare_gen9_blind_reader import protected_inputs, read, rows, sha, write
from safe_synth_build import environment_versions, source_hashes
from synth_integrity import _finite_box, _target_checks
import synth_panel

HERE = Path(__file__).resolve().parent
DIAG = HERE / "_diag"
SEED = 20261122041
N_GROUPS = 12


def decode(path):
    pixels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if pixels is None:
        raise ValueError(f"cannot decode {path}")
    return pixels


def make_sheets(out, groups):
    for start in range(0,len(groups),4):
        block = groups[start:start+4]
        sheet = Image.new("RGB", (1210, 42+246*len(block)), "white")
        draw = ImageDraw.Draw(sheet)
        titles = ("Normal full frame", "Normal source box", "CODE full frame", "CODE context locator")
        for i,title in enumerate(titles):
            draw.text((7+i*300,6),title,fill="black")
        for i,group in enumerate(block):
            normal = decode(Path(group["variants"]["pos"]["path"]))
            code = decode(Path(group["variants"]["code"]["path"]))
            box = group["variants"]["pos"]["box"]
            normal_box = Image.fromarray(normal).convert("RGB")
            ImageDraw.Draw(normal_box).rectangle(box, outline="red", width=4)
            code_box = Image.fromarray(code).convert("RGB")
            for b in group["context_boxes"]:
                ImageDraw.Draw(code_box).rectangle(b, outline="yellow", width=3)
            sequence = (normal_box,crop_box(normal,box),code,code_box)
            y = 35+i*246
            for column,pixels in enumerate(sequence):
                review_tile(pixels,4+column*300,y,sheet,max_width=292,max_height=218)
            draw.text((7,y+224),f"{group['index']:02d}  {group['scene_group_id']}",fill="black")
        sheet.save(out/f"contact_{start//4+1}.png")


def visual_input_sha256(groups):
    bindings = [
        dict(index=g["index"], scene_group_id=g["scene_group_id"], paired_plan=g["paired_plan"],
             variants={k:{field:value for field,value in r.items() if field!="path"}
                       for k,r in g["variants"].items()})
        for g in groups
    ]
    stable_json = json.dumps(bindings,sort_keys=True,separators=(",",":"),ensure_ascii=False)
    return hashlib.sha256(stable_json.encode("utf-8")).hexdigest()


def prepare(args):
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    root = out/"render"
    plans = {}
    old_write = synth_panel._write_diagnostic

    def preserve(path,name,sample,seed,degrade):
        old_write(path,name,sample,seed,degrade)
        if name.endswith(("_pos","_code")):
            plans[name] = dict(seed=seed,profile=sample["profile"],value=sample["label"],
                               quad=np.asarray(sample["quad"],float).tolist(),
                               glass_quad=np.asarray(sample["glass_quad"],float).tolist(),
                               digit_box=sample["digit_box"],camera=sample["camera_diagnostic"],
                               code_context=sample.get("code_context"))

    options = dict(count=N_GROUPS,seed0=SEED,scene="device",plain_p=1.0,code_p=1.0,far_p=0.0,
                   degrade_spec=None,sheet_n=0,target_mode="experimental_v2")
    with patch.object(synth_panel,"_write_diagnostic",preserve):
        synth_panel.generate_scene_groups(out_dir=root,**options)
    manifest = {r["id"]:r for r in rows(root/"manifest.jsonl")}
    targets = {r["id"]:r for r in rows(root/"targets_v2.jsonl")}
    diagnostics = {r["id"]:r for r in rows(root/"diagnostics.jsonl")}
    protected, locks = protected_inputs(args.regression,args.real_lock,args.cache)
    inventories = {
        "dref_train":detector_inventory(args.dref,"train",locks),
        "dref_val":detector_inventory(args.dref,"val",locks),
        "gen9_reader_val":reader_inventory(args.reader,"val",locks),
        "frozen_evaluation":protected,
    }
    for rec in protected:
        # Existing evaluation feature records include frame and crop IDs,
        # but they do not all carry file paths (DC238 cached crop arrays).
        rec.setdefault("path","protected frame or canonical cache")
        rec.setdefault("variant","protected")
        rec["dhash_int"] = int("".join(map(str,rec["dhash_bits"])),2)
    groups = []
    for i in range(N_GROUPS):
        gid = f"sg_{SEED}_{i}"
        pair = {k:plans[f"{gid}_{k}"] for k in ("pos","code")}
        normal, code = pair["pos"], pair["code"]
        if any(normal[k]!=code[k] for k in ("seed","profile","value","quad","glass_quad","digit_box","camera")):
            raise ValueError(f"plan parity failed: {gid}")
        path = root/"images"/f"{gid}_pos.png"
        normal_frame,code_frame = decode(path),decode(root/"images"/f"{gid}_code.png")
        if normal_frame.shape != code_frame.shape:
            raise ValueError(f"image shape mismatch: {gid}")
        glass = np.zeros_like(normal_frame)
        cv2.fillConvexPoly(glass,np.rint(normal["glass_quad"]).astype(np.int32),255)
        changed = normal_frame != code_frame
        if np.any(changed & (glass==0)):
            raise ValueError(f"pixels changed outside LCD: {gid}")
        ctx = code["code_context"]
        boxes = [r["box"] for r in ctx["image_coordinate_boxes"] if _finite_box(r["box"])]
        box, digit = manifest[f"{gid}_pos"]["box"], normal["digit_box"]
        width,height = normal_frame.shape[1],normal_frame.shape[0]
        geometry_ok = bool(_finite_box(box) and _finite_box(digit)
                           and 0<=box[0]<box[2]<=width-1+.11
                           and 0<=box[1]<box[3]<=height-1+.11
                           and box[0]<=digit[0]<digit[2]<=box[2]
                           and box[1]<=digit[1]<digit[3]<=box[3])
        fingerprints,variants = [],{}
        for k in ("pos","code"):
            rid = f"{gid}_{k}"
            png = root/"images"/(rid+".png")
            digest = sha(png)
            if digest != targets[rid]["image_sha256"] or digest != diagnostics[rid]["image_sha256"]:
                raise ValueError(f"renderer evidence binding mismatch: {rid}")
            row = dict(id=rid,scene_group_id=gid)
            fingerprints.append(fingerprint(png,row,digest,"frame"))
            if geometry_ok:
                fingerprints.append(fingerprint(png,row,digest,"source_box_crop",box))
            variants[k] = dict(**row,path=str(png),image_sha256=digest,w=width,h=height,box=box)
        matches = {}
        for k,inventory in inventories.items():
            result = pair_hits(fingerprints,inventory)
            if result["identity_matches"] or result["near_pairs_for_visual_check"]:
                matches[k] = result
        groups.append(dict(index=i,scene_group_id=gid,geometry_containment=geometry_ok,variants=variants,
                           context_boxes=boxes,paired_plan=pair,changed_inside_lcd=int(changed.sum()),
                           changed_outside_lcd=0,leakage_matches=matches))
    write(out/"plan.json",dict(groups=groups, options=options, rendering_sources=source_hashes(),
                               source_hash=sha(__file__),environment=environment_versions(),locks=locks,
                               visual_input_sha256=visual_input_sha256(groups),
                               inventory_sizes={k:len(v) for k,v in inventories.items()},
                               rendered_manifests={n:sha(root/n) for n in ("manifest.jsonl","targets_v2.jsonl","diagnostics.jsonl")}))
    make_sheets(out, groups)
    print("Paired frames:",len(groups),"geometry complete:",sum(g["geometry_containment"] for g in groups),
          "cross-inventory matches:",sum(bool(g["leakage_matches"]) for g in groups))


def export(args):
    review, plan = read(args.review),read(args.plan)
    visual_hash = visual_input_sha256(plan["groups"])
    if review["visual_input_sha256"] != visual_hash:
        raise ValueError("review is not bound to rendered plan")
    if any(sha(Path(path)) != expected for path,expected in plan["locks"].items()):
        raise ValueError("a checked comparison inventory changed")
    observations = {r["index"]:r for r in review["observations"]}
    if len(observations)!=len(review["observations"]) or set(observations)!={g["index"] for g in plan["groups"]}:
        raise ValueError("every rendered group must have a unique visual observation")
    output = args.out.resolve()
    images = output/"train2017"
    annotations = output/"annotations"
    images.mkdir(parents=True,exist_ok=False)
    annotations.mkdir()
    coco = dict(images=[], annotations=[], categories=[dict(id=1,name="glucose_band")])
    targets,decisions = [],{}
    for g in plan["groups"]:
        obs = observations[g["index"]]
        val = g["paired_plan"]["pos"]["value"]
        visible = (obs["normal_value"]==obs["code_value"]==val and obs["code_text"]=="CODE"
                   and obs["normal_strokes_inside_box"] and bool(obs["reason"].strip()))
        approved = visible and g["geometry_containment"] and g["changed_inside_lcd"]>0 and not g["leakage_matches"]
        proof = {}
        for mode,original in g["variants"].items():
            source = Path(original["path"])
            if sha(source)!=original["image_sha256"]:
                raise ValueError(f"reviewed frame changed: {source}")
            proof[mode] = crop_box(decode(source),original["box"])
        raw_diff = int(np.count_nonzero(proof["pos"]!=proof["code"]))
        normal_crop = cv2.resize(proof["pos"],(144,96))
        code_crop = cv2.resize(proof["code"],(144,96))
        resized_diff = int(np.count_nonzero(normal_crop!=code_crop))
        decisions[g["scene_group_id"]] = dict(visible=visible,approved=approved,**obs,
                    shared_source_box_differing_pixels=raw_diff,
                    resized_shared_source_box_differing_pixels=resized_diff)
        for k,original in g["variants"].items():
            source = Path(original["path"])
            filename = original["id"]+".png"
            shutil.copyfile(source,images/filename)
            img_id = len(coco["images"])+1
            coco["images"].append(dict(id=img_id,file_name=filename,width=original["w"],height=original["h"]))
            if approved and k=="pos":
                x0,y0,x1,y1 = original["box"]
                coco["annotations"].append(dict(id=len(coco["annotations"])+1,image_id=img_id,category_id=1,
                                                bbox=[x0,y0,x1-x0,y1-y0],area=(x1-x0)*(y1-y0),iscrowd=0))
            ev = dict(method="same_plan_full_frame_context_review", reason=obs["reason"],crop_state="not_selected",
                      image_sha256=original["image_sha256"],crop_sha256=None,
                      observed_full_frame_numeric=obs["normal_value"] if k=="pos" else obs["code_value"],
                      observed_code_marker=obs["code_text"] if k=="code" else None)
            target = dict(id=original["id"],scene_group_id=original["scene_group_id"],target_schema_version=2,
                          w=original["w"],h=original["h"],box=original["box"],
                          detector_target=("positive" if k=="pos" else "negative") if approved else "ignore",
                          reader_target_kind="ignore",reader_label=None,digit_band_present=True if approved else None,
                          legibility="unknown",content_kind="glucose" if k=="pos" else "code",
                          target_evidence=ev)
            errors = []
            _target_checks(target,errors)
            if errors:
                raise ValueError(errors)
            targets.append(target)
    write(annotations/"instances_train2017.json",coco)
    (output/"targets_v2.jsonl").write_text("".join(json.dumps(t,ensure_ascii=False)+"\n" for t in targets),encoding="utf-8")
    from train_band import CocoBand
    dataset = CocoBand(output,"instances_train2017.json",size=416,include_neg=True)
    counts = {k:sum(t["detector_target"]==k for t in targets) for k in ("positive","negative","ignore")}
    if (len(dataset.pos_idx),len(dataset.neg_idx),dataset.ignored_count)!=tuple(counts.values()):
        raise ValueError("actual detector loader differs from approved targets")
    write(output/"verification.json",dict(plan_sha256=sha(args.plan),review_sha256=sha(args.review),
          visual_input_sha256=visual_hash,
          source_sha256=sha(__file__),detector_counts=counts,groups=decisions,reader_ignore=len(targets),
          sidecar_sha256=sha(output/"targets_v2.jsonl")))
    print("Detector view:",counts,"reader ignore:",len(targets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action",choices=("prepare","export"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--dref",type=Path,default=DIAG/"dref_pool_20261122")
    parser.add_argument("--reader",type=Path,default=DIAG/"gen9_certified_reader_20261122")
    parser.add_argument("--regression",type=Path,default=DIAG/"synth_regression_20261121_final")
    parser.add_argument("--real-lock",type=Path,default=DIAG/"frozen_dc238_20261121/photo-lock.json")
    parser.add_argument("--cache",type=Path,default=DIAG/"stack_diagnosis_20261120_canonical")
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--review",type=Path)
    args = parser.parse_args()
    if args.action=="prepare":
        prepare(args)
    else:
        if not args.plan or not args.review:
            parser.error("export requires review and plan")
        export(args)
