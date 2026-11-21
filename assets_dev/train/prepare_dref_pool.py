"""Prepare a small visibly reviewed, scene-grouped v2 detector corpus.

Use prepare to freeze a shortlist and make review sheets. Use export with
explicit observations for the individual triplets. Neither action trains.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

from freeze_synth_regression import guard_training_inputs
from prepare_gen9_blind_reader import features, protected_inputs, read, rows, sha, write
from synth_integrity import _finite_box
from train_band import CocoBand, NegRatioBatchSampler, assign

HERE = Path(__file__).resolve().parent
DIAG = HERE / "_diag"
SOURCE = HERE / "synth_coco/GEN10B_TRAIN"
SEED = "Dref-smoke-20261122-v1"
VARIANTS = ("positive", "off_lcd", "no_device")


def crop_box(pixels, box):
    x0, y0, x1, y1 = box
    return pixels[math.floor(y0):math.ceil(y1), math.floor(x0):math.ceil(x1)]


def prepared_row(source, index, variant):
    path = source / "train2017" / (index["id"] + ".png")
    pixels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if pixels is None or pixels.shape != (index["h"], index["w"]):
        raise ValueError(f"source decode/shape mismatch: {path}")
    image_hash = sha(path)
    fingerprint = features(index["id"], index["scene_group_id"], pixels, image_hash)
    records = [fingerprint]
    if variant == "positive":
        roi = crop_box(pixels, index["box"])
        records.append(features(index["id"] + ":source_box", index["scene_group_id"], roi, "not_a_file"))
    saved = dict(id=index["id"], scene_group_id=index["scene_group_id"], variant=variant,
                 path=str(path), image_sha256=image_hash, w=index["w"], h=index["h"],
                 box=index["box"], value=index["label"], fingerprints=records)
    return saved, pixels


def review_tile(pixels, x, y, canvas, max_width=242, max_height=217):
    tile = Image.fromarray(pixels).convert("RGB") if not isinstance(pixels, Image.Image) else pixels
    tile.thumbnail((max_width, max_height))
    canvas.paste(tile, (x + (max_width-tile.width)//2, y))


def review_sheet(out, groups, image_cache):
    for start in range(0, len(groups), 5):
        block = groups[start:start+5]
        canvas = Image.new("RGB", (1020, 28 + 242*len(block)), "white")
        draw = ImageDraw.Draw(canvas)
        for i, title in enumerate(("Source box", "Band crop", "Off LCD", "No device")):
            draw.text((8 + i*254, 5), title, fill="black")
        for i, group in enumerate(block):
            y = 28 + i*242
            positive, off, absent = group["rows"]
            p, o, n = [image_cache[r["id"]] for r in group["rows"]]
            frame = Image.fromarray(p).convert("RGB")
            outline = ImageDraw.Draw(frame)
            outline.rectangle(positive["box"], outline="red", width=5)
            # The in-frame group position and the untouched band crop stay
            # separate so the overlay cannot conceal cut strokes.
            for column, pixels in enumerate((frame, crop_box(p, positive["box"]), o, n)):
                review_tile(pixels, 6 + column*254, y, canvas)
            draw.text((8, y+221), f"{group['index']:02d} {group['split']}  {group['scene_group_id']}", fill="black")
        canvas.save(out / f"review_{start//5+1}.png")


def prepare(source, out, regression, real_lock, cache, max_train, max_val):
    protected, bindings = protected_inputs(regression, real_lock, cache)
    source_rows = rows(source / "manifest.jsonl")
    grouped = defaultdict(dict)
    for row in source_rows:
        variant = "positive" if row["has_band"] else row["neg_reason"]
        gid = row["scene_group_id"]
        if variant in grouped[gid]:
            raise ValueError(f"duplicate group variant: {gid} {variant}")
        grouped[gid][variant] = row

    def rank(gid):
        return hashlib.sha256(f"{SEED}:{gid}".encode()).hexdigest()

    shortlisted, image_cache, proofs, rejected = [], {}, defaultdict(list), Counter()
    count = Counter()
    for gid in sorted(grouped, key=rank):
        variants = grouped[gid]
        if set(variants) != set(VARIANTS):
            rejected["incomplete_triplet"] += 1
            continue
        positive = variants["positive"]
        box, digit = positive["box"], positive["digit_box"]
        if (not _finite_box(box) or not _finite_box(digit) or positive.get("band_clip") or
            not (0 <= box[0] < box[2] <= positive["w"]-1 and 0 <= box[1] < box[3] <= positive["h"]-1) or
            not (box[0] <= digit[0] < digit[2] <= box[2] and box[1] <= digit[1] < digit[3] <= box[3])):
            rejected["geometry_prefilter"] += 1
            continue
        # A geometry filter only orders a reviewable shortlist. Pixel review
        # determines acceptance in export.
        split = "val" if int(rank(gid)[:8], 16) % 4 == 0 else "train"
        if count[split] >= {"train":max_train,"val":max_val}[split]:
            continue
        loaded = [prepared_row(source, variants[v], v) for v in VARIANTS]
        records = [fingerprint for row, _ in loaded for fingerprint in row["fingerprints"]]
        try:
            guard_training_inputs(records, protected)
            guard_training_inputs(records, proofs["val" if split == "train" else "train"])
        except ValueError as exc:
            rejected[str(exc)] += 1
            continue
        shortlisted.append(dict(index=len(shortlisted), split=split, scene_group_id=gid,
                                rows=[row for row, _ in loaded]))
        image_cache.update({row["id"]:pixels for row, pixels in loaded})
        proofs[split].extend(records)
        count[split] += 1
        if count["train"] == max_train and count["val"] == max_val:
            break
    if count["train"] < max_train or count["val"] < max_val:
        raise ValueError(f"shortlist counts are incomplete: {count}")
    out.mkdir(parents=True, exist_ok=False)
    review_sheet(out, shortlisted, image_cache)
    write(out/"candidates.json", dict(groups=shortlisted, split_counts=count, prefilter_rejected=rejected,
          seed=SEED, protected_count=len(protected), protected_sha256=bindings,
          source_manifest=str(source/"manifest.jsonl"), source_manifest_sha256=sha(source/"manifest.jsonl"),
          source_sha256=sha(__file__)))


def verify_loader(split_root, split, count):
    import torch
    from torch.utils.data import DataLoader
    name = "val2017" if split == "val" else "train2017"
    ds = CocoBand(split_root, f"instances_{name}.json", size=416, include_neg=True)
    if (len(ds.pos_idx), len(ds.neg_idx), ds.ignored_count) != (count, count*2, 0):
        raise ValueError(f"unexpected actual loader classes: {split}")
    if split != "train":
        return dict(positive=count, negative=count*2)
    sampler = NegRatioBatchSampler(ds.pos_idx, ds.neg_idx, 128, .25, 1, seed=2026112001)
    batch = next(iter(sampler))
    torch.set_num_threads(2)
    x, b, has = next(iter(DataLoader(ds, batch_sampler=[batch], num_workers=0)))
    pos, _ = assign(b, 26, 26, 16, 1.5, force=has.view(-1).bool())
    if list(x.shape) != [160, 1, 416, 416] or has.view(-1).tolist() != [1.]*128+[0.]*32:
        raise ValueError("actual mixed batch does not match preregistered slots")
    if not pos[:128].any() or pos[128:].any():
        raise ValueError("unexpected assignment in mixed batch")
    return dict(positive=count, negative=count*2, actual_batch_shape=list(x.shape),
                positive_slots=128, negative_slots=32, negative_assignment_cells=int(pos[128:].sum()),
                slot_ids=[Path(ds.items[i][0]).stem for i in batch],
                batch_pixel_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest())


def export(candidates, review, out, regression, real_lock, cache):
    plan, adjudication = read(candidates), read(review)
    if sha(candidates) != adjudication["candidates_sha256"]:
        raise ValueError("review of different shortlist")
    approved = adjudication["approved"]
    accepted = {r["index"]:r for r in approved}
    if len(accepted) != len(approved) or set(accepted).intersection(adjudication["excluded"]):
        raise ValueError("duplicate or conflicting review disposition")
    if set(accepted).union(adjudication["excluded"]) != {g["index"] for g in plan["groups"]}:
        raise ValueError("all candidate disposition must be explicit")
    protected, bindings = protected_inputs(regression, real_lock, cache)
    if bindings != plan["protected_sha256"] or sha(Path(plan["source_manifest"])) != plan["source_manifest_sha256"]:
        raise ValueError("source or protection lock changed")
    checked, fingerprints = defaultdict(list), defaultdict(list)
    for group in plan["groups"]:
        observation = accepted.get(group["index"])
        if observation is None:
            continue
        split = group["split"]
        if observation["observed_value"] != group["rows"][0]["value"] or any(
            not observation[k].strip() for k in ("bbox_evidence", "off_evidence", "no_device_evidence")):
            raise ValueError(f"invalid visible evidence for group {group['index']}")
        for row in group["rows"]:
            if sha(Path(row["path"])) != row["image_sha256"]:
                raise ValueError(f"source frame changed: {row['id']}")
            fingerprints[split].extend(row["fingerprints"])
        checked[split].append((group, observation))
    for split in ("train", "val"):
        if not checked[split]:
            raise ValueError(f"no approved {split} groups")
        guard_training_inputs(fingerprints[split], protected)
    guard_training_inputs(fingerprints["train"], fingerprints["val"])
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for split in ("train", "val"):
        split_root = out / split
        image_folder = split_root / ("train2017" if split == "train" else "val2017")
        image_folder.mkdir(parents=True)
        (split_root/"annotations").mkdir()
        images, targets, annotations = [], [], []
        for group, observation in checked[split]:
            for row in group["rows"]:
                variant = row["variant"]
                positive = variant == "positive"
                filename = row["id"] + ".png"
                shutil.copyfile(row["path"], image_folder/filename)
                images.append(dict(id=len(images)+1,file_name=filename,width=row["w"],height=row["h"]))
                if positive:
                    x0, y0, x1, y1 = row["box"]
                    annotations.append(dict(id=len(annotations)+1,image_id=len(images),category_id=1,
                                            bbox=[x0,y0,x1-x0,y1-y0],area=(x1-x0)*(y1-y0),iscrowd=0))
                evidence = dict(method="decoded_full_frame_and_source_box_visual_review",
                    reason=observation[{"positive":"bbox_evidence","off_lcd":"off_evidence","no_device":"no_device_evidence"}[variant]],
                    image_sha256=row["image_sha256"],crop_state="not_selected",crop_sha256=None)
                targets.append(dict(id=row["id"],scene_group_id=group["scene_group_id"],
                    target_schema_version=2,w=row["w"],h=row["h"],box=row["box"],
                    content_kind="glucose" if positive else variant,
                    detector_target="positive" if positive else "negative",
                    digit_band_present=positive,legibility="readable" if positive else "unknown",
                    reader_target_kind="ignore",reader_label=None,target_evidence=evidence))
        ann_path = split_root/"annotations"/f"instances_{image_folder.name}.json"
        write(ann_path, dict(images=images,annotations=annotations,categories=[dict(id=1,name="glucose_band")]))
        targets_path = split_root/"targets_v2.jsonl"
        targets_path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in targets),encoding="utf-8")
        summary[split] = dict(groups=len(checked[split]),targets_sha256=sha(targets_path),
                              annotations_sha256=sha(ann_path), **verify_loader(split_root,split,len(checked[split])))
    write(out/"verification.json", dict(splits=summary,candidates_sha256=sha(candidates),review_sha256=sha(review),
          protected_sha256=bindings,source_manifest_sha256=plan["source_manifest_sha256"],
          source_sha256={n:sha(HERE/n) for n in ("prepare_dref_pool.py","train_band.py","detector_v2_inputs.py")},
          review_scope="small source scene cohort; no model training or performance inference"))
    print(json.dumps({k:{a:b for a,b in v.items() if a!="slot_ids"} for k,v in summary.items()},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=("prepare","export"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--regression",type=Path,default=DIAG/"synth_regression_20261121_final")
    parser.add_argument("--real-lock",type=Path,default=DIAG/"frozen_dc238_20261121/photo-lock.json")
    parser.add_argument("--cache",type=Path,default=DIAG/"stack_diagnosis_20261120_canonical")
    parser.add_argument("--train",type=int,default=24)
    parser.add_argument("--val",type=int,default=8)
    parser.add_argument("--candidates",type=Path)
    parser.add_argument("--review",type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source,args.out,args.regression,args.real_lock,args.cache,args.train,args.val)
    else:
        if not args.candidates or not args.review:
            parser.error("export requires --candidates and --review")
        export(args.candidates,args.review,args.out,args.regression,args.real_lock,args.cache)
