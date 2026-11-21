"""Audit detector/reader cross-split scene, byte, pixel, and dHash aliases."""
import argparse
from collections import Counter
from pathlib import Path

import cv2

from audit_split_leakage import DHASH_NEAR
from prepare_dref_pool import crop_box
from prepare_gen9_blind_reader import features, read, rows, sha, write


def fingerprint(path, row, digest, variant, box=None):
    if sha(path) != digest:
        raise ValueError(f"input hash drift: {path}")
    pixels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if pixels is None:
        raise ValueError(f"image decode failed: {path}")
    if box is not None:
        pixels = crop_box(pixels, box)
        digest = "not_a_file"
    rec = features(row["id"], row["scene_group_id"], pixels, digest)
    rec.update(path=str(path), variant=variant,
               dhash_int=int("".join(map(str, rec["dhash_bits"])), 2))
    return rec


def detector_inventory(root, split, locks):
    dataset = root / split
    manifest = dataset / "targets_v2.jsonl"
    locks[str(manifest)] = sha(manifest)
    folder = dataset / ("train2017" if split == "train" else "val2017")
    records = []
    for row in rows(manifest):
        png = folder / (row["id"]+".png")
        ev = row["target_evidence"]
        records.append(fingerprint(png, row, ev["image_sha256"], "frame"))
        if row["detector_target"] == "positive":
            records.append(fingerprint(png, row, ev["image_sha256"], "source_box_crop", row["box"]))
    return records


def reader_inventory(root, split, locks):
    dataset = root / split
    manifest = dataset / "bound_targets_v2.jsonl"
    approval = dataset / "adjudication.json"
    locks[str(manifest)], locks[str(approval)] = sha(manifest), sha(approval)
    if read(approval)["bound_targets_sha256"] != locks[str(manifest)]:
        raise ValueError(f"approved crop table changed: {manifest}")
    records = []
    for row in rows(manifest):
        if row["reader_target_kind"] == "ignore":
            continue
        ev = row["target_evidence"]
        records.append(fingerprint(Path(ev["image_path"]), row, ev["image_sha256"], "frame"))
        records.append(fingerprint(Path(ev["crop_path"]), row, ev["crop_sha256"], "reader_crop"))
    return records


def pair_hits(left, right):
    proven, near = [], []
    evidence_fields = ("id", "scene_group_id", "path", "variant")
    for train in left:
        for val in right:
            distance = (train["dhash_int"] ^ val["dhash_int"]).bit_count()
            checks = dict(scene=train["scene_group_id"]==val["scene_group_id"],
                          file=train["file_sha256"]==val["file_sha256"],
                          pixels=train["pixel_sha256"]==val["pixel_sha256"])
            if any(checks.values()) or distance <= DHASH_NEAR:
                hit = dict(train={k:train[k] for k in evidence_fields},
                           val={k:val[k] for k in evidence_fields},
                           matching_identity=[k for k,v in checks.items() if v], dhash_distance=distance)
                (proven if any(checks.values()) else near).append(hit)
    return dict(identity_matches=proven, near_pairs_for_visual_check=near,
                train_n=len(left), val_n=len(right), pair_n=len(left)*len(right))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--detector",type=Path,required=True)
    parser.add_argument("--reader",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    locks = {}
    d = {s:detector_inventory(args.detector,s,locks) for s in ("train","val")}
    r = {s:reader_inventory(args.reader,s,locks) for s in ("train","val")}
    audit = dict(detector_train_reader_val=pair_hits(d["train"], r["val"]),
                 reader_train_detector_val=pair_hits(r["train"], d["val"]))
    write(args.out, dict(audit=audit,input_locks=locks,source_sha256=sha(__file__),
                         dhash_threshold=DHASH_NEAR))
    for direction, result in audit.items():
        print(direction, result["pair_n"], "pairs", len(result["identity_matches"]), "identity",
              len(result["near_pairs_for_visual_check"]), "near")


if __name__ == "__main__":
    main()
