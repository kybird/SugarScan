"""Seal individual background-probe transcriptions and count exact crops."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2

from controlled_reference import render
from controlled_reference_v2 import CHECKPOINT, read, sha, sources
from prepare_gen9_blind_reader import write
from probe_controlled_v2_background import certify_background, substitute_background


def indexed(items):
    result = {row["token"]:row for row in items}
    if len(result) != len(items):
        raise ValueError("duplicate token")
    return result


def adjudicate(root, review, review_sha256):
    paths = dict(public=root/"public/manifest.json",evidence=root/"sealed/evidence.json",
                 probe=Path(__file__).with_name("probe_controlled_v2_background.py"))
    summary = read(root/"summary.json")
    for name,path in paths.items():
        key = "probe_source_sha256" if name=="probe" else name+"_sha256"
        if sha(path) != summary[key]:
            raise ValueError(f"locked {name} changed")
    if summary["sources"] != sources() or summary["checkpoint_sha256"] != sha(CHECKPOINT):
        raise ValueError("locked sources or detector checkpoint changed")
    if any(sha(Path(path)) != digest for path,digest in summary["protected_locks"].items()):
        raise ValueError("locked protected input changed")
    if sha(review) != review_sha256:
        raise ValueError("blind transcription seal changed")
    public = indexed(read(paths["public"]))
    sealed = indexed(read(paths["evidence"]))
    reviewed = indexed(read(review))
    if set(reviewed) != set(public) or set(public) != {k for k,row in sealed.items()
                     if row["certificate"] is not None and row.get("protected_guard")=="pass"}:
        raise ValueError("review or candidate coverage changed")

    result = []
    unique = {}
    for token in sorted(public):
        item, record, answer = public[token],sealed[token],reviewed[token]
        if len(token)!=20 or any(c not in "0123456789abcdef" for c in token):
            raise ValueError("unsafe token")
        if item["path"] != f"images/{token}.png":
            raise ValueError("unexpected public image path")
        p_crop = root/"public"/item["path"]
        s_crop = root/f"sealed/crops/{token}.png"
        frame_path = root/f"sealed/frames/{token}.png"
        if not (sha(p_crop)==sha(s_crop)==item["sha256"]==record["crop_sha256"]==answer["sha256"]):
            raise ValueError("crop provenance changed")
        if sha(frame_path)!=record["frame_sha256"] or record["status"]!="ignore":
            raise ValueError("frame provenance or pending status changed")
        frame, crop = cv2.imread(str(frame_path),0),cv2.imread(str(p_crop),0)
        canonical = render(record["plan"])
        expected = substitute_background(canonical,record["style"])
        if frame is None or crop is None or frame.tobytes()!=expected.tobytes():
            raise ValueError("frame differs from the locked background recipe")
        proof = certify_background(record["plan"],canonical,frame,crop,record["box"])
        if proof != record["certificate"]:
            raise ValueError("source, crop or tensor proof changed")

        text = answer["text"]
        kind = answer["status"]
        if ((kind == "numeric" and (not isinstance(text,str) or not text.isascii() or not text.isdigit())) or
                (kind == "ignore" and text is not None) or kind not in ("numeric", "ignore")):
            raise ValueError("invalid blind transcript")
        match = kind=="numeric" and text==record["plan"]["value"]
        pixel_hash = hashlib.sha256(crop.tobytes()).hexdigest()
        row = dict(token=token,scene_group_id=record["group"],style=record["style"],
                   label=record["plan"]["value"],transcript=text,match=match,
                   crop_path=str(p_crop),crop_file_sha256=sha(p_crop),crop_pixel_sha256=pixel_hash,
                   actual_tensor_sha256=proof["actual_tensor_sha256"],duplicate_of=None,
                   reader_target_kind="numeric" if match else "ignore")
        if match:
            first = unique.setdefault(pixel_hash,row)
            if first["label"] != row["label"]:
                raise ValueError("identical crop carries conflicting numeric labels")
            if first is not row:
                row.update(duplicate_of=first["token"],reader_target_kind="ignore")
        result.append(row)
    by_style = {}
    for row in result:
        layer=by_style.setdefault(row["style"],Counter())
        layer.update({"reviewed":1,"matches":int(row["match"])})
    return dict(scope="individually examined exact crops only; no layer approval",
                result=dict(reviewed=len(result),matched=sum(r["match"] for r in result),
                    unique_numeric=len(unique),unique_scene_groups=len({r["scene_group_id"] for r in result}),
                    exact_duplicates=sum(r["duplicate_of"] is not None for r in result)),
                review_sha256=review_sha256,review_path=str(review),public_sha256=sha(paths["public"]),
                locked_summary_sha256=sha(root/"summary.json"),adjudicator_sha256=sha(Path(__file__)),
                detector_checkpoint_sha256=summary["checkpoint_sha256"],by_style=by_style,targets=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--cohort",type=Path,required=True)
    parser.add_argument("--review",type=Path,required=True)
    parser.add_argument("--review-sha256",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    report = adjudicate(args.cohort.resolve(),args.review.resolve(),args.review_sha256)
    write(args.out,report)
    print(json.dumps(report["result"],indent=2))
