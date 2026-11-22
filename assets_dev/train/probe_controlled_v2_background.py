"""Compare two synthetic surroundings while holding the V2 device raster fixed."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from audit_cross_model_split import detector_inventory, reader_inventory
from controlled_reference import render
from controlled_reference_v2 import plans, sha, sources
from controlled_reference_v2_check import certify
from expand_controlled_reference_v2 import CHECKPOINT, DIAG, b640
from eval_reject_stages import CONF_GATE, MIN_FRAC
from freeze_synth_regression import guard_training_inputs
from prepare_gen9_blind_reader import crop_actual, features, protected_inputs, write

BODY = (36, 44, 480, 852)
BACKGROUNDS = ("bright_gradient", "soft_textile")


def substitute_background(frame, style):
    height,width = frame.shape
    yy,xx = np.ogrid[:height,:width]
    if style == "bright_gradient":
        pattern = 190 + 22 * yy / (height-1) + 17 * xx / (width-1)
    elif style == "soft_textile":
        pattern = 133 + 20*np.cos(yy/42) + 14*np.cos(xx/29) + 7*np.cos((xx+yy)/11)
    else:
        raise ValueError("unsupported V2 background")
    result = pattern.astype(np.uint8)
    x0,y0,x1,y1 = BODY
    result[y0:y1,x0:x1] = frame[y0:y1,x0:x1]
    return result


def certify_background(plan, canonical, frame, crop, box):
    """Prove that the actual crop retains the independently checked device pixels."""
    x0,y0,x1,y1 = BODY
    if canonical.shape != frame.shape or not np.array_equal(frame[y0:y1,x0:x1],
                                                              canonical[y0:y1,x0:x1]):
        raise ValueError("device raster changed")
    canonical_crop, edges = crop_actual(canonical,box)
    actual_crop, _ = crop_actual(frame,box)
    if not np.array_equal(actual_crop,crop):
        raise ValueError("actual background crop changed")
    proof = certify(plan,canonical,canonical_crop,box)
    body = np.zeros_like(frame)
    body[y0:y1,x0:x1] = 255
    mask_crop,_ = crop_actual(body,box)
    full_support = mask_crop==255
    if not full_support.any() or not np.array_equal(crop[full_support],canonical_crop[full_support]):
        raise ValueError("actual resize changed pixels in the protected device")
    return dict(canonical_certificate=proof,actual_edges=edges,
                compared_protected_pixels=int(full_support.sum()),
                actual_crop_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),
                actual_tensor_sha256=hashlib.sha256(((crop.astype(np.float32)/255.0-.5)[None,None]).tobytes()).hexdigest())


def probe(out):
    groups = Counter()
    selected = []
    for p in plans():
        if groups[p["layer"]] < 2:
            selected.append(p)
            groups[p["layer"]] += 1
    guards, locks = protected_inputs(DIAG/"synth_regression_20261121_final",
        DIAG/"frozen_dc238_20261121/photo-lock.json",DIAG/"stack_diagnosis_20261120_canonical")
    guards.extend(reader_inventory(DIAG/"gen9_certified_reader_20261122","val",locks))
    guards.extend(detector_inventory(DIAG/"dref_pool_20261122","val",locks))
    out.mkdir(parents=True,exist_ok=False)
    for directory in ("sealed/frames","sealed/crops","public/images"):
        (out/directory).mkdir(parents=True)
    infer = b640()
    evidence, public = [], []
    for plan in selected:
        base = render(plan)
        group = "controlled_v2_background_"+plan["id"]
        for style in BACKGROUNDS:
            token = hashlib.sha256(f"{group}:{style}".encode()).hexdigest()[:20]
            frame = substitute_background(base,style)
            box,score,area = infer(frame)
            frame_path = out/f"sealed/frames/{token}.png"
            if not cv2.imwrite(str(frame_path),frame):
                raise OSError(frame_path)
            record = dict(token=token,group=group,plan=plan,style=style,box=box,score=score,area=area,
                          frame_sha256=sha(frame_path),status="ignore",certificate=None,reached=False)
            evidence.append(record)
            if score < CONF_GATE or area < MIN_FRAC:
                record["failure"] = "detector_gate"
                continue
            try:
                crop,_ = crop_actual(frame,box)
            except ValueError as error:
                record["failure"] = str(error)
                continue
            record["reached"] = True
            sealed_crop = out/f"sealed/crops/{token}.png"
            if not cv2.imwrite(str(sealed_crop),crop):
                raise OSError(sealed_crop)
            record["crop_sha256"] = sha(sealed_crop)
            try:
                record["certificate"] = certify_background(plan,base,frame,crop,box)
            except ValueError as error:
                record["failure"] = str(error)
            try:
                guard_training_inputs([features(token,group,frame,sha(frame_path)),
                                       features(token+"_crop",group,crop,sha(sealed_crop))],guards)
                record["protected_guard"] = "pass"
            except ValueError as error:
                record["protected_guard"] = str(error)
            if record["certificate"] and record["protected_guard"]=="pass":
                relative = f"images/{token}.png"
                (out/"public"/relative).write_bytes(sealed_crop.read_bytes())
                public.append(dict(token=token,path=relative,sha256=record["crop_sha256"]))
    write(out/"sealed/evidence.json",evidence)
    write(out/"public/manifest.json",sorted(public,key=lambda r:r["token"]))
    by_style = {}
    for style in BACKGROUNDS:
        selected_records = [r for r in evidence if r["style"]==style]
        by_style[style] = dict(planned=len(selected_records),reached=sum(r["reached"] for r in selected_records),
            certified=sum(r["certificate"] is not None for r in selected_records),
            guard_pass=sum(r.get("protected_guard")=="pass" for r in selected_records),
            public=sum(r["certificate"] is not None and r.get("protected_guard")=="pass" for r in selected_records),
            certificate_failures=dict(Counter(r["failure"] for r in selected_records if "failure" in r)))
    summary = dict(pairs=len(selected), styles=by_style,protected_inputs=len(guards),protected_locks=locks,
                   sources=sources(),probe_source_sha256=sha(Path(__file__)),
                   checkpoint_sha256=sha(CHECKPOINT),evidence_sha256=sha(out/"sealed/evidence.json"),
                   public_sha256=sha(out/"public/manifest.json"))
    write(out/"summary.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("protected_locks","sources")},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out",type=Path,required=True)
    probe(parser.parse_args().out.resolve())
