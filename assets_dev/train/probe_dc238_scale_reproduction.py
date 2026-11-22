"""Reproduce the observed DC238 AABB area anchors on paired synthetic scenes."""
import argparse
from collections import Counter
from pathlib import Path
import random

import cv2
import numpy as np
import torch

from audit_dc238_band_overlap import overlap
from probe_detector_scale_ladder import (
    BINDING, CHECKPOINT, DIAG, POSE_TOLERANCE_PX, REFERENCE_ZOOM, TOLERANCE,
    BandNet, dump, fit, measure, read, render, sha, synth, with_band,
)


AUDIT_SHA = "1cafe6d26c8da85cc4574d7dbc1ff8a58ba2765beef15812f57d718c02c63002"
ANCHORS = (("dc238_p10", "real", "p10"), ("dc238_median", "real", "median"),
           ("dc238_p90", "real", "p90"), ("gen10b_median", "synth", "median"))


def stats(values):
    if not values:
        return None
    return dict(min=min(values), median=float(np.median(values)), max=max(values))


def audit_targets(path, expected_sha):
    actual_sha = sha(path)
    if actual_sha != expected_sha.lower():
        raise ValueError("area audit SHA mismatch")
    document = read(path)
    summary = document["summary"]
    fractions = [row["human_fraction"] for row in document["labeled_rows"]]
    if len(fractions)!=summary["real"]["n"] or len(document["labeled_rows"]) != len(
            {row["id"] for row in document["labeled_rows"]}):
        raise ValueError("area audit real population differs")
    quantiles = np.quantile(fractions, [.1,.5,.9])
    keys = ("p10","median","p90")
    if not np.array_equal(quantiles,[summary["real"]["area_fraction"][key] for key in keys]):
        raise ValueError("area anchors differ from original real features")
    binding = dict(sha256=actual_sha, source_bindings=summary["hash_bindings"],
                   real=summary["real"], synth=summary["synth"], original_formula=summary["formula"])
    return {name:summary[domain]["area_fraction"][key] for name,domain,key in ANCHORS}, binding


def summarize(rows, targets):
    result = {}
    for arm,target in targets.items():
        selected = [row for row in rows if row["arm"] == arm]
        valid = [row for row in selected if not row["failures"]]
        result[arm] = dict(
            target_fraction=target, planned=len(selected), validated=len(valid),
            failures=Counter(fail for row in selected for fail in row["failures"]),
            band_float_fraction=stats([row["band_float_fraction"] for row in valid]),
            band_pixel_fraction=stats([row["band_pixel_fraction"] for row in valid]),
            pixel_minus_target_fraction=stats([row["band_pixel_fraction"]-target for row in valid]),
            detector_gate=Counter("+".join(row["detector"]["gate_failures"]) or "pass" for row in valid),
            detector_score=stats([row["detector"]["score"] for row in valid]),
            detector_fraction=stats([row["detector"]["fraction"] for row in valid]),
            detector_iou_with_render_band=stats([row["detector"]["iou"] for row in valid]),
            detector_digit_inclusion=stats([row["detector"]["digit_box_inclusion"] for row in valid]),
        )
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--area-audit", type=Path, default=DIAG/"dc238_band_scale_20261122.json")
    parser.add_argument("--audit-sha256", default=AUDIT_SHA)
    parser.add_argument("--seed", type=int, default=20261122107)
    parser.add_argument("--groups", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.groups < 1:
        parser.error("--groups must be positive")
    targets, source = audit_targets(args.area_audit,args.audit_sha256)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    lock = DIAG/"stack_diagnosis_20261120_canonical"/"baseline-lock.json"
    checkpoint_sha = sha(CHECKPOINT)
    if sha(lock) != source["source_bindings"]["baseline_lock_sha256"] or (
            checkpoint_sha not in {c["sha256"] for c in read(lock)["checkpoints"]}):
        raise ValueError("frozen detector or original evaluation lock differs")
    state = torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
    model = BandNet(width=state["width"],stride=state["stride"]).eval()
    model.load_state_dict(state["model"])
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"images").mkdir()
    rows = []
    previous = synth.PROCEDURAL_BG,synth.DISTRACT_LAYER,synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG,synth.DISTRACT_LAYER = True,True
        for group in range(args.groups):
            seed = f"{args.seed}:g{group}"
            synth.DISTRACT_FAMILY = random.Random(seed+":family").choice(synth.DISTRACTOR_FAMILIES)
            reference = with_band(render(seed,REFERENCE_ZOOM))
            for arm,target in targets.items():
                sample,tries = fit(seed,reference,target)
                details = dict(group=group,seed=seed,arm=arm,requested_fraction=target,
                               reference_zoom=REFERENCE_ZOOM,
                               reference_fraction=reference["band"]["fraction"])
                if sample is None:
                    rows.append(dict(**details,zoom_attempts=tries,
                                     failures=["requested_zoom_outside_renderer_range"]))
                    continue
                observation = measure(sample,reference,target,model,args.out,f"g{group:02d}_{arm}",tries)
                detector = observation["detector"]
                detector.update(overlap(detector["box"],observation["band_float_box"]))
                observation["realized_minus_gen10b_median"] = observation["band_pixel_fraction"]-targets["gen10b_median"]
                rows.append(details | observation)
    finally:
        synth.PROCEDURAL_BG,synth.DISTRACT_LAYER,synth.DISTRACT_FAMILY = previous
    result = dict(source_audit=source, model=BINDING(checkpoint_sha,lock), seed=args.seed,
                  planned=args.groups*len(targets), arms=summarize(rows,targets),
                  tolerance=TOLERANCE, pose_tolerance_px=POSE_TOLERANCE_PX,
                  scope="paired synthetic re-render; real source used only as summary area setpoints",
                  sources={name:sha(Path(__file__).with_name(name))
                           for name in ("probe_dc238_scale_reproduction.py","probe_detector_scale_ladder.py",
                                        "prepare_far_blind_pairs.py","audit_dc238_band_overlap.py","synth_panel.py")})
    dump(args.out/"rows.json",rows)
    dump(args.out/"summary.json",result)
    print(result["arms"])


if __name__=="__main__":
    main()
