"""Render fixed-scene AABB scale ladders and diagnose the frozen B640 detector."""
import argparse
from collections import Counter
import math
from pathlib import Path
import random

import cv2
import numpy as np
import torch

from audit_dc238_band_scale import area, containment
from prepare_far_blind_pairs import CHECKPOINT, DIAG, BandNet, detect, dump, read, sha, synth, write_png

LEVELS = (.01, .015, .02, .025, .03)
REFERENCE_ZOOM = .40
TOLERANCE = .00025
POSE_TOLERANCE_PX = .01


def box_of(quad):
    return np.r_[quad.min(axis=0), quad.max(axis=0)].tolist()


def rounded_box(box, width, height):
    return [max(0,min(bound,int(value))) for value,bound in zip(box,(width,height,width,height))]


def inside(box, width, height):
    return 0 <= box[0] < box[2] <= width-1 and 0 <= box[1] < box[3] <= height-1


def render(seed, zoom):
    rng = random.Random(seed)
    value = synth.sample_value(rng)
    return synth.render_panel(value,rng,scene="device",render_options=dict(
        shared_numeric_layout=True,pose_scale=1.0,isolated_optics=True,
        allow_clip_shot=False,min_band_frac=0.0,zoom_range=(zoom,zoom)))


def same_pose(reference, sample):
    invariants = ("label","profile","W","H","inverted","clip_shot","seg_axis","band_shadow","band_reflect")
    if (any(reference[k]!=sample[k] for k in invariants) or
            not np.array_equal(reference["quad_panel"],sample["quad_panel"])):
        return None
    a = np.concatenate((reference["band"]["quad"],reference["glass_quad"])).astype(float)
    b = np.concatenate((sample["band"]["quad"],sample["glass_quad"])).astype(float)
    a, b = a-a.mean(axis=0), b-b.mean(axis=0)
    scale = (a*b).sum()/(a*a).sum()
    return float(np.abs(b-scale*a).max())


def with_band(sample):
    quad = np.asarray(sample["quad"],dtype=float)
    box = box_of(quad)
    sample["band"] = dict(quad=quad,box=box,fraction=area(box)/sample["panel"].size)
    return sample


def fit(seed, reference, target):
    zoom = REFERENCE_ZOOM * math.sqrt(target/reference["band"]["fraction"])
    tries = []
    sample = None
    for _ in range(3):
        if not 0 < zoom <= 1:
            break
        sample = with_band(render(seed,zoom))
        observed = sample["band"]["fraction"]
        tries.append(dict(requested_zoom=zoom,actual_fraction=observed))
        if abs(observed-target) <= TOLERANCE or observed <= 0:
            break
        zoom *= math.sqrt(target/observed)
    return sample, tries


def measure(sample, reference, target, model, output, name, tries):
    frame = sample["panel"]
    height, width = frame.shape
    band = sample["band"]
    box = band["box"]
    digit = list(map(float,sample["digit_box"])) if sample["digit_box"] is not None else None
    residual = same_pose(reference,sample)
    retained = digit is not None and inside(digit,width,height)
    glyph_pixels = int(np.count_nonzero(sample["glyph_mask"]))
    failures = []
    if abs(band["fraction"]-target)>TOLERANCE:
        failures.append("size_target_missed")
    if residual is None or residual > POSE_TOLERANCE_PX:
        failures.append("pose_or_scene_drift")
    if not inside(box,width,height) or not retained or glyph_pixels == 0:
        failures.append("box_or_digit_support_missing")
    if retained and containment(box,digit) < .999:
        failures.append("band_box_loses_digit_support")
    pbox, score, fraction, gates = detect(model,frame)
    pixel_box = rounded_box(box,width,height)
    pixel_prediction = rounded_box(pbox,width,height)
    pixel_digit = rounded_box(digit,width,height) if digit is not None else None
    png = output/"images"/f"{name}.png"
    write_png(png,frame)
    return dict(requested_fraction=target, zoom_attempts=tries, band_float_box=box, digit_float_box=digit,
                band_float_fraction=band["fraction"], band_pixel_box=pixel_box,
                band_pixel_fraction=area(pixel_box)/frame.size,
                band_pixel_minus_float_fraction=area(pixel_box)/frame.size-band["fraction"],
                band_quad_fraction=cv2.contourArea(band["quad"].astype(np.float32))/frame.size,
                centered_pose_max_residual_px=residual, frame_wh=[width,height],
                glyph_mask_active_pixels=glyph_pixels, digit_support_in_frame=retained,
                digit_pixel_box=pixel_digit, failures=failures,
                detector=dict(score=score, box=pbox, fraction=fraction, pixel_box=pixel_prediction,
                              gate_failures=gates, band_inclusion=containment(pbox,box),
                              digit_box_inclusion=containment(pbox,digit) if retained else None,
                              pixel_band_inclusion=containment(pixel_prediction,pixel_box)),
                image=png.relative_to(output).as_posix(), sha256=sha(png), source_value=sample["label"],
                profile=sample["profile"],detector_target="ignore",reader_target_kind="ignore",
                legibility="unknown")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261122107)
    parser.add_argument("--groups", type=int, default=6)
    args = parser.parse_args()
    if args.groups < 1:
        parser.error("--groups must be positive")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    lock = DIAG/"stack_diagnosis_20261120_canonical"/"baseline-lock.json"
    checkpoint_sha = sha(CHECKPOINT)
    if checkpoint_sha not in {x["sha256"] for x in read(lock)["checkpoints"]}:
        raise ValueError("B640 source checkpoint changed")
    state = torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
    model = BandNet(width=state["width"],stride=state["stride"]).eval()
    model.load_state_dict(state["model"])
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/"images").mkdir()
    evidence = []
    prior = synth.PROCEDURAL_BG,synth.DISTRACT_LAYER,synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG,synth.DISTRACT_LAYER = True,True
        for group in range(args.groups):
            seed = f"{args.seed}:g{group}"
            synth.DISTRACT_FAMILY = random.Random(seed+":family").choice(synth.DISTRACTOR_FAMILIES)
            ref = with_band(render(seed,REFERENCE_ZOOM))
            for level in LEVELS:
                sample, tries = fit(seed,ref,level)
                if sample is None:
                    evidence.append(dict(group=group,requested_fraction=level,zoom_attempts=tries,
                                         failures=["requested_zoom_outside_renderer_range"]))
                    continue
                evidence.append(dict(group=group,**measure(sample,ref,level,model,out,
                                     f"g{group:02d}_a{level*1000:02.0f}",tries)))
    finally:
        synth.PROCEDURAL_BG,synth.DISTRACT_LAYER,synth.DISTRACT_FAMILY = prior
    summaries = {}
    for level in LEVELS:
        planned = [r for r in evidence if r["requested_fraction"]==level]
        valid = [r for r in planned if not r["failures"]]
        gates = Counter("+".join(r["detector"]["gate_failures"]) or "pass" for r in valid)
        summaries[str(level)] = dict(planned=len(planned),validated=len(valid),rejected=len(planned)-len(valid),
            reasons=Counter(reason for r in planned for reason in r["failures"]),gates_on_valid=gates,
            zero_overlap=sum(r["detector"]["band_inclusion"]==0 for r in valid),
            digit_inclusion_below_half=sum(r["detector"]["digit_box_inclusion"]<.5 for r in valid),
            max_abs_float_error=max((abs(r["band_float_fraction"]-level) for r in valid),default=None),
            max_abs_pixel_minus_float=max((abs(r["band_pixel_minus_float_fraction"]) for r in valid),default=None))
    summary = dict(seed=args.seed,planned=args.groups*len(LEVELS),levels=summaries,
                   tolerance=TOLERANCE,pose_tolerance_px=POSE_TOLERANCE_PX,model=BINDING(checkpoint_sha,lock),
                   sources={str(p.name):sha(p) for p in [Path(__file__),Path(synth.__file__),
                            Path(__file__).with_name("prepare_far_blind_pairs.py")]})
    dump(out/"summary.json",summary)
    dump(out/"rows.json",evidence)
    print(summaries)


def BINDING(checkpoint_sha, lock):
    return dict(checkpoint_sha256=checkpoint_sha,baseline_lock_sha256=sha(lock),input=640,device="cpu",
                thresholds=read(lock)["thresholds"])


if __name__ == "__main__":
    main()
