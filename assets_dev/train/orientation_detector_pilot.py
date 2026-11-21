"""Paired synthetic-only detector warm-start experiment. See orientation report.

No reader training. Training and evaluation are separate commands.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter, defaultdict

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
import torch
from PIL import Image

from audit_split_leakage import DHASH_NEAR
from band_net import BandNet
from diagnose_transferred_stacks import ahash, sha
from eval_real_judge import load_oriented, LABELS
from freeze_dc238_regression import index, json_rows, write
from probe_frame_orientation import infer
from reader_crnn import CRNN
from train_band import NegRatioBatchSampler

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "synth_coco/GEN10B_TRAIN"
INITIAL = HERE / "band_out/ps10b_det_neg25.pt"
READER = HERE / "reader_out/ps10b_rdr/best.pt"
SEEDS = (20261121, 20261122, 20261123)
GROUPS = 128
STEPS = 96
ARMS = ("upright", "quarter_turn")


def transform(image, box, turns):
    h, w = image.shape
    result = np.ascontiguousarray(np.rot90(image, turns))
    if box is None or turns == 0:
        return result, box
    x0, y0, x1, y1 = box
    if turns == 1:
        return result, [y0, w-x1, y1, w-x0]
    if turns == -1:
        return result, [h-y1, x0, h-y0, x1]
    raise ValueError("unsupported turn")


def near_eval(pixels, protected):
    small = np.asarray(Image.fromarray(pixels).resize((9, 8)), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return bool(np.any(np.count_nonzero(protected != bits, axis=1) <= DHASH_NEAR))


def prepare(out, regression, bf16):
    out.mkdir(parents=True, exist_ok=False)
    source_rows = json_rows(SOURCE / "manifest.jsonl")
    groups = defaultdict(list)
    for row in source_rows:
        groups[row["scene_group_id"]].append(row)
    targets = json_rows(regression / "manifest.jsonl")
    protected = np.array([r["dhash_bits"] for r in targets], dtype=bool)
    if protected.shape != (72, 64):
        raise ValueError("unexpected protected fixture size")
    by_arm = {arm: [] for arm in ARMS}
    records, groups_used = [], []
    for arm in ARMS:
        (out / arm / "train2017").mkdir(parents=True)
        (out / arm / "annotations").mkdir()
    rank = lambda s: hashlib.sha256(("orientation-pilot-v1/" + s).encode()).digest()
    for gid in sorted(groups, key=rank):
        batch = sorted(groups[gid], key=lambda r: r["id"])
        if {r.get("neg_reason") for r in batch} != {None, "off_lcd", "no_device"} or len(batch) != 3:
            raise ValueError("unexpected synthetic group")
        pos = next(r for r in batch if r["scene_kind"] == "positive")
        x0,y0,x1,y1 = pos["box"]
        if not (0 <= x0 < x1 <= pos["w"] and 0 <= y0 < y1 <= pos["h"]):
            continue
        turn = (0, 1, 0, -1)[len(groups_used) % 4]
        images = []
        for row in batch:
            src = SOURCE / "train2017" / (row["id"] + ".png")
            pixels = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if pixels is None or pixels.shape != (row["h"], row["w"]):
                raise ValueError(str(src))
            variants = [transform(pixels, row["box"], k) for k in (0, turn)]
            if any(near_eval(im, protected) for im, _ in variants):
                break
            images.append((row, src, variants))
        if len(images) != 3:
            continue
        groups_used.append(gid)
        for row, src, variants in images:
            item = dict(id=row["id"], group=gid, source_sha256=sha(src), turns_ccw=turn)
            for arm, (im, box) in zip(ARMS, variants):
                target = out / arm / "train2017" / src.name
                if not cv2.imwrite(str(target), im):
                    raise OSError(target)
                item[arm] = sha(target)
                assert np.array_equal(im, cv2.imread(str(target), cv2.IMREAD_GRAYSCALE))
                by_arm[arm].append(dict(id=row["id"], scene_group_id=gid, has_band=int(box is not None),
                    box=box, w=im.shape[1], h=im.shape[0], neg_reason=row.get("neg_reason"),
                    reader_target_kind="ignore", reader_label=None))
            records.append(item)
        if len(groups_used) == GROUPS:
            break
    if len(groups_used) != GROUPS:
        raise ValueError("insufficient eligible groups")
    for arm, rows in by_arm.items():
        images, annotations = [], []
        for n, row in enumerate(rows):
            images.append(dict(id=n, file_name=row["id"]+".png", width=row["w"], height=row["h"]))
            if row["has_band"]:
                x,y,r,b = row["box"]
                annotations.append(dict(id=n, image_id=n, category_id=1, bbox=[x,y,r-x,b-y], area=(r-x)*(b-y), iscrowd=0))
        write(out / arm / "annotations/instances_train2017.json", dict(images=images, annotations=annotations,
              categories=[dict(id=1, name="glucose_band")]))
        with (out / arm / "manifest.jsonl").open("x", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    write(out / "inputs.json", dict(rows=records, initial_sha256=sha(INITIAL), reader_sha256=sha(READER),
          manifest_sha256=sha(SOURCE/"manifest.jsonl"), protected_sha256=sha(regression/"manifest.jsonl"),
          source_hashes={p:sha(HERE/p) for p in ("orientation_detector_pilot.py","train_band.py","band_net.py")},
          groups=groups_used, seeds=SEEDS, steps=STEPS, batch_positive=16, batch_negative=4,
          autocast="bfloat16" if bf16 else "float16"))


def train(out):
    config = json.loads((out/"inputs.json").read_text())
    if config["initial_sha256"] != sha(INITIAL) or any(sha(HERE/p) != h for p,h in config["source_hashes"].items()):
        raise ValueError("initial weights or training source changed")
    paths = [out / f"{arm}_{seed}.pt" for seed in SEEDS for arm in ARMS]
    if any(p.exists() for p in paths):
        raise FileExistsError("use a fresh training output")
    rows = config["rows"]
    positives = [i for i,r in enumerate(rows) if r["id"].endswith("_pos")]
    negatives = [i for i,r in enumerate(rows) if not r["id"].endswith("_pos")]
    for arm in ARMS:
        for r in rows:
            if sha(out/arm/"train2017"/(r["id"]+".png")) != r[arm]:
                raise ValueError("training pixels changed")
    for seed in SEEDS:
        sampler = NegRatioBatchSampler(positives, negatives, 16, .25, 1, seed)
        indices = []
        while len(indices) < STEPS:
            indices.extend(iter(sampler))
        write(out / f"schedule_{seed}.json", [[rows[i]["id"] for i in batch] for batch in indices[:STEPS]])
        for arm in ARMS:
            tag = f"{arm}_{seed}"
            cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "train-one", "--data", str(out/arm),
                   "--out", str(out/(tag+".pt")), "--resume", str(INITIAL), "--width", "1.5", "--stride", "16",
                   "--size", "416", "--batch", "16", "--neg-ratio", ".25", "--steps", str(STEPS),
                   "--workers", "0", "--lr", ".0001", "--seed", str(seed), "--log", "24"]
            if config["autocast"] == "bfloat16":
                cmd.append("--pilot-bf16")
            with (out/(tag+".log")).open("x") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(tag, sha(out/(tag+".pt")), flush=True)
        if config["autocast"] == "bfloat16":
            logs = [json.loads((out/f"{arm}_{seed}.updates.json").read_text()) for arm in ARMS]
            if logs[0] != logs[1] or logs[0]["executed"] != STEPS:
                raise RuntimeError(f"optimizer schedule differs from the paired design: {seed}")


def train_one():
    """Count calls that GradScaler actually passes to AdamW."""
    from torch.optim.optimizer import register_optimizer_step_post_hook
    import train_band
    if "--pilot-bf16" in sys.argv:
        sys.argv.remove("--pilot-bf16")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA bfloat16 is required for the matched-update run")
        torch.set_autocast_gpu_dtype(torch.bfloat16)
        print("CUDA autocast:", torch.get_autocast_gpu_dtype(), flush=True)
    updates = []
    hook = register_optimizer_step_post_hook(lambda optimizer, args, kwargs: updates.append(optimizer.param_groups[0]["lr"]))
    sys.argv.pop(1)
    try:
        train_band.main()
    finally:
        hook.remove()
    path = Path(sys.argv[sys.argv.index("--out")+1])
    write(path.with_suffix(".updates.json"), dict(attempts=STEPS, executed=len(updates), learning_rates=updates))


def evaluate(out, frozen):
    config = json.loads((out/"inputs.json").read_text())
    lock = json.loads((frozen/"baseline-lock.json").read_text())
    if sha(READER) != config["reader_sha256"] or sha(LABELS) != lock["labels_sha256"]:
        raise ValueError("evaluation source changed")
    truth = index(json_rows(LABELS))
    device = lock["device"]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    reader = CRNN().to(device).eval()
    reader.load_state_dict(torch.load(READER,map_location="cpu",weights_only=True)["model"])
    summary = {}
    for seed in SEEDS:
        paired = {}
        for arm in ARMS:
            tag = f"{arm}_{seed}"
            path = out / (tag + ".pt")
            ck = torch.load(path,map_location="cpu",weights_only=True)
            if ck["steps"] != STEPS or ck["seed"] != seed:
                raise ValueError("unexpected checkpoint")
            detector = BandNet(width=ck["width"],stride=ck["stride"]).to(device).eval()
            detector.load_state_dict(ck["model"])
            rows, counts = {}, defaultdict(Counter)
            for cid, gt in truth.items():
                stem = cid.split("/",1)[1]
                frame = load_oriented(stem)
                if ahash(frame) != lock["images"][stem]["gray_sha256"]:
                    raise ValueError(cid)
                r = infer(frame, gt, detector, reader, device)
                rows[cid] = r
                groups = ["labeled" if gt["value"] is not None else "unlabeled"]
                if gt["value"] is not None:
                    groups += [k for k in ("rot90", "rot45", "faint") if gt.get(k)]
                for g in groups:
                    counts[g][r["outcome"]] += 1
                    counts[g]["detector_gate"] += int(r["stage"] == "detector_gate")
            paired[arm] = rows
            write(out/(tag+"_eval.json"), dict(checkpoint_sha256=sha(path), counts=counts, rows=rows))
            summary[tag] = counts
        write(out/f"transitions_{seed}.json", [dict(id=cid, gt=truth[cid]["value"],
              before=a["outcome"], after=b["outcome"], before_text=a["text"], after_text=b["text"])
              for cid,a in paired["upright"].items() for b in [paired["quarter_turn"][cid]]
              if (a["outcome"],a["text"]) != (b["outcome"],b["text"])])
    write(out/"eval-summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["train-one"]:
        train_one()
        sys.exit(0)
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("action", choices=["prepare","train","evaluate"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--regression", type=Path, default=HERE/"_diag/synth_regression_20261121_final")
    ap.add_argument("--frozen", type=Path, default=HERE/"_diag/stack_diagnosis_20261120_canonical")
    ap.add_argument("--bf16", action="store_true", help="prepare a matched-update CUDA bfloat16 experiment")
    args = ap.parse_args()
    if args.action == "prepare":
        prepare(args.out.resolve(), args.regression, args.bf16)
    elif args.action == "train":
        train(args.out.resolve())
    else:
        evaluate(args.out.resolve(), args.frozen)
