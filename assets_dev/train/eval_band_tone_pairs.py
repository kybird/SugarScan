"""Run paired B640+Bbest CPU inference on the low-tone synthetic pilot."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from audit_dc238_band_scale import read, sha
from band_net import BandNet
from diagnose_transferred_stacks import ahash
from probe_frame_orientation import infer
from reader_crnn import CRNN

HERE = Path(__file__).resolve().parent
ARMS = ("control", "low_tone")
UNSCORED = {"source": "skipped", "value": None}


def checkpoint(path, lock):
    digest = sha(path)
    if digest not in {row["sha256"] for row in lock["checkpoints"]}:
        raise ValueError(f"checkpoint differs from the frozen run: {path}")
    return torch.load(path, map_location="cpu", weights_only=True), digest


def measure_pair(pair_directory, control, low, detector, reader):
    for key in ("pair", "source_id", "source_sha256", "scene_group_id"):
        if control[key]!=low[key]:
            raise ValueError(f"paired input has different {key}")
    for key in ("aabb", "frame_wh"):
        if control["metrics"][key]!=low["metrics"][key]:
            raise ValueError(f"paired input has different {key}")
    results = {}
    for arm,row in zip(ARMS,(control,low)):
        path = pair_directory/row["image"]
        if sha(path)!=row["metrics"]["image_sha256"]:
            raise ValueError(f"input PNG differs: {path}")
        with Image.open(path) as opened:
            frame = np.asarray(opened.convert("L"))
        if ahash(frame)!=row["decoded_pixel_sha256"]:
            raise ValueError(f"decoded raster differs: {path}")
        result = infer(frame, UNSCORED, detector, reader, "cpu")
        # UNSCORED selects the unchanged gates without producing accuracy or negative labels.
        results[arm] = {k:result[k] for k in ("stage","text","confidence","score","box",
                                              "fraction","reader_input_sha256")}
        results[arm]["confirmed_value"] = result["value"] if result["stage"]=="confirmed" else None
    return dict(pair=control["pair"], source_id=control["source_id"], results=results)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--baseline-lock", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    experiment = read(args.pairs)
    lock = read(args.baseline_lock)
    if any(len(experiment["rows"][arm])!=experiment["pairs"] for arm in ARMS):
        raise ValueError("paired population size differs")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    det_ck, det_sha = checkpoint(HERE/"band_out/ps10b_det_neg25.pt", lock)
    rdr_ck, rdr_sha = checkpoint(HERE/"reader_out/ps10b_rdr/best.pt", lock)
    detector = BandNet(width=det_ck["width"], stride=det_ck["stride"]).eval()
    detector.load_state_dict(det_ck["model"])
    reader = CRNN().eval()
    reader.load_state_dict(rdr_ck["model"])
    rows = [measure_pair(args.pairs.parent,control,low,detector,reader)
            for control,low in zip(*(experiment["rows"][arm] for arm in ARMS))]
    paired = [(row["results"]["control"],row["results"]["low_tone"]) for row in rows]
    summary = dict(n=len(rows),
                   stages={arm:Counter(row["results"][arm]["stage"] for row in rows) for arm in ARMS},
                   stage_transitions=Counter(a["stage"]+"->"+b["stage"] for a,b in paired),
                   raw_text_changed=sum(a["text"]!=b["text"] for a,b in paired),
                   crop_hash_changed=sum(a["reader_input_sha256"]!=b["reader_input_sha256"] for a,b in paired),
                   box_changed=sum(a["box"]!=b["box"] for a,b in paired),
                   confirmed_value_changed=sum(a["confirmed_value"]!=b["confirmed_value"] for a,b in paired))
    result = dict(summary=summary,rows=rows,pairs_sha256=sha(args.pairs),baseline_lock_sha256=sha(args.baseline_lock),
                  detector_sha256=det_sha,reader_sha256=rdr_sha,script_sha256=sha(Path(__file__)),
                  inference_source_sha256=sha(HERE/"probe_frame_orientation.py"),device="cpu",
                  torch=torch.__version__,opencv=cv2.__version__)
    with args.out.open("x",encoding="utf-8") as output:
        json.dump(result,output,indent=2)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
