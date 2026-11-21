"""Compare trusted local readers with B best on the same cached B640 crops and gates."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from diagnose_transferred_stacks import classify
from eval_reject_stages import CONF_GATE, MIN_FRAC, conf_of
from reader_crnn import BandCrops, CRNN, decode_greedy

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def category(row):
    if row["positive"]:
        return row["outcome"]
    return "unlabeled_confirmed" if row["stage"] == "confirmed" else "unlabeled_unconfirmed"


def write(path, data):
    with path.open("x", encoding="utf-8") as target:
        json.dump(data,target,indent=2,ensure_ascii=False)


@torch.inference_mode()
def predict(checkpoint, base, pixels, eligible, device):
    reader = CRNN().to(device).eval()
    reader.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=False)["model"])
    result = [dict(row, text=None, confidence=None, raw_correct=None, reader_evaluated=False)
              for row in base]
    for index in eligible:
        image = torch.from_numpy(pixels[index].astype(np.float32)/255.-.5)[None,None].to(device)
        logits = reader(image).cpu()
        text = decode_greedy(logits)[0]
        confidence = conf_of(logits[0].numpy())
        row = result[index]
        truth = dict(source="human" if row["positive"] else "skipped",value=row["gt"])
        row.update(text=text,confidence=confidence,reader_evaluated=True,
                   **classify(truth,row["score"],row["fraction"],text,confidence,row["crop_ok"]))
    return result


@torch.inference_mode()
def score_validation(checkpoint, dataset, device):
    reader = CRNN().to(device).eval()
    reader.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=False)["model"])
    layers = {"numeric":Counter(),"blank":Counter()}
    rows = []
    for item, (filename, _, label) in enumerate(dataset.items):
        image, _, _, _ = dataset[item]
        text = decode_greedy(reader(image[None].to(device)).cpu())[0]
        layer = "numeric" if label else "blank"
        layers[layer]["n"] += 1
        layers[layer]["exact"] += int(label==text)
        rows.append(dict(id=filename,label=label,text=text))
    return dict(target_sha256=dataset.bound_targets_sha256,counts=layers,rows=rows)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation-set", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    paths = args.cache
    crop_path = paths/"B640_reader_inputs.npz"
    baseline_path = paths/"B640__B_best.json"
    lock_path = paths/"baseline-lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    records = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline = {row["id"]:row for row in records}
    with np.load(crop_path,allow_pickle=False) as cache:
        ids = list(map(str,cache["ids"]))
        pixels = cache["pixels"]
        valid = cache["valid"]
    if len(ids)!=len(records) or len(set(ids))!=len(records) or set(ids)!=set(baseline):
        raise ValueError("frozen cache does not contain exactly the baseline IDs")
    old = [baseline[id_] for id_ in ids]
    eligible = [i for i,row in enumerate(old) if valid[i] and row["score"]>=CONF_GATE and row["fraction"]>=MIN_FRAC]
    if any(hashlib.sha256(pixels[i].tobytes()).hexdigest()!=old[i]["reader_input_sha256"] for i in eligible):
        raise ValueError("cached reader pixels changed")
    original = HERE/"reader_out/ps10b_rdr/best.pt"
    if sha(original) not in {r["sha256"] for r in lock["checkpoints"]}:
        raise ValueError("baseline reader differs from frozen checkpoint")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    device = lock["device"]
    reproduced = predict(original,old,pixels,eligible,device)
    fields = ("text","value","stage","confidence","outcome")
    if any(old[i][k]!=reproduced[i][k] for i in eligible for k in fields):
        raise ValueError("original reader does not reproduce the frozen per-ID results")
    if len({checkpoint.parent.name for checkpoint in args.checkpoints}) != len(args.checkpoints):
        raise ValueError("each checkpoint must have a distinct experiment directory")
    args.out.mkdir(parents=True,exist_ok=False)
    validation = BandCrops(args.validation_set) if args.validation_set else None
    results = {"B_best":dict(counts=Counter(map(category,old)),checkpoint_sha256=sha(original))}
    for checkpoint in args.checkpoints:
        rows = predict(checkpoint,old,pixels,eligible,device)
        events = [dict(id=a["id"],before=category(a),after=category(b),before_text=a["text"],after_text=b["text"])
                  for a,b in zip(old,rows) if b["reader_evaluated"] and
                  (category(a),a["text"])!=(category(b),b["text"])]
        name = checkpoint.parent.name
        results[name] = dict(counts=Counter(map(category,rows)),checkpoint_sha256=sha(checkpoint),
                             changed=len(events),new_wrong=sum(e["after"]=="wrong" and e["before"]!="wrong" for e in events))
        if validation is not None:
            heldout = score_validation(checkpoint,validation,device)
            results[name]["synthetic_validation"] = heldout["counts"]
            write(args.out/(name+".validation.json"),heldout)
        write(args.out/(name+".json"),dict(rows=[dict(row,outcome=category(row)) for row in rows],paired=events))
    result = dict(n=len(old),reader_eligible=len(eligible),results=results,
                  artifacts=dict(cache=sha(crop_path),baseline=sha(baseline_path),lock=sha(lock_path)),
                  sources={name:sha(HERE/name) for name in ("compare_frozen_reader.py","reader_crnn.py",
                           "diagnose_transferred_stacks.py","eval_reject_stages.py")},
                  device=device,torch=torch.__version__)
    write(args.out/"summary.json",result)
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
