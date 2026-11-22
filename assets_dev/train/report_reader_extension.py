"""Verify matched reader runs and compare each seed on identical real inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from certified_reader_inputs import digest
from train_certified_reader import SEEDS, UPDATES, POSITIVE_SLOTS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired(base_dir, wider_dir, base_scores, wider_scores):
    a,b = [read(p/"plan.json") for p in (base_dir,wider_dir)]
    for key in ("seed","validation_sha256","initial_state_sha256","updates","blank_slots",
                "numeric_slots","blank_loss_weight","numeric_loss_weight","lr","optimizer"):
        if a[key]!=b[key]:
            raise ValueError(f"training control changed: {key}")
    arms = []
    rates = []
    for folder,plan in ((base_dir,a),(wider_dir,b)):
        slots = folder/"batches.npy"
        if digest(slots)!=plan["schedule_sha256"]:
            raise ValueError("slot history changed")
        indexes = np.load(slots,allow_pickle=False)
        names = np.asarray([item["id"] for item in plan["items"]])
        arms.append(names[indexes[:,POSITIVE_SLOTS:]])
        model = torch.load(folder/"last.pt",map_location="cpu",weights_only=False)
        rates.append(model["executed_learning_rates"])
    if not np.array_equal(*arms) or len(rates[0])!=UPDATES or rates[0]!=rates[1]:
        raise ValueError("blank input order or actual update schedule changed")

    before,after = [read(score/(folder.name+".json"))["rows"]
                    for score,folder in ((base_scores,base_dir),(wider_scores,wider_dir))]
    if [r["id"] for r in before]!=[r["id"] for r in after]:
        raise ValueError("real evaluation ID order changed")
    for left,right in zip(before,after):
        fields=("gt","positive","reader_input_sha256","score","fraction")
        if any(left[k]!=right[k] for k in fields):
            raise ValueError(f"real evaluation inputs changed: {left['id']}")
    changed = [dict(id=left["id"],before=left["outcome"],after=right["outcome"],
                    before_text=left["text"],after_text=right["text"])
               for left,right in zip(before,after) if left["outcome"]!=right["outcome"]]
    return dict(seed=a["seed"],optimizer_updates=len(rates[0]),unchanged_blank_slots=int(arms[0].size),
                baseline=Counter(r["outcome"] for r in before),extended=Counter(r["outcome"] for r in after),
                newly_wrong=sum(x["after"]=="wrong" for x in changed),changed=changed)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--diag", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--retried-seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    root = args.diag
    def directory(seed):
        suffix = "_retry" if seed==args.retried_seed else ""
        return root/f"reader_v2_extended_20261122_{seed}{suffix}"

    result = [paired(root/f"reader_gen9_scratch_20261122_{s}",directory(s),
                     root/"reader_gen9_scratch_comparison_20261122",root/"reader_v2_extended_comparison_20261122")
              for s in SEEDS]
    with args.out.open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps([{k:v for k,v in row.items() if k!="changed"} for row in result],indent=2))


if __name__=="__main__":
    main()
