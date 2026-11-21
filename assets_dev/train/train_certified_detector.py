"""Run the registered BandNet training on the reviewed detector split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from band_net import BandNet
from certified_reader_inputs import digest
from train_certified_reader import SEEDS
import train_band

UPDATES = 2250
POSITIVE_SLOTS = 128
NEGATIVE_RATIO = .25


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--preflight", action="store_true", help="two updates for device and batch validation")
    args = parser.parse_args()
    report = json.loads((args.pool/"verification.json").read_text(encoding="utf-8"))
    for split in ("train","val"):
        root = args.pool/split
        item = report["splits"][split]
        if item["targets_sha256"]!=digest(root/"targets_v2.jsonl") or item["annotations_sha256"]!=digest(
                root/"annotations"/f"instances_{split}2017.json"):
            raise ValueError(f"reviewed detector split changed: {split}")
    data = args.pool/"train"
    dataset = train_band.CocoBand(data,"instances_train2017.json",416,1,grow=.06,include_neg=True)
    sampler = train_band.NegRatioBatchSampler(dataset.pos_idx,dataset.neg_idx,POSITIVE_SLOTS,NEGATIVE_RATIO,1,args.seed)
    updates = 2 if args.preflight else UPDATES
    batches = []
    while len(batches) < updates:
        batches.extend(sampler)
    slots = np.asarray(batches[:updates],dtype=np.int32)
    args.out.mkdir(parents=True,exist_ok=False)
    plan = args.out/"batches.npy"
    np.save(plan,slots,allow_pickle=False)
    torch.manual_seed(args.seed)
    initial = hashlib.sha256()
    for name,value in BandNet(width=1.5,stride=16).state_dict().items():
        initial.update(name.encode())
        initial.update(value.numpy().tobytes())
    output = args.out/"last.pt"
    cmd = ["--data",str(data),"--out",str(output),"--seed",str(args.seed),"--steps",str(updates),
           "--batch",str(POSITIVE_SLOTS),"--neg-ratio",str(NEGATIVE_RATIO),"--size","416",
           "--width","1.5","--stride","16","--grow",".06","--lr",".008","--log","1" if args.preflight else "100",
           "--workers","4"]
    here = Path(__file__).resolve().parent
    frozen = dict(seed=args.seed,updates=updates,preflight=args.preflight,cli=cmd,
                  train_ids=[Path(p).stem for p,_ in dataset.items],positive_slots=POSITIVE_SLOTS,negative_slots=32,
                  schedule_sha256=digest(plan),pool_sha256=digest(args.pool/"verification.json"),
                  initial_sha256=initial.hexdigest(),precision="bfloat16",torch=str(torch.__version__),
                  sources={name:digest(here/name) for name in ("train_certified_detector.py","train_band.py",
                          "band_net.py","detector_v2_inputs.py","synth_integrity.py")})
    (args.out/"plan.json").write_text(json.dumps(frozen,indent=2),encoding="utf-8")
    print("Frozen detector plan:", args.out, len(dataset.items), "unique inputs", flush=True)
    if args.plan_only:
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("registered detector execution requires CUDA BF16")
    torch.set_autocast_gpu_dtype(torch.bfloat16)
    torch.use_deterministic_algorithms(True)
    rates = []
    hook = register_optimizer_step_post_hook(lambda opt, _args, _kwargs: rates.append(opt.param_groups[0]["lr"]))
    sys.argv[1:] = cmd
    try:
        train_band.main()
    finally:
        hook.remove()
    result = dict(executed_updates=len(rates),learning_rates=rates,
                  peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(),
                  checkpoint_sha256=digest(output) if output.exists() else None)
    (args.out/"update-audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    if len(rates)!=updates:
        raise RuntimeError("actual optimizer updates differ from the frozen detector budget")


if __name__=="__main__":
    main()
