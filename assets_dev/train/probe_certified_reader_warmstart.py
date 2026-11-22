"""One matched exploration from the existing synthetic-only B reader."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from certified_reader_inputs import digest
from reader_crnn import BLANK, BandCrops, CRNN, collate, run_epoch

STEPS = 96
SEED = 2026112001
RATE = .0001


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--diag", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = args.diag
    here = Path(__file__).resolve().parent
    initial = here/"reader_out/ps10b_rdr/best.pt"
    expected = "2f378b4864e2d34e9e32649c70f3369a1bc893bf10a6907e1b98954e1f148af3"
    if digest(initial)!=expected:
        raise ValueError("existing synthetic-only reader checkpoint changed")
    primary = BandCrops(root/"gen9_certified_reader_20261122/train")
    extra = BandCrops(root/"controlled_reference_v2_expand_20261122")
    args.out.mkdir(parents=True,exist_ok=False)
    arms = {
        "gen9": ([primary],root/f"reader_gen9_scratch_20261122_{SEED}"),
        "v2": ([primary,extra],root/f"reader_v2_extended_20261122_{SEED}"),
    }
    locked_blank = None
    for name,(datasets,plan_dir) in arms.items():
        plan = json.loads((plan_dir/"plan.json").read_text(encoding="utf-8"))
        if plan["target_sha256"] != primary.bound_targets_sha256 or (
                list(plan.get("additional_target_sha256",{}).values()) !=
                [ds.bound_targets_sha256 for ds in datasets[1:]]):
            raise ValueError("registered target hashes changed")
        slots = plan_dir/"batches.npy"
        if digest(slots)!=plan["schedule_sha256"]:
            raise ValueError("registered scratch schedule changed")
        items = [item for ds in datasets for item in ds.items]
        if [(item[0],item[2]) for item in items]!=[(item["id"],item["label"]) for item in plan["items"]]:
            raise ValueError("warm-start references different inputs")
        schedule = np.load(slots,allow_pickle=False)[:STEPS]
        blank = np.asarray([item[0] for item in items])[schedule[:,96:]]
        if locked_blank is not None and not np.array_equal(locked_blank,blank):
            raise ValueError("blank order differs")
        locked_blank = blank
        torch.manual_seed(SEED)
        # CUDA CTC has no deterministic backward in this Torch runtime.
        torch.use_deterministic_algorithms(True,warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        model = CRNN().cuda()
        model.load_state_dict(torch.load(initial,map_location="cpu",weights_only=True)["model"])
        opt = torch.optim.Adam(model.parameters(),lr=RATE)
        criterion = torch.nn.CTCLoss(blank=BLANK,zero_infinity=True)
        loader = torch.utils.data.DataLoader(torch.utils.data.ConcatDataset(datasets),
                                            batch_sampler=schedule.tolist(),collate_fn=collate)
        loss = run_epoch(model,loader,criterion,opt,"cuda")
        updates = {int(v["step"]) for v in opt.state.values()}
        if updates!={STEPS} or not np.isfinite(loss):
            raise RuntimeError("unexpected update budget")
        folder = args.out/name
        folder.mkdir()
        out = folder/"last.pt"
        torch.save(dict(model=model.state_dict(),seed=SEED,steps=STEPS,lr=RATE,
                        input_sha256=[ds.bound_targets_sha256 for ds in datasets],initial_sha256=expected,
                        plan_sha256=digest(plan_dir/"plan.json"),schedule_sha256=hashlib.sha256(
                            schedule.tobytes()).hexdigest(),source_sha256=digest(Path(__file__)),
                        determinism="warn_only (CUDA CTC backward)",loss=loss),out)
        print(name,STEPS,loss,digest(out),flush=True)


if __name__=="__main__":
    main()
