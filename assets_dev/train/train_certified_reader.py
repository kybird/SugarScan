"""Train a scratch reader with the preregistered numeric and blank exposure."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from certified_reader_inputs import digest
from reader_crnn import BLANK, CHARSET, BandCrops, CRNN, collate, run_epoch

SEEDS = (2026112001, 2026112002, 2026112003)
UPDATES = 3800
POSITIVE_SLOTS = 96
BLANK_SLOTS = 32


def schedule(labels, seed):
    numeric = [i for i, label in enumerate(labels) if label]
    blanks = [i for i, label in enumerate(labels) if not label]
    if set("".join(labels)) != set(CHARSET) or not any(len(label) == 3 for label in labels) or not blanks:
        raise ValueError("approved targets must cover all digits, three-digit values and explicit blank")
    positive_rng = random.Random(seed)
    blank_rng = random.Random(seed + 1)
    return np.asarray([
        positive_rng.choices(numeric, k=POSITIVE_SLOTS) + blank_rng.choices(blanks, k=BLANK_SLOTS)
        for _ in range(UPDATES)
    ], dtype=np.int32)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--set", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.set / "adjudication.json").read_text(encoding="utf-8"))
    if manifest.get("split") not in (None, "train"):
        raise ValueError("a validation manifest cannot enter training")
    dataset = BandCrops(args.set)
    if dataset.bound_targets_sha256 is None:
        raise ValueError("the registered reader requires adjudicated synthetic data")
    labels = [label for _, _, label in dataset.items]
    planned = schedule(labels, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    plan_path = args.out / "batches.npy"
    np.save(plan_path, planned, allow_pickle=False)
    source_files = [Path(__file__).with_name(name) for name in (
        "train_certified_reader.py", "reader_crnn.py", "certified_reader_inputs.py", "synth_integrity.py",
    )]
    torch.manual_seed(args.seed)
    model = CRNN()
    initial_hash = hashlib.sha256()
    for name, value in model.state_dict().items():
        initial_hash.update(name.encode())
        initial_hash.update(value.numpy().tobytes())
    config = dict(seed=args.seed, target_sha256=dataset.bound_targets_sha256, schedule_sha256=digest(plan_path),
                  items=[dict(id=name, label=label) for name, _, label in dataset.items],
                  ignored=dataset.skipped, initial_state_sha256=initial_hash.hexdigest(),
                  source_sha256={p.name: digest(p) for p in source_files},
                  updates=UPDATES, numeric_slots=POSITIVE_SLOTS, blank_slots=BLANK_SLOTS,
                  numeric_loss_weight=1., blank_loss_weight=1., optimizer="Adam", schedule="CosineAnnealingLR",
                  lr=.001, torch=torch.__version__, planned_visits=dict(Counter(planned.ravel().astype(str))))
    (args.out / "plan.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Frozen plan:", args.out, len(dataset), "unique inputs", flush=True)
    if args.plan_only:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=UPDATES)
    criterion = torch.nn.CTCLoss(blank=BLANK, zero_infinity=True)
    update_rates = []

    def advance(opt, _args, _kwargs):
        if opt is optimizer:
            update_rates.append(opt.param_groups[0]["lr"])
            scheduler.step()

    hook = register_optimizer_step_post_hook(advance)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=planned.tolist(), collate_fn=collate)
    try:
        loss = run_epoch(model, loader, criterion, optimizer, device)
    finally:
        hook.remove()
    if len(update_rates) != UPDATES or not np.isfinite(loss):
        raise RuntimeError("training did not finish the registered finite update budget")
    checkpoint = args.out / "last.pt"
    torch.save(dict(model=model.state_dict(), opt=optimizer.state_dict(), sched=scheduler.state_dict(),
                    config=config, device=device, loss=loss, executed_learning_rates=update_rates), checkpoint)
    print("Final checkpoint:", checkpoint, digest(checkpoint))


if __name__ == "__main__":
    main()
