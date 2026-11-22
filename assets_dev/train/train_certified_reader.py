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
from reader_crnn import BLANK, CHARSET, BandCrops, CRNN, collate, evaluate, run_epoch

SEEDS = (2026112001, 2026112002, 2026112003)
UPDATES = 3800
POSITIVE_SLOTS = 96
BLANK_SLOTS = 32


def schedule(labels, seed):
    numeric = [i for i, label in enumerate(labels) if label]
    blanks = [i for i, label in enumerate(labels) if not label]
    if any(not (10 <= int(labels[i]) <= 600 and labels[i] == str(int(labels[i]))) for i in numeric):
        raise ValueError("registered reader expects an integer glucose label from 10 to 600")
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
    parser.add_argument("--additional-set", type=Path, action="append", default=[],
                        help="verified training-only bound tensors")
    parser.add_argument("--validation-set", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.set / "adjudication.json").read_text(encoding="utf-8"))
    if manifest.get("split") not in (None, "train"):
        raise ValueError("a validation manifest cannot enter training")
    primary = BandCrops(args.set)
    validation = BandCrops(args.validation_set)
    if primary.bound_targets_sha256 is None or validation.bound_targets_sha256 is None:
        raise ValueError("the registered reader requires adjudicated synthetic data")
    validation_manifest = json.loads((args.validation_set / "adjudication.json").read_text(encoding="utf-8"))
    if validation_manifest.get("split") != "val" or manifest.get("upstream_adjudication_sha256") != (
            validation_manifest.get("upstream_adjudication_sha256")):
        raise ValueError("training and validation must come from the same frozen split")
    training = [primary]
    for path in args.additional_set:
        report = json.loads((path/"adjudication.json").read_text(encoding="utf-8"))
        if report.get("split") != "train":
            raise ValueError(f"additional bound set must be training-only: {path}")
        extra = BandCrops(path)
        if extra.bound_targets_sha256 is None:
            raise ValueError(f"unbound training inputs: {path}")
        training.append(extra)
    items = [item for source in training for item in source.items]
    training_names = {item[0] for item in items}
    if len(items) != len(training_names):
        raise ValueError("training IDs overlap across bound sources")
    if training_names.intersection(item[0] for item in validation.items):
        raise ValueError("validation IDs overlap training")
    dataset = torch.utils.data.ConcatDataset(training)
    labels = [label for _, _, label in items]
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
    config = dict(seed=args.seed, target_sha256=primary.bound_targets_sha256, schedule_sha256=digest(plan_path),
                  validation_sha256=validation.bound_targets_sha256,
                  items=[dict(id=name,label=label,source=str(source.root))
                         for source in training for name,_,label in source.items],
                  additional_target_sha256={str(source.root):source.bound_targets_sha256 for source in training[1:]},
                  ignored=sum(source.skipped for source in training), initial_state_sha256=initial_hash.hexdigest(),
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
            if len(update_rates) % 250 == 0 or len(update_rates) == UPDATES:
                print(f"Reader update {len(update_rates)}/{UPDATES}", flush=True)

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
    validation_loader = torch.utils.data.DataLoader(validation, batch_size=32, collate_fn=collate)
    exact, count = evaluate(model, validation_loader, device, dump=True)
    result = dict(exact=exact, n=count, checkpoint_sha256=digest(checkpoint),
                  validation_sha256=validation.bound_targets_sha256)
    (args.out / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Frozen validation:", json.dumps(result))


if __name__ == "__main__":
    main()
