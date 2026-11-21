"""Freeze photo IDs, paired outcomes and pre-existing difficulty annotations.

Consumes a diagnose_transferred_stacks run. No inference or target relabeling.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = HERE / "dc238_labels.jsonl"
IMAGES = HERE.parent / "upstream/datacluster-glucometer-ocr/glucometer_images"
DEVICES = HERE / "device_labels.jsonl"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def index(rows):
    result = {r["id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate image ID")
    return result


def outcome(row, value):
    if value is None:
        return "unlabeled_confirmed" if row["stage"] == "confirmed" else "unlabeled_unconfirmed"
    if row["stage"] != "confirmed":
        return "unconfirmed"
    return "correct" if row["value"] == value else "wrong"


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run(source, out):
    lock_file = source / "baseline-lock.json"
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    truth = index(json_rows(LABELS))
    device = index(json_rows(DEVICES))
    if sha(LABELS) != lock["labels_sha256"]:
        raise ValueError("labels differ from the inference run")
    photos = {}
    for stem, im in sorted(lock["images"].items()):
        cid = "datacluster/" + stem
        row = truth[cid]
        path = IMAGES / (stem + ".jpg")
        if sha(path) != im["file_sha256"]:
            raise ValueError(f"photo changed: {cid}")
        if (row["source"], row["value"] is None) not in (("human", False), ("skipped", True)):
            raise ValueError(f"unsupported annotation: {cid}")
        identity = device.get(cid, {})
        known_device = [identity.get(k, "").strip() for k in ("brand", "model", "variant")]
        photos[stem] = dict(id=cid, image_sha256=im["file_sha256"], source=row["source"],
                            gt=row["value"], device=" ".join(filter(None, known_device)) or "unknown",
                            human_tags=[k for k in ("rot90", "rot45", "faint") if row.get(k) is True])
    if len(photos) != len(truth):
        raise ValueError("inference run has incomplete photo coverage")
    out.mkdir(parents=True, exist_ok=False)
    base_path = source / "B640__B_best.json"
    base = index(json.loads(base_path.read_text(encoding="utf-8")))
    write(out / "photo-lock.json", dict(labels_sha256=sha(LABELS), device_labels_sha256=sha(DEVICES),
          baseline_lock_sha256=sha(lock_file), baseline_predictions_sha256=sha(base_path),
          thresholds=lock["thresholds"], photos=list(photos.values())))
    matrix = json.loads((source / "summary.json").read_text(encoding="utf-8"))["matrix"]
    summaries = {}
    for spec in matrix:
        name = spec["detector"] + "__" + spec["reader"]
        path = source / (name + ".json")
        candidate = index(json.loads(path.read_text(encoding="utf-8")))
        if not photos.keys() == candidate.keys() == base.keys():
            raise ValueError(f"ID mismatch: {name}")
        counts, stages, transitions = defaultdict(Counter), defaultdict(Counter), []
        for stem, photo in photos.items():
            a, b = base[stem], candidate[stem]
            if any(r["gt"] != photo["gt"] or r["positive"] != (photo["source"] == "human") for r in (a, b)):
                raise ValueError(f"target mismatch: {stem}")
            before, after = (outcome(r, photo["gt"]) for r in (a, b))
            strata = ["all", "device/" + photo["device"]]
            if photo["source"] == "human":
                strata += ["value_label"] + ["tag/" + k for k in (photo["human_tags"] or ["untagged"])]
            else:
                strata += ["skipped"]
            for group in strata:
                counts[group][after] += 1
                stages[group][b["stage"]] += 1
            if (before, a["stage"], a["text"]) != (after, b["stage"], b["text"]):
                transitions.append(dict(id=photo["id"], device=photo["device"], tags=photo["human_tags"],
                                        gt=photo["gt"], before=before, after=after,
                                        stages=[a["stage"], b["stage"]], texts=[a["text"], b["text"]]))
        write(out / (name + ".json"), dict(input_sha256=sha(path), counts=counts, stages=stages,
                                          paired_changes=transitions))
        summaries[name] = counts
    write(out / "summary.json", summaries)
    print(json.dumps(summaries["B640__B_best"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.run, args.out)
