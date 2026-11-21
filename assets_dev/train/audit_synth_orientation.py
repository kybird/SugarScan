"""Read transformed LCD top-edge angles from transferred positive manifests."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def audit(root):
    manifest = root / "manifest.jsonl"
    bins = Counter()
    extreme = None
    ids = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["scene_kind"] != "positive":
            continue
        if row["id"] in ids:
            raise ValueError(f"duplicate positive: {row['id']}")
        ids.add(row["id"])
        (x0, y0), (x1, y1), _, _ = row["glass_quad"]
        if (x0, y0) == (x1, y1):
            raise ValueError(f"degenerate top edge: {row['id']}")
        angle = math.degrees(math.atan2(y1-y0, x1-x0))
        absolute = abs(angle)
        if not math.isfinite(angle):
            raise ValueError(row["id"])
        label = next((f"lt{limit}" for limit in (30, 60, 75, 105) if absolute < limit), "ge105")
        bins[label] += 1
        if extreme is None or absolute > abs(extreme["degrees"]):
            extreme = dict(id=row["id"], degrees=angle)
    if not ids:
        raise ValueError(f"no positives: {root}")
    return dict(n=len(ids), counts=bins, extreme=extreme,
                manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("corpora", type=Path, nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    result = {str(path): audit(path) for path in args.corpora}
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result, indent=2))
