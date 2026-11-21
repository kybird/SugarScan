"""Independent stored corpus inspection, without rendering, inference or training."""
import argparse
import json
from pathlib import Path

from synth_integrity import validate_corpus


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("corpus")
    ap.add_argument("--image-limit", type=int, default=None,
                    help="decode sorted first N images; omitted means all")
    ap.add_argument("--json", default=None, help="new output file, never overwritten")
    args = ap.parse_args()
    try:
        report = validate_corpus(args.corpus, args.image_limit)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report = {"pass": False, "errors": [f"corpus inspection failed: {exc}"]}
    report["corpus"] = str(Path(args.corpus).resolve())
    report["image_selection"] = "all" if args.image_limit is None else "sorted_prefix"
    result = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json:
        with Path(args.json).open("x", encoding="utf-8") as f:
            f.write(result + "\n")
    print(result)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
