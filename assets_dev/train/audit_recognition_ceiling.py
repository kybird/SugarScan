"""Locate where the frozen DC238 pipeline loses labeled readings."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from eval_reject_stages import CONF_GATE, MIN_FRAC


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.input.read_bytes()
    rows = json.loads(source)
    scored = [row for row in rows if row["positive"]]
    failed = [row for row in scored if row["stage"] == "detector_gate"]
    pass_detector = len(scored)-len(failed)
    def gate_reasons(row):
        reasons = []
        if row["score"] < CONF_GATE:
            reasons.append("score")
        if row["fraction"] < MIN_FRAC:
            reasons.append("area")
        return "+".join(reasons)
    failures = Counter(gate_reasons(row) for row in failed)
    downstream = Counter((row["outcome"],row["stage"],bool(row["raw_correct"])) for row in scored
                         if row["stage"] != "detector_gate")
    required = math.ceil(.99*len(scored))
    result = dict(source_sha256=hashlib.sha256(source).hexdigest(),positive=len(scored),required_correct=required,
                  detector_pass=pass_detector,required_extra_detector_pass=max(0,required-pass_detector),
                  detector_failures=failures,detector_failure_ids={r["id"]:gate_reasons(r) for r in failed},
                  downstream={"|".join(map(str,k)):n for k,n in sorted(downstream.items())},
                  blocked_raw_correct_ids=[r["id"] for r in scored if r["stage"]=="confidence_gate"
                                           and r["raw_correct"]])
    with args.out.open("x",encoding="utf-8") as output:
        json.dump(result,output,indent=2)
    print(json.dumps({k:v for k,v in result.items() if not k.endswith("_ids")},indent=2))


if __name__ == "__main__":
    main()
