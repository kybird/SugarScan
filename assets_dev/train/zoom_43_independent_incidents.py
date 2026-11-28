"""43차 — 전이 행의 독립 사건 수 (2026-11-26, 읽기 전용). Codex 2026-11-26 01:31:
"DC238 283→28 두 행은 같은 파일/동일 B reader_input SHA 쌍으로 보인다. frozen 전체 분모에는 두 행을 두고 원본 파일 SHA·dHash 성분을
대조한 독립 사건 수를 별도로 보고."

분모(2,507·238)는 동결 목록 그대로 두고, 전이 묶음마다 행 수·서로 다른 원본 파일 SHA 수·서로 다른 dHash8 연결 성분 수·같은 파일 묶음을 적는다.
사용(assets_dev/train, melotts python -B -u): zoom_43_independent_incidents.py --eval _diag/zoom_43_eval_20261126 --out <json 경로>
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--freeze", type=Path, default=Path(__file__).resolve().parent / "_diag" / "real_photo_groups_freeze_20261122_v2" / "groups_freeze.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ev = json.loads((args.eval / "eval43.json").read_text(encoding="utf-8"))
    fz = {r["id"]: r for r in json.loads(args.freeze.read_text(encoding="utf-8"))["rows"]}
    res = dict(scope="43차 — 전이 행의 독립 사건 수(원본 파일 SHA·dHash8 성분). 분모는 동결 목록 그대로", corpus={},
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), eval43_json_sha256=sha_file(args.eval / "eval43.json"), freeze_sha256=sha_file(args.freeze)))

    def group(ids):
        shas, dh = Counter(fz[i]["sha256"] for i in ids), Counter(fz[i]["dhash8_component"] for i in ids)
        dup = {s: [i for i in ids if fz[i]["sha256"] == s] for s, n in shas.items() if n > 1}
        return dict(n_rows=len(ids), n_distinct_file_sha256=len(shas), n_distinct_dhash8_component=len(dh), same_file_groups=dup)

    for cname, c in (("datumo", "datumo"), ("dc238_positive", "dc238")):
        t = ev["transitions"][f"{cname}:Z43B_vs_REF"]
        d = {}
        for k in ("new_wrong_ids", "regressed_ids", "recovered_ids", "resolved_wrong_ids"):
            g = group(t[k])
            src = {r["id"]: r for r in (json.loads(l) for l in (args.eval / f"rows_{c}_{'Z43B' if k in ('new_wrong_ids', 'recovered_ids') else 'REF'}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
            g["n_distinct_reader_input_sha256"] = len({src[i]["reader_input_sha256"] for i in t[k]})
            g["reader_input_sha256_by_id"] = {i: src[i]["reader_input_sha256"][:16] for i in t[k]} if t[k] else {}
            d[k] = g
        res["corpus"][cname] = d
        for k, g in d.items():
            print(f"{cname} {k}: rows {g['n_rows']} · distinct file sha256 {g['n_distinct_file_sha256']} · distinct dhash8 component {g['n_distinct_dhash8_component']} · distinct reader input sha256 {g['n_distinct_reader_input_sha256']}"
                  + (f" · same-file groups {[[i[-22:] for i in v] for v in g['same_file_groups'].values()]}" if g["same_file_groups"] else ""))
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("out", args.out, sha_file(args.out)[:16])


if __name__ == "__main__":
    main()
