"""39차 — 리뷰 큐 보강: 회복·이탈 사진 표본 (2026-11-25, 추론 없음).

eval_confuse_39.py 가 남긴 행 파일만 읽어 B39 대 A39 의 회복(A 미정답→B 정답)·이탈(A 정답→B 비정답) 사진에서 결정적 무작위
표본을 골라 eval_confuse_39.make_queue 와 같은 판([A39 | B39 | REF] 416 입력·top1 상자)을 만든다. 새 오확정 큐는 평가 본 실행에
이미 있다(queue/). 실촬 픽셀은 판을 그리는 데만 쓰고 학습 입력으로 쓰지 않는다.

사용(assets_dev/train, melotts python -B -u): confuse_review_queue_39.py --eval _diag/confuse_39_eval_b_20261125 --out <새 폴더> [--n 12]
"""
import argparse
import json
import random
from pathlib import Path

import eval_confuse_39 as e39
import score_w_real as sw


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", type=Path, required=True, help="eval_confuse_39.py 출력 폴더")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ev = json.loads((args.eval / "eval39.json").read_text(encoding="utf-8"))
    rows = {a: {r["id"]: r for c in ("datumo", "dc238") for r in e39.jsonl(args.eval / f"rows_{c}_{a}.jsonl")} for a in e39.ARMS}
    photos, _lists, mism, missing = sw.build_lists(json.loads(sw.FREEZE.read_text(encoding="utf-8")), None)
    assert not mism and not missing
    by_id = {p["id"]: p for p in photos}
    rng = random.Random(20261125)
    res = dict(scope="39차 리뷰 큐 보강 — 회복·이탈 표본(추론 없음)", n_per_queue=args.n, eval39_sha256=e39.sha_file(args.eval / "eval39.json"), queues={})
    for tag, key, field in (("recover", "datumo:B39_vs_A39", "recovered_ids"), ("regress", "datumo:B39_vs_A39", "regressed_ids")):
        ids = sorted(set(ev["transitions"][key][field]))
        pick = ids if len(ids) <= args.n else rng.sample(ids, args.n)
        d = out / tag
        d.mkdir()
        res["queues"][tag] = dict(pool=len(ids), picked=sorted(pick), **e39.make_queue(d, pick, rows, by_id))
    (out / "review_queue39.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: dict(pool=v["pool"], n=v["n"], pngs=v["pngs"]) for k, v in res["queues"].items()}, ensure_ascii=False),
          "sha256", e39.sha_file(out / "review_queue39.json"), flush=True)


if __name__ == "__main__":
    main()
