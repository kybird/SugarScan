"""38차 — 기본 경로 불변 확인 (2026-11-25, 학습·평가 없음).

confuse 주입구를 넣은 synth_panel.py 로 confuse 옵션 **없이** 풀 장면을 다시 렌더했을 때 회색 패널 SHA 가
pool.json 의 기록(`gray_sha256`)과 장별 일치하는지 전수로 확인한다 — 38차 축이 기존 생성 결과를 바꾸지
않았다는 관문이다. 어긋난 장면은 숨기지 않고 목록으로 남긴다.

사용(assets_dev/train, melotts python -B -u): confuse_base_check_38.py --pool _diag/scale_pool_20261123 --out <새 폴더>
    [--limit N]
"""
import argparse
import json
from pathlib import Path
import time

from collections import Counter

import confuse_pairs_38 as c38


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 앞 N장만")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    pool = json.loads((args.pool.resolve() / "pool.json").read_text(encoding="utf-8"))
    rows = pool["rows"][:args.limit] if args.limit else pool["rows"]
    bad = []
    for n, r in enumerate(rows, 1):
        o, res = c38.render(r["seed"])
        h = c38.sha(o["panel"])
        if res is not None or h != r["gray_sha256"]:
            bad.append(dict(i=r["i"], seed=r["seed"], split=r["split"], profile=r["profile"], got=h, want=r["gray_sha256"]))
        if n % 300 == 0:
            print(f"check {n}/{len(rows)} {round(time.perf_counter() - t0, 1)}s bad {len(bad)}", flush=True)
    res = dict(scope="38차 기본 경로 불변 확인(confuse 옵션 없는 렌더의 회색 패널 SHA = pool.json 기록)", n=len(rows),
               ok=len(rows) - len(bad), by_split=dict(Counter(r["split"] for r in rows)), bad=bad,
               hash_bindings=dict(synth_panel_sha256=c38.sha_file(c38.HERE / "synth_panel.py"),
                                  confuse_axis_38_sha256=c38.sha_file(c38.HERE / "confuse_axis_38.py"),
                                  confuse_pairs_38_sha256=c38.sha_file(c38.HERE / "confuse_pairs_38.py"),
                                  script_sha256=c38.sha_file(Path(__file__)),
                                  pool_json_sha256=c38.sha_file(args.pool / "pool.json")),
               seconds=round(time.perf_counter() - t0, 1))
    c38.write_json(out / "base_invariance.json", res)
    print(json.dumps(dict(n=res["n"], ok=res["ok"], by_split=res["by_split"], bad=len(bad), seconds=res["seconds"]),
                     ensure_ascii=False), flush=True)
    print("sha256", c38.sha_file(out / "base_invariance.json"), flush=True)


if __name__ == "__main__":
    main()
