"""38차 — rows 수준의 GT 밴드 안 차이 예외 장면 자리 진단 (2026-11-25, 학습·평가 없음).

pairs38.json 의 violations 중 GT 밴드 안에서 A/B 차이가 0 이 아닌 장면을 다시 렌더해, 살아남은 시간·날짜 줄마다
그 줄 자체의 탐침 값(GT 밴드 상자 접촉 픽셀 수·혈당 숫자 획 픽셀 겹침 수 — 몸체 좌표, 잉크 +2px)과 캔버스 좌표의
밴드 안 차이 픽셀 수를 나란히 남긴다. 몸체 좌표에서는 닿지 않는데 워프·반올림 뒤 다각형이 밴드 가장자리에서
겹치는 경우를 다른 침범과 분간하는 자이다. 실제 사진은 쓰지 않는다.

사용(assets_dev/train, melotts python -B -u): confuse_edge_38.py --pairs _diag/confuse_38b_20261125/pairs38.json
    --pool _diag/scale_pool_20261123 --out <새 폴더>
"""
import argparse
import json
from pathlib import Path
import time

import confuse_pairs_38 as c38


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=Path, required=True, help="confuse_pairs_38.py 산출 pairs38.json")
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    pair = json.loads(args.pairs.resolve().read_text(encoding="utf-8"))
    pool = json.loads((args.pool.resolve() / "pool.json").read_text(encoding="utf-8"))
    by_seed = {r["seed"]: r for r in pool["rows"]}
    res = []
    for name, s in pair["scan"].items():
        for v in s["violations"]:
            if not v.get("diff_in_band"):
                continue
            r = by_seed[v["seed"]]
            spec = dict(s["spec"], arm="digits")
            A, _ra = c38.render(r["seed"], dict(spec, arm="pattern"))
            B, rb = c38.render(r["seed"], spec)
            vc, _ = c38.verify(A, B, rb)
            res.append(dict(level=name, seed=r["seed"], split=r["split"], profile=r["profile"], tilt_deg=round(vc["tilt_deg"], 1),
                            diff_in_band=vc["canvas"]["diff_in_band"], region_band_overlap_px=vc["canvas"]["region_band_overlap_px"],
                            diff_in_glyph=vc["canvas"]["diff_in_glyph"],
                            rows=[dict(kind=a["kind"], text=a["text"], gt_touch_px=a["gt_touch_px"], glyph_hit_px=a["glyph_hit_px"],
                                       rect_body=a["rect_body"]) for a in rb["aux"] if a.get("region_row") and not a.get("skip")],
                            skipped=[dict(kind=a["kind"], text=a["text"], gt_touch_px=a.get("gt_touch_px"), glyph_hit_px=a.get("glyph_hit_px"))
                                     for a in rb["aux"] if a.get("region_row") and a.get("skip")]))
    doc = dict(scope="38차 rows 수준 GT 밴드 안 차이 예외 장면 자리 진단", n=len(res), rows=res,
               hash_bindings=dict(pairs38_sha256=c38.sha_file(args.pairs), pool_json_sha256=c38.sha_file(args.pool / "pool.json"),
                                  synth_panel_sha256=c38.sha_file(c38.HERE / "synth_panel.py"),
                                  confuse_axis_38_sha256=c38.sha_file(c38.HERE / "confuse_axis_38.py"),
                                  confuse_pairs_38_sha256=c38.sha_file(c38.HERE / "confuse_pairs_38.py"),
                                  script_sha256=c38.sha_file(Path(__file__))),
               seconds=round(time.perf_counter() - t0, 1))
    c38.write_json(out / "edge38.json", doc)
    print(json.dumps(dict(n=len(res), rows=[dict(level=x["level"], seed=x["seed"], diff_in_band=x["diff_in_band"], overlap=x["region_band_overlap_px"],
                                                 rows=[(y["kind"], y["gt_touch_px"], y["glyph_hit_px"]) for y in x["rows"]]) for x in res]),
                     ensure_ascii=False), flush=True)
    print("sha256", c38.sha_file(out / "edge38.json"), flush=True)


if __name__ == "__main__":
    main()
