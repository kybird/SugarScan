"""75차 기하 조사 보강 — 대조 C 가 리더 입력 크롭(72차 저장 범위) 안에 실제로 보이는 비율 분포(봉인 전, 추론 0·판독값 0).
스모크 빌드에서 C 위치는 있지만 그림자가 크롭 밖이라 C 입력 = A 입력(변화 0px)인 장면이 있었다 — 그런 장면은 대조가 아니다.
C 지지집합 가운데 크롭 범위 안에 드는 면적 비율로 적격 하한을 정하기 위한 자료.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_cvisible75.py
출력 _diag/shadow_effect75_20261129/survey_c_visible/cvisible75.json
"""
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import certify_glyph_masks as cgm
import shadow_pairs75 as sp
import wide_lcd_pool_72 as wp
import wide_lcd_pool_74 as w74

D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
OUT = HERE / "_diag" / "shadow_effect75_20261129" / "survey_c_visible"
T0 = time.perf_counter()
q = lambda v: ({k: round(float(x), 4) for k, x in zip(("min", "p5", "p50", "p95", "max"), np.quantile(v, [0, .05, .5, .95, 1]))} if len(v) else None)


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} 이 이미 있다 — 덮어쓰지 않는다.")
    cv2.setNumThreads(1)
    cgm.SCENE = "device"
    rows = [r for r in json.loads((D72 / "pool" / "wide_pool.json").read_text(encoding="utf-8"))["rows"] if r["split"] == "val"]
    out = []
    for r in rows:
        o = cgm.render_cert(r["seed"])
        gray = np.ascontiguousarray(o["panel"])
        geo = sp.b_geometry(o)
        if geo is None:
            continue
        glass = sp.glass_mask(gray.shape, o["glass_quad"])
        rects = sp.element_rects_frame(o)
        soft_b = sp.rect_soft(gray.shape, geo["cx"], geo["cy"], geo["L"], geo["wdt"], geo["t"], ang=geo["angle"])
        c = sp.place_c(soft_b, glass, sp.exclusion_mask(o, rects), geo["e"], geo["n"])
        if c is None:
            continue
        soft_c = sp.shift_soft(soft_b, c[0], c[1])
        sup, core = soft_c > 0, soft_c >= sp.CORE_FRAC * sp.K_DEPTH
        PX0, PY0, PX1, PY1 = r["range"]
        inbox = np.zeros(gray.shape, bool)
        inbox[PY0:PY1, PX0:PX1] = True
        chg_c = (sp.apply_soft(gray, soft_c) != gray).astype(np.uint8)
        _, n256, _ = sp.changed_confined(chg_c, sup.astype(np.uint8), r["range"], (wp.H_IN, wp.W_IN))
        _, n384, _ = sp.changed_confined(chg_c, sup.astype(np.uint8), r["range"], (w74.H74, w74.W74))
        out.append(dict(i=r["i"], zone=c[2], sup_in=float((sup & inbox).sum() / sup.sum()), core_in=float((core & inbox).sum() / core.sum()),
                        mass_in=float(soft_c[inbox].sum() / soft_c.sum()), changed_px_256=n256, changed_px_384=n384))
    summ = dict(n_c_found=len(out), zone=dict(Counter(x["zone"] for x in out)), sup_in=q([x["sup_in"] for x in out]), core_in=q([x["core_in"] for x in out]),
                mass_in=q([x["mass_in"] for x in out]))
    for key in ("sup_in", "core_in", "mass_in"):
        summ[f"n_ge_{key}"] = {str(t): sum(1 for x in out if x[key] >= t) for t in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)}
    summ["n_changed_px_gt0"] = dict(s256=sum(1 for x in out if x["changed_px_256"] > 0), s384=sum(1 for x in out if x["changed_px_384"] > 0))
    summ["zone_by_core_in_ge_0_5"] = dict(Counter(x["zone"] for x in out if x["core_in"] >= 0.5))
    summ["seconds"] = round(time.perf_counter() - T0, 1)
    OUT.mkdir(parents=True)
    (OUT / "cvisible75.json").write_text(json.dumps(dict(scope="75차 C 크롭 안 보이는 비율(봉인 전, 추론 0)", summary=summ, rows=out), ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
