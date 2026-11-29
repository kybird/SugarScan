"""75차 부속 검사 — 같은 원본 범위를 256×160 과 384×240 로 읽을 때 글자 픽셀 수와 화면 내 비율 (§74 설명 정정의 근거, 2026-11-29).
72차·74차 저장 획 마스크(wide_inputs.npz·wide_inputs74.npz, 보호 280)의 혈당 획 세로 폭을 입력 픽셀과 입력 높이 대비 비율로 각각 잰다.
추론·학습 0. 사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u glyph_scale_check75.py
출력 _diag/shadow_effect75_20261129/survey_glyph_scale/glyph_scale75.json
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
D74 = HERE / "_diag" / "wide_lcd_resolution74_20261128"
OUT = HERE / "_diag" / "shadow_effect75_20261129" / "survey_glyph_scale"
q = lambda v: {k: round(float(x), 4) for k, x in zip(("min", "p5", "p50", "p95", "max"), np.quantile(v, [0, .05, .5, .95, 1]))}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} 이 이미 있다 — 덮어쓰지 않는다.")
    T0 = time.perf_counter()
    z72, z74 = np.load(D72 / "pool" / "wide_inputs.npz"), np.load(D74 / "pool" / "wide_inputs74.npz")
    m72, m74, idx = z72["masks"], z74["masks"], z72["idx"]                    # NpzFile 멤버는 1회만 읽는다
    assert np.array_equal(idx, z74["idx"])
    w = json.loads((D72 / "pool" / "wide_pool.json").read_text(encoding="utf-8"))["rows"]
    rows = []
    for k, i in enumerate(idx):
        if w[int(i)]["split"] != "val":
            continue
        ys, xs = np.nonzero(m72[k])
        ys2, xs2 = np.nonzero(m74[k])
        h1, w1 = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
        h2, w2 = int(ys2.max() - ys2.min() + 1), int(xs2.max() - xs2.min() + 1)
        rows.append(dict(i=int(i), h256=h1, w256=w1, h384=h2, w384=w2, height_px_ratio=h2 / h1, width_px_ratio=w2 / w1,
                         in_frame_h_256=h1 / 160, in_frame_h_384=h2 / 240, in_frame_w_256=w1 / 256, in_frame_w_384=w2 / 384,
                         in_frame_h_ratio=(h2 / 240) / (h1 / 160), in_frame_w_ratio=(w2 / 384) / (w1 / 256)))
    assert len(rows) == 280
    summ = dict(n=len(rows), glyph_height_px_256=q([r["h256"] for r in rows]), glyph_height_px_384=q([r["h384"] for r in rows]),
                height_px_ratio_384_over_256=q([r["height_px_ratio"] for r in rows]), width_px_ratio_384_over_256=q([r["width_px_ratio"] for r in rows]),
                in_frame_h_ratio_384_over_256=q([r["in_frame_h_ratio"] for r in rows]), in_frame_w_ratio_384_over_256=q([r["in_frame_w_ratio"] for r in rows]),
                note="같은 픽셀 범위·같은 resize 방식: 글자 픽셀 수는 1.5배(면적 2.25배), 입력 높이·너비에서 차지하는 비율은 그대로(비율의 비 ≈ 1)")
    OUT.mkdir(parents=True)
    (OUT / "glyph_scale75.json").write_text(json.dumps(dict(scope="75차 부속 — 256·384 같은 범위의 글자 픽셀 수·화면 내 비율", summary=summ, rows=rows,
                                                        hash_bindings=dict(script_sha256=sha(Path(__file__)), wide_inputs_npz_72=sha(D72 / "pool" / "wide_inputs.npz"),
                                                                          wide_inputs74_npz=sha(D74 / "pool" / "wide_inputs74.npz")), seconds=round(time.perf_counter() - T0, 1)),
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
