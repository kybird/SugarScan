"""h03(288) 검산 재현 — 중간 8 좌하단 획의 국소 분해 (2026-11-23).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다"(2026-11-23 Codex):
"h03의 입력-획 마스크를 겹쳐 좌하단 켜진 획에서 국소 대비·획 길이 방향 여러
지점의 연결성·꺼진 획 오염을 검산, 행 전체에서 사용한 최솟값이 해당 실패를
놓친 이유를 재현."

행 인증이 쓴 값 = 획 전체 평균 대비(획 px vs 주변 링). 재현 가설: 좌하단
획의 한쪽 끝이 희미해도 전체 평균은 ≥30 을 유지하고, '획 단위 최소'는
획 **내부**의 국소 희미을 보지 못한다 — 지점별 최소 대비가 그 간극을
수치로 드러낸다. 출력: 지점별 대비표·연결 갭·꺼진 획(인접 오프 성분)
픽셀 강도·주석 PNG(원본 크롭+획 마스크 겹침).

사용:
  python -B assets_dev/train/audit_h03_stroke.py \
      --out assets_dev/train/_diag/h03_audit_20261123
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import certify_glyph_masks as cgm

HERE = Path(__file__).resolve().parent
SEED = 2026112319
VALUE = "288"
N_POINTS = 8            # 획 길이 방향 표본 지점 수


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    r = cgm.certify(SEED)
    gray = r.pop("crop_u8")          # 로더 경로 144×96 원본 크롭
    cert = json.loads((HERE / "_diag" / "glyph_mask_cert_v2_20261123" / "cert.json").read_text(encoding="utf-8"))
    row = next(x for x in cert["rows"] if x["seed"] == SEED)

    # 다시 렌더해 획별 마스크 확보(certify 는 마스크를 돌려주지 않음)
    rr = cgm.render_cert(SEED)
    sp = rr["stroke_plane"]
    reg = rr["stroke_registry"]
    quad = np.asarray(rr["quad"], np.float32)
    box = [quad[:, 0].min(), quad[:, 1].min(), quad[:, 0].max(), quad[:, 1].max()]
    x0, y0, x1, y1 = (int(v) for v in box)
    PX0, PY0 = max(0, int(x0 - cgm.PAD)), max(0, int(y0 - cgm.PAD))
    PX1, PY1 = min(rr["panel"].shape[1], int(x1 + cgm.PAD) + 1), min(rr["panel"].shape[0], int(y1 + cgm.PAD) + 1)
    sp_small = cv2.resize(sp[PY0:PY1, PX0:PX1], (cgm.CROP_W, cgm.CROP_H),
                          interpolation=cv2.INTER_NEAREST)
    # 중간 글자(레지스트리 순서=좌→우): 값 '288' 의 index 1 = 중간 '8'
    mid = reg[1]
    assert mid["ch"] == VALUE[1], mid["ch"]
    ids = mid["ids"]

    # 각 획: 바운딕박스로 좌하단 획 식별(세로 획 중 하단·좌측)
    strokes = []
    for sid in ids:
        m = (sp_small == sid)
        ys, xs = np.nonzero(m)
        strokes.append(dict(id=sid, x0=xs.min(), x1=xs.max(), y0=ys.min(), y1=ys.max(),
                            mask=m, px=int(m.sum())))
    digit_x0 = min(s["x0"] for s in strokes)
    digit_x1 = max(s["x1"] for s in strokes)
    digit_y1 = max(s["y1"] for s in strokes)
    vert = [s for s in strokes if (s["y1"] - s["y0"]) > 1.4 * (s["x1"] - s["x0"])]
    low_left = min(vert, key=lambda s: (s["x0"] + s["x1"]) / 2 + (digit_x1 - (s["y0"] + s["y1"]) / 4))
    target = max(vert, key=lambda s: (s["y1"] - s["y0"]) * ((s["x0"] < (digit_x0 + digit_x1) / 2) * 2 - 1)
                 if False else 0)  # 아래 단순화: 좌측 세로획(E) 후보 중 최하단
    e_cands = [s for s in vert if (s["x0"] + s["x1"]) / 2 < (digit_x0 + digit_x1) / 2]
    target = max(e_cands, key=lambda s: s["y1"]) if e_cands else low_left

    # 지점별 국소 대비: 획 길이 방향 N 지점, 창 7×7 — 국소 링(창 밖 13×13−획)
    m = target["mask"].astype(np.uint8)
    ys, xs = np.nonzero(m)
    order = np.argsort(ys)                     # 위→아래 따라가기
    points = []
    for k in range(N_POINTS):
        idx = order[int(k * (len(order) - 1) / (N_POINTS - 1))]
        py, px = ys[idx], xs[idx]
        win = gray[max(0, py - 3):py + 4, max(0, px - 3):px + 4]
        ring_mask = np.zeros_like(m, bool)
        ring_mask[max(0, py - 6):py + 7, max(0, px - 6):px + 7] = True
        ring = gray[ring_mask & ~m.astype(bool)]
        s_px = win[win.shape[0] // 2, win.shape[1] // 2] if win.size else 0
        sep = float(abs(float(s_px) - ring.mean())) if len(ring) else 0.0
        points.append(dict(k=k, y=int(py), x=int(px), gray=float(s_px),
                           ring_mean=round(float(ring.mean()), 1) if len(ring) else None,
                           local_sep=round(sep, 1)))
    # 연결성: 획 길이 방향 밴드별 획 픽셀 존재(빈 밴드=갭)
    band_h = max(1, (target["y1"] - target["y0"] + 1) // 8)
    bands = []
    for b in range(8):
        seg = m[target["y0"] + b * band_h: target["y0"] + (b + 1) * band_h]
        bands.append(bool(seg.any()))
    gaps = [i for i, ok in enumerate(bands) if not ok]
    # 꺼진 획 오염: 글자 bbox 안에서 이 획이 아닌 픽셀(오프 성분)의 최대 강도
    inside = np.zeros_like(m, bool)
    inside[target["y0"]:target["y1"] + 1, target["x0"]:target["x1"] + 1] = True
    off = inside & ~m.astype(bool)
    off_max = int(gray[off].max()) if off.any() else None

    # 주석 PNG: 원본 크롭 + 대상 획(적) + 지점(청)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    vis[m > 0] = (0, 0, 255)
    for p in points:
        cv2.circle(vis, (p["x"], p["y"]), 2, (255, 200, 0), -1)
    cv2.imwrite(str(args.out / "h03_stroke_overlay.png"), vis)

    result = dict(seed=SEED, value=VALUE, target_stroke=dict(
                    id=target["id"], bbox=[int(target["x0"]), int(target["y0"]),
                                           int(target["x1"]), int(target["y1"])],
                    px=target["px"]),
                  stroke_mean_sep_certified=[s["sep"] for s in row["strokes"] if s["id"] == target["id"]],
                  row_min_sep=row["min_sep"],
                  pointwise_local_sep=[p["local_sep"] for p in points],
                  pointwise_min=min(p["local_sep"] for p in points),
                  connectivity_bands=bands, gaps=gaps,
                  off_pixel_max_intensity=off_max,
                  reproduction=("행 최솟값(획 단위)=%.1f — 획 전체 평균 기반이라 "
                                "획 내부 국소 희미을 못 본다. 지점별 최소=%.1f가 간극."
                                % (row["min_sep"], min(p["local_sep"] for p in points))),
                  points=points,
                  overlay=dict(path=str(args.out / "h03_stroke_overlay.png"),
                               sha256=sha256(args.out / "h03_stroke_overlay.png")),
                  hash_bindings=dict(script_sha256=sha256(Path(__file__)),
                                     cert_row_certified=row["certified"]))
    (args.out / "h03_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "points"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
