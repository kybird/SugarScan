"""17차 "26장" 과 18차 "21장" — DC238 "합성 최솟값 미만" 후보의 정의 대조 (2026-11-24, 19차).

Codex 2026-11-24 20:41: "26(17차 축정렬 폭) 대 21(18차 외관 측정 파이프라인) 후보의 ID 교집합·필드·
실패 n 을 대조해 같은 정의이면 왜 5장 빠졌는지, 다르면 별개라고 명시."

두 수는 같은 207장(DC238 값 양성)을 다른 폭으로 센 것이다. 이 스크립트는 두 행 파일을 ID 로 맞춰
교집합·여집합과 장면별 두 폭·기울기·측정 깃발을 남긴다. 실촬 99% 분모는 바꾸지 않는다(둘 다 DC238 207
안의 층일 뿐이다). 새로 재지 않는다.

사용(assets_dev/train, melotts):
  python -B reconcile_small_band_counts.py --geom _diag/digit_centre_geometry_20261124 \\
      --appr _diag/digit_appearance_20261124_v4 --out _diag/reconcile_small_band_<날짜>/reconcile.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm_geom(i):
    return i.replace(" ", "_")


def norm_appr(k):
    return k.split("~", 1)[1].replace(" ", "_") if "~" in k else k


def q(v):
    v = np.asarray(v, np.float64)
    return dict(n=int(len(v)), min=round(float(v.min()), 2), p50=round(float(np.median(v)), 2), max=round(float(v.max()), 2)) if len(v) else dict(n=0)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--geom", type=Path, required=True, help="recompute_digit_centre_geometry.py 출력 폴더")
    ap.add_argument("--appr", type=Path, required=True, help="measure_digit_appearance.py 출력 폴더")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise FileExistsError(f"already exists: {a.out}")
    g = {norm_geom(r["id"]): r for r in rows(a.geom / "rows.jsonl") if r["corpus"] == "dc238"}
    b = {norm_appr(r["key"]): r for r in rows(a.appr / "rows.jsonl") if r["corpus"] == "dc238" and r["scale"] == "lb"}
    assert set(g) == set(b), (len(g), len(b), len(set(g) ^ set(b)))
    thr = json.loads((a.geom / "digit_centre_geometry.json").read_text(encoding="utf-8"))["synth_min_w"]
    A = {i for i, r in g.items() if r["below_synth_min"]}
    B = {i for i, r in b.items() if r["below_synth_min"]}

    def row(i):
        return dict(id=g[i]["id"], aabb_w=round(g[i]["w"], 2), rect_w=b[i]["rect_w"], rect_h=b[i]["rect_h"], angle=round(g[i]["angle"], 1),
                    pose=g[i]["pose"], ruler_fail=bool(b[i]["fail"]), flags=list(b[i]["flags"]))
    gap = [g[i]["w"] - b[i]["rect_w"] for i in g if b[i]["rect_w"] is not None]
    sideways = lambda S: sum(1 for i in S if abs(abs(g[i]["angle"]) - 90.0) < 0.5)      # 기울기 부호는 방향일 뿐이다
    res = dict(
        scope="DC238 값 양성 중 '합성 숫자 줄 폭 최솟값 미만' 후보 — 17차 AABB 폭과 18차 rectified 긴 변의 정의 대조",
        threshold_px=thr,
        definition_17="recompute_digit_centre_geometry.py: 사람 밴드 쿼드의 416 letterbox 축정렬 상자 x 폭(box[2]−box[0]) < synth_min_w",
        definition_18="measure_digit_appearance.py: 사람 쿼드를 긴 변이 가로가 되게 정류한 그림의 폭 rect_w(= round(긴 변)+1, 416 축척) < SYNTH_MIN_W",
        n_dc238=len(g), n_17=len(A), n_18=len(B), intersection=len(A & B), only_17=len(A - B), only_18=len(B - A),
        sideways_90_in_17=sideways(A), sideways_90_in_18=sideways(B), sideways_90_in_only_17=sideways(A - B),
        ruler_fail_in_17=sum(bool(b[i]["fail"]) for i in A), ruler_fail_in_18=sum(bool(b[i]["fail"]) for i in B),
        aabb_w_minus_rect_w=q(gap), rect_w_gt_aabb_w_all=bool(all(x < -0.5 for x in gap)),
        only_17_rows=[row(i) for i in sorted(A - B, key=lambda i: g[i]["w"])], only_18_rows=[row(i) for i in sorted(B - A)],
        members=[row(i) for i in sorted(A | B, key=lambda i: g[i]["w"])],
        inputs=dict(geom_rows_sha256=hashlib.sha256((a.geom / "rows.jsonl").read_bytes()).hexdigest(),
                    appr_rows_sha256=hashlib.sha256((a.appr / "rows.jsonl").read_bytes()).hexdigest()),
        denominator_note="실촬 99% 분모 변경 없음 — 두 집합 모두 DC238 207장 안의 층이다.")
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in res if not k.endswith("_rows") and k != "members"}, ensure_ascii=False))
    print("only_17:", [(r["aabb_w"], r["rect_w"], r["angle"]) for r in res["only_17_rows"]])
    print("out_sha256", hashlib.sha256(a.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
