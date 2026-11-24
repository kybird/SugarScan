"""숫자 줄 중심·크기를 코퍼스쪼 갈라 같은 416 letterbox 좌표로 다시 잰다 (2026-11-24, 18차 A, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-24 17:19 판정:
"가로형 993/1865는 가로 layout 비중이며 '993장 모두 x≤0.40' 주장 금지. Datumo에서 x≤0.40 실제 n, DC238에서
실제 n, 화면 중심과 값 밴드 중심을 같은 416 letterbox 좌표로 각각 다시 계산하고 기기 자세(콘텐츠 가로/세로),
원본 프레임 종횡비, 숫자 중심, 값 크기를 분리. 현재 p5만으로 실촬 '거의 없음'을 단정하지 않는다."

측정 단위는 전부 **모델 입력과 같은 letterbox 416 좌표**다(train_band.letterbox 의 정방향 매핑
lb = orig·r + (dx,dy)). 사람 밴드 쿼드는 EXIF 적용 표시 프레임 좌표다(16차 확인).

- 숫자 중심: 사람 밴드 쿼드(실촬)·숫자 줄 쿼드 외접 상자(합성)의 중심 cx, cy. 화면 중심(0.5, 0.5) 과의 차이도 같이.
- 기기 자세(콘텐츠 가로/세로): 사람 밴드 쿼드 네 점의 주축(긴 변) 각도. |각|≤30° upright · 30~60° tilted ·
  ≥60° sideways. 쿼드가 거의 정사각이면(주축/단축 비 < 1.05) 주축 방향을 못 믿으니 undetermined 로 둔다.
- 원본 프레임 종횡비: 원본 센서 raw_w/raw_h 와 EXIF 표시 disp_w/disp_h 를 세로(≤0.85)·거의 정사각·가로(>1.15)로.
- 값 크기: 밴드 폭·높이 px, 폭층(<60·60~90·90~120·≥120), 합성 최솟값 미만 여부.

IoU·모델 점수는 읽지 않는다 — 사례를 모델 결과로 고르지 않는다(Codex 17:19).

사용(assets_dev/train, melotts):
  python -B -u recompute_digit_centre_geometry.py --run _diag/w_real_score_20261124 --out _diag/digit_centre_geometry_<날짜>
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FREEZE = HERE / "_diag" / "real_photo_groups_freeze_20261122_v2" / "groups_freeze.json"
BAND = HERE / "band_boxes.jsonl"
DC_LABELS = HERE / "dc238_labels.jsonl"
POOL = HERE / "_diag" / "scale_pool_20261123" / "pool.json"
IN_SIZE = 416
BUDGET = 4000                      # 행 파일은 표시 프레임 크기·EXIF·값만 쓴다(예측 열은 읽지 않음)
X_CUTS = (0.35, 0.40, 0.45)
WIDTH_BINS = (0, 60, 90, 120, 10 ** 9)
WIDE_PROFILES = ("onetouch_ultramini", "wide_unknown")   # 17차 measure_synth_aux_rows.by_profile.wide 와 같다
SYNTH_MIN_W = 62.735               # 17차 real_cut_causes.digit_row_geometry.synthetic_pool_1865.w.min


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path, bom=False):
    raw = Path(path).read_bytes()
    return [json.loads(l) for l in (raw.decode("utf-8-sig") if bom else raw.decode("utf-8")).splitlines() if l.strip()]


def to_letterbox_pts(pts, W, H):
    r = min(IN_SIZE / H, IN_SIZE / W)
    nh, nw = int(round(H * r)), int(round(W * r))
    dy, dx = (IN_SIZE - nh) // 2, (IN_SIZE - nw) // 2
    return np.asarray(pts, np.float64) * r + np.float64([dx, dy])


def aabb(p):
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def pose(pts=None):
    """콘텐츠 자세 — 사람 밴드 쿼드 네 점의 주축(긴 변 = 숫자 줄 방향) 각도.
    upright(|각|≤30°) · tilted(30~60°) · sideways(≥60°). 쿼드가 거의 정사각(주축/단축 비 < 1.05)이면 주축 방향을
    못 믿는다 → undetermined. 합성(렌더)은 포즈가 없다."""
    if pts is None:
        return dict(pose="n/a(render)", angle=None, elongation=None, low_elong=False)
    c = pts - pts.mean(axis=0)
    _u, s, vt = np.linalg.svd(c, full_matrices=False)
    angle = float(np.degrees(np.arctan2(vt[0][1], vt[0][0])))
    angle = angle + 180.0 if angle <= -90 else (angle - 180.0 if angle > 90 else angle)
    elong = float(s[0] / s[1]) if s[1] > 1e-9 else 999.0
    low = elong < 1.05
    return dict(pose=("undetermined" if low else "upright" if abs(angle) <= 30 else "tilted" if abs(angle) < 60 else "sideways"),
                angle=round(angle, 1), elongation=round(min(elong, 999.0), 3), low_elong=low)


def frame_class(aspect):
    return "portrait(<=0.85)" if aspect <= 0.85 else ("near-square" if aspect <= 1.15 else "landscape(>1.15)")


def width_class(w):
    return "<60" if w < WIDTH_BINS[1] else ("60-90" if w < WIDTH_BINS[2] else ("90-120" if w < WIDTH_BINS[3] else ">=120"))


def q(vals, ps=(5, 25, 50, 75, 95)):
    v = np.asarray([x for x in vals if x is not None], np.float64)
    return dict(n=int(len(v)), **{f"p{p}": round(float(np.percentile(v, p)), 3) for p in ps}) if len(v) else dict(n=0)


def summarize(rows):
    n = len(rows)
    return dict(n=n, cx_le={str(c): sum(r["cx"] <= c for r in rows) for c in X_CUTS}, cx=q([r["cx"] for r in rows]),
                cy=q([r["cy"] for r in rows]), dx_from_centre=q([r["cx"] - 0.5 for r in rows]),
                dy_from_centre=q([r["cy"] - 0.5 for r in rows]), w=q([r["w"] for r in rows]), h=q([r["h"] for r in rows]),
                aspect=q([r["w"] / r["h"] for r in rows if r["h"]]), below_synth_min=sum(r["below_synth_min"] for r in rows))


def by(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return {str(k): summarize(v) for k, v in sorted(g.items(), key=lambda kv: (-len(kv[1]), str(kv[0])))}


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run = args.run.resolve()
    fz = {r["id"]: r for r in json.loads(FREEZE.read_text(encoding="utf-8"))["rows"]}
    bands = {b["id"]: b for b in read_jsonl(BAND) if b.get("source") == "human"}
    dcl = {r["id"].split("/", 1)[1]: r for r in read_jsonl(DC_LABELS, bom=True)}
    pool = json.loads(POOL.read_text(encoding="utf-8"))["rows"]
    real, dropped = [], Counter()
    for corpus in ("datumo", "dc238"):
        for r in read_jsonl(run / f"rows_{corpus}_{BUDGET}.jsonl"):
            pid = r["id"]
            quad = bands[pid]["quad"] if (corpus == "datumo" and pid in bands) else (
                dcl[pid].get("quad") if corpus == "dc238" and pid in dcl and r["positive"] else None)
            if quad is None:
                dropped[f"{corpus}:no_human_quad"] += 1
                continue
            pts = to_letterbox_pts(quad, r["disp_w"], r["disp_h"])
            box = aabb(pts)
            value = str(r["gt_value"])
            real.append(dict(corpus=corpus, id=pid, device=(fz[pid].get("device_key") if pid in fz else None),
                             box=box, cx=(box[0] + box[2]) / 2 / IN_SIZE, cy=(box[1] + box[3]) / 2 / IN_SIZE,
                             w=box[2] - box[0], h=box[3] - box[1], digit_n=len(value), value=value,
                             below_synth_min=(box[2] - box[0]) < SYNTH_MIN_W,
                             frame_display=frame_class(r["disp_w"] / r["disp_h"]),
                             frame_raw=frame_class(r["raw_w"] / r["raw_h"]),
                             raw_aspect=round(r["raw_w"] / r["raw_h"], 3), display_aspect=round(r["disp_w"] / r["disp_h"], 3),
                             exif=str(r["exif_orientation"]), quad_in_canvas=bool(
                                 pts[:, 0].min() >= 0 and pts[:, 0].max() <= IN_SIZE and pts[:, 1].min() >= 0 and pts[:, 1].max() <= IN_SIZE),
                             **pose(pts)))
    synth = []
    for p in pool:
        b = p["gt_box_letterbox"]
        synth.append(dict(corpus="synthetic", id=p["i"], device=p["profile"], box=b, cx=(b[0] + b[2]) / 2 / IN_SIZE,
                          cy=(b[1] + b[3]) / 2 / IN_SIZE, w=b[2] - b[0], h=b[3] - b[1], digit_n=int(p["digit_n"]),
                          value=str(p["value"]), below_synth_min=(b[2] - b[0]) < SYNTH_MIN_W,
                          frame_display="n/a(canvas)", frame_raw="n/a", raw_aspect=None,
                          display_aspect=round(p["gray_hw"][1] / p["gray_hw"][0], 3), exif="n/a",
                          quad_in_canvas=True, wide=p["profile"] in WIDE_PROFILES, zoom=p["zoom"],
                          **pose()))
    res = dict(scope="숫자 줄 중심·크기 — 코퍼스별, 같은 416 letterbox 좌표 (무학습)", x_cuts=X_CUTS, synth_min_w=SYNTH_MIN_W,
               counts=dict(real_rows=len(real), synthetic_rows=len(synth), dropped=dict(dropped),
                           real_quad_outside_canvas=sum(not r["quad_in_canvas"] for r in real)),
               real_by_corpus={c: summarize([r for r in real if r["corpus"] == c]) for c in ("datumo", "dc238")},
               synthetic=synthesize_summary(synth),
               real_by_pose={c: by([r for r in real if r["corpus"] == c], lambda r: r["pose"] + ("(low_elong)" if r["low_elong"] else ""))
                             for c in ("datumo", "dc238")},
               real_by_frame_aspect={c: by([r for r in real if r["corpus"] == c], lambda r: f"display {r['frame_display']} | raw {r['frame_raw']}")
                                     for c in ("datumo", "dc238")},
               real_by_width={c: by([r for r in real if r["corpus"] == c], lambda r: width_class(r["w"])) for c in ("datumo", "dc238")},
               real_by_exif={c: by([r for r in real if r["corpus"] == c], lambda r: r["exif"]) for c in ("datumo", "dc238")},
               datumo_by_device=by([r for r in real if r["corpus"] == "datumo"], lambda r: r["device"] or "(no device key)"),
               dc238_small=dict(n=sum(r["below_synth_min"] for r in real if r["corpus"] == "dc238"),
                                cx_le={str(c): sum(r["cx"] <= c for r in real if r["corpus"] == "dc238" and r["below_synth_min"]) for c in X_CUTS},
                                cx=q([r["cx"] for r in real if r["corpus"] == "dc238" and r["below_synth_min"]]),
                                cy=q([r["cy"] for r in real if r["corpus"] == "dc238" and r["below_synth_min"]]),
                                w=q([r["w"] for r in real if r["corpus"] == "dc238" and r["below_synth_min"]]),
                                pose=dict(Counter(r["pose"] for r in real if r["corpus"] == "dc238" and r["below_synth_min"]))),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)),
                                  rows={c: sha_file(run / f"rows_{c}_{BUDGET}.jsonl") for c in ("datumo", "dc238")},
                                  freeze_sha256=sha_file(FREEZE), band_boxes_sha256=sha_file(BAND),
                                  dc238_labels_sha256=sha_file(DC_LABELS), pool_json_sha256=sha_file(POOL),
                                  train_band_sha256=sha_file(HERE / "train_band.py")))
    (out / "digit_centre_geometry.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in real + synth), encoding="utf-8")
    for c in ("datumo", "dc238"):
        s = res["real_by_corpus"][c]
        print(f"[{c}] n {s['n']} cx<=0.35/0.40/0.45 {s['cx_le']} cx {s['cx']} cy {s['cy']} | w {s['w']} | below synth min {s['below_synth_min']}")
    print("[synthetic]", json.dumps(res["synthetic"], ensure_ascii=False))
    print("counts", json.dumps(res["counts"], ensure_ascii=False))
    for k in ("real_by_pose", "real_by_frame_aspect", "real_by_width", "real_by_exif"):
        print(k, json.dumps({c: {kk: (v["n"], v["cx_le"]["0.4"]) for kk, v in d.items()} for c, d in res[k].items()}, ensure_ascii=False))
    print("datumo_by_device (n, cx<=0.40)", {k: (v["n"], v["cx_le"]["0.4"]) for k, v in res["datumo_by_device"].items()})
    print(json.dumps(dict(sha256=sha_file(out / "digit_centre_geometry.json"))))


def synthesize_summary(synth):
    wide = [r for r in synth if r["wide"]]
    port = [r for r in synth if not r["wide"]]
    zooms = np.percentile([r["zoom"] for r in synth], [33.3, 66.7])

    def zb(r):
        return "zoom low" if r["zoom"] <= zooms[0] else ("zoom mid" if r["zoom"] <= zooms[1] else "zoom high")
    return dict(all=summarize(synth), wide_layout=summarize(wide), portrait_layout=summarize(port),
                by_width=by(synth, lambda r: width_class(r["w"])), by_zoom=by(synth, zb),
                wide_profiles=WIDE_PROFILES,
                note="합성의 wide 는 프로파일(layout) 여부다. 포즈·EXIF 는 없다(렌더). 값 크기는 숫자 줄 쿼드 외접 상자 기준 — 실촬 사람 밴드 상자(주석 여유 포함)와 정의가 다르다.")


if __name__ == "__main__":
    main()
