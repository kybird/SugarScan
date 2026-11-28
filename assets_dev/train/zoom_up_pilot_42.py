"""42차 — 합성 촬영 배율(줌) 상향 파일럿 QA (2026-11-25, 무학습 — 렌더 QA 와 후속 설계만).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 23:38 지시(원문):
"42차는 §18.6에 보류해 둔 합성 촬영 배율 분포 실험을 준비한다. §19~20의 가로 이동, §41의 추론 단계 확대와 구분한다. 기존
GEN10 줌 하향 실패 원인을 확인하고 우리 현재 생성기의 촬영 배율 훅으로 상향 파일럿만 한다. A=현행 CAM_ZOOM_RANGE(0.55~1.0),
B=동일 난수 u에 기존 범위를 0.70~1.0에 선형 대응(비교 범위를 선등록). 같은 시드, 값, 프로파일, 포즈, 조명 난수, 극성, LCD
레이아웃, 원본 캔버스를 고정한다. 줌에 따른 프레이밍과 가장자리 잔존은 실험 효과로 측정한다. 최종 샷을 반환하기까지
실패·다시 뽑기 과정에서 포즈나 숫자 획이 달라진 쌍은 로그에 남기고 유효로 세지 않는다. 기존 풀에서 반복 가능하게 고른 최대
64 seed만 평가하고 그중 성공·실패·회전·상한 근처 최대 12쌍을 원본/416 실제 입력으로 눈검 handoff. 416 좌표에서 밴드 폭/높이와
획 두께, 밴드/글자 실제 절단, 캔버스에 남은 기기 몸체·보조 줄과 어느 값/프로파일이 실패했는지, 좌표와 입력 SHA를 기존
측정기로 집계한다. 합성 가독성 보정으로 밝기·반사·회전·이동을 별도 변경하지 않는다. … 42차는 합성 렌더 QA와 후속 실험
설계만 승인. 새 코퍼스 전량 렌더·학습·실촬 재추론·앱 변경·커밋·푸시는 다음 리뷰 전 보류."

주입구는 생성기에 이미 있는 렌더 옵션 zoom_range 다(생성기 코드 변경 0). 측정은 기존 자를 그대로 쓴다 —
measure_synth_aux_rows.measure(17차: 416 밴드 폭·높이·숫자 줄 프레임 안 비율·보조 줄/인쇄물 잔존)와
measure_digit_appearance.measure(18차: 416 획 두께·숫자 높이). 전자는 안에서 cgm.render_cert 로 렌더하므로
그 호출에 zoom_range 만 준다(스파이 렌더 픽셀 불변은 check_spy 로 이미 확인된 도구).

사용(assets_dev/train, melotts python -B -u): zoom_up_pilot_42.py --pool _diag/scale_pool_20261123 --out <새 폴더> [--n 64] [--panels 12]
"""
import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import certify_glyph_masks as cgm
import measure_digit_appearance as mda
import measure_synth_aux_rows as msa
import synth_panel as synth
import verify_path_contract_32 as vpc
from candidate_paths_smoke import IN_SIZE
from train_band import letterbox

HERE = Path(__file__).resolve().parent
RANGE_A = (float(synth.CAM_ZOOM_RANGE[0]), float(synth.CAM_ZOOM_RANGE[1]))
RANGE_B = (0.70, 1.0)
CAP = 6
T0 = time.perf_counter()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def render(seed, zr):
    """풀 조리(STROKE_IDS·PROCEDURAL_BG·DISTRACT_LAYER)로 굽되 줌 범위만 바꾼다."""
    old = (synth.STROKE_IDS, synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY)
    try:
        synth.STROKE_IDS = True
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(seed)
        return synth.render_panel(synth.sample_value(rng), rng, scene="device",
                                  render_options={"zoom_range": [float(zr[0]), float(zr[1])]})
    finally:
        (synth.STROKE_IDS, synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY) = old


def measure_arm(seed, zr):
    """measure_synth_aux_rows.measure 를 그대로 돌린다 — 그 안의 cgm.render_cert 에 zoom_range 만 준다."""
    real = cgm.render_cert
    cgm.render_cert = lambda s: render(s, zr)
    try:
        return msa.measure(seed)
    finally:
        cgm.render_cert = real


def corners(box):
    return np.float32([[[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]])


def cam_state(o):
    """최종 카메라 상태 — 유리 사각형(워프 전) → glass_quad(워프 후) 동차변환의 원근 항(포즈 유지 여부)과 실제 배율."""
    gl = o["glass_rect_panel"]
    gq = np.asarray(o["glass_quad"], np.float32).reshape(4, 2)
    Hm = cv2.getPerspectiveTransform(corners(gl)[0], gq)
    persp = float(max(abs(Hm[2, 0]), abs(Hm[2, 1])))
    ratio = cv2.contourArea(gq) / max(1e-6, (gl[2] - gl[0]) * (gl[3] - gl[1]))
    return dict(pose_kept=bool(persp > 1e-7), persp=persp, s_eff=round(float(np.sqrt(ratio)), 4))


def tilt(o):
    q = np.asarray(o["quad"], np.float64)
    return float(np.degrees(np.arctan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0])))


def ruler416(o):
    """18차 synth_scene 과 같은 glue — 416 letterbox 입력과 획 평면으로 measure."""
    gray = np.ascontiguousarray(o["panel"])
    sp, reg = o["stroke_plane"], o["stroke_registry"]
    lut = np.zeros(int(sp.max()) + 2, np.uint8)
    for k, e in enumerate(reg):
        for sid in e["ids"]:
            lut[sid] = k + 1
    plane = lut[sp]
    lb, r, dx, dy = letterbox(gray, IN_SIZE)
    H, W = gray.shape
    nh, nw = int(round(H * r)), int(round(W * r))
    plane_lb = np.zeros((IN_SIZE, IN_SIZE), np.uint8)
    plane_lb[dy:dy + nh, dx:dx + nw] = cv2.resize(plane, (nw, nh), interpolation=cv2.INTER_NEAREST)
    quad_lb = np.asarray(o["quad"], np.float64) * r + np.float64([dx, dy])
    mm = mda.measure(lb, quad_lb, [e["ch"] for e in reg], plane_lb)
    row = mm.get("row") or {}
    return dict(digit_h=row.get("digit_h"), stroke_px=row.get("stroke_px"), stroke_ratio=row.get("stroke_ratio"), contrast=row.get("contrast"),
                ruler_stroke=row.get("ruler_stroke"), flags=list(mm.get("flags", [])), info=list(mm.get("info", []))), lb


def arm(seed, zr):
    o = render(seed, zr)
    try:
        m, err = measure_arm(seed, zr), None
    except Exception as e:                                       # 자가 실패하면 기록으로 남기고 멈추지 않는다
        m, err = None, f"{type(e).__name__}: {e}"
    rz, lb = ruler416(o)
    ids = {i for e in o["stroke_registry"] for i in e["ids"]}
    present = set(np.unique(o["stroke_plane"]).tolist())
    q = np.asarray(o["quad"], np.float64)
    return dict(requested_zoom=float(o["camera_diagnostic"]["requested_zoom"]), configured=[float(v) for v in o["camera_diagnostic"]["configured_zoom_range"]],
                **cam_state(o), label=o["label"], profile=o["profile"], inverted=bool(o["inverted"]), W=int(o["W"]), H=int(o["H"]),
                rects=[[round(float(v), 4) for v in rr[:4]] + [str(rr[4])] for rr in o["rects"]], text_heights=o["text_heights"],
                quad_panel=np.round(np.asarray(o["quad_panel"], np.float64), 4).tolist(), glass_rect_panel=[round(float(v), 4) for v in o["glass_rect_panel"]],
                registry=vpc.jsonable(o["stroke_registry"]), missing_stroke_ids=len(ids - present), stroke_ids=len(ids),
                quad_canvas=np.round(q, 2).tolist(), glass_quad_canvas=np.round(np.asarray(o["glass_quad"], np.float64), 2).tolist(),
                tilt_deg=round(tilt(o), 2), gray_sha256=sha(o["panel"]), frame_u8_sha256=sha(lb), measure=m, measure_error=err, ruler=rz), o, lb


def classify(a, b):
    """사전 등록 유효 팔정 — 고정 조건 동치 → 포즈·절단 → 유효(배율 상승/불변)."""
    same = all(a[k] == b[k] for k in ("label", "profile", "inverted", "W", "H", "rects", "text_heights", "quad_panel", "glass_rect_panel", "registry"))
    ua = (a["requested_zoom"] - RANGE_A[0]) / (RANGE_A[1] - RANGE_A[0])
    ub = (b["requested_zoom"] - RANGE_B[0]) / (RANGE_B[1] - RANGE_B[0])
    same_u = abs(ua - ub) < 1e-9
    tr = lambda x: (x["measure"] is not None and x["measure"]["digit_row_inside"] < 1.0) or x["missing_stroke_ids"] > 0
    ratio = (b["s_eff"] / a["s_eff"]) if a["s_eff"] else None
    base = dict(u=round(ua, 4), same_u=bool(same_u), fixed_equal=bool(same), truncated_A=bool(tr(a)), truncated_B=bool(tr(b)), s_eff_ratio=round(ratio, 4) if ratio else None)
    if not (same and same_u):
        return "invalid:fixed_mismatch", base
    if a["gray_sha256"] == b["gray_sha256"]:
        return "no_zoom_effect:identical", base
    # 잘림 구도(clip_shot)는 최종 구도가 요청 줌과 무관하다 — 쿼드가 두 팔에서 같으면(픽셀은 재샘플링 반올림만 다름) 줌 효과 없음
    same_framing = max(float(np.abs(np.asarray(a["quad_canvas"]) - np.asarray(b["quad_canvas"])).max()),
                       float(np.abs(np.asarray(a["glass_quad_canvas"]) - np.asarray(b["glass_quad_canvas"])).max())) < 0.01
    if same_framing:
        return "no_zoom_effect:same_framing", base
    if a["pose_kept"] != b["pose_kept"]:
        return "invalid:pose_abandoned_one_arm", base
    if tr(a) or tr(b):
        return "invalid:truncated", base
    return ("valid:increased" if ratio is not None and ratio >= 1.05 else "valid:unchanged"), base


def sample(rows, n):
    """사전 등록 표본 — 프로파일별로 sha256('42:'+seed) 오름차순으로 줄 세우고 프로파일당 CAP 장까지 돌아가며 뽑는다(결과와 무관)."""
    by = defaultdict(list)
    for r in rows:
        by[r["profile"]].append(r)
    for p in by:
        by[p].sort(key=lambda r: hashlib.sha256(f"42:{r['seed']}".encode()).hexdigest())
    picked = []
    while len(picked) < n:
        progressed = False
        for p in sorted(by):
            got = sum(x["profile"] == p for x in picked)
            if got < min(CAP, len(by[p])) and len(picked) < n:
                picked.append(by[p][got])
                progressed = True
        if not progressed:
            break
    return picked


def q(vals):
    v = np.asarray([x for x in vals if x is not None], np.float64)
    return dict(n=int(len(v)), min=round(float(v.min()), 2), p5=round(float(np.percentile(v, 5)), 2), p50=round(float(np.median(v)), 2),
                p95=round(float(np.percentile(v, 95)), 2), max=round(float(v.max()), 2)) if len(v) else dict(n=0)


def remnants(m):
    """프레임에 남은 것 — 보조 줄·인쇄물(베젤·브랜드·버튼 기호)을 완전 잔존·일부·소멸로 가른다(17차 자의 seen.inside)."""
    rows = [x.get("seen") for x in (m or {}).get("aux_rows", []) if x.get("seen")]
    pr = [x for x in (m or {}).get("prints", []) if x.get("seen")]
    cls = lambda s: "full" if s["inside"] >= 0.999 else ("part" if s["inside"] > 0.001 else "gone")
    return dict(aux=dict(Counter(cls(s) for s in rows)), aux_total=len(rows),
                prints=dict(Counter((x["kind"], cls(x["seen"])) for x in pr)), prints_total=len(pr),
                prints_by_kind={k: sum(1 for x in pr if x["kind"] == k and cls(x["seen"]) == "full") for k in ("bezel", "body_brand", "button_symbol", "panel_print")})


def strip(text, w, h=18):
    s = np.full((h, int(w), 3), 40, np.uint8)
    cv2.putText(s, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    return s


def with_overlay(gray, a, to_tile):
    im = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for key, col, th in (("glass_quad_canvas", (0, 220, 255), 1), ("quad_canvas", (230, 230, 0), 2)):
        pts = np.round(np.array([to_tile(x, y) for x, y in a[key]])).astype(np.int32)
        cv2.polylines(im, [pts], True, col, th)
    return im


def make_panels(out, items, keep):
    """한 쌍 = [A 원본 캔버스 | B 원본 캔버스 | A 416 입력 | B 416 입력]. 시안 밴드 쿼드·노랑 유리 쿼드. 4줄씩 한 판."""
    qd = out / "queue"
    qd.mkdir()
    rows, public, sealed = [], [], []
    for tag, rec in items:
        oa, la = keep[rec["seed"]][0]
        ob, lb = keep[rec["seed"]][1]
        A, B = rec["A"], rec["B"]
        tiles, labels = [], []
        for name, o, l, x in (("A", oa, la, A), ("B", ob, lb, B)):
            H, W = x["H"], x["W"]
            tiles.append(with_overlay(o["panel"], x, lambda px, py: (px, py)))
            labels.append(f"{name} canvas seed {rec['seed']} {rec['profile']} value {rec['value']} | zoom req {x['requested_zoom']:.3f} eff {x['s_eff']:.3f} pose {'kept' if x['pose_kept'] else 'ABANDONED'} | cyan band, yellow glass")
            r = min(IN_SIZE / H, IN_SIZE / W)
            nh, nw = int(round(H * r)), int(round(W * r))
            dy, dx = (IN_SIZE - nh) // 2, (IN_SIZE - nw) // 2
            tiles.append(with_overlay(l, x, lambda px, py: (px * r + dx, py * r + dy)))
            m = x["measure"] or {}
            rz = x["ruler"]
            labels.append(f"{name} 416 input | band lb w/h {m.get('digit_lb_w')}/{m.get('digit_lb_h')} inside {m.get('digit_row_inside')} stroke px {rz.get('stroke_px')} digit h {rz.get('digit_h')}")
        tiles = [np.vstack([strip(lb_, t.shape[1]), t]) for lb_, t in zip(labels, tiles)]
        hmax = max(t.shape[0] for t in tiles)
        tiles = [np.vstack([t, np.full((hmax - t.shape[0], t.shape[1], 3), 40, np.uint8)]) if t.shape[0] < hmax else t for t in tiles]
        c = rec["cls"]
        head = strip(f"[{tag}] {rec['category']} | u {c['u']} | eff ratio B/A {c['s_eff_ratio']} | truncated A {c['truncated_A']} B {c['truncated_B']} | tilt {A['tilt_deg']}", sum(t.shape[1] for t in tiles) + 18)
        rows.append(np.vstack([head, np.hstack(sum([[t, np.full((t.shape[0], 6, 3), 40, np.uint8)] for t in tiles[:-1]], []) + [tiles[-1]])]))
        sealed.append(dict(tag=tag, seed=rec["seed"], category=rec["category"], profile=rec["profile"], value=rec["value"], digit_n=rec["digit_n"],
                           A={k: A[k] for k in ("requested_zoom", "s_eff", "pose_kept", "tilt_deg", "frame_u8_sha256", "gray_sha256")},
                           B={k: B[k] for k in ("requested_zoom", "s_eff", "pose_kept", "tilt_deg", "frame_u8_sha256", "gray_sha256")}, cls=c))
    for n in range(0, len(rows), 4):
        grp = rows[n:n + 4]
        wmax = max(g.shape[1] for g in grp)
        img = np.vstack(sum([[np.hstack([g, np.full((g.shape[0], wmax - g.shape[1], 3), 40, np.uint8)]), np.full((10, wmax, 3), 40, np.uint8)] for g in grp[:-1]], [])
                        + [np.hstack([grp[-1], np.full((grp[-1].shape[0], wmax - grp[-1].shape[1], 3), 40, np.uint8)])])
        png = qd / f"q{n // 4 + 1:02d}.png"
        if not cv2.imwrite(str(png), img):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(png=png.name, sha256=sha_file(png), shape=list(img.shape), rows=[s["seed"] for s in sealed[n:n + 4]]))
    (qd / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (qd / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(rows), by_tag=dict(Counter(t for t, _ in items)), public_sha256=sha_file(qd / "manifest_public.json"), sealed_sha256=sha_file(qd / "manifest_sealed.json"))


def run(args, out):
    pool = json.loads((args.pool.resolve() / "pool.json").read_text(encoding="utf-8"))
    rows = pool["rows"]
    picked = sample(rows, args.n)
    recs, keep = [], {}
    for k, row in enumerate(picked, 1):
        A, oa, la = arm(row["seed"], RANGE_A)
        B, ob, lb = arm(row["seed"], RANGE_B)
        cat, cls = classify(A, B)
        recs.append(dict(seed=row["seed"], split=row["split"], profile=row["profile"], value=row["value"], digit_n=int(row["digit_n"]),
                         wide=bool(A["W"] > 1.5 * A["H"]), pool_gray_ok=bool(A["gray_sha256"] == row["gray_sha256"]), category=cat, cls=cls, A=A, B=B))
        keep[row["seed"]] = ((oa, la), (ob, lb))
        if k % 8 == 0 or k == len(picked):
            print(f"  seed {k}/{len(picked)} {round(time.perf_counter() - T0, 1)}s", flush=True)
    n = len(recs)
    comp = dict(n=n, by_profile=dict(Counter(r["profile"] for r in recs)), by_digit_n=dict(Counter(r["digit_n"] for r in recs)), by_split=dict(Counter(r["split"] for r in recs)),
                wide=dict(Counter(r["wide"] for r in recs)), canvas_wh=dict(Counter(f"{r['A']['W']}x{r['A']['H']}" for r in recs)),
                requested_zoom_A=q([r["A"]["requested_zoom"] for r in recs]), requested_zoom_B=q([r["B"]["requested_zoom"] for r in recs]))
    print("composition " + json.dumps(comp, ensure_ascii=False), flush=True)
    cats = Counter(r["category"] for r in recs)
    valid = [r for r in recs if r["category"].startswith("valid")]
    inc = [r for r in valid if r["category"] == "valid:increased"]

    def sizes(rs):
        if not rs:
            return dict(n=0)
        g = lambda arm, f: [f(r[arm]) for r in rs]
        mv = lambda arm, key: [r[arm]["measure"][key] for r in rs if r[arm]["measure"]]
        return dict(n=len(rs), eff_ratio=q(r["cls"]["s_eff_ratio"] for r in rs), s_eff_A=q(g("A", lambda x: x["s_eff"])), s_eff_B=q(g("B", lambda x: x["s_eff"])),
                    band_lb_w=[q(mv("A", "digit_lb_w")), q(mv("B", "digit_lb_w"))], band_lb_h=[q(mv("A", "digit_lb_h")), q(mv("B", "digit_lb_h"))],
                    band_ratio_B_over_A=dict(w=q([b["measure"]["digit_lb_w"] / a["measure"]["digit_lb_w"] for a, b in ((r["A"], r["B"]) for r in rs) if a["measure"] and b["measure"]]),
                                             h=q([b["measure"]["digit_lb_h"] / a["measure"]["digit_lb_h"] for a, b in ((r["A"], r["B"]) for r in rs) if a["measure"] and b["measure"]])),
                    lcd_lb_w=[q(mv("A", "lcd_lb_w")), q(mv("B", "lcd_lb_w"))], lcd_lb_h=[q(mv("A", "lcd_lb_h")), q(mv("B", "lcd_lb_h"))],
                    stroke_px=[q([r["A"]["ruler"]["stroke_px"] for r in rs if r["A"]["ruler"]["stroke_px"] is not None]), q([r["B"]["ruler"]["stroke_px"] for r in rs if r["B"]["ruler"]["stroke_px"] is not None])],
                    digit_h_416=[q([r["A"]["ruler"]["digit_h"] for r in rs if r["A"]["ruler"]["digit_h"]]), q([r["B"]["ruler"]["digit_h"] for r in rs if r["B"]["ruler"]["digit_h"]])],
                    stroke_ratio=[q([r["A"]["ruler"]["stroke_ratio"] for r in rs if r["A"]["ruler"]["stroke_ratio"]]), q([r["B"]["ruler"]["stroke_ratio"] for r in rs if r["B"]["ruler"]["stroke_ratio"]])],
                    contrast=[q([abs(r["A"]["ruler"]["contrast"]) for r in rs if r["A"]["ruler"]["contrast"] is not None]), q([abs(r["B"]["ruler"]["contrast"]) for r in rs if r["B"]["ruler"]["contrast"] is not None])],
                    stroke_le4=[sum(1 for r in rs if r["A"]["ruler"]["stroke_px"] is not None and r["A"]["ruler"]["stroke_px"] <= 4), sum(1 for r in rs if r["B"]["ruler"]["stroke_px"] is not None and r["B"]["ruler"]["stroke_px"] <= 4)],
                    ruler_measured=[sum(1 for r in rs if r["A"]["ruler"]["stroke_px"]), sum(1 for r in rs if r["B"]["ruler"]["stroke_px"])],
                    ruler_flags=[dict(Counter(f for r in rs for f in r["A"]["ruler"]["flags"])), dict(Counter(f for r in rs for f in r["B"]["ruler"]["flags"]))],
                    tilt_abs=q(abs(r["A"]["tilt_deg"]) for r in rs), by_profile=dict(Counter(r["profile"] for r in rs)), by_digit_n=dict(Counter(r["digit_n"] for r in rs)))

    def rem(rs):
        if not rs:
            return dict(n=0)
        out_ = {}
        for a in ("A", "B"):
            rr = [remnants(r[a]["measure"]) for r in rs if r[a]["measure"]]
            out_[a] = dict(aux=dict(sum((Counter(x["aux"]) for x in rr), Counter())), aux_total=sum(x["aux_total"] for x in rr),
                          prints_full_by_kind={k: sum(x["prints_by_kind"][k] for x in rr) for k in ("bezel", "body_brand", "button_symbol", "panel_print")},
                          prints_total=sum(x["prints_total"] for x in rr), measure_errors=sum(1 for r in rs if r[a]["measure_error"]))
        return out_
    fails = [r for r in recs if r["category"].startswith("invalid")]
    res = dict(scope="42차 — 합성 촬영 배율(줌) 상향 파일럿 QA(무학습·QA 와 후속 설계만)", range_A=list(RANGE_A), range_B=list(RANGE_B),
               gate=dict(pool_gray_A=f"{sum(r['pool_gray_ok'] for r in recs)}/{n}", synth_zoom_range=[float(synth.CAM_ZOOM_RANGE[0]), float(synth.CAM_ZOOM_RANGE[1])]),
               composition=comp, categories=dict(cats), categories_by_profile={k: dict(Counter(r["profile"] for r in recs if r["category"] == k)) for k in cats},
               categories_by_digit_n={k: dict(Counter(r["digit_n"] for r in recs if r["category"] == k)) for k in cats},
               categories_by_wide={k: dict(Counter(r["wide"] for r in recs if r["category"] == k)) for k in cats},
               invalid_detail=[dict(seed=r["seed"], profile=r["profile"], value=r["value"], category=r["category"], cls=r["cls"],
                                    pose_A=r["A"]["pose_kept"], pose_B=r["B"]["pose_kept"], inside_A=r["A"]["measure"]["digit_row_inside"] if r["A"]["measure"] else None,
                                    inside_B=r["B"]["measure"]["digit_row_inside"] if r["B"]["measure"] else None, missing_A=r["A"]["missing_stroke_ids"], missing_B=r["B"]["missing_stroke_ids"],
                                    s_eff_A=r["A"]["s_eff"], s_eff_B=r["B"]["s_eff"]) for r in recs if not r["category"].startswith("valid")],
               valid_sizes=sizes(valid), increased_sizes=sizes(inc), unchanged_sizes=sizes([r for r in valid if r["category"] == "valid:unchanged"]),
               valid_remnants=rem(valid), increased_remnants=rem(inc),
               rows=[dict(seed=r["seed"], profile=r["profile"], value=r["value"], digit_n=r["digit_n"], wide=r["wide"], category=r["category"], cls=r["cls"],
                          A={k: r["A"][k] for k in ("requested_zoom", "s_eff", "pose_kept", "tilt_deg", "missing_stroke_ids", "gray_sha256", "frame_u8_sha256", "quad_canvas", "glass_quad_canvas")},
                          B={k: r["B"][k] for k in ("requested_zoom", "s_eff", "pose_kept", "tilt_deg", "missing_stroke_ids", "gray_sha256", "frame_u8_sha256", "quad_canvas", "glass_quad_canvas")},
                          A_measure={k: (r["A"]["measure"] or {}).get(k) for k in ("digit_lb_w", "digit_lb_h", "digit_row_inside", "lcd_lb_w", "lcd_lb_h")},
                          B_measure={k: (r["B"]["measure"] or {}).get(k) for k in ("digit_lb_w", "digit_lb_h", "digit_row_inside", "lcd_lb_w", "lcd_lb_h")},
                          A_ruler=r["A"]["ruler"], B_ruler=r["B"]["ruler"]) for r in recs])
    want = [("failure_pose", lambda r: r["category"] == "invalid:pose_abandoned_one_arm", 3), ("failure_truncated", lambda r: r["category"] == "invalid:truncated", 3),
            ("rotation", lambda r: r["category"] == "valid:increased" and abs(r["A"]["tilt_deg"]) >= 15, 2), ("upper", lambda r: r["category"].startswith("valid") and r["cls"]["u"] >= 0.9, 2),      # 사전 등록: 상한 근처(u ≥ 0.9) — 상승·불변 다 해당
            
            ("success", lambda r: r["category"] == "valid:increased", 12), ("unchanged", lambda r: r["category"] == "valid:unchanged", 2)]
    items, seen = [], set()
    for tag, pred, cap in want:
        got = 0
        for r in sorted([x for x in recs if pred(x)], key=lambda x: (x["profile"], x["seed"])):   # 프로파열 이름순 — 다양성
            if got >= cap or len(items) >= args.panels:
                break
            if r["seed"] in seen:
                continue
            seen.add(r["seed"])
            items.append((tag, r))
            got += 1
    res["queue"] = make_panels(out, items, keep)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), synth_panel_sha256=sha_file(HERE / "synth_panel.py"), pool_json_sha256=sha_file(args.pool / "pool.json"),
                                measure_synth_aux_rows_sha256=sha_file(Path(msa.__file__)), measure_digit_appearance_sha256=sha_file(Path(mda.__file__)))
    res["seconds"] = round(time.perf_counter() - T0, 1)
    dump(out / "pilot42.json", res)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--panels", type=int, default=12)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    res = run(args, out)
    vs, rs_ = res["valid_sizes"], res["valid_remnants"]
    brief = lambda s: {k: s.get(k) for k in ("n", "eff_ratio", "band_lb_w", "band_lb_h", "stroke_px", "digit_h_416", "stroke_le4")} if s.get("n") else s
    print(json.dumps(dict(gate=res["gate"], categories=res["categories"], composition_by_profile=res["composition"]["by_profile"],
                          valid=brief(vs), increased=brief(res["increased_sizes"]), unchanged=brief(res["unchanged_sizes"]), remnants=rs_,
                          queue=res["queue"], seconds=res["seconds"], sha256=sha_file(out / "pilot42.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
