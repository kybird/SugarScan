"""46차(음성 학습 승인 철회 뒤 지시) — 혈당 영역 후보 유무 대 점수에 밀림 분리 (2026-11-26, 무학습·무추론 — 저장 행만).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 11:06(원문):
"다음 검증은 동일 화면에 큰 혈당값과 작은 날짜·시간이 모두 읽히는 기존 실촬 실패 사례에서 혈당 영역에 실제 후보가 없었는지, 있었으나 점수에
밀렸는지의 차이를 분리하는 것. 39/43/45 기존 눈검 사례·위치 행을 우선 재사용한다. 날짜 정답 라벨을 추가로 요구하지 않는다. 새 학습 없이
기존 좌표·점수 행으로 가능한 범위까지 확인해 카드 응답. 가장 큰 글자 규칙을 앱에 적용하거나 도입으로 결론 내리지 않는다."

자(전부 기존 저장 행, 새 추론 0):
  37차 _diag/topk_37_20261125/rows_*.jsonl — 고정 기준 REF(25차 B 선택자 SEL_rank_B_4000.pt, 416 단일 입력)의 실촬 2,745장 행.
      사람 밴드가 있는 553장(Datumo 346·DC238 207)에만 human_band_box·ref 가 있다.
      cands = 11차 후보 규칙(diagnose_selector_geometry.scene_boxes)의 목록 — 열지도 내림차순(동점은 행 우선)으로 셀을 훑되 이미 고른 셀과
      체비쇼프 거리 1 이하인 셀은 건너뛰고(NMS) 최대 5개. 각 후보의 rank 는 그 셀의 **NMS 전 열지도 순위**(1~2,704)다.
      ref.best_rank_within_1cell = 사람 밴드 **중심 셀 주변 3×3셀** 안의 최고 열지도 순위(상위 5 제한 없음), ref.gt_cell_rank = 중심 셀의 순위.
  39/43/45차 평가 폴더 — 팔별 실촬 행(rows_*.jsonl)·사람 밴드 553장의 상위 5 후보(position_candidates*.json)·봉인된 눈검 큐.
분류(혈당 영역 = 사람 밴드 상자; 혈당 영역 후보 = 목록 안에서 사람 밴드와 IoU ≥ 0.50):
  top1 이 혈당 영역 / 혈당 영역 후보가 목록 2~5번째(점수가 더 높은 다른 후보에 밀림) / 목록 5개 안에 혈당 영역 후보 없음.
  REF 만 추가로 목록에 없는 경우를 가른다: (1) 중심 3×3셀 안 1~5위 셀이 목록에 있는데 IoU<0.5 인지 NMS 로 묶였는지 (2) 목록이 열지도를 훑은 깊이
  (마지막 후보의 열지도 순위) — 가려지지 않은 밴드 셀은 모두 그 깊이 밖이라는 하한. 중심 3×3 순위는 보조 지표다(밴드는 3×3 보다 크다).
  top1 이 혈당 영역 밖이면 저장 상자 좌표로 위치를 적는다(밴드 아래·가로 겹침 / 혈당 영역과 낮은 IoU 로 겹침 / 밴드 위 / …).
  '밴드 아래·가로 겹침'은 좌표 위치 이름이다 — 날짜 라벨이 있어서 붙인 이름이 아니다(세로 간격을 밴드 높이 단위로 함께 적는다).
한계: 사람 밴드 상자는 553장에만 있다 — 나머지 사진은 이 자로 가를 수 없다(다른 팔이 정답 확정한 top1 상자를 근사로 쓴 것은 따로 표시).

사용(assets_dev/train, melotts python -B -u): candidate_presence_46.py --out <새 폴더>
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

IN_SIZE = 416
HERE = Path(__file__).resolve().parent
T37, E39, E43, E45 = (HERE / "_diag" / n for n in ("topk_37_20261125", "confuse_39_eval_b_20261125", "zoom_43_eval_20261126", "zoom_45_eval_20261126"))
ARMS = {  # 팔: (평가 폴더, 저장 후보 파일, 기록 비교 상대)
    "REF(25차 B·고정 기준)": (E43, "position_candidates.json", None),
    "Z43B(43차 전체 확대)": (E43, "position_candidates.json", "REF"),
    "Z45M(45차 혼합)": (E45, "position_candidates_new.json", "REF"),
    "A39(39차 빗금)": (E39, "position_candidates.json", "REF"),
    "B39(39차 숫자)": (E39, "position_candidates.json", "REF"),
}
TAG = {"REF(25차 B·고정 기준)": "43", "Z43B(43차 전체 확대)": "43", "Z45M(45차 혼합)": "45", "A39(39차 빗금)": "39", "B39(39차 숫자)": "39"}   # 눈검 큐가 든 차수
KEY = {"REF(25차 B·고정 기준)": "REF", "Z43B(43차 전체 확대)": "Z43B", "Z45M(45차 혼합)": "Z45M", "A39(39차 빗금)": "A39", "B39(39차 숫자)": "B39"}
IOU50 = 0.50
L_ON, L_OUT, L_NONE = "top1 이 혈당 영역(IoU≥0.5)", "혈당 영역 후보가 목록 2~5번째(점수에 밀림)", "목록 5개 안에 혈당 영역 후보 없음"
HR = (("1위", lambda b: b == 1), ("2~5위", lambda b: b <= 5), ("6~52위(전체 2,704셀의 상위 2%)", lambda b: b <= 52),
      ("53~270위(상위 10%)", lambda b: b <= 270), ("271위 밖", lambda b: True))


def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def iou(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / uni if uni > 0 else 0.0


def hr_cat(b):
    return next(n for n, f in HR if f(b))


def where(box, hb):
    """top1 상자가 사람 밴드에 대해 어디에 있는가 — 원본 좌표만으로. 낮은 IoU 겹침(0<IoU<0.5) 이 우선이다."""
    if box is None:
        return "상자 없음"
    v = iou(box, hb)
    if v >= IOU50:
        return "혈당 영역(IoU≥0.5)"
    bh = hb[3] - hb[1]
    below = box[1] >= hb[3] - 0.10 * bh
    above = box[3] <= hb[1] + 0.10 * bh
    xover = (min(box[2], hb[2]) - max(box[0], hb[0])) > 0.3 * min(box[2] - box[0], hb[2] - hb[0])
    if v > 0:
        return "혈당 영역과 낮은 IoU로 겹침"
    if below and xover:
        return "밴드 아래(세로 겹침 없음)·가로 겹침"
    if below:
        return "밴드 아래(가로 안 겹침)"
    if above:
        return "밴드 위"
    return "옆·그 밖"


def gap_bh(box, hb, w):
    """세로 간격(밴드 높이 단위) — 밴드 아래는 상자 윗변−밴드 아랫변, 밴드 위는 밴드 윗변−상자 아랫변."""
    bh = hb[3] - hb[1]
    if w.startswith("밴드 아래"):
        return (box[1] - hb[3]) / bh
    if w == "밴드 위":
        return (hb[1] - box[3]) / bh
    return None


def band_geom(r):
    """사람 밴드의 416 입력 크기(셀 단위)와 중심 셀 주변 3×3셀 안에 다 들어가는가(37차 scene_boxes 의 중심 셀 식과 같다)."""
    hb, lb = r["human_band_box"], r["letterbox"]
    x0, y0, x1, y1 = hb[0] * lb["r"] + lb["dx"], hb[1] * lb["r"] + lb["dy"], hb[2] * lb["r"] + lb["dx"], hb[3] * lb["r"] + lb["dy"]
    G = int(r["ref"]["grid"])
    cs = IN_SIZE / G
    gxi, gyi = int((x0 + x1) / 2 / IN_SIZE * G), int((y0 + y1) / 2 / IN_SIZE * G)
    return dict(w=(x1 - x0) / cs, h=(y1 - y0) / cs, fits=bool(x0 >= (gxi - 1) * cs and x1 <= (gxi + 2) * cs and y0 >= (gyi - 1) * cs and y1 <= (gyi + 2) * cs),
                area_frac=(x1 - x0) * (y1 - y0) / (IN_SIZE * IN_SIZE))


def split(r, iou_key="iou_human"):
    """37차 행 하나의 분류: (라벨, 혈당 영역 후보 또는 None)."""
    c = r["cands"]
    if c[0][iou_key] >= IOU50:
        return L_ON, None
    b = next((x for x in c[1:] if x[iou_key] >= IOU50), None)
    return (L_OUT, b) if b else (L_NONE, None)


def none_sub(r):
    """목록에 혈당 영역 후보가 없는 행 — 중심 3×3셀 안의 1~5위 셀이 목록에 있는가(NMS 에 안 걸렸나)."""
    b, c = int(r["ref"]["best_rank_within_1cell"]), r["cands"]
    if b <= 5:
        hit = next((x for x in c if x["rank"] == b), None)
        assert hit is not None or b > 1, "열지도 1위 셀은 목록 첫 후보여야 한다"
        return "중심 3×3셀 안 1~5위 셀이 목록에 있음(그 상자가 사람 밴드와 IoU<0.5)" if hit else "중심 3×3셀 안 2~5위 셀이 NMS 로 묶여 목록에 없음"
    return "중심 3×3셀 안 최고 순위 6위 밖"


def band_cells_uncovered(r):
    """사람 밴드 안(셀 중심 기준)인 셀 수와, 그중 목록의 다섯 셀 어느 것과도 체비쇼프 거리 1 이하가 아닌(NMS 로 가려지지 않은) 셀 수.
    목록은 열지도 순서로 훑어 거리 1 이하만 건너뛰므로, 가려지지 않은 밴드 셀은 모두 열지도 순위가 목록 마지막 후보보다 낮다."""
    hb, lb, G = r["human_band_box"], r["letterbox"], int(r["ref"]["grid"])
    cs = IN_SIZE / G
    x0, y0, x1, y1 = hb[0] * lb["r"] + lb["dx"], hb[1] * lb["r"] + lb["dy"], hb[2] * lb["r"] + lb["dx"], hb[3] * lb["r"] + lb["dy"]
    picked = [tuple(c["cell"]) for c in r["cands"]]
    cells = [(xi, yi) for xi in range(G) for yi in range(G) if x0 <= (xi + .5) * cs < x1 and y0 <= (yi + .5) * cs < y1]
    return len(cells), sum(1 for c in cells if all(max(abs(c[0] - p[0]), abs(c[1] - p[1])) > 1 for p in picked))


def low_iou_row(r):
    """목록에 없는 행 중 중심 3×3셀 안 1~5위 셀이 목록에 있는 것 — 그 셀의 후보 행(사람 밴드와 IoU<0.5)."""
    b = int(r["ref"]["best_rank_within_1cell"])
    c = r["cands"][0] if b == 1 else next(x for x in r["cands"] if x["rank"] == b)
    return dict(id=r["id"], rank=b, iou=c["iou_human"], contains_band=c["contains_human"], fraction=c["fraction"], score=c["score"], box_over_band=round(area(c["orig_box"]) / area(r["human_band_box"]), 3))


def q(vals):
    v = sorted(vals)
    if not v:
        return dict(n=0)
    return dict(n=len(v), min=round(v[0], 4), p50=round(v[len(v) // 2], 4), p90=round(v[int(round(0.9 * (len(v) - 1)))], 4), max=round(v[-1], 4))


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows37 = {r["id"]: r for c in ("datumo", "dc238") for r in jl(T37 / f"rows_{c}.jsonl")}
    assert len(rows37) == 2745, len(rows37)
    ref37 = {i: r for i, r in rows37.items() if r.get("human_band_box") and r.get("ref")}
    assert len(ref37) == 553, len(ref37)
    band = {i: r["human_band_box"] for i, r in ref37.items()}
    W = lambda i: where(ref37[i]["top1_actual"]["orig_box"], band[i])
    CR = lambda i: hr_cat(int(ref37[i]["ref"]["best_rank_within_1cell"]))
    res = dict(scope="46차(승인 철회 뒤) — 혈당 영역 후보 유무 대 점수에 밀림 분리(저장 행만, 추론 0·학습 0)", ref={}, arms={}, limits=[], hash_bindings={})

    # ── A. REF(고정 기준) 사람 밴드 553: 목록 분리 × 중심 3×3셀 열지도 순위 × top1 위치 ──
    geom = {i: band_geom(r) for i, r in ref37.items()}
    sp = {i: split(r)[0] for i, r in ref37.items()}
    bc = {i: split(r)[1] for i, r in ref37.items()}
    off_ids = sorted(i for i, k in sp.items() if k != L_ON)
    out_ids = sorted(i for i, k in sp.items() if k == L_OUT)
    none_ids = sorted(i for i, k in sp.items() if k == L_NONE)
    cnt = lambda ids, f: dict(Counter(f(i) for i in ids))

    def proxy(ids):
        c = Counter(("중심 3×3에 1위" if int(ref37[i]["ref"]["best_rank_within_1cell"]) == 1 else "중심 3×3에 1위 없음",
                     "top1 IoU≥0.5" if ref37[i]["cands"][0]["iou_human"] >= IOU50 else "top1 IoU<0.5") for i in ids)
        return {f"{a}·{b}": n for (a, b), n in sorted(c.items())}

    A = dict(n=len(ref37), by_outcome=cnt(list(ref37), lambda i: ref37[i]["top1_actual"]["outcome"]), split=cnt(list(ref37), lambda i: sp[i]),
             grids=cnt(list(ref37), lambda i: int(ref37[i]["ref"]["grid"])),
             band_cells=dict(w=q([g["w"] for g in geom.values()]), h=q([g["h"] for g in geom.values()]), area_frac=q([g["area_frac"] for g in geom.values()]),
                             fits_3x3=sum(g["fits"] for g in geom.values())),
             proxy_check=dict(all=proxy(list(ref37)), band_fits_3x3=proxy([i for i in ref37 if geom[i]["fits"]]),
                              band_wider_than_3x3=proxy([i for i in ref37 if not geom[i]["fits"]])),
             by_center_rank={}, outcome_by_split={}, top1_gate_pass_by_split={})
    for cat, _ in HR:
        ids = [i for i in ref37 if CR(i) == cat]
        if ids:
            A["by_center_rank"][cat] = dict(n=len(ids), split=cnt(ids, lambda i: sp[i]), outcome=cnt(ids, lambda i: ref37[i]["top1_actual"]["outcome"]),
                                            top1_gate_pass=sum(ref37[i]["cands"][0]["gate_pass"] for i in ids), where=cnt(ids, W))
    for k in (L_ON, L_OUT, L_NONE):
        ids = [i for i in ref37 if sp[i] == k]
        A["outcome_by_split"][k] = cnt(ids, lambda i: ref37[i]["top1_actual"]["outcome"])
        A["top1_gate_pass_by_split"][k] = sum(ref37[i]["cands"][0]["gate_pass"] for i in ids)
    A["off_band_where"] = cnt(off_ids, W)
    A["where_by_split"] = {k: cnt([i for i in off_ids if sp[i] == k], W) for k in (L_OUT, L_NONE)}
    for cat in ("밴드 아래(세로 겹침 없음)·가로 겹침", "밴드 아래(가로 안 겹침)", "밴드 위"):
        A.setdefault("gap_bh_by_where", {})[cat] = q([gap_bh(ref37[i]["top1_actual"]["orig_box"], band[i], cat) for i in off_ids if W(i) == cat])
    low = [i for i in off_ids if W(i) == "혈당 영역과 낮은 IoU로 겹침"]
    A["low_iou_overlap"] = dict(
        n=len(low), by_split=cnt(low, lambda i: sp[i]), contains_band=sum(ref37[i]["cands"][0]["contains_human"] for i in low),
        iou=q([ref37[i]["cands"][0]["iou_human"] for i in low]),
        area_ratio_box_over_band=dict(contains_band=q([area(ref37[i]["top1_actual"]["orig_box"]) / area(band[i]) for i in low if ref37[i]["cands"][0]["contains_human"]]),
                                      partial=q([area(ref37[i]["top1_actual"]["orig_box"]) / area(band[i]) for i in low if not ref37[i]["cands"][0]["contains_human"]])))
    A["outranked"] = dict(
        n=len(out_ids), list_pos=cnt(out_ids, lambda i: ref37[i]["cands"].index(bc[i]) + 1), heat_rank=cnt(out_ids, lambda i: hr_cat(bc[i]["rank"])),
        heat_rank_q=q([bc[i]["rank"] for i in out_ids]),
        band_cand_score=q([bc[i]["score"] for i in out_ids]), top1_score=q([ref37[i]["cands"][0]["score"] for i in out_ids]),
        score_ratio_band_over_top1=q([bc[i]["score"] / max(1e-9, ref37[i]["cands"][0]["score"]) for i in out_ids]),
        band_cand_gate_pass=sum(bc[i]["gate_pass"] for i in out_ids), top1_gate_pass=sum(ref37[i]["cands"][0]["gate_pass"] for i in out_ids),
        band_cand_crop_ok=sum(bc[i]["crop_ok"] for i in out_ids), band_cand_text_is_gt=sum(bc[i]["text"] == str(ref37[i]["gt"]) for i in out_ids),
        any_band_cand_text_is_gt=sum(any(c["iou_human"] >= IOU50 and c["text"] == str(ref37[i]["gt"]) for c in ref37[i]["cands"][1:]) for i in out_ids),
        band_cand_text_is_gt_and_gate_pass=sum(bc[i]["text"] == str(ref37[i]["gt"]) and bc[i]["gate_pass"] for i in out_ids),
        band_cand_gt_by_list_pos={str(k): sum(ref37[i]["cands"].index(bc[i]) + 1 == k and bc[i]["text"] == str(ref37[i]["gt"]) for i in out_ids) for k in (2, 3, 4, 5)},
        band_cand_highconf=sum(bc[i]["highconf"] for i in out_ids), top1_outcome=cnt(out_ids, lambda i: ref37[i]["top1_actual"]["outcome"]),
        top1_where=cnt(out_ids, W), ids=out_ids)
    A["none"] = dict(
        n=len(none_ids), center_rank=cnt(none_ids, CR), sub=cnt(none_ids, lambda i: none_sub(ref37[i])),
        sub_by_center_rank={cat: cnt([i for i in none_ids if CR(i) == cat], lambda i: none_sub(ref37[i])) for cat, _ in HR if any(CR(i) == cat for i in none_ids)},
        center_rank_by_band_size={k: cnt([i for i in none_ids if geom[i]["fits"] == f], CR) for k, f in (("밴드가 3×3 안에 다 들어감", True), ("밴드가 3×3 보다 큼", False))},
        split_by_band_size={k: cnt([i for i in off_ids if geom[i]["fits"] == f], lambda i: sp[i]) for k, f in (("밴드가 3×3 안에 다 들어감", True), ("밴드가 3×3 보다 큼", False))},
        top1_where=cnt(none_ids, W), top1_where_by_center_rank={cat: cnt([i for i in none_ids if CR(i) == cat], W) for cat, _ in HR if any(CR(i) == cat for i in none_ids)},
        top1_outcome=cnt(none_ids, lambda i: ref37[i]["top1_actual"]["outcome"]), top1_gate_pass=sum(ref37[i]["cands"][0]["gate_pass"] for i in none_ids),
        scan_depth_last_cand_rank=q([int(ref37[i]["cands"][-1]["rank"]) for i in none_ids]),
        band_cells=dict(all=q([band_cells_uncovered(ref37[i])[0] for i in none_ids]), uncovered_gt0=sum(band_cells_uncovered(ref37[i])[1] > 0 for i in none_ids),
                         uncovered_cells=q([band_cells_uncovered(ref37[i])[1] for i in none_ids])),
        scan_depth_by_center_rank={cat: q([int(ref37[i]["cands"][-1]["rank"]) for i in none_ids if CR(i) == cat]) for cat, _ in HR if any(CR(i) == cat for i in none_ids)},
        in_list_low_iou=[low_iou_row(ref37[i]) for i in none_ids if none_sub(ref37[i]).startswith("중심 3×3셀 안 1~5위 셀이 목록에")],
        ids=none_ids)
    below = [i for i in ref37 if W(i) == "밴드 아래(세로 겹침 없음)·가로 겹침"]
    A["below_band_x_overlap"] = dict(n=len(below), split=cnt(below, lambda i: sp[i]), center_rank=cnt(below, CR),
                                     top1_gate_pass=sum(ref37[i]["cands"][0]["gate_pass"] for i in below), top1_outcome=cnt(below, lambda i: ref37[i]["top1_actual"]["outcome"]),
                                     gap_bh=q([gap_bh(ref37[i]["top1_actual"]["orig_box"], band[i], "밴드 아래(세로 겹침 없음)·가로 겹침") for i in below]),
                                     top1_score=q([ref37[i]["cands"][0]["score"] for i in below]),
                                     confirmed_wrong_ids=[i for i in below if ref37[i]["top1_actual"]["outcome"] == "wrong"])
    res["ref"] = A

    # ── B. 팔별 오확정·새 오확정·눈검 큐 사례: 사람 밴드가 있는 것만 가르고, 없는 것은 다른 팔의 정답 확정 상자를 근사로 따로 가른다 ──
    NOBAND = "사람 밴드 없음(이 자로 못 가름)"
    REF_LABEL = "REF(25차 B·고정 기준)"
    sealed = {}
    for tag, folder in (("39", E39), ("43", E43), ("45", E45)):
        p = folder / "queue" / "manifest_sealed.json"
        if p.exists():
            sealed[tag] = [x["id"] for x in json.loads(p.read_text(encoding="utf-8"))["rows"]]
    rows_by, pos_by = {}, {}
    for label, (folder, cfile, _base) in ARMS.items():
        arm = KEY[label]
        rows_by[label] = {r["id"]: r for c in ("datumo", "dc238") for r in jl(folder / f"rows_{c}_{arm}.jsonl")}
        pos_by[label] = json.loads((folder / cfile).read_text(encoding="utf-8"))["rows"][arm]
    assert all(len(v) == 2745 for v in rows_by.values()), {k: len(v) for k, v in rows_by.items()}
    par = Counter()   # 자의 검증 — 43차 REF 저장 후보·행이 37차 행과 같은 모델·좌표계인가
    for i, r in ref37.items():
        c = pos_by[REF_LABEL][i]["cands"]
        par["top1_iou_일치"] += int(abs(c[0]["iou"] - r["cands"][0]["iou_human"]) < 1e-4)
        par["후보_수_일치"] += int(len(c) == len(r["cands"]))
        par["후보_전부_IoU_일치"] += int(len(c) == len(r["cands"]) and all(abs(a["iou"] - b["iou_human"]) < 1e-4 for a, b in zip(c, r["cands"])))
        par["top1_상자_일치"] += int(max(abs(p - v) for p, v in zip(rows_by[REF_LABEL][i]["pred_box_display"], r["top1_actual"]["orig_box"])) == 0)

    def classify(label, i):
        r, hb = rows_by[label][i], band.get(i)
        d = dict(id=i, corpus=r["corpus"], gt_value=r["gt_value"], text=r["reader_text"], score=round(r["detector_score"], 4), top1_box=r.get("pred_box_display"))
        if hb is None:
            d["cls"] = NOBAND
            return d
        c = pos_by[label][i]["cands"]
        d["where"] = where(r.get("pred_box_display"), hb)
        if c[0]["iou"] >= IOU50:
            d["cls"] = "top1 이 혈당 영역(판독·값 오류)"
        else:
            b = next((x for x in c[1:] if x["iou"] >= IOU50), None)
            if b:
                d.update(cls=L_OUT, list_pos=c.index(b) + 1, heat_rank=b["rank"], band_score=round(b["score"], 4), band_gate=b["gate"],
                         score_ratio=round(b["score"] / max(1e-9, c[0]["score"]), 3))
            else:
                d["cls"] = L_NONE
        if i in ref37:
            d["center_rank"] = CR(i)
        return d

    # 근사 혈당 영역: 어느 팔이든 정답 확정한 top1 상자(게이트를 통과하고 정답을 판독한 상자). 사진마다 팔 순서대로 첫 것.
    correct_box = {}
    for label in ARMS:
        for i, r in rows_by[label].items():
            if r["outcome"] == "correct" and r.get("pred_box_display") and i not in correct_box:
                correct_box[i] = dict(arm=label, box=r["pred_box_display"])
    approx_check = Counter(("근사 상자가 사람 밴드와 IoU≥0.5" if iou(v["box"], band[i]) >= IOU50 else "근사 상자가 사람 밴드와 IoU<0.5") for i, v in correct_box.items() if i in band)

    def classify_approx(i):
        """사람 밴드 없는 사진 — REF(37차 행, 전 사진 후보 목록 있음)의 분류. 근사 영역은 다른 팔이 정답 확정한 top1 상자."""
        v = correct_box.get(i)
        if v is None:
            return dict(id=i, cls="정답 확정한 팔 없음(근사 영역 없음)")
        r, c = rows37[i], rows37[i]["cands"]
        d = dict(id=i, approx_arm=v["arm"], gt_value=r["gt"], text=r["top1_actual"]["text"], score=r["top1_actual"]["score"], where=where(r["top1_actual"]["orig_box"], v["box"]))
        if iou(r["top1_actual"]["orig_box"], v["box"]) >= IOU50:
            d["cls"] = "top1 이 혈당 영역 근사(IoU≥0.5)"
            return d
        b = next((x for x in c[1:] if iou(x["orig_box"], v["box"]) >= IOU50), None)
        if b:
            d.update(cls=L_OUT, list_pos=c.index(b) + 1, heat_rank=b["rank"], band_score=round(b["score"], 4), band_gate=b["gate_pass"], band_text=b["text"])
        else:
            d["cls"] = L_NONE
        return d

    def classify_approx_any(label, i):
        """사람 밴드 없는 사진 — 팔의 top1 상자만 가른다(REF 외의 팔은 사람 밴드 553장 밖에 후보 목록 저장이 없다)."""
        v = correct_box.get(i)
        if v is None:
            return dict(id=i, cls="정답 확정한 팔 없음(근사 영역 없음)")
        box = rows_by[label][i].get("pred_box_display")
        return dict(id=i, approx_arm=v["arm"], gt_value=rows_by[label][i]["gt_value"], text=rows_by[label][i]["reader_text"], score=round(rows_by[label][i]["detector_score"], 4),
                    cls="top1 이 혈당 영역 근사(IoU≥0.5)" if iou(box, v["box"]) >= IOU50 else "top1 이 혈당 영역 근사 밖(후보 목록 저장 없음 — 밀림·없음 못 가름)")

    C = lambda xs: dict(Counter(x["cls"] for x in xs))
    withband = lambda xs: [x for x in xs if x["cls"] != NOBAND]
    for label in ARMS:
        rows = rows_by[label]
        wrong = sorted(i for i, r in rows.items() if r["outcome"] == "wrong")
        allc = [classify(label, i) for i in wrong]
        baserows = rows_by[REF_LABEL] if ARMS[label][2] else None
        new = [i for i in wrong if baserows and baserows[i]["outcome"] != "wrong"]
        newc = [classify(label, i) for i in new]
        qids = sealed.get(TAG[label], [])
        qc = [classify(label, i) for i in qids if i in rows and rows[i]["outcome"] == "wrong"]
        nob = [i for i in wrong if i not in band]
        res["arms"][label] = dict(
            n_rows=len(rows), outcome=dict(Counter(r["outcome"] for r in rows.values())), wrong=len(wrong), wrong_split=C(allc), wrong_with_band=withband(allc),
            new_wrong_vs_base=len(new), new_wrong_split=C(newc), new_wrong_with_band=withband(newc),
            queue_n=len(qids), queue_outcome_in_arm=dict(Counter(rows[i]["outcome"] for i in qids if i in rows)), queue_wrong=len(qc), queue_wrong_split=C(qc),
            queue_wrong_with_band=withband(qc),
            wrong_no_band=len(nob), wrong_no_band_approx_split=C([classify_approx(i) for i in nob] if label == REF_LABEL else [classify_approx_any(label, i) for i in nob]),
            wrong_no_band_approx=[classify_approx(i) for i in nob] if label == REF_LABEL else [classify_approx_any(label, i) for i in nob])
    res["approx"] = dict(n_photos_with_correct_box=len(correct_box), n_without_human_band=sum(i not in band for i in correct_box),
                         check_on_human_band=dict(approx_check), wrong_no_band_by_arm={l: res["arms"][l]["wrong_no_band"] for l in ARMS})
    res["parity"] = dict(n=len(ref37), **par)

    pc_all = A["proxy_check"]["all"]
    res["limits"] = ["사람 밴드 상자는 553장(Datumo 346·DC238 207)에만 있다 — 나머지 실촬은 사람이 그린 혈당 영역이 없어 이 자로 못 가른다.",
                     f"열지도 순위(상위 5 제한 없음)는 REF 의 37차 저장 행에만 있고, 그것도 사람 밴드 중심 셀 주변 3×3셀 안의 최고 순위다 — 사람 밴드 553장은 전부 3×3 보다 커서(416 입력에서 폭 중앙값 {A['band_cells']['w']['p50']:.1f}셀·높이 {A['band_cells']['h']['p50']:.1f}셀) 중심에서 먼 곳의 반응은 못 본다(top1 상자가 혈당 영역에 있는 {A['split'][L_ON]}장 중 {pc_all['중심 3×3에 1위 없음·top1 IoU≥0.5']}장은 중심 3×3 에 열지도 1위 셀이 없다).",
                     "목록에 혈당 영역 후보가 없는 경우 저장 행으로 알 수 있는 것은 '가려지지 않은 밴드 셀이 목록이 훑은 깊이(마지막 후보의 열지도 순위) 밖'이라는 것까지다 — 열지도 전체는 저장돼 있지 않아 더 낮은 순위의 반응 강도는 모른다.",
                     "후보 목록(최대 5개)은 NMS(이미 고른 셀과 체비쇼프 거리 1 이하 건너뜀) 뒤 목록이고, 후보의 열지도 순위는 NMS 전 순위다 — 두 숫자는 다르다.",
                     "'밴드 아래·가로 겹침'은 좌표 위치 이름이다 — 날짜·시간 라벨이 있어 붙인 이름이 아니다(눈검 사례 43 q01·q02, 45 q01 에서 그 자리가 시간·날짜 줄이었다). 세로 간격을 밴드 높이 단위로 함께 적었다.",
                     "같은 화면에 혈당값과 날짜·시간이 모두 '읽히는지'는 사진마다 확인하지 않았다 — 사람 밴드가 있고 top1 이 밴드와 IoU<0.5 인 사진이 분석 대상이다.",
                     "사람 밴드 없는 오확정에 쓴 근사 혈당 영역은 다른 팔이 정답 확정한 top1 상자다 — 다른 팔이 정답 확정하지 못한 사진은 가르지 못한다."]
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), **{f"t37_rows_{c}": sha_file(T37 / f"rows_{c}.jsonl") for c in ("datumo", "dc238")},
                                **{f"position_candidates_{KEY[l]}": sha_file(ARMS[l][0] / ARMS[l][1]) for l in ARMS}, queue_manifests={t: sha_file(f / "queue" / "manifest_sealed.json") for t, f in (("39", E39), ("43", E43), ("45", E45))})
    (out / "cp46.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    print("== REF 사람 밴드 553: 판정", A["by_outcome"], "| 분리", A["split"], "| 격자", A["grids"])
    print("   밴드 크기(셀):", A["band_cells"])
    print("   자의 검증(중심 3×3 프록시):", A["proxy_check"])
    for cat, v in A["by_center_rank"].items():
        print(f"   중심3x3 {cat}: n {v['n']} | 분리 {v['split']} | 판정 {v['outcome']} | top1 게이트 {v['top1_gate_pass']} | top1 위치 {v['where']}")
    print("   분리별 판정:", A["outcome_by_split"], "| top1 게이트:", A["top1_gate_pass_by_split"])
    print("   top1 밖 위치:", A["off_band_where"])
    print("   위치 × 분리:", A["where_by_split"])
    print("   세로 간격(밴드 높이 단위):", A["gap_bh_by_where"])
    print("   낮은 IoU 겹침:", {k: v for k, v in A["low_iou_overlap"].items()})
    print("== 밀림:", {k: v for k, v in A["outranked"].items() if k != "ids"})
    print("== 없음:", {k: v for k, v in A["none"].items() if k not in ("ids", "in_list_low_iou", "top1_where_by_center_rank")})
    print("   목록 마지막 후보의 열지도 순위(훑은 깊이):", A["none"]["scan_depth_last_cand_rank"], "| 차수별:", A["none"]["scan_depth_by_center_rank"])
    print("   밴드 셀 수·가려지지 않은 셀 수:", A["none"]["band_cells"])
    print("   목록에 있는 1~5위 셀(낮은 IoU):", A["none"]["in_list_low_iou"])
    print("== top1 이 '밴드 아래·가로 겹침':", {k: v for k, v in A["below_band_x_overlap"].items() if k != "confirmed_wrong_ids"})
    print("== 43차 REF 저장 파일 대 37차 행 일치:", res["parity"])
    print("== 근사 혈당 영역:", {k: v for k, v in res["approx"].items()})
    for label, v in res["arms"].items():
        print(f"== {label}: 판정 {v['outcome']} | 오확정 {v['wrong']} → {v['wrong_split']} | 새 오확정 {v['new_wrong_vs_base']} → {v['new_wrong_split']} | "
              f"눈검 큐 {v['queue_n']}중 오확정 {v['queue_wrong']} → {v['queue_wrong_split']} | 밴드 없는 오확정 {v['wrong_no_band']} → 근사 {v['wrong_no_band_approx_split']}")
    print("out", out / "cp46.json", sha_file(out / "cp46.json")[:16])


if __name__ == "__main__":
    main()
