"""37차 부속 — diag_topk_37.py 의 행 파일(topk_37_*/rows_*.jsonl)에서 거리·게이트·위험 표를 더 낸다. 학습·추론 없음(읽기만).
쓰는 법(assets_dev/train, melotts): python -B -u summarize_topk_37.py <diag_topk_37 출력 폴더>
추가로 보는 것:
- top1 탈락 범주별로 밴드 중심 셀의 열지도 순위(gt_cell_rank)와 "밴드 주변 1칸 안 가장 높은 순위"(best_rank_within_1cell)가
  얼마나 먼지 — 후보를 더 넓혀 봐야 하는지의 거리.
- top1 이 밴드 근처에 있을 때 게이트의 어느 쪽(점수·면적)이 막는지.
- 게이트를 통과한 top1 가운데 사람 밴드와 겹치지 않는 것(엉뚱한 부위를 확정할 위험).
- 36차에서 A→B 로 새로 오확정이 된 Datumo 사진이 이 진단에서 어디에 있는지.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from candidate_paths_smoke import IN_SIZE
from diag_topk_37 import GATE_AREA, GATE_SCORE, loss_category


def lines(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def q(vals):
    v = sorted(vals)
    if not v:
        return None
    return dict(min=v[0], p25=float(np.percentile(v, 25)), median=float(np.median(v)), p75=float(np.percentile(v, 75)), max=v[-1])


def le(vals, cuts):
    return {str(c): sum(1 for x in vals if x <= c) for c in cuts}


def near(c):
    """밴드 근처 — 사람 밴드 상자를 담거나 IoU≥0.5."""
    return c["contains_human"] or c["iou_human"] >= .5


def legs(c):
    """게이트에서 막힌 다리 — 점수·면적."""
    s, a = c["score"] < GATE_SCORE, c["fraction"] < GATE_AREA
    return "+".join(k for k, f in (("score", s), ("area", a)) if f) or "pass"


def t1(r):
    return r["cands"][0]


def crop_contains(c, hb):
    """실제 크롭(crop_pixel_range — ±2px 여백에 프레임으로 잘림)이 사람 밴드 상자를 담는다(엄격). 후보의 명목 orig_box 와 다르다."""
    if not (c["crop_ok"] and c["crop_range"]):
        return False
    x0, y0, x1, y1 = c["crop_range"]
    return bool(x0 <= hb[0] and y0 <= hb[1] and x1 >= hb[2] and y1 >= hb[3])


def iou50(c):
    return c["iou_human"] >= .5


# 위치 판정 네 기준 — 서로 섞지 않는다(Codex 19:32).
CRIT = {"nominal": ("엄격 포함(명목 orig_box)", lambda c: c["contains_human"]),
        "crop": ("엄격 포함(실제 크롭)", lambda c: c["crop_contains"]),
        "iou50": ("IoU ≥ 0.5 단독", iou50),
        "or": ("OR(엄격 포함 명목, IoU ≥ 0.5)", lambda c: c["contains_human"] or c["iou_human"] >= .5)}


def upper_tab(rs, k, gate):
    ok = lambda c: c["crop_ok"] and (c["gate_pass"] if gate else True)
    any_ = lambda r, f: any(ok(c) and f(c) for c in r["cands"][:k])
    out = dict(n=len(rs), read=sum(any_(r, lambda c: c["raw_exact"]) for r in rs))
    for name, (_label, f) in CRIT.items():
        both = lambda c, f=f: f(c) and c["raw_exact"]
        out[f"pos_{name}"] = sum(any_(r, f) for r in rs)
        out[f"both_{name}"] = sum(any_(r, both) for r in rs)
    return out


def loss_cat(r, pos):
    """top1 결과 분류 — 위치 판정 함수 pos 를 명시해서 부른다. 분류 순서 top1 위치 → 판독 → 게이트, 위치 실패 시 5위 안 후보 → 밴드 중심 셀 원시 순위."""
    first = t1(r)
    low = [c for c in r["cands"][1:5] if c["crop_ok"]]
    if first["crop_ok"] and pos(first):
        if not first["raw_exact"]:
            return "D 판독 실패(top1 위치는 됨)"
        return "A top1 성공(위치·판독·게이트)" if first["gate_pass"] else "C 검출 게이트(top1 위치·판독 됨)"
    hit = [c for c in low if pos(c) and c["raw_exact"]]
    if hit:
        return "B1 순위(5위 안에 위치·판독 되는 후보, 게이트 미통과)"
    if any(pos(c) for c in low):
        return "B2 순위+판독(5위 안에 위치는 되는 후보, 판독 실패)"
    if r["ref"]["gt_cell_rank"] <= 5:
        return "E 밴드 중심 셀 원시 순위 5 안, 선택 후보에 근접 상자 없음(크기·억제 미확정)"
    return "F 후보 없음(선택 5개에 근접 후보 없음, 밴드 중심 셀 원시 순위 5 밖)"


def gt_cell(r):
    """사람 밴드 중심이 놓인 격자 셀 — 11차 gt_cell_center 와 같은 식(저장된 상자·letterbox 에서 계산, 추론 없음)."""
    hb, lb, G = r["human_band_box"], r["letterbox"], r["ref"]["grid"]
    gcx = ((hb[0] * lb["r"] + lb["dx"]) + (hb[2] * lb["r"] + lb["dx"])) / 2
    gcy = ((hb[1] * lb["r"] + lb["dy"]) + (hb[3] * lb["r"] + lb["dy"])) / 2
    return min(max(int(gcx / IN_SIZE * G), 0), G - 1), min(max(int(gcy / IN_SIZE * G), 0), G - 1)


def corrections(rows):
    """Codex 19:32 가 요구한 §37 측정·표기 정정분 — 전부 저장 행에서 다시 세고 추가 추론은 없다."""
    orc = [r for r in rows if r["human_band_box"]]
    for r in orc:
        for c in r["cands"]:
            c["crop_contains"] = crop_contains(c, r["human_band_box"])
    K = (1, 3, 5)
    dts, dcs = [r for r in orc if r["corpus"] == "datumo"], [r for r in orc if r["corpus"] == "dc238"]
    faint = [r for r in dcs if r["faint"]]
    upper = dict(all={str(k): upper_tab(orc, k, False) for k in K}, all_gated={str(k): upper_tab(orc, k, True) for k in K},
                 datumo={str(k): upper_tab(dts, k, False) for k in K}, dc238={str(k): upper_tab(dcs, k, False) for k in K},
                 dc238_faint={str(k): upper_tab(faint, k, False) for k in K},
                 dc238_faint_gated={str(k): upper_tab(faint, k, True) for k in K})
    split = lambda rs: dict(n=len(rs), datumo=sum(r["corpus"] == "datumo" for r in rs), dc238=sum(r["corpus"] == "dc238" for r in rs),
                            dc238_faint=sum(r["faint"] for r in rs))
    loss = {}
    for name, (_label, f) in CRIT.items():
        cf = {r["id"]: loss_cat(r, f) for r in orc}
        loss[name] = {cat: split([r for r in orc if cf[r["id"]] == cat]) for cat in sorted(set(cf.values()))}
        assert sum(v["n"] for v in loss[name].values()) == len(orc)
    gpo = [r for r in orc if t1(r)["gate_pass"]]
    far = [r for r in gpo if not CRIT["or"][1](t1(r))]
    far_split = dict(oracle_top1_gate_pass=len(gpo), or_near=len(gpo) - len(far), or_far=len(far),
                     far_iou_zero=sum(t1(r)["iou_human"] == 0 for r in far), far_iou_between_0_and_05=sum(0 < t1(r)["iou_human"] < .5 for r in far),
                     far_nonblank=sum(bool(t1(r)["text"]) for r in far), far_highconf=sum(t1(r)["highconf"] for r in far))
    slot = {}
    for name in ("nominal", "crop", "iou50", "or"):
        cf = {r["id"]: loss_cat(r, CRIT[name][1]) for r in orc}
        for letter in "EF":
            rs = [r for r in orc if cf[r["id"]][0] == letter]
            sel, sup = Counter(), 0
            for r in rs:
                g = gt_cell(r)
                hit = [j for j, c in enumerate(r["cands"], 1) if tuple(c["cell"]) == g]
                if hit:
                    sel[str(hit[0])] += 1
                elif any(max(abs(c["cell"][0] - g[0]), abs(c["cell"][1] - g[1])) <= 1 for c in r["cands"]):
                    sup += 1
            slot[f"{name}:{letter}"] = dict(n=len(rs), gt_cell_selected_by_slot=dict(sorted(sel.items())), gt_cell_suppressed_within_1cell=sup,
                                            gt_cell_rank_median=float(np.median([r["ref"]["gt_cell_rank"] for r in rs])) if rs else None)
    return dict(criteria={k: v[0] for k, v in CRIT.items()}, upper=upper, top1_loss=loss, far_split=far_split, raw_rank_vs_slot=slot,
                note="상한은 오라클이 후보를 고른 값. 게이트 후 추가 후보의 무이득은 위치 정답 553장 범위이고, Datumo 전체 위치 미검증 raw 상한(top1 85→top5 90)과는 다른 수다.")


def dist(rs, cuts):
    """범주 안에서 밴드 중심 셀의 순위·밴드 주변 1칸 안 최고 순위의 분포."""
    g = [r["ref"]["gt_cell_rank"] for r in rs]
    b = [r["ref"]["best_rank_within_1cell"] for r in rs]
    return dict(n=len(rs), gt_cell_rank=q(g), best_rank_within_1cell=q(b), gt_cell_rank_le=le(g, cuts), best_rank_within_1cell_le=le(b, cuts))


def loss_category_near(r):
    """top1 탈락 분해를 교집합 기준(밴드 포함 또는 IoU≥0.5)으로 — diag_topk_37.loss_category 는 엄격 포함 기준이다.
    사람 밴드 상자에 여백이 있어 숫자를 제대로 담은 상자도 엄격 포함에서는 걸러지기 때문에 둘을 나란히 낸다."""
    first = t1(r)
    low = [c for c in r["cands"][1:5] if c["crop_ok"]]
    if first["crop_ok"] and near(first):
        if not first["raw_exact"]:
            return "D 판독 실패"
        return "A top1 성공" if first["gate_pass"] else "C 검출 게이트"
    hit = [c for c in low if near(c) and c["raw_exact"]]
    if hit:
        return "B 순위" if any(c["gate_pass"] for c in hit) else "B 순위+게이트"
    if any(near(c) for c in low):
        return "B 순위+판독"
    if r["ref"]["gt_cell_rank"] <= 5:
        return "E 크기 부족"
    return "F 후보 없음"


def main():
    out = Path(sys.argv[1]).resolve()
    rows = lines(out / "rows_datumo.jsonl") + lines(out / "rows_dc238.jsonl")
    orc = [r for r in rows if r["human_band_box"]]
    cats = {r["id"]: loss_category(r) for r in orc}
    cats_near = {r["id"]: loss_category_near(r) for r in orc}
    cuts = (5, 10, 20, 52, 135)
    split = lambda rs: dict(n=len(rs), datumo=sum(r["corpus"] == "datumo" for r in rs), dc238=sum(r["corpus"] == "dc238" for r in rs),
                            dc238_faint=sum(r["faint"] for r in rs), ids=[r["id"] for r in rs])
    table = lambda cf: {name: split([r for r in orc if cf[r["id"]] == name]) for name in sorted(set(cf.values()))}
    dist_tab = lambda cf: {name: dist([r for r in orc if cf[r["id"]] == name], cuts) for name in sorted(set(cf.values()))}
    top1_loss_near, top1_loss_contains = table(cats_near), table(cats)
    by_cat, by_cat_near = dist_tab(cats), dist_tab(cats_near)
    pos_ok = [r for r in orc if near(t1(r))]
    top1_near = dict(n=len(pos_ok), iou=q([t1(r)["iou_human"] for r in pos_ok]), score=q([t1(r)["score"] for r in pos_ok]),
                     fraction=q([t1(r)["fraction"] for r in pos_ok]), gate_leg=dict(Counter(legs(t1(r)) for r in pos_ok)),
                     raw_exact=sum(t1(r)["raw_exact"] for r in pos_ok),
                     raw_exact_and_gate=sum(t1(r)["raw_exact"] and t1(r)["gate_pass"] for r in pos_ok))
    gp = [r for r in rows if t1(r)["gate_pass"]]
    gpo = [r for r in orc if t1(r)["gate_pass"]]
    far = [r for r in gpo if not near(t1(r))]
    wrong_region = dict(all_photos_top1_gate_pass=len(gp), all_top1_gate_pass_nonblank=sum(bool(t1(r)["text"]) for r in gp),
                        all_top1_gate_pass_highconf=sum(t1(r)["highconf"] for r in gp),
                        oracle_top1_gate_pass=len(gpo), oracle_gate_pass_contains_band=sum(t1(r)["contains_human"] for r in gpo),
                        oracle_gate_pass_near=len(gpo) - len(far), oracle_gate_pass_far=len(far),
                        oracle_gate_pass_far_nonblank=sum(bool(t1(r)["text"]) for r in far),
                        oracle_gate_pass_far_highconf=sum(t1(r)["highconf"] for r in far),
                        oracle_gate_pass_far_ids=[r["id"] for r in far])
    crits = dict(contains=lambda c: c["contains_human"] and c["raw_exact"], iou50=lambda c: near(c) and c["raw_exact"])
    first_hit = {}
    for crit, f in crits.items():
        slot, sc, gated = Counter(), [], 0
        for r in orc:
            for j, c in enumerate(r["cands"], 1):
                if f(c):
                    slot[str(j)] += 1
                    sc.append(c["score"])
                    gated += int(c["gate_pass"])
                    break
        first_hit[crit] = dict(first_slot=dict(sorted(slot.items())), score_of_first_hit=q(sc), first_hit_gate_pass=gated)
    slot_score = {}
    for j in range(5):
        cc = [r["cands"][j] for r in orc if len(r["cands"]) > j and near(r["cands"][j]) and r["cands"][j]["raw_exact"]]
        slot_score[str(j + 1)] = dict(n=len(cc), score=q([c["score"] for c in cc]), gate_pass=sum(c["gate_pass"] for c in cc))
    faint = [dict(id=r["id"], gt=r["gt"], gt_cell_rank=r["ref"]["gt_cell_rank"],
                  cands=[dict(slot=j, score=c["score"], text=c["text"], conf=c["confidence"], contains=c["contains_human"], iou=c["iou_human"])
                         for j, c in enumerate(r["cands"], 1)]) for r in orc if r["faint"]]
    audit = Path(__file__).resolve().parent / "_diag" / "codex_audit_36_20261125" / "audit.json"
    pr = json.loads(audit.read_text(encoding="utf-8"))["paired"]["datumo"] if audit.exists() else {}
    new_wrong = sorted(set(pr.get("unconfirmed->wrong", [])) | set(pr.get("correct->wrong", [])))
    byid = {r["id"]: r for r in rows}
    nwo = [byid[i] for i in new_wrong if i in byid and byid[i]["human_band_box"]]
    link36 = dict(new_wrong_confirmed_a_to_b=len(new_wrong), found=sum(i in byid for i in new_wrong), with_human_band=len(nwo),
                  top1_contains_band=sum(t1(r)["contains_human"] for r in nwo), top1_near=sum(near(t1(r)) for r in nwo),
                  any_candidate_contains_and_exact=sum(any(c["contains_human"] and c["raw_exact"] for c in r["cands"]) for r in nwo),
                  any_candidate_near_and_exact=sum(any(near(c) and c["raw_exact"] for c in r["cands"]) for r in nwo),
                  rows=[dict(id=r["id"], gt=r["gt"], top1=dict(text=t1(r)["text"], score=t1(r)["score"], contains=t1(r)["contains_human"], iou=t1(r)["iou_human"]),
                             best_near_exact=next((c["text"] for c in r["cands"] if near(c) and c["raw_exact"]), None)) for r in nwo])
    res = dict(scope="37차 부속 — top1 탈락 범주별 거리·게이트 다리·엉뚱한 부위 위험·36차 신규 오확정 연결",
               gate=dict(score=GATE_SCORE, area=GATE_AREA), rank_cuts=list(cuts),
               top1_loss_near=top1_loss_near, top1_loss_contains=top1_loss_contains,
               distance_by_category=by_cat, distance_by_category_near=by_cat_near,
               top1_near_band=top1_near, wrong_region=wrong_region, first_hit=first_hit,
               hit_slot_score=slot_score, dc238_faint=faint, link_36=link36, corrected=corrections(rows))
    (out / "topk37_extra.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
