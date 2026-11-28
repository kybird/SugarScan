"""66차 저장 행 독립 재집계 — transition66 의 요약 코드를 부르지 않고 결과 JSON·행 파일(rows_transition.jsonl)·원 행(C·REF)에서 다시 센다.
IoU 는 이 파일의 식으로 사람 밴드 상자와 pred_box_display 에서 직접 다시 계산한다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_66.py _diag/transition66_20261127 _diag/on_dedup65_20261127 _diag/zoom_43_eval_20261126 _diag/oracle_split_20261124
불일치 그룹이 하나라도 있으면 종료 코드 1. 분모 — Datumo 2,507·DC238 양성 207·위치 라벨 553(Datumo 346·DC238 207)."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

d, d65, e43, orc = (Path(x) for x in sys.argv[1:5])
HERE = Path(__file__).resolve().parent
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
lines = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
res = J(d / "transition66.json")
W = lines(d / "rows_transition.jsonl")
ev65, ev43 = J(d65 / "eval" / "eval65.json"), J(e43 / "eval43.json")
Craw = {r["id"]: r for r in lines(d65 / "eval" / "rows_datumo_C.jsonl") + lines(d65 / "eval" / "rows_dc238_C.jsonl")}
Rraw = {r["id"]: r for r in lines(e43 / "rows_datumo_REF.jsonl") + lines(e43 / "rows_dc238_REF.jsonl")}
hb = {r["id"]: [float(v) for v in r["verify"]["band_box"]] for r in lines(orc / "rows_oracle.jsonl") if r.get("limit") and r.get("verify", {}).get("band_box")}
pc = J(e43 / "position_candidates.json")["rows"]["REF"]
th = res["thresholds"]
bad = 0


def grp(name, ok, mine=None, theirs=None):
    global bad
    bad += not ok
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f" | 재계산 {mine} | transition66 {theirs}"))


def iou2(a, b):
    if not a or not b:
        return 0.0
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def stage2(r):
    if r["stage"] == "detector_gate":
        return "검출 관문 거절(" + r["gate_reason"] + ")"
    if r["stage"] == "confirmed":
        return "정답 확정" if r["outcome"] == "correct" else "오답 확정"
    return {"reader": "판독 빈 출력", "value_gate": "값 파싱 실패", "confidence_gate": "확신도 미달"}[r["stage"]]


def cls2(o, n):
    return "new_wrong" if n == "wrong" and o != "wrong" else "resolved_wrong" if o == "wrong" and n != "wrong" else "recovered" if n == "correct" and o != "correct" else "regressed" if o == "correct" and n != "correct" else "unchanged_" + n


# ① 해시 — 결과 기록 = 지금 파일
hb_ = res["hash_bindings"]
grp("결과 자 해시 = 현재 파일", hb_["script_sha256"] == sha(HERE / "transition66.py"))
grp("C 행·REF 행·eval65·eval43·위치 후보·사람 밴드·행 파일 해시 = 기록",
    all(hb_["c_rows"][k] == sha(d65 / "eval" / f"{k}.jsonl") for k in ("rows_datumo_C", "rows_dc238_C")) and all(hb_["ref_rows"][k] == sha(e43 / f"{k}.jsonl") for k in ("rows_datumo_REF", "rows_dc238_REF"))
    and hb_["eval65_json"] == sha(d65 / "eval" / "eval65.json") and hb_["eval43_json"] == sha(e43 / "eval43.json") and hb_["position_candidates"] == sha(e43 / "position_candidates.json")
    and hb_["rows_oracle"] == sha(orc / "rows_oracle.jsonl") and hb_["rows_transition"] == sha(d / "rows_transition.jsonl"))
grp("C 행 = 65차 기록, REF 행 = 43차·65차 기록", all(sha(d65 / "eval" / f"rows_{c}_C.jsonl") == ev65["hash_bindings"]["new_rows"][f"rows_{c}_C"] for c in ("datumo", "dc238"))
    and all(sha(e43 / f"rows_{c}_REF.jsonl") == ev43["hash_bindings"]["rows"][f"{c}_REF"] == ev65["hash_bindings"]["stored_rows"]["REF"][f"rows_{c}_REF"] for c in ("datumo", "dc238")))
# ② 짝짓기
ids_w = [w["id"] for w in W]
grp("행 파일 id = C 행 id = REF 행 id, 중복 0, n 2,745", len(ids_w) == len(set(ids_w)) == 2745 and set(ids_w) == set(Craw) == set(Rraw))
grp("원 행끼리 gt·positive 같음", all(Craw[i]["gt_value"] == Rraw[i]["gt_value"] and Craw[i]["positive"] == Rraw[i]["positive"] for i in Craw))
grp("행 파일의 REF·C outcome·stage·점수 = 원 행", all(w["REF"]["outcome"] == Rraw[w["id"]]["outcome"] and w["C"]["outcome"] == Craw[w["id"]]["outcome"] and w["REF"]["stage"] == Rraw[w["id"]]["stage"]
    and w["C"]["stage"] == Craw[w["id"]]["stage"] and abs(w["C"]["detector_score"] - Craw[w["id"]]["detector_score"]) < 1e-12 for w in W))
grp("위치 라벨 집합 = 사람 밴드 553 = 43차 후보 553", set(hb) == set(pc) and len(hb) == 553 and all(w["position_labeled"] == (w["id"] in hb) for w in W))
grp("분모 Datumo 2,507·DC238 양성 207·혼합 31", sum(w["corpus"] == "datumo" for w in W) == 2507 and sum(w["corpus"] == "dc238" and w["positive"] for w in W) == 207
    and sum(w["corpus"] == "dc238" and not w["positive"] for w in W) == 31)
# ③ 전이 재계산(규칙을 다시 씀) — Datumo
dt = [w for w in W if w["corpus"] == "datumo"]
T = {w["id"]: cls2(w["REF"]["outcome"], w["C"]["outcome"]) for w in dt}
grp("행 파일의 transition 열 = 재분류", all(T[w["id"]] == w["transition"] for w in dt))
cnt = Counter(T.values())
grp("Datumo 전이 36·19·39·33 (카드 값 = 65차 기록)", (cnt["new_wrong"], cnt["resolved_wrong"], cnt["recovered"], cnt["regressed"]) == (36, 19, 39, 33)
    and res["datumo"]["sets"] == {"new_wrong": 36, "resolved_wrong": 19, "recovered": 39, "regressed": 33}
    and all(res["transitions"][k]["n"] == cnt[k] == ev65["transitions"]["datumo:C_vs_REF"][m] for k, m in (("new_wrong", "n_new_wrong"), ("resolved_wrong", "n_resolved_wrong"), ("recovered", "n_recovered"), ("regressed", "n_regressed"))))
mx = {o: dict(Counter(w["C"]["outcome"] for w in dt if w["REF"]["outcome"] == o)) for o in ("correct", "wrong", "unconfirmed")}
grp("Datumo 결과 행렬", {o: {k: mx[o].get(k, 0) for k in ("correct", "wrong", "unconfirmed")} for o in mx} == {o: {k: res["datumo"]["matrix"][o].get(k, 0) for k in ("correct", "wrong", "unconfirmed")} for o in mx})
# ④ 전이별 마지막 단계 분포·교차표
for k in ("new_wrong", "resolved_wrong", "recovered", "regressed"):
    ids = [w["id"] for w in dt if T[w["id"]] == k]
    t = res["transitions"][k]
    rs, cs_ = Counter(stage2(Rraw[i]) for i in ids), Counter(stage2(Craw[i]) for i in ids)
    cross = {(stage2(Rraw[i]), stage2(Craw[i])) for i in ids}
    cross_n = Counter((stage2(Rraw[i]), stage2(Craw[i])) for i in ids)
    ok = dict(rs) == t["ref_last_stage"] and dict(cs_) == t["c_last_stage"] and sum(rs[s] for s in rs if s.startswith("검출")) == t["ref_rejected_at_gate"] and sum(cs_[s] for s in cs_ if s.startswith("검출")) == t["c_rejected_at_gate"]
    ok = ok and all(t["cross_last_stage"]["rows"][a][b] == cross_n[(a, b)] for a, b in cross) and t["cross_last_stage"]["n"] == len(ids)
    grp(f"전이 {k}: 마지막 단계 분포·관문 거절 수·교차표", ok, (dict(rs), dict(cs_)), (t["ref_last_stage"], t["c_last_stage"]))
# ⑤ 위치 — IoU 를 직접 다시 계산
P = {}
Wm = {w["id"]: w for w in W}
for i in hb:
    for arm, rows in (("REF", Rraw), ("C", Craw)):
        pb = [float(v) for v in rows[i]["pred_box_display"]]
        P[(arm, i)] = dict(iou=iou2(pb, hb[i]), gate=rows[i]["detector_score"] >= th["detector"] and rows[i]["detector_fraction"] >= th["min_fraction"])
        if arm == "REF":
            assert abs(P[(arm, i)]["iou"] - float(pc[i]["cands"][0]["iou"])) <= 1e-4 and P[(arm, i)]["gate"] == bool(pc[i]["cands"][0]["gate"])
        else:
            assert abs(P[(arm, i)]["iou"] - float(rows[i]["position"]["iou"])) <= 1e-4 and P[(arm, i)]["gate"] == bool(rows[i]["position"]["gate"])
        assert abs(Wm[i]["C" if arm == "C" else "REF"]["iou"] - P[(arm, i)]["iou"]) < 1e-12
grp("위치 553: REF 43차 후보 IoU·gate, C position IoU·gate, 행 파일 IoU = 재계산", True)
summ = lambda arm, ids: dict(n=len(ids), iou_ge_05=sum(P[(arm, i)]["iou"] >= .5 for i in ids), gate=sum(P[(arm, i)]["gate"] for i in ids), both=sum(P[(arm, i)]["iou"] >= .5 and P[(arm, i)]["gate"] for i in ids),
                             blocked=sum(P[(arm, i)]["iou"] >= .5 and not P[(arm, i)]["gate"] for i in ids), iou_zero=sum(P[(arm, i)]["iou"] == 0 for i in ids))
for arm in ("REF", "C"):
    s = summ(arm, list(hb))
    t = res["position"][arm]
    grp(f"위치 553 {arm}: IoU≥.50·관문 통과·둘 다·막힘·IoU 0", (s["iou_ge_05"], s["gate"], s["both"], s["blocked"], s["iou_zero"]) == (t["iou_ge_05"], t["gate_pass"], t["iou_ge_05_and_gate"], t["iou_ge_05_not_gate"], t["iou_zero"])
        and s["both"] == ev65["position"]["table"][arm]["all"]["top1:iou50:gated"] and s["iou_ge_05"] == ev65["position"]["table"][arm]["all"]["top1:iou50"], s, t)
    blk = [i for i in hb if P[(arm, i)]["iou"] >= .5 and not P[(arm, i)]["gate"]]
    src = Rraw if arm == "REF" else Craw
    rs_ = Counter("score+area" if src[i]["detector_score"] < th["detector"] and src[i]["detector_fraction"] < th["min_fraction"]
                  else "score" if src[i]["detector_score"] < th["detector"] else "area" for i in blk)
    grp(f"막힌 사진 {arm}: 수·사유(점수)·점수 중앙값", len(blk) == res["blocked_at_gate"][arm]["n"] and dict(rs_) == res["blocked_at_gate"][arm]["reasons"]
        and abs(sorted(src[i]["detector_score"] for i in blk)[len(blk) // 2] - res["blocked_at_gate"][arm]["score_median"]) < 1e-3, (len(blk), dict(rs_)), (res["blocked_at_gate"][arm]["n"], res["blocked_at_gate"][arm]["reasons"]))
blkR = {i for i in hb if P[("REF", i)]["iou"] >= .5 and not P[("REF", i)]["gate"]}
blkC = {i for i in hb if P[("C", i)]["iou"] >= .5 and not P[("C", i)]["gate"]}
grp("막힌 사진 겹침 37", len(blkR & blkC) == res["blocked_at_gate"]["overlap"] == 37)
for k in ("new_wrong", "resolved_wrong", "recovered", "regressed"):
    ids = [w["id"] for w in dt if T[w["id"]] == k]
    lab = [i for i in ids if i in hb]
    t = res["transitions"][k]["position"]
    mc = (len(lab), len(ids) - len(lab), sum(P[("C", i)]["iou"] >= .5 for i in lab), sum(P[("C", i)]["gate"] for i in lab))
    mr = (len(lab), len(ids) - len(lab), sum(P[("REF", i)]["iou"] >= .5 for i in lab), sum(P[("REF", i)]["gate"] for i in lab))
    grp(f"전이 {k} 위치: 라벨 수·미상 수·IoU≥.50·관문 통과 (REF·C)", mc == (t["C"]["n_labeled"], t["C"]["n_unknown"], t["C"]["iou_ge_05"], t["C"]["gate_pass"])
        and mr == (t["REF"]["n_labeled"], t["REF"]["n_unknown"], t["REF"]["iou_ge_05"], t["REF"]["gate_pass"]), (mr, mc), (t["REF"]["n_labeled"], t["C"]["n_labeled"]))
# ⑥ 새 오확정 — 자릿수 관계를 다시 분류
nw = [w["id"] for w in dt if T[w["id"]] == "new_wrong"]
few = same = more = suf = pre = 0
for i in nw:
    g, p = str(int(Craw[i]["gt_value"])), Craw[i]["reader_text"]
    if len(p) < len(g):
        few += 1
        suf += g.endswith(p)
        pre += g.startswith(p)
    same += len(p) == len(g)
    more += len(p) > len(g)
rc = res["new_wrong"]["c_read_class"]
grp("새 오확정 36: 자릿수 적음 24(뒷자리만 9·앞자리만 3·부분 일치 아님 12)·같음 10·초과 2", (few, suf, pre, few - suf - pre, same, more) == (24, 9, 3, 12, 10, 2)
    and rc["앞자리 소실(뒷자리만)"] == 9 and rc["뒷자리 소실(앞자리만)"] == 3 and rc["자릿수 부족(부분 일치 아님)"] == 12 and rc["자릿수 초과"] == 2
    and sum(v for k, v in rc.items() if k.startswith("자릿수 같음")) == 10 and res["new_wrong"]["position_verifiable"] == sum(i in hb for i in nw) == 3 and res["new_wrong"]["position_unknown"] == 33
    and all(Craw[i]["crop_ok"] for i in nw) and res["new_wrong"]["c_crop_ok"] == 36)
grp("새 오확정 행 목록 36 = 재산 목록", sorted(x["id"] for x in res["new_wrong"]["rows"]) == sorted(nw))
# ⑦ DC238 양성
dp = [w["id"] for w in W if w["corpus"] == "dc238" and Craw[w["id"]]["positive"]]
lost = [i for i in dp if Rraw[i]["outcome"] == "correct" and Craw[i]["outcome"] != "correct"]
grp("DC238 양성: REF 정답 2 → C 0, 잃은 2행 = 기록", len(lost) == 2 and Craw and sum(Rraw[i]["outcome"] == "correct" for i in dp) == 2 and sum(Craw[i]["outcome"] == "correct" for i in dp) == 0
    and sorted(x["id"] for x in res["dc238_positive"]["lost_correct_rows"]) == sorted(lost) and res["dc238_positive"]["sets"]["regressed"] == 2)
grp("DC238 잃은 2행의 C 단계 = 확신도 미달 1·검출 관문 거절(score) 1", Counter(stage2(Craw[i]) for i in lost) == Counter({"확신도 미달": 1, "검출 관문 거절(score)": 1}))
for arm in ("REF", "C"):
    s = summ(arm, dp)
    t = res["dc238_positive"]["position"][arm]
    grp(f"DC238 위치 {arm}: IoU≥.50·관문 통과·둘 다·막힘", (s["iou_ge_05"], s["gate"], s["both"], s["blocked"]) == (t["iou_ge_05"], t["gate_pass"], t["iou_ge_05_and_gate"], t["iou_ge_05_not_gate"]))
# ⑧ 기기·자릿수 표의 합
for key, nm in (("by_device", "기기"), ("by_digits", "자릿수")):
    tab = res[key]["table"]
    tot = {k: sum(v[k] for v in tab.values()) for k in ("n", "REF_correct", "REF_wrong", "C_correct", "C_wrong", "new_wrong", "recovered", "regressed", "resolved_wrong")}
    grp(f"{nm} 표 합 = Datumo 총계(2,507·59·23·65·40·36·39·33·19)", tot == dict(n=2507, REF_correct=59, REF_wrong=23, C_correct=65, C_wrong=40, new_wrong=36, recovered=39, regressed=33, resolved_wrong=19), tot)
grp("기기 키 빈 행 = 기록(unknown)", sum(1 for w in dt if not Craw[w["id"]]["device_key"]) == res["by_device"]["unknown"])
# ⑨ 판
man = J(d / "panels" / "manifest_public.json")["rows"]
grp("판 파일·sha·개수 ≤6", all((d / "panels" / m["png"]).is_file() and sha(d / "panels" / m["png"]) == m["sha256"] for m in man) and len(man) == res["panels"]["n"] <= 6, len(man), res["panels"]["n"])
grp("판 매니페스트 해시 = 기록", sha(d / "panels" / "manifest_public.json") == res["panels"]["public_sha256"])
grp("결과 JSON 이음새(행 파일 2,745줄·gate 통과·전이 재현)", len(W) == 2745 and res["gate"]["passed"] is True and all(res["datumo"]["reproduce_65th"].values()))
print("mismatch groups", bad)
sys.exit(1 if bad else 0)
