"""71차 보조 진단 1 — 저장 행만으로 가른다(추론 0). 검토자 카드 AC#3 의 '실경로만 막히는지' 를 읽기 위한 분해다.
① 553 장면(위치 라벨)에서 같은 체크포인트의 사람 밴드 크롭 판독(곡선 human553)과 검출기 상자 크롭 판독(실경로 행)을 장면 단위로 짝지어
   둘 다 정답 / 사람 크롭만 정답 / 검출기 크롭만 정답 / 둘 다 오답, 그리고 관문 통과·확정 정답 수를 센다.
② 두 상자의 비슷함은 IoU 가르기가 아니라 **교집합의 크기**로 본다(사용자 지시 2026-11-28: 사람 크롭은 그릴 때마다 달라 정확히 맞을 수 없다).
   장면별 교집합 면적(px²) 과 사람 밴드 상자 면적 대비 비율을 내고, 그 비율 구간(없음·25% 미만·25~50%·50~75%·75% 이상)마다
   사람 크롭 정답·검출기 크롭 정답·검출기 관문 통과 수를 센다.
③ 검출기 관문 통과 수는 같은 검출기·같은 크롭이라 점·팔과 무관해야 한다 — 확인.
출력: _diag/reader_budget_curve71_20261128/eval/diag71_gap.json (정본 산출). 사용: C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u diag71_gap.py"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
D71 = HERE / "_diag" / "reader_budget_curve71_20261128"
E = D71 / "eval"
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
import candidate_paths_smoke as cps

T0 = time.perf_counter()
A, B = "b0", "b12"
ARMS, PT = (A, B), ("5000", "10000", "20000")
STRATA = ["겹침 없음", "25% 미만", "25~50%", "50~75%", "75% 이상"]


def overlap(hb, db):
    """두 상자의 교집합 면적(px²) 과 그것의 사람 상자·검출기 상자 면적 대비 비율."""
    x0, y0 = max(min(hb[0], hb[2]), min(db[0], db[2])), max(min(hb[1], hb[3]), min(db[1], db[3]))
    x1, y1 = min(max(hb[0], hb[2]), max(db[0], db[2])), min(max(hb[1], hb[3]), max(db[1], db[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ah = abs(hb[2] - hb[0]) * abs(hb[3] - hb[1])
    ad = abs(db[2] - db[0]) * abs(db[3] - db[1])
    return dict(inter_px=inter, cover_human=(inter / ah if ah else 0.0), cover_detector=(inter / ad if ad else 0.0), human_area=ah, detector_area=ad)


def stratum(c):
    return STRATA[0] if c <= 0 else STRATA[1] if c < .25 else STRATA[2] if c < .5 else STRATA[3] if c < .75 else STRATA[4]


def fixtures():
    """자명한 경우 — 완전 일치=1·겹침 없음=0·반쪽=0.5·안에 들어간 작은 상자=검출기 상자 전부(1.0)·사람 상자의 9%·네 점에서 겹침=사람 상자의 25%."""
    same = overlap((0, 0, 10, 10), (0, 0, 10, 10))
    none = overlap((0, 0, 10, 10), (20, 20, 30, 30))
    half = overlap((0, 0, 10, 10), (0, 0, 10, 5))
    inner = overlap((0, 0, 10, 10), (2, 2, 5, 5))
    rev = overlap((0, 0, 10, 10), (5, 5, 15, 15))
    return dict(same=(same["inter_px"], same["cover_human"]), none=(none["inter_px"], none["cover_human"]), half=(half["inter_px"], half["cover_human"]),
                inner=(inner["inter_px"], inner["cover_human"], inner["cover_detector"]), rev=(rev["inter_px"], rev["cover_human"]),
                ok=(same["inter_px"] == 100 and same["cover_human"] == 1 and none["inter_px"] == 0 and half["inter_px"] == 50 and half["cover_human"] == .5
                    and inner["inter_px"] == 9 and inner["cover_human"] == .09 and inner["cover_detector"] == 1 and rev["inter_px"] == 25 and rev["cover_human"] == .25))


fx = fixtures()
assert fx["ok"], fx
ev = J(E / "curve71.json")
pre = J(D71 / "prereg71.json")
assert ev["smoke"] is False and ev["gate"]["passed"] is True
crow = jsonl(E / "curve_rows71.jsonl")
hum = pre["curves"]["human553"]["rows"]
hid = [x["id"] for x in hum]
assert len(hid) == 553 and len(set(hid)) == 553
import eval_confuse_39 as e39
import verify_path_contract_32 as vpc
hb = {x["id"]: [float(v) for v in x["verify"]["band_box"]] for x in e39.jsonl(HERE / "_diag/oracle_split_20261124/rows_oracle.jsonl")
      if x.get("limit") and x.get("verify", {}).get("band_box")}
assert set(hb) == set(hid), "553 id 집합이 oracle 과 다르다"
realA = {r["id"]: r for r in jsonl(E / f"rows_real71_{A}_5000.jsonl")}
ov = {i: overlap(hb[i], [float(v) for v in realA[i]["pred_box_display"]]) for i in hid}
# 교집합·합집합으로 만든 IoU 가 기존 box_iou 와 같은지(식의 자기 검증)
assert all(abs(ov[i]["inter_px"] / (ov[i]["human_area"] + ov[i]["detector_area"] - ov[i]["inter_px"]) - float(vpc.box_iou(realA[i]["pred_box_display"], hb[i]))) < 1e-9
           for i in hid if ov[i]["inter_px"] > 0)
ch = np.array([ov[i]["cover_human"] for i in hid])
ip = np.array([ov[i]["inter_px"] for i in hid])
q = lambda v: [float(x) for x in np.quantile(v, [0, .25, .5, .75, .95, 1])]
res = dict(scope="71차 보조 진단 1 — 저장 행 분해(추론 0). 사람 크롭 대 검출기 크롭 짝(553 장면)·두 상자의 교집합 크기 구간별 판독·검출기 관문 통과 수의 점·팔 불변 확인.",
           rule="두 상자가 얼마나 비슷한가는 교집합의 크기로 본다(사용자 지시 2026-11-28). 구간은 교집합 면적 ÷ 사람 밴드 상자 면적: " + "·".join(STRATA) + ". IoU 0.5 가르기를 쓰지 않는다.",
           fixtures=fx, n=553, strata=STRATA,
           summary=dict(inter_px_quantiles_0_25_50_75_95_100=[round(x) for x in q(ip)], cover_human_quantiles_0_25_50_75_95_100=[round(x, 4) for x in q(ch)],
                        n_by_stratum={s: int(sum(1 for i in hid if stratum(ov[i]["cover_human"]) == s)) for s in STRATA},
                        note="교집합 면적(px²) 은 사진 해상도에 따라 크기가 다르다 — 구간은 사람 밴드 상자 면적 대비 비율로 나눴다"),
           gap={}, stages={}, rows=[dict(id=i, **{k: round(v, 6) for k, v in ov[i].items()}) for i in hid])
stage_totals_ok = True
for a in ARMS:
    res["gap"][a], res["stages"][a] = {}, {}
    for p in PT:
        hrow = {r["i"]: r for r in crow if r["arm"] == a and str(r["step"]) == p and r["set"] == "human553"}
        real = {r["id"]: r for r in jsonl(E / f"rows_real71_{a}_{p}.jsonl")}
        pos = {x: k for k, x in enumerate(hid)}
        H = {hid[k]: (q_["text"] == q_["value"]) for k, q_ in hrow.items()}
        D, gate, conf_c, blank_h, blank_d = {}, 0, 0, 0, 0
        for i in H:
            r = real[i]
            D[i] = (str(r["text"]) == str(r["gt"]))
            jj = cps.classify_v2(r["detector_score"], r["detector_fraction"], r["text"], r["conf"], dict(source=r["source"], value=r["gt"]))
            gate += jj["stage"] != "detector_gate"
            conf_c += jj["outcome"] == "correct"
            blank_d += not str(r["text"] or "").strip()
            blank_h += not str(hrow[pos[i]]["text"] or "").strip()
        human_only = [i for i in H if H[i] and not D[i]]
        by = {}
        for s in STRATA:
            ids = [i for i in H if stratum(ov[i]["cover_human"]) == s]
            by[s] = dict(n=len(ids), human_crop_exact=sum(H[i] for i in ids), detector_crop_exact=sum(D[i] for i in ids),
                         detector_gate_pass=sum(real[i]["detector_score"] >= cps.GATE_SCORE and real[i]["detector_fraction"] >= cps.GATE_AREA for i in ids),
                         both=sum(H[i] and D[i] for i in ids))
        res["gap"][a][p] = dict(n=len(H), human_crop_exact=sum(H.values()), detector_crop_exact=sum(D.values()),
                                both=sum(H[i] and D[i] for i in H), human_only=len(human_only),
                                detector_only=sum(D[i] and not H[i] for i in H), neither=sum(not H[i] and not D[i] for i in H),
                                gap=sum(H.values()) - sum(D.values()), detector_gate_pass=gate, confirmed_correct=conf_c,
                                human_blank=blank_h, detector_blank=blank_d, by_intersection=by,
                                human_only_by_intersection={s: sum(1 for i in human_only if stratum(ov[i]["cover_human"]) == s) for s in STRATA})
        s = ev["real_path"][a][p]["summary"]
        res["stages"][a][p] = dict(datumo=s["datumo"]["positive"]["stage"], dc238=s["dc238"]["positive"]["stage"], trap=s["dc238"]["trap"]["confirmed"])
        stage_totals_ok = stage_totals_ok and sum(s["datumo"]["positive"]["stage"].values()) == 2507 and sum(s["dc238"]["positive"]["stage"].values()) == 207
res["stage_totals_ok"] = bool(stage_totals_ok)
dg0 = (res["stages"][A]["5000"]["datumo"]["detector_gate"], res["stages"][A]["5000"]["dc238"]["detector_gate"])
res["detector_gate_counts"] = dict(datumo=dg0[0], dc238=dg0[1])
res["detector_gate_invariant_across_arms_points"] = bool(all((res["stages"][a][p]["datumo"]["detector_gate"], res["stages"][a][p]["dc238"]["detector_gate"]) == dg0 for a in ARMS for p in PT))
res["hash_bindings"] = dict(script_sha256=sha(Path(__file__)), curve71_json=sha(E / "curve71.json"), curve_rows71=sha(E / "curve_rows71.jsonl"), prereg71_json=sha(D71 / "prereg71.json"),
                            rows_oracle=sha(HERE / "_diag/oracle_split_20261124/rows_oracle.jsonl"),
                            **{f"rows_real71_{a}_{p}": sha(E / f"rows_real71_{a}_{p}.jsonl") for a in ARMS for p in PT})
res["seconds"] = round(time.perf_counter() - T0, 1)
assert not (E / "diag71_gap.json").exists(), "diag71_gap.json 이 이미 있다 — 덮어쓰지 않는다"
(E / "diag71_gap.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("fixtures", fx["ok"], "| 구간별 장면 수", res["summary"]["n_by_stratum"], "| 교집합 px² 분위", res["summary"]["inter_px_quantiles_0_25_50_75_95_100"], "| 사람 상자 대비", res["summary"]["cover_human_quantiles_0_25_50_75_95_100"])
for a in ARMS:
    for p in PT:
        g = res["gap"][a][p]
        print(f"{a} {p}: 사람 크롭 {g['human_crop_exact']}/553 · 검출기 크롭 {g['detector_crop_exact']}/553 · 둘 다 {g['both']} · 사람만 {g['human_only']} · 검출기만 {g['detector_only']} · 둘 다 오답 {g['neither']} · 관문 통과 {g['detector_gate_pass']} · 확정 정답 {g['confirmed_correct']}")
        for s in STRATA:
            b = g["by_intersection"][s]
            print(f"    {s}: n {b['n']} 사람 {b['human_crop_exact']} 검출기 {b['detector_crop_exact']} 둘 다 {b['both']} 관문 통과 {b['detector_gate_pass']} | 사람만 정답 {g['human_only_by_intersection'][s]}")
print("검출기 관문 수 점·팔 불변", res["detector_gate_invariant_across_arms_points"], res["detector_gate_counts"], "| sha", sha(E / "diag71_gap.json")[:16], f"{res['seconds']}s")
