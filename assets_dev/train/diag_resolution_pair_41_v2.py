"""41차 v2 — 같은 짝진 진단의 표본만 바로잡기 (2026-11-25, 무학습).

Codex 2026-11-25 23:24 지시(원문): "사전등록 정렬이 코퍼스에 편향되어 DC238 62장·Datumo 2장이다. … 현재 결과는 이 표본 기술로만
보존한다. 새 가설·학습 전에 같은 짝진 진단의 표본만 바로잡는다. 41차 v2는 새 out에 결과 보존, 현재 41차 파일 덮어쓰기 금지.
표본 규칙을 실행 전 카드에 기록. Datumo 32·DC238 32. 코퍼스별 전역 top1 IoU>=.5 성공 8·실패 24를 목표로, 각 통합층 안에서
기존 416 밴드 크기 사분위를 가능한 한 고르게 뽑는다. stratum 안에서는 sha256('41-v2:'+corpus+':'+id) 오름차순. groups_freeze의
session_key와 dhash8_component로 연결된 기존 촬영/유사 장면은 우선 그룹당 1장, 그룹이 모자라면 부족 수와 중복 사유를 별도
표기하고 해당 코퍼스 안에서만 목표를 채운다. 결과·A/B 점수·가독성은 표본 선정에 사용 금지. 창 규칙, A/B 입력, REF, 좌표
변환, 지표는 그대로. 두 코퍼스 각각과 전체 보고, 기존 창 배율과 cap 여부도 분리. 41차 원본 통계와 혼합하지 않는다."

규칙은 실행 전 카드 note(23:29)에 적은 것과 같다. 창·A/B 입력·REF·좌표·지표 계산은 diag_resolution_pair_41.py 의 함수를
그대로 import 해 쓴다(그 파일은 손대지 않는다). 표본 선정에는 고정 행의 IoU·밴드 크기·그룹 키만 쓴다.

사용(assets_dev/train, melotts python -B -u): diag_resolution_pair_41_v2.py --oracle _diag/oracle_split_20261124
    --combo _diag/combo_2x2_20261125 --rank _diag/rank_ab_20261125 --freeze _diag/real_photo_groups_freeze_20261122_v2/groups_freeze.json
    --out <새 폴더> [--panels 8]
"""
import argparse
import hashlib
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import diag_resolution_pair_41 as v1
import measure_digit_appearance as mda
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import GATE_AREA, GATE_SCORE, IN_SIZE, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
TARGET = dict(datumo=dict(success=8, failure=24), dc238=dict(success=8, failure=24))
T0 = time.perf_counter()
sha_file, dump, jsonl = v1.sha_file, v1.dump, v1.jsonl


def order_key(corpus, pid):
    return hashlib.sha256(f"41-v2:{corpus}:{pid}".encode("utf-8")).hexdigest()


def components(pop, fzr):
    """코퍼스 안에서 session_key 과 dhash8_component 로 연결된 연결 성분(키가 None 인 것은 연결 아님)."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    links = defaultdict(list)
    for q in pop:
        fr = fzr[q["id"]]
        for kind in ("session_key", "dhash8_component"):
            v = fr.get(kind)
            if v is not None:
                links[(q["corpus"], kind, str(v))].append(q["id"])
    for ids in links.values():
        for i in ids[1:]:
            parent[find(ids[0])] = find(i)
    return {q["id"]: find(q["id"]) for q in pop}


def sample_v2(pop, fzr):
    """카드에 먼저 적은 규칙 — 코퍼스별 성공 8·실패 24, 크기 사분위 계급별 2·6 장, 해시 순서, 1차 통과는 그룹당 1장,
    2차 통과는 부족분을 같은 코퍼스 안에서 채우고 중복 사유를 남긴다."""
    grp = components(pop, fzr)
    picks, info = [], {}
    for corpus, tgt in TARGET.items():
        cp = [q for q in pop if q["corpus"] == corpus]
        cuts = [float(np.quantile([q["short416"] for q in cp], k / 4)) for k in (1, 2, 3)]
        for q in cp:
            q["pos"] = "success" if q["iou"] >= 0.5 else "failure"
            q["qclass"] = int(sum(q["short416"] >= c for c in cuts))
        per = dict(success=tgt["success"] // 4, failure=tgt["failure"] // 4)
        used, taken, first = set(), {}, {}
        for pos in ("success", "failure"):
            for qc in range(4):
                got = 0
                for q in sorted([q for q in cp if q["pos"] == pos and q["qclass"] == qc], key=lambda q: order_key(corpus, q["id"])):
                    if got >= per[pos]:
                        break
                    g = grp[q["id"]]
                    if g in used:
                        continue
                    used.add(g)
                    taken[q["id"]] = dict(id=q["id"], corpus=corpus, pos=pos, qclass=qc, group=g, dup=None)
                    first[g] = q["id"]
                    got += 1
        first_pass = dict(Counter(p["pos"] for p in taken.values()))
        for pos in ("success", "failure"):
            need = tgt[pos] - sum(p["pos"] == pos for p in taken.values())
            while need > 0:
                have = Counter(p["qclass"] for p in taken.values() if p["pos"] == pos)
                deficit = sorted(range(4), key=lambda qc: (-((per[pos] - have[qc]) if have[qc] < per[pos] else 0), qc))
                cands = sorted([q for q in cp if q["pos"] == pos and q["id"] not in taken], key=lambda q: (deficit.index(q["qclass"]) if have[q["qclass"]] < per[pos] else 4 + deficit.index(q["qclass"]), order_key(corpus, q["id"])))
                if not cands:
                    break
                q = cands[0]
                g = grp[q["id"]]
                fr, fr0 = fzr[q["id"]], fzr.get(first[g]) if g in first else None
                why = [k for k in ("session_key", "dhash8_component") if fr0 is not None and fr.get(k) is not None and fr.get(k) == fr0.get(k)]
                taken[q["id"]] = dict(id=q["id"], corpus=corpus, pos=pos, qclass=q["qclass"], group=g,
                                      dup=dict(kind="group" if why else "class", shared=why, first_in_group=first.get(g)))
                first.setdefault(g, q["id"])
                need -= 1
        info[corpus] = dict(population=len(cp), cuts_416px=[round(c, 2) for c in cuts], groups=len(set(grp[q["id"]] for q in cp)),
                            target=tgt, first_pass_groups=first_pass, picked=dict(Counter(p["pos"] for p in taken.values())),
                            by_qclass={pos: dict(sorted(Counter(p["qclass"] for p in taken.values() if p["pos"] == pos).items())) for pos in ("success", "failure")},
                            duplicates=[p for p in taken.values() if p["dup"]], pool_by_pos=dict(Counter(q["pos"] for q in cp)),
                            pool_by_pos_qclass={f"{pos}:{qc}": sum(q["pos"] == pos and q["qclass"] == qc for q in cp) for pos in ("success", "failure") for qc in range(4)})
        picks += list(taken.values())
    return picks, info


def measure(im, quad_in, gt):
    try:
        mm = mda.measure(im, quad_in, str(gt))
        row = mm.get("row") or {}
        return dict(digit_h=row.get("digit_h"), stroke_px=row.get("stroke_px"), stroke_ratio=row.get("stroke_ratio"), contrast=row.get("contrast"),
                    ruler_stroke=row.get("ruler_stroke"), flags=list(mm.get("flags", [])), info=list(mm.get("info", [])))
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {e}")


def scene(q, p, sel, fx, quad, dev):
    display, meta = sw.load_display(p["path"])
    H, W = display.shape
    hb = q["hb"]
    wx, wy, side, winfo = v1.window(hb, W, H)
    a, b, m = v1.arm_inputs(display, wx, wy, side)
    s, k4 = m["s"], IN_SIZE / m["s"]
    rec = dict(id=q["id"], corpus=q["corpus"], gt=p["gt"], pos=q["pos"], qclass=q["qclass"], short416=round(q["short416"], 2), r_full=round(q["r_full"], 5), hb=hb,
               stratum=f"{q['corpus']}:{q['pos']}:Q{q['qclass'] + 1}", raw=[meta["raw_w"], meta["raw_h"]], exif=meta["exif_orientation"], disp=[W, H],
               letterbox={kk: m[kk] for kk in ("r", "dx", "dy", "nh", "nw", "padding")}, window=dict(x0=m["ix0"], y0=m["iy0"], side=s, **winfo),
               interp=m["interp"], gain=round(k4 / m["r"], 4), band_short_in_window=round(min(hb[2] - hb[0], hb[3] - hb[1]) * k4, 2), arms={})
    pf, _lg = v1.top1(sel, letterbox(display, IN_SIZE)[0], dev)
    rec["parity_full_frame"] = dict(score=bool(round(pf["score"], 5) == fx["detector_score"]), fraction=bool(round(pf["fraction"], 6) == fx["detector_fraction"]))
    quad_in = np.float32([[(x - m["ix0"]) * k4, (y - m["iy0"]) * k4] for x, y in quad])
    for arm, im in (("A", a), ("B", b)):
        pb, _lg = v1.top1(sel, im, dev)
        box = [m["ix0"] + pb["lbx"][0] * s / IN_SIZE, m["iy0"] + pb["lbx"][1] * s / IN_SIZE, m["ix0"] + pb["lbx"][2] * s / IN_SIZE, m["iy0"] + pb["lbx"][3] * s / IN_SIZE]
        rec["arms"][arm] = dict(score=round(pb["score"], 5), fraction=round(pb["fraction"], 6), gate=bool(pb["score"] >= GATE_SCORE and pb["fraction"] >= GATE_AREA),
                                cell=[int(pb["cell"][0]), int(pb["cell"][1])], disp_box=[round(v, 2) for v in box], **v1.position(box, hb, display.shape), ruler=measure(im, quad_in, p["gt"]))
    return rec, (a, b), float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())

def summ(rs):
    """한 부분집합의 A/B 요약 — 도달(IoU≥0.5·명목·실제 크롭)·게이트·짝·점수·자. 41차 v1 의 summ 과 같은 항목이다."""
    if not rs:
        return dict(n=0)
    md = lambda vals: (round(float(np.median(vals)), 4) if len(vals) else None)
    A, B = [r["arms"]["A"] for r in rs], [r["arms"]["B"] for r in rs]
    rz = lambda arm, key: [x["ruler"][key] for x in arm if x["ruler"].get(key) is not None]
    return dict(
        n=len(rs), corpus=dict(Counter(r["corpus"] for r in rs)), pos=dict(Counter(r["pos"] for r in rs)), qclass=dict(sorted(Counter(r["qclass"] for r in rs).items())),
        reach=dict(iou50=[sum(x["iou"] >= .5 for x in A), sum(x["iou"] >= .5 for x in B)], nominal=[sum(x["nominal"] for x in A), sum(x["nominal"] for x in B)],
                   actual=[sum(x["actual"] for x in A), sum(x["actual"] for x in B)],
                   gated_iou50=[sum(x["iou"] >= .5 and x["gate"] for x in A), sum(x["iou"] >= .5 and x["gate"] for x in B)],
                   gate_pass=[sum(x["gate"] for x in A), sum(x["gate"] for x in B)]),
        pair_iou50=dict(b_only=sum(b_["iou"] >= .5 and a_["iou"] < .5 for a_, b_ in zip(A, B)), a_only=sum(a_["iou"] >= .5 and b_["iou"] < .5 for a_, b_ in zip(A, B)),
                        both=sum(a_["iou"] >= .5 and b_["iou"] >= .5 for a_, b_ in zip(A, B)), neither=sum(a_["iou"] < .5 and b_["iou"] < .5 for a_, b_ in zip(A, B))),
        score=dict(median_A=md([x["score"] for x in A]), median_B=md([x["score"] for x in B]), median_B_minus_A=md([b_["score"] - a_["score"] for a_, b_ in zip(A, B)]),
                   b_gt_a=sum(b_["score"] > a_["score"] for a_, b_ in zip(A, B)), a_gt_b=sum(a_["score"] > b_["score"] for a_, b_ in zip(A, B))),
        ruler=dict(digit_h=[md(rz(A, "digit_h")), md(rz(B, "digit_h"))], stroke_px=[md(rz(A, "stroke_px")), md(rz(B, "stroke_px"))],
                   contrast=[md(rz(A, "contrast")), md(rz(B, "contrast"))], ruler_stroke=[md(rz(A, "ruler_stroke")), md(rz(B, "ruler_stroke"))],
                   measured=[len(rz(A, "digit_h")), len(rz(B, "digit_h"))],
                   stroke_B_gt_A=sum(1 for a_, b_ in zip(A, B) if a_["ruler"].get("stroke_px") and b_["ruler"].get("stroke_px") and b_["ruler"]["stroke_px"] > a_["ruler"]["stroke_px"]),
                   stroke_le4=[sum(1 for x in A if x["ruler"].get("stroke_px") is not None and x["ruler"]["stroke_px"] <= 4), sum(1 for x in B if x["ruler"].get("stroke_px") is not None and x["ruler"]["stroke_px"] <= 4)]),
        band_short_in_window_median=md([r["band_short_in_window"] for r in rs]), gain_median=md([r["gain"] for r in rs]), gain_min=md([min(r["gain"] for r in rs)]), gain_max=md([max(r["gain"] for r in rs)]),
        window=dict(clamped=sum(r["window"]["clamped_x"] or r["window"]["clamped_y"] for r in rs), side_capped=sum(r["window"]["side_capped"] for r in rs),
                    interp=dict(Counter(r["interp"] for r in rs)), exif=dict(Counter(str(r["exif"]) for r in rs)), padding=dict(Counter(r["letterbox"]["padding"] for r in rs))))


def gain_class(recs):
    """창 배율(gain) 계급 — 표본의 gain 사분위수(서술용 분리일 뿐 표본 선정에 쓰지 않는다)."""
    g = sorted(r["gain"] for r in recs)
    cuts = [float(np.quantile(g, k / 4)) for k in (1, 2, 3)] if len(g) >= 4 else []
    for r in recs:
        r["gclass"] = int(sum(r["gain"] >= c for c in cuts))
    return cuts


def run(args, out, dev):
    rank = json.loads((args.rank.resolve() / "rank_ab.json").read_text(encoding="utf-8"))
    sel_path = args.rank.resolve() / "ckpt" / "SEL_rank_B_4000.pt"
    gate = dict(ref_sha_ok=sha_file(sel_path) == rank["arms"]["B"]["checkpoint_sha256"]["4000"], ref_sha256=sha_file(sel_path), fixture=v1.fixture())
    gate["passed"] = bool(gate["ref_sha_ok"] and gate["fixture"]["passed"])
    dump(out / "gate.json", gate)
    print("gate", json.dumps(dict(ref_sha_ok=gate["ref_sha_ok"], fixture={k: v["passed"] for k, v in gate["fixture"].items() if isinstance(v, dict)})), flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — gate.json 참조")
    sel = v1.d3.load_sel(sel_path)
    orow = {r["id"]: r for r in jsonl(args.oracle / "rows_oracle.jsonl") if r.get("limit") and r.get("verify", {}).get("band_box")}
    fixed = {c: {r["id"]: r for r in jsonl(args.combo / f"rows_{c}_B_r5k.jsonl")} for c in ("datumo", "dc238")}
    photos, _l, mism, missing = sw.build_lists(json.loads(sw.FREEZE.read_text(encoding="utf-8")), None)
    assert not mism and not missing
    by_id = {p["id"]: p for p in photos}
    fzr = {r["id"]: r for r in json.loads(Path(args.freeze).read_text(encoding="utf-8"))["rows"]}
    quads = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            bq = json.loads(l)
            if bq.get("source") == "human":
                quads[bq["id"]] = [[float(x), float(y)] for x, y in bq["quad"]]
    pop = []
    for i, r in orow.items():
        p, fx = by_id[i], fixed[by_id[i]["corpus"]][i]
        hb = [float(v) for v in r["verify"]["band_box"]]
        rfull = min(IN_SIZE / fx["disp_h"], IN_SIZE / fx["disp_w"])
        iou = float(vpc.box_iou(fx["pred_box_display"], hb)) if fx.get("pred_box_display") else 0.0
        pop.append(dict(id=i, corpus=p["corpus"], gt=p["gt"], hb=hb, r_full=rfull, short416=min(hb[2] - hb[0], hb[3] - hb[1]) * rfull, iou=iou))
    picks, sinfo = sample_v2(pop, fzr)
    pop_by = {q["id"]: q for q in pop}
    for k, v in sinfo.items():
        print(f"sample {k}: {json.dumps(dict(population=v['population'], cuts=v['cuts_416px'], groups=v['groups'], first_pass=v['first_pass_groups'], picked=v['picked'], by_qclass=v['by_qclass'], pool=v['pool_by_pos_qclass'], duplicates=len(v['duplicates'])), ensure_ascii=False)}", flush=True)
    recs, keep, dup_by_id = [], {}, {p["id"]: p["dup"] for p in picks}
    for k, pk in enumerate(picks, 1):
        q, p = pop_by[pk["id"]], by_id[pk["id"]]
        fx = fixed[q["corpus"]][q["id"]]
        rec, ab, dmean = scene(q, p, sel, fx, quads.get(q["id"]) or [[q["hb"][0], q["hb"][1]], [q["hb"][2], q["hb"][1]], [q["hb"][2], q["hb"][3]], [q["hb"][0], q["hb"][3]]], dev)
        rec["dup"], rec["input_absdiff_px_mean"] = dup_by_id[q["id"]], round(dmean, 3)
        recs.append(rec)
        keep[q["id"]] = ab
        if k % 8 == 0 or k == len(picks):
            print(f"  pair {k}/{len(picks)} {round(time.perf_counter() - T0, 1)}s", flush=True)
    gcuts = gain_class(recs)
    sets = dict(overall=recs, datumo=[r for r in recs if r["corpus"] == "datumo"], dc238=[r for r in recs if r["corpus"] == "dc238"])
    for c in ("overall", "datumo", "dc238"):
        for pos in ("success", "failure"):
            sets[f"{c}:{pos}"] = [r for r in sets[c] if r["pos"] == pos]
    for c in ("datumo", "dc238", "overall"):
        for cap in (False, True):
            sets[f"{c}:cap={'y' if cap else 'n'}"] = [r for r in sets[c] if bool(r["window"]["side_capped"]) == cap]
        for gq in range(4):
            sets[f"{c}:gainQ{gq + 1}"] = [r for r in sets[c] if r["gclass"] == gq]
        for qq in range(4):
            sets[f"{c}:sizeQ{qq + 1}"] = [r for r in sets[c] if r["qclass"] == qq]
    res = dict(scope="41차 v2 — 같은 짝진 진단(416 전역 축소 정보 손실)의 표본만 바로잡기. 41차 v1 통계와 혼합하지 않는다", gate=gate, sampling=sinfo,
               gain_cuts=[round(c, 4) for c in gcuts],
               checks=dict(parity_full_frame=f"{sum(r['parity_full_frame']['score'] and r['parity_full_frame']['fraction'] for r in recs)}/{len(recs)}",
                           band_in_input=f"{sum(0 <= (r['hb'][0] - r['window']['x0']) * IN_SIZE / r['window']['side'] and (r['hb'][2] - r['window']['x0']) * IN_SIZE / r['window']['side'] <= IN_SIZE and 0 <= (r['hb'][1] - r['window']['y0']) * IN_SIZE / r['window']['side'] and (r['hb'][3] - r['window']['y0']) * IN_SIZE / r['window']['side'] <= IN_SIZE for r in recs)}/{len(recs)}",
                           input_absdiff_px_median=round(float(np.median([r["input_absdiff_px_mean"] for r in recs])), 3)),
               summary={k: summ(v) for k, v in sets.items()},
               score_rank_spearman={c: (float(np.corrcoef(v1.ranks([r["arms"]["A"]["score"] for r in rs]), v1.ranks([r["arms"]["B"]["score"] for r in rs]))[0, 1]) if len(rs) > 2 else None) for c, rs in (("overall", recs), ("datumo", sets["datumo"]), ("dc238", sets["dc238"]))},
               rows=recs)
    cells = {"b_only": lambda r: r["arms"]["B"]["iou"] >= .5 and r["arms"]["A"]["iou"] < .5, "a_only": lambda r: r["arms"]["A"]["iou"] >= .5 and r["arms"]["B"]["iou"] < .5,
             "both": lambda r: r["arms"]["A"]["iou"] >= .5 and r["arms"]["B"]["iou"] >= .5, "neither": lambda r: r["arms"]["A"]["iou"] < .5 and r["arms"]["B"]["iou"] < .5}
    qp, seen = [], set()
    for tag, pred in cells.items():                                 # 판은 셀마다 코퍼스 하나씩(가능하면 가장자리 창 우선)
        for corpus in ("datumo", "dc238"):
            for r in sorted(recs, key=lambda r: (r["corpus"] != corpus, not (r["window"]["clamped_x"] or r["window"]["clamped_y"]), r["id"])):
                if r["id"] in seen or not pred(r):
                    continue
                seen.add(r["id"])
                qp.append((tag, r))
                break
    res["queue"] = v1.make_panels(out, qp[:args.panels], keep, sel, dev) if qp else dict(n=0)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), v1_script_sha256=sha_file(Path(v1.__file__)), freeze_json_sha256=sha_file(args.freeze),
                                rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"), measure_digit_appearance_sha256=sha_file(Path(mda.__file__)),
                                combo_rows={c: sha_file(args.combo / f"rows_{c}_B_r5k.jsonl") for c in ("datumo", "dc238")}, oracle_rows_sha256=sha_file(args.oracle / "rows_oracle.jsonl"))
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["not_claimed"] = ["41차 v1 통계와의 혼합", "실경로 정확도(사람 밴드 중심 창 — 조건부 진단)", "개선 판정", "혼동 영역 배제",
                          "디더링·해상도 변경·새 학습·전량 추론·추가 표본·앱 변경·커밋·푸시"]
    res["seconds"] = round(time.perf_counter() - T0, 1)
    dump(out / "res41v2.json", res)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument("--combo", type=Path, required=True)
    ap.add_argument("--rank", type=Path, required=True)
    ap.add_argument("--freeze", type=Path, required=True, help="groups_freeze.json(session_key·dhash8_component)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    import compare_scale_2k as cs
    import diagnose_bn_stats as dbn
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    dbn.DEVICE = v1.car.DEVICE = vpc.DEVICE = cs.DEVICE = v1.d3.DEVICE = dev
    set_deterministic()
    res = run(args, out, dev)
    s = res["summary"]
    brief = {k: dict(n=v["n"], reach=v["reach"]["iou50"], gated=v["reach"]["gated_iou50"], gate=v["reach"]["gate_pass"], pair=v["pair_iou50"], score=v["score"]["median_A"], scoreB=v["score"]["median_B"], b_gt_a=v["score"]["b_gt_a"], a_gt_b=v["score"]["a_gt_b"]) for k, v in s.items() if v.get("n") and (k.count(":") <= 1 or k.startswith("overall:"))}
    print(json.dumps(dict(checks=res["checks"], spearman=res["score_rank_spearman"], gain_cuts=res["gain_cuts"], summary=brief, queue=res["queue"], seconds=res["seconds"],
                          sha256=sha_file(out / "res41v2.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
