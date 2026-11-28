"""48차 — 양성 감독 확대 팔 평가 (2026-11-26). 새 팔 P48 만 채점하고 REF(25차 B 4K×r5k)는 43차 저장 결과를 쓴다.

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 12:56 RESUMED(원문):
"고정 r5k·현행 게이트, 합성 보호 280/음성 288, Datumo 2507·DC238 207 양성/31 혼합 전체. 평가 기준은 553장 IoU>=.50 top1과 게이트 통과 위치 및
최종 정답확정·오확정·미확정. 47차의 339장 그룹은 고정 ID로 재비교하되 결과에 따라 분모를 바꾸지 않는다. 채택 조건은 Datumo 정답확정 및 553장
게이트 통과 위치 증가, Datumo와 DC238 양성 각각 오확정 증가 없음, DC238 양성 정답 감소 및 혼합 확정 증가 없음, 보호 양성 정답과 안전·음성
거절 회귀 없음. 새 오확정 대표 크롭만 최대 8판."

관문: 16차 파일 단언, 자산 해시(REF = 25차 B 4K·r5k), 48차 학습 기록(관문·스모크 통과·초기 텐서가 25차 B 와 같음·4K 전량), 43차 저장 기록의
REF 체크포인트 SHA. REF 를 같은 경로로 코퍼스별 일부 다시 채점해 저장 행과 대조 — 어긋나면 멈춘다.
평가 코드는 eval_confuse_39·eval_zoom_43·eval_zoom_45 의 함수를 그대로 쓴다(score_real·position_diag·pos_table·pos_pairs·transitions).

사용(assets_dev/train, melotts python -B -u): eval_poswide_48.py --train48 <48차 학습 폴더> --hm47 <47차 정본 폴더> --eval43 _diag/zoom_43_eval_20261126
    --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123 --rank _diag/rank_ab_20261125 --rb _diag/reader_budget_20261125 --out <새 폴더> [--limit N] [--pos-limit N]
"""
import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_selector_loss_ab as dab
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import eval_confuse_39 as e39
import eval_zoom_43 as e43
import eval_zoom_45 as e45
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, frame_tensor, set_deterministic
from train_band import letterbox
from zoom_train_43 import tensor_state_sha

HERE = Path(__file__).resolve().parent
NEW, BASE = "P48", "REF"
ARMS = (BASE, NEW)
sha_file, jsonl, dump = e39.sha_file, e39.jsonl, e39.dump
transitions, sign_test_p, neg_confirmed, neg_pass = e39.transitions, e39.sign_test_p, e39.neg_confirmed, e39.neg_pass
jrows, iou_stats, incidents, stored_val_rows, crop_u8 = e45.jrows, e45.iou_stats, e45.incidents, e45.stored_val_rows, e45.crop_u8
PKEYS = ("outcome", "stage", "reader_text", "detector_score", "reader_input_sha256")
G_ON, G_OUT, G_NONE = "top1 이 혈당 영역", "혈당 후보가 목록 2~5번째(점수에 밀림)", "목록 5개 안에 혈당 영역 후보 없음"
SHORT = {G_ON: "82(top1 이 혈당 영역)", G_OUT: "132(목록 2~5번째)", G_NONE: "339(목록에 없음)"}


def make_queue(out, ids, rows, by_id, sels, rdr, dev):
    """새 오확정 대표의 실제 리더 입력 크롭만 — 한 사진 = [REF 크롭 ×2 | P48 크롭 ×2], 판당 6장(해시 순서)."""
    qd = out / "queue"
    qd.mkdir()
    crops = {}
    with torch.no_grad():
        for i in ids:
            arr, _m = sw.load_display(by_id[i]["path"])
            x, r, dx, dy = frame_tensor(arr)
            for a in ARMS:
                pb = car.run_b(sels[a], rdr, arr, x, r, dx, dy)
                crops[(i, a)] = pb["crop"]
                assert pb["text"] == rows[a][i]["reader_text"] and abs(pb["score"] - rows[a][i]["detector_score"]) < 1e-4, (i, a)
    public, sealed = [], []
    for n, grp in enumerate([ids[k:k + 6] for k in range(0, len(ids), 6)], 1):
        tiles = []
        for i in grp:
            p = by_id[i]
            head = np.full((40, 2 * 288 + 6, 3), 40, np.uint8)
            cv2.putText(head, f"{i[-36:]} gt={p['gt']} {p['corpus']}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(head, " | ".join(f"{a} {rows[a][i]['outcome'][:4]} '{rows[a][i]['reader_text']}' {rows[a][i]['detector_score']:.2f}" for a in ARMS),
                        (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
            line = [head[:, :288], head[:, 294:]]
            for a in ARMS:
                cr = np.full((192, 288, 3), 40, np.uint8)
                c = crop_u8(crops[(i, a)]) if crops[(i, a)] is not None else None
                if c is not None:
                    cr = cv2.resize(c, (288, 192), interpolation=cv2.INTER_NEAREST)
                cv2.putText(cr, a, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 230, 0) if a == NEW else (255, 160, 0), 1, cv2.LINE_AA)
                line.append(cr)
            tiles.append(np.vstack([np.hstack(line[:2]), np.hstack(line[2:])]))
        img = np.vstack(sum([[t, np.full((6, t.shape[1], 3), 40, np.uint8)] for t in tiles[:-1]], []) + [tiles[-1]]) if len(tiles) > 1 else tiles[0]
        png = qd / f"q{n:02d}.png"
        if not cv2.imwrite(str(png), img):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(png=png.name, sha256=sha_file(png), n=len(grp)))
        sealed += [dict(png=png.name, id=i, corpus=rows[BASE][i]["corpus"], gt_value=rows[BASE][i]["gt_value"],
                        **{a: dict(outcome=rows[a][i]["outcome"], text=rows[a][i]["reader_text"], score=rows[a][i]["detector_score"], box=rows[a][i]["pred_box_display"],
                                   reader_confidence=rows[a][i]["reader_confidence"], crop_sha=rows[a][i]["reader_input_sha256"]) for a in ARMS}) for i in grp]
    (qd / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (qd / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(ids), pngs=len(public), public_sha256=sha_file(qd / "manifest_public.json"), sealed_sha256=sha_file(qd / "manifest_sealed.json"),
                note="한 사진 = [REF 리더 입력 크롭 ×2 | P48 리더 입력 크롭 ×2](crop_loader_path 144×96 을 2배). 크롭만 — 원본·416 입력은 없다.")


T0 = time.perf_counter()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rank", type=Path, required=True)
    ap.add_argument("--rb", type=Path, required=True)
    ap.add_argument("--train48", type=Path, required=True)
    ap.add_argument("--hm47", type=Path, required=True, help="47차 정본 폴더(고정 ID 군 groups.json)")
    ap.add_argument("--eval43", type=Path, default=HERE / "_diag" / "zoom_43_eval_20261126")
    ap.add_argument("--combo", type=Path, default=HERE / "_diag" / "combo_2x2_20261125")
    ap.add_argument("--oracle", type=Path, default=HERE / "_diag" / "oracle_split_20261124")
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 코퍼스마다 앞 N장")
    ap.add_argument("--pos-limit", type=int, default=0, help="연기 검사용 — 위치 진단 사진 앞 N장만")
    ap.add_argument("--ref-check-n", type=int, default=60, help="전량 실행에서 REF 를 다시 채점해 저장 행과 대조할 장수(코퍼스별)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    g, ctx = sw.gate(args)
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    rb = json.loads((args.rb / "reader_budget.json").read_text(encoding="utf-8"))
    t48 = json.loads((args.train48 / "train48.json").read_text(encoding="utf-8"))
    ev43 = json.loads((args.eval43 / "eval43.json").read_text(encoding="utf-8"))
    g47 = json.loads((args.hm47 / "groups.json").read_text(encoding="utf-8"))
    sel_paths = {NEW: args.train48 / "ckpt" / "SEL_rank_P48_4000.pt", BASE: args.rank / "ckpt" / "SEL_rank_B_4000.pt"}
    rdr_path = args.rb / "ckpt" / "RDR_j50_5000.pt"
    tr = t48["arms"][NEW]["training"]
    gb = dict(ref_sha_ok=sha_file(sel_paths[BASE]) == rank["arms"]["B"]["checkpoint_sha256"]["4000"] == ev43["model"]["sels"]["REF"],
              rdr_5k_sha_ok=sha_file(rdr_path) == rb["training"]["checkpoint_sha256"]["5000"] == ev43["model"]["rdr_r5k"],
              new_sha_ok=sha_file(sel_paths[NEW]) == t48["arms"][NEW]["checkpoint_sha256"]["4000"],
              new_tensor_sha_ok=t48["arms"][NEW]["checkpoint_tensor_sha256"]["4000"] == tensor_state_sha(sel_paths[NEW]),
              train48_gate_ok=bool(t48["gate"]["passed"]), train48_smoke_ok=bool(t48["smoke"]["passed"]),
              init_identical_to_25th_B=tr["init_params_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"],
              train48_full_4k=bool(tr["updates"] == 4000 and tr["radius"] == 1 and tr["aux_weight"] == 0.01),
              eval43_nonsmoke=bool(not ev43["smoke"]), hm47_nonsmoke=bool(not json.loads((args.hm47 / "heatmap47.json").read_text(encoding="utf-8")).get("smoke")),
              shas={k: sha_file(p)[:12] for k, p in sel_paths.items()}, rdr=sha_file(rdr_path)[:12])
    gb["passed"] = bool(all(v for k, v in gb.items() if k.endswith("_ok") or k.endswith("_4k") or k.startswith("init_") or k.endswith("nonsmoke")))
    dump(out / "gate.json", dict(round16_assertions=g, assets=gb))
    print(f"gate round16={g['passed']} assets={gb['passed']} {gb['shas']} rdr={gb['rdr']}", flush=True)
    if not (g["passed"] and gb["passed"]):
        raise SystemExit("관문 미통과 (gate.json 참조)")
    sels = {k: d3.load_sel(p) for k, p in sel_paths.items()}
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(rdr_path, map_location=dev)["state"])
    photos, lists, mismatch, missing = sw.build_lists(ctx["fz"], None)
    assert not (mismatch or missing) and lists["datumo_denominator"] == 2507 and lists["dc238_denominator"] == 238
    if not args.limit:
        assert not sw.verify_images(photos), "원본 SHA 불일치"
    by_id = {p["id"]: p for p in photos}
    bands = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            if b.get("source") == "human":
                bands[b["id"]] = b
    res = dict(scope="48차 양성 감독 확대 팔 평가 — P48 만 채점, REF 는 43차 저장 결과, 리더 r5k 고정", device=dev, smoke=bool(args.limit or args.pos_limit),
               gate=dict(round16_assertions=g, assets=gb), model=dict(thresholds=g["thresholds"], sels={k: sha_file(p) for k, p in sel_paths.items()}, rdr_r5k=sha_file(rdr_path)),
               synthetic={}, real={}, parity={}, transitions={}, position={}, fixed_groups_47={}, candidate={}, incidents={}, queue={},
               not_claimed=["앱 변경·채택", "실촬 학습", "게이트·리더 변경", "다른 반경·가중치·시드"])

    # ── 1) 합성 보호셋 — 새 팔만 채점, REF 는 43차 기록 ──
    pool = cs.Pool(args.pool.resolve())
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}
    va277 = [i for i in va_idx if pool.rows[i]["seed"] not in exposed]
    groups_neg, _meta = dab.build_negatives()
    rows_ = dw.eval_rows(sels[NEW], rdr, pool, va_idx)
    entry = {}
    for name, idxs in (("val280", va_idx), ("val277", va277)):
        rr = rows_ if name == "val280" else [r for r in rows_ if r["i"] in set(va277)]
        entry[name] = dw.summarize(rr)
        entry[name]["iou0"] = sum(r["iou"] == 0 for r in rr)
        entry[name]["iou_ge_05"] = sum(r["iou"] >= .5 for r in rr)
    entry["rows_val280"] = {r["i"]: dict(iou=r["iou"], stroke_full=r["stroke_full"], score=r["score"], gate_pass=r["gate_pass"], raw_exact=r["raw_exact"], outcome=r["outcome"]) for r in rows_}
    entry["negatives"] = dab.eval_negatives(sels[NEW], rdr, groups_neg)
    res["synthetic"][NEW] = entry
    res["synthetic"][BASE] = ev43["synthetic"][BASE]
    for a in ARMS:
        v = res["synthetic"][a]["val280"]
        print(f"[{a}] val280 final {v['final_exact']}/{v['final_wrong']}/gate {v['final_gate_rejected']} IoU0 {v['iou0']} IoU≥.5 {v['iou_ge_05']} | neg pass {neg_pass(res['synthetic'][a])} conf {neg_confirmed(res['synthetic'][a])}", flush=True)

    # ── 2) 실촬 — 새 팔 전량 채점, REF 는 저장 행 ──
    stored = {(a, c): jrows(args.eval43 / f"rows_{c}_{a}.jsonl") for a in (BASE,) for c in ("datumo", "dc238")}
    photos_f = photos if not args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.limit] + [p for p in photos if p["corpus"] == "dc238"][:args.limit])
    rows_new, _d = e39.score_real(photos_f, {NEW: sels[NEW]}, rdr, bands, dev)
    check = photos_f if args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.ref_check_n] + [p for p in photos if p["corpus"] == "dc238"][:args.ref_check_n])
    rows_ref, _d = e39.score_real(check, {BASE: sels[BASE]}, rdr, bands, dev)
    bad = [r["id"] for r in rows_ref[BASE] if r["id"] not in stored[(BASE, r["corpus"])] or any(r[k] != stored[(BASE, r["corpus"])][r["id"]][k] for k in PKEYS)]
    res["parity"]["ref_rescored_vs_stored"] = dict(n=len(rows_ref[BASE]), equal=len(rows_ref[BASE]) - len(bad), mismatched=bad[:8], smoke=bool(args.limit))
    print("parity", json.dumps(res["parity"], ensure_ascii=False), flush=True)
    dump(out / "parity.json", res["parity"])
    if bad:
        raise SystemExit("REF 재채점이 저장 행과 다르다 — 평가 경로가 바뀌었다 (비교 전 handoff)")
    for c in ("datumo", "dc238"):
        with open(out / f"rows_{c}_{NEW}.jsonl", "w", encoding="utf-8") as f:
            for r in rows_new[NEW]:
                if r["corpus"] == c:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
    R = {a: {c: ([r for r in rows_new[NEW] if r["corpus"] == c] if a == NEW else list(stored[(a, c)].values())) for c in ("datumo", "dc238")} for a in ARMS}
    for a in ARMS:
        res["real"][a] = e43.real_summary(R[a]["dc238"], R[a]["datumo"])
        x = res["real"][a]
        print(f"[{a}] Datumo {x['datumo']['correct']}·{x['datumo']['wrong']}·{x['datumo']['unconfirmed']} | DC238 pos {x['dc238']['positives']['correct']}/{x['dc238']['positives']['wrong']} mixed conf {x['dc238']['unlabeled']['confirmed']}", flush=True)

    # ── 3) 짝 전이(REF → P48) ──
    rowm = {a: {r["id"]: r for r in R[a]["datumo"] + R[a]["dc238"]} for a in ARMS}
    common = lambda ids: [i for i in ids if all(i in rowm[a] for a in ARMS)]
    ids_dt = common([r["id"] for r in R[BASE]["datumo"]])
    ids_dcp = common([r["id"] for r in R[BASE]["dc238"] if r["positive"]])
    ids_dcm = common([r["id"] for r in R[BASE]["dc238"] if not r["positive"]])
    for cname, ids in (("datumo", ids_dt), ("dc238_positive", ids_dcp), ("dc238_mixed31", ids_dcm)):
        tr_ = transitions([rowm[BASE][i] for i in ids], [rowm[NEW][i] for i in ids])
        tr_["sign_test_exploratory"] = dict(correct_p=sign_test_p(tr_["n_recovered"], tr_["n_regressed"]), wrong_p=sign_test_p(tr_["n_new_wrong"], tr_["n_resolved_wrong"]), note="사진 단위 탐색 지표 — 판정에는 쓰지 않는다")
        res["transitions"][f"{cname}:P48_vs_REF"] = tr_
    res["transitions"]["val280:P48_vs_REF"] = transitions(stored_val_rows(res["synthetic"][BASE]), e39.to_rows(rows_, "val280"))

    # ── 4) 사람 밴드 553 위치 — 새 팔만 진단, REF 는 저장 후보; 주 지표 IoU>=0.50 ──
    orow = {r["id"]: r for r in jsonl(args.oracle / "rows_oracle.jsonl") if r.get("limit") and r.get("verify", {}).get("band_box")}
    pos_stored = json.loads((args.eval43 / "position_candidates.json").read_text(encoding="utf-8"))["rows"]
    photos_b = [p for p in photos if p["id"] in pos_stored[BASE]]
    if args.pos_limit:
        photos_b = photos_b[:args.pos_limit]
    ids_all = [p["id"] for p in photos_b]
    pos_new = e39.position_diag(photos_b, {NEW: sels[NEW]}, orow, dev)
    pos = {BASE: {i: pos_stored[BASE][i] for i in ids_all}, NEW: pos_new[NEW]}
    ids_dt_b = [p["id"] for p in photos_b if p["corpus"] == "datumo"]
    ids_dc_b = [p["id"] for p in photos_b if p["corpus"] == "dc238"]
    res["position"] = dict(n=len(ids_all), n_datumo=len(ids_dt_b), n_dc238=len(ids_dc_b),
                           table={a: dict(all=e39.pos_table(pos[a], ids_all), datumo=e39.pos_table(pos[a], ids_dt_b), dc238=e39.pos_table(pos[a], ids_dc_b)) for a in ARMS},
                           top1_iou_distribution={a: iou_stats([pos[a][i]["cands"][0]["iou"] for i in ids_all]) for a in ARMS},
                           pairs={"P48_vs_REF": e39.pos_pairs(pos[BASE], pos[NEW], ids_all)},
                           note="주 지표 = top1 IoU>=0.50 (게이트 전·후 따로). 명목·실제 크롭 포함은 진단. REF 는 43차 저장 후보.")
    mism = sum(1 for i in ids_all if i in rowm[NEW] and rowm[NEW][i]["crop_ok"] and (pos[NEW][i]["cands"][0]["gate"] != (rowm[NEW][i]["score_pass"] and rowm[NEW][i]["area_pass"])
                                                                                      or abs(pos[NEW][i]["cands"][0]["score"] - rowm[NEW][i]["detector_score"]) > 1e-5))
    res["position"]["top1_gate_score_matches_real_rows_P48"] = f"{len(ids_all) - mism}/{len(ids_all)}"
    dump(out / "position_candidates_new.json", dict(n=len(ids_all), rows=pos_new))
    print("position top1", json.dumps({a: {k: v for k, v in res["position"]["table"][a]["all"].items() if k.startswith("top1")} for a in ARMS}), flush=True)

    # ── 5) 47차 고정 ID 군(339·132·82) 재비교 — 분모는 고정 ──
    state = lambda arm, i: ("top1 IoU≥.5·게이트 통과" if pos[arm][i]["cands"][0]["iou"] >= .5 and pos[arm][i]["cands"][0]["gate"] else
                            "top1 IoU≥.5·게이트 미통과" if pos[arm][i]["cands"][0]["iou"] >= .5 else
                            "혈당 후보 목록 2~5번째" if any(c["iou"] >= .5 for c in pos[arm][i]["cands"][1:]) else "목록에 없음")
    for gname in (G_NONE, G_OUT, G_ON):
        ids = [i for i in pos[BASE] if g47.get(i, {}).get("group") == gname and i in pos[NEW] and i in rowm[NEW] and i in rowm[BASE]]
        fg = dict(n_47=len([1 for v in g47.values() if v["group"] == gname]), n_compared=len(ids))
        for a in ARMS:
            c1 = [pos[a][i]["cands"][0] for i in ids]
            fg[a] = dict(top1_iou50=sum(c["iou"] >= .5 for c in c1), top1_iou50_gated=sum(c["iou"] >= .5 and c["gate"] for c in c1),
                         any_iou50_in_top5=sum(any(c["iou"] >= .5 for c in pos[a][i]["cands"]) for i in ids),
                         outcomes=dict(Counter(rowm[a][i]["outcome"] for i in ids)), states=dict(Counter(state(a, i) for i in ids)),
                         top1_iou_mean=round(float(np.mean([c["iou"] for c in c1])), 4) if c1 else None)
        fg["state_move_REF_to_P48"] = dict(Counter(f"{state(BASE, i)} → {state(NEW, i)}" for i in ids))
        fg["outcome_move_REF_to_P48"] = dict(Counter(f"{rowm[BASE][i]['outcome']} → {rowm[NEW][i]['outcome']}" for i in ids))
        fg["new_wrong_ids"] = [i for i in ids if rowm[NEW][i]["outcome"] == "wrong" and rowm[BASE][i]["outcome"] != "wrong"]
        fg["resolved_wrong_ids"] = [i for i in ids if rowm[BASE][i]["outcome"] == "wrong" and rowm[NEW][i]["outcome"] != "wrong"]
        fg["new_correct_ids"] = [i for i in ids if rowm[NEW][i]["outcome"] == "correct" and rowm[BASE][i]["outcome"] != "correct"]
        res["fixed_groups_47"][SHORT[gname]] = fg
    print("fixed47", json.dumps({k: {a: (v[a]["top1_iou50"], v[a]["top1_iou50_gated"], v[a]["outcomes"].get("correct", 0), v[a]["outcomes"].get("wrong", 0)) for a in ARMS} for k, v in res["fixed_groups_47"].items()}, ensure_ascii=False), flush=True)

    # ── 6) 판정(Codex 12:56 고정 기준, 전부 고정 기준 REF 대비) ──
    dtN, dtR = res["real"][NEW]["datumo"], res["real"][BASE]["datumo"]
    dpN, dpR = res["real"][NEW]["dc238"]["positives"], res["real"][BASE]["dc238"]["positives"]
    mx = lambda a: res["real"][a]["dc238"]["unlabeled"]["confirmed"]
    pt = {a: res["position"]["table"][a]["all"] for a in ARMS}
    sy = {a: res["synthetic"][a] for a in ARMS}
    vN, vR = sy[NEW]["val280"], sy[BASE]["val280"]
    c = dict(datumo_correct_increases=dtN["correct"] > dtR["correct"],
             position_top1_iou50_gated_increases=pt[NEW]["top1:iou50:gated"] > pt[BASE]["top1:iou50:gated"],
             datumo_wrong_not_increases=dtN["wrong"] <= dtR["wrong"],
             dc238_positive_wrong_not_increases=dpN["wrong"] <= dpR["wrong"],
             dc238_positive_correct_not_decreases=dpN["correct"] >= dpR["correct"],
             dc238_mixed_confirmed_not_increases=mx(NEW) <= mx(BASE),
             protected_correct_not_decreases=vN["final_exact"] >= vR["final_exact"],
             protected_wrong_not_increases=vN["final_wrong"] <= vR["final_wrong"],
             negatives_gate_pass_not_increases=neg_pass(sy[NEW]) <= neg_pass(sy[BASE]),
             negatives_confirmed_not_increases=neg_confirmed(sy[NEW]) <= neg_confirmed(sy[BASE]))
    res["candidate"] = dict(conditions=c, passed=bool(all(c.values())), decision=("판정 조건 전부 충족" if all(c.values()) else "판정 조건 미충족"),
                            failed=[k for k, v in c.items() if not v], note="고정 기준 = 25차 REF(24차 B 4K × r5k). top1 IoU≥.50 게이트 전 값은 position.table 에 함께 있다(조건은 아니다).")
    print("candidate", json.dumps(c, ensure_ascii=False), res["candidate"]["decision"], flush=True)

    # ── 7) 독립 사건 수(같은 원본 파일 중복 분리) ──
    fz = {r["id"]: r for r in ctx["fz"]["rows"]}
    for cname in ("datumo", "dc238_positive"):
        t = res["transitions"][f"{cname}:P48_vs_REF"]
        res["incidents"][cname] = {k: incidents(t[k], fz) for k in ("new_wrong_ids", "regressed_ids", "recovered_ids", "resolved_wrong_ids")}

    # ── 8) 새 오확정 대표의 실제 리더 입력 크롭(REF 대비, 해시 순서 최대 24 = 4판 이하) ──
    qids = sorted(set(res["transitions"]["datumo:P48_vs_REF"]["new_wrong_ids"]) | set(res["transitions"]["dc238_positive:P48_vs_REF"]["new_wrong_ids"]),
                  key=lambda i: hashlib.sha256(f"48q:{i}".encode()).hexdigest())[:24]
    if (args.limit or args.pos_limit) and not qids:
        qids = common([r["id"] for r in R[BASE]["datumo"]])[:4]
    res["queue"] = make_queue(out, qids, rowm, by_id, sels, rdr, dev) if qids else dict(n=0)
    res["queue"]["forced_smoke_queue"] = bool((args.limit or args.pos_limit) and not (res["transitions"]["datumo:P48_vs_REF"]["new_wrong_ids"] or res["transitions"]["dc238_positive:P48_vs_REF"]["new_wrong_ids"]))
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), eval_confuse_39_sha256=sha_file(Path(e39.__file__)), eval_zoom_43_sha256=sha_file(Path(e43.__file__)),
                                eval_zoom_45_sha256=sha_file(Path(e45.__file__)), score_w_real_sha256=sha_file(Path(sw.__file__)),
                                train48_json_sha256=sha_file(args.train48 / "train48.json"), eval43_json_sha256=sha_file(args.eval43 / "eval43.json"),
                                hm47_groups_sha256=sha_file(args.hm47 / "groups.json"),
                                stored_rows={f"rows_{c}_{a}": sha_file(args.eval43 / f"rows_{c}_{a}.jsonl") for c in ("datumo", "dc238") for a in (BASE,)},
                                new_rows={f"rows_{c}_{NEW}.jsonl": sha_file(out / f"rows_{c}_{NEW}.jsonl") for c in ("datumo", "dc238")})
    res["seconds"] = round(time.perf_counter() - T0, 1)
    dump(out / "eval48.json", res)
    first = {a: dict(datumo=f"{res['real'][a]['datumo']['correct']}·{res['real'][a]['datumo']['wrong']}·{res['real'][a]['datumo']['unconfirmed']}",
                     dc238=f"{res['real'][a]['dc238']['positives']['correct']}/{res['real'][a]['dc238']['positives']['wrong']}", mixed=res['real'][a]['dc238']['unlabeled']['confirmed'],
                     val280=res['synthetic'][a]['val280']['final_exact']) for a in ARMS}
    print(json.dumps(dict(first_line=first, candidate=res["candidate"]["decision"], queue=res["queue"].get("n"), sha256=sha_file(out / "eval48.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
