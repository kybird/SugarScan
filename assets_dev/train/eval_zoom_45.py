"""45차 — 혼합 줌 팔 평가 (2026-11-26). 새 팔 Z45M 만 채점하고 REF·Z43B 는 43차 저장 결과를 쓴다.

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 09:14 RESUMED(원문):
"25차 REF와 43차 전체 확대 팔은 보존된 결과를 쓰고, 새 혼합 팔 1개만 … 학습/평가한다. 기존 평가 코드 재사용, 첫 스모크에서 REF 저장 행과 대조.
판정은 고정 기준 대비 Datumo 2507 정답확정 증가, 553장 top1 IoU>=.50 위치와 게이트 후 위치 각각 증가가 필요하다. Datumo 및 DC238 양성 207
각각 오확정 증가 없음, DC238 혼합 31 확정 증가 및 양성 정답 감소 없음, 합성 보호 정답 감소 및 오확정 증가 없음. 실제 크롭 엄격 포함은
별도 진단으로만 보고한다. 전체 분모 및 짝 전이와 대표 새 오확정의 실제 크롭만 제출."
사용자 판정 정정(2026-11-26 09:00): 위치 판정의 주 지표는 사람 상자·예측 상자의 IoU(기본 통과 IoU>=0.50, 연속 분포 병기).

관문: 16차 파일 단언, 자산 해시(REF = 24차 B 4K·r5k), 45차 학습 기록, 43차 저장 기록의 REF·Z43B 체크포인트 SHA. REF 를 같은 경로로
일부 다시 채점해 저장 행과 대조(스모크: 부분 집합 전부 / 전량: 코퍼스별 --ref-check-n 장) — 어긋나면 멈춘다.

사용(assets_dev/train, melotts python -B -u): eval_zoom_45.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123 --rank _diag/rank_ab_20261125
    --rb _diag/reader_budget_20261125 --train45 <45차 학습 폴더> --mix <혼합 폴더> --eval43 _diag/zoom_43_eval_20261126 --out <새 폴더> [--limit N] [--pos-limit N]
"""
import argparse
import hashlib
import json
import platform
import random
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
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, frame_tensor, set_deterministic
from train_band import letterbox
from zoom_train_43 import tensor_state_sha

HERE = Path(__file__).resolve().parent
NEW, B43, BASE = "Z45M", "Z43B", "REF"
ARMS = (BASE, B43, NEW)
sha_file, jsonl, dump = e39.sha_file, e39.jsonl, e39.dump
transitions, sign_test_p, neg_confirmed, neg_pass = e39.transitions, e39.sign_test_p, e39.neg_confirmed, e39.neg_pass
PKEYS = ("outcome", "stage", "reader_text", "detector_score", "reader_input_sha256")


def jrows(path):
    return {r["id"]: r for r in (json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip())}


def stored_val_rows(entry):
    return [dict(id=str(i), corpus="val280", outcome=v["outcome"], stage=("confirmed" if v["outcome"] != "unconfirmed" else "unconfirmed"), reader_text=None,
                 detector_score=round(float(v["score"]), 5), gate_reason=None, pred_box_display=None, reader_confidence=None, band_diag=None,
                 gt_value=None, device_key=None) for i, v in sorted(entry["rows_val280"].items(), key=lambda kv: int(kv[0]))]


def iou_stats(vals):
    v = np.asarray([x for x in vals if x is not None], np.float64)
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), mean=round(float(v.mean()), 4), **{f"p{p}": round(float(np.percentile(v, p)), 4) for p in (5, 25, 50, 75, 95)},
                hist=dict(zero=int((v == 0).sum()), lt25=int(((v > 0) & (v < .25)).sum()), lt50=int(((v >= .25) & (v < .5)).sum()),
                          lt75=int(((v >= .5) & (v < .75)).sum()), ge75=int((v >= .75).sum())))


def incidents(ids, fz):
    if not ids:
        return dict(n_rows=0)
    shas, dh = Counter(fz[i]["sha256"] for i in ids), Counter(fz[i]["dhash8_component"] for i in ids)
    return dict(n_rows=len(ids), distinct_file_sha256=len(shas), distinct_dhash8_component=len(dh),
                same_file_groups=[[x for x in ids if fz[x]["sha256"] == s] for s, n in shas.items() if n > 1])


def crop_u8(c):
    a = c.detach().cpu().numpy() if hasattr(c, "detach") else np.asarray(c)
    return cv2.cvtColor(np.clip(np.squeeze(a) * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def make_queue(out, ids, rows, by_id, sels, rdr, dev):
    """대표 새 오확정의 실제 입력 — 한 사진 = [REF 416+top1 상자 | REF 리더 입력 ×2 | Z45M 416+top1 상자 | Z45M 리더 입력 ×2]."""
    qd = out / "queue"
    qd.mkdir()
    crops = {}
    with torch.no_grad():
        for i in ids:
            arr, _m = sw.load_display(by_id[i]["path"])
            x, r, dx, dy = frame_tensor(arr)
            for a in (BASE, NEW):
                pb = car.run_b(sels[a], rdr, arr, x, r, dx, dy)
                crops[(i, a)] = pb["crop"]
                assert pb["text"] == rows[a][i]["reader_text"] and abs(pb["score"] - rows[a][i]["detector_score"]) < 1e-4, (i, a)
    COL = {BASE: (255, 160, 0), NEW: (0, 200, 0)}
    public, sealed = [], []
    for n, grp in enumerate([ids[k:k + 6] for k in range(0, len(ids), 6)], 1):
        tiles = []
        for i in grp:
            p = by_id[i]
            arr, _m = sw.load_display(p["path"])
            lb, r, dx, dy = letterbox(arr, IN)
            H, W = lb.shape
            head = np.full((36, 2 * H + 2 * 288 + 18, 3), 40, np.uint8)
            texts = [f"{i[-34:]} gt={p['gt']} {p['corpus']}", " | ".join(f"{a} {rows[a][i]['outcome'][:4]} '{rows[a][i]['reader_text']}' {rows[a][i]['detector_score']:.2f}" for a in (BASE, NEW))]
            for k, t in enumerate(texts):
                cv2.putText(head, t, (4, 14 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
            line = []
            for a in (BASE, NEW):
                im = e39.panel(lb)
                rr = rows[a][i]
                if rr.get("pred_box_display"):
                    bx = [v * r + dx if j % 2 == 0 else v * r + dy for j, v in enumerate(rr["pred_box_display"])]
                    cv2.rectangle(im, (max(0, int(bx[0])), max(0, int(bx[1]))), (min(H - 1, int(bx[2])), min(H - 1, int(bx[3]))), COL[a], 2)
                cv2.putText(im, f"{a} {rr['outcome'][:4]}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL[a], 1, cv2.LINE_AA)
                c = crop_u8(crops[(i, a)])
                cr = np.full((H, 288, 3), 40, np.uint8)
                if c is not None:
                    cr[(H - 192) // 2:(H - 192) // 2 + 192] = cv2.resize(c, (288, 192), interpolation=cv2.INTER_NEAREST)
                line += [im, cr]
            tiles.append(np.vstack([head, np.hstack(sum([[t, np.full((t.shape[0], 6, 3), 40, np.uint8)] for t in line[:-1]], []) + [line[-1]])]))
        img = np.vstack(sum([[t, np.full((6, t.shape[1], 3), 40, np.uint8)] for t in tiles[:-1]], []) + [tiles[-1]]) if len(tiles) > 1 else tiles[0]
        png = qd / f"q{n:02d}.png"
        if not cv2.imwrite(str(png), img):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(png=png.name, sha256=sha_file(png), n=len(grp)))
        sealed += [dict(png=png.name, id=i, corpus=rows[BASE][i]["corpus"], gt_value=rows[BASE][i]["gt_value"],
                        **{a: dict(outcome=rows[a][i]["outcome"], stage=rows[a][i]["stage"], text=rows[a][i]["reader_text"], score=rows[a][i]["detector_score"],
                                   box=rows[a][i]["pred_box_display"], gate_reason=rows[a][i].get("gate_reason"), reader_confidence=rows[a][i]["reader_confidence"],
                                   crop_sha=rows[a][i]["reader_input_sha256"], also_wrong_Z43B=bool(rows[B43][i]["outcome"] == "wrong")) for a in (BASE, NEW)}) for i in grp]
    (qd / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (qd / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(ids), pngs=len(public), public_sha256=sha_file(qd / "manifest_public.json"), sealed_sha256=sha_file(qd / "manifest_sealed.json"),
                note="한 사진 = [REF 416 입력+top1 상자 | REF 리더 입력 ×2 | Z45M 416 입력+top1 상자 | Z45M 리더 입력 ×2]. REF 가 상자를 못 낸 경우 no crop.")


IN = 416
T0 = time.perf_counter()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rank", type=Path, required=True)
    ap.add_argument("--rb", type=Path, required=True)
    ap.add_argument("--train45", type=Path, required=True)
    ap.add_argument("--mix", type=Path, required=True)
    ap.add_argument("--eval43", type=Path, required=True, help="43차 평가 폴더(저장 REF·Z43B 행·위치 후보)")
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
    t45 = json.loads((args.train45 / "train45.json").read_text(encoding="utf-8"))
    ev43 = json.loads((args.eval43 / "eval43.json").read_text(encoding="utf-8"))
    sel_paths = {NEW: args.train45 / "ckpt" / "SEL_rank_Z45M_4000.pt", BASE: args.rank / "ckpt" / "SEL_rank_B_4000.pt"}
    rdr_path = args.rb / "ckpt" / "RDR_j50_5000.pt"
    gb = dict(ref_sha_ok=sha_file(sel_paths[BASE]) == rank["arms"]["B"]["checkpoint_sha256"]["4000"] == ev43["model"]["sels"]["REF"],
              rdr_5k_sha_ok=sha_file(rdr_path) == rb["training"]["checkpoint_sha256"]["5000"] == ev43["model"]["rdr_r5k"],
              z43b_sha_ok=sha_file(args.rank.parent / "zoom_43_train_20261126" / "ckpt" / "SEL_rank_Z43B_4000.pt") == ev43["model"]["sels"]["Z43B"],
              new_sha_ok=sha_file(sel_paths[NEW]) == t45["arms"][NEW]["checkpoint_sha256"]["4000"],
              new_tensor_sha_ok=t45["arms"][NEW]["checkpoint_tensor_sha256"]["4000"] == tensor_state_sha(sel_paths[NEW]),
              train45_gate_ok=bool(t45["gate"]["passed"]), init_identical=bool(t45["init_identical"]["vs_24th_B"]),
              train45_full_steps=bool(t45["design"]["steps"] == 4000 and not t45["smoke"]), eval43_nonsmoke=bool(not ev43["smoke"]),
              shas={k: sha_file(p)[:12] for k, p in sel_paths.items()}, rdr=sha_file(rdr_path)[:12])
    gb["passed"] = bool(all(v for k, v in gb.items() if k.endswith("_ok") or k == "eval43_nonsmoke"))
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
        assert not sw.verify_images(photos), "원본 SHA 불일치"          # 스모크는 건너뛴다(2,745장 해시 ~1분)
    by_id = {p["id"]: p for p in photos}
    bands = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            if b.get("source") == "human":
                bands[b["id"]] = b
    res = dict(scope="45차 혼합 줌 팔 평가 — Z45M 만 채점, REF·Z43B 는 43차 저장 결과, 리더 r5k 고정", device=dev, smoke=bool(args.limit),
               gate=dict(round16_assertions=g, assets=gb), model=dict(thresholds=g["thresholds"], sels={k: sha_file(p) for k, p in sel_paths.items()}, rdr_r5k=sha_file(rdr_path)),
               synthetic={}, real={}, parity={}, transitions={}, position={}, candidate={}, incidents={}, queue={},
               not_claimed=["앱 변경·채택", "실촬 학습", "게이트·리더 변경", "다른 혼합 비율·시드·문턱"])

    # ── 1) 합성 보호셋 — 새 팔만 채점, REF·Z43B 는 43차 기록 ──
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
    for a in (BASE, B43):
        res["synthetic"][a] = ev43["synthetic"][a]
    for a in ARMS:
        v = res["synthetic"][a]["val280"]
        print(f"[{a}] val280 final {v['final_exact']}/{v['final_wrong']}/gate {v['final_gate_rejected']} IoU0 {v['iou0']} | neg pass {neg_pass(res['synthetic'][a])} conf {neg_confirmed(res['synthetic'][a])}", flush=True)

    # ── 2) 실촬 — 새 팔 전량 채점, REF·Z43B 는 저장 행 ──
    stored = {(a, c): jrows(args.eval43 / f"rows_{c}_{a}.jsonl") for a in (BASE, B43) for c in ("datumo", "dc238")}
    photos_f = photos if not args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.limit] + [p for p in photos if p["corpus"] == "dc238"][:args.limit])
    rows_new, _d = e39.score_real(photos_f, {NEW: sels[NEW]}, rdr, bands, dev)
    check = photos_f if args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.ref_check_n] + [p for p in photos if p["corpus"] == "dc238"][:args.ref_check_n])
    rows_ref, _d = e39.score_real(check, {BASE: sels[BASE]}, rdr, bands, dev)
    keys = PKEYS
    bad = [r["id"] for r in rows_ref[BASE] if r["id"] not in stored[(BASE, r["corpus"])] or any(r[k] != stored[(BASE, r["corpus"])][r["id"]][k] for k in keys)]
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

    # ── 3) 짝 전이(고정 기준 REF → Z45M; Z43B → Z45M 은 참고) ──
    rowm = {a: {r["id"]: r for r in R[a]["datumo"] + R[a]["dc238"]} for a in ARMS}
    common = lambda ids: [i for i in ids if all(i in rowm[a] for a in ARMS)]        # 스모크(부분 집합)에서도 성립하게
    ids_dt = common([r["id"] for r in R[BASE]["datumo"]])
    ids_dcp = common([r["id"] for r in R[BASE]["dc238"] if r["positive"]])
    ids_dcm = common([r["id"] for r in R[BASE]["dc238"] if not r["positive"]])
    for cname, ids in (("datumo", ids_dt), ("dc238_positive", ids_dcp), ("dc238_mixed31", ids_dcm)):
        for base, new, tag in ((BASE, NEW, "Z45M_vs_REF"), (B43, NEW, "Z45M_vs_Z43B"), (BASE, B43, "Z43B_vs_REF(43차 기록)")):
            tr = transitions([rowm[base][i] for i in ids], [rowm[new][i] for i in ids])
            tr["sign_test_exploratory"] = dict(correct_p=sign_test_p(tr["n_recovered"], tr["n_regressed"]), wrong_p=sign_test_p(tr["n_new_wrong"], tr["n_resolved_wrong"]), note="사진 단위 탐색 지표 — 판정에는 쓰지 않는다")
            res["transitions"][f"{cname}:{tag}"] = tr
    res["transitions"]["val280:Z45M_vs_REF"] = transitions(stored_val_rows(res["synthetic"][BASE]), e39.to_rows(rows_, "val280"))

    # ── 4) 사람 밴드 553 위치 — 새 팔만 진단, REF·Z43B 는 저장 후보; 주 지표 IoU>=0.50 ──
    orow = {r["id"]: r for r in jsonl(args.oracle / "rows_oracle.jsonl") if r.get("limit") and r.get("verify", {}).get("band_box")}
    pos_stored = json.loads((args.eval43 / "position_candidates.json").read_text(encoding="utf-8"))["rows"]
    ids_all = list(pos_stored[BASE])
    photos_b = [p for p in photos if p["id"] in pos_stored[BASE]]
    if args.pos_limit:
        photos_b = photos_b[:args.pos_limit]
        ids_all = [p["id"] for p in photos_b]
    pos_new = e39.position_diag(photos_b, {NEW: sels[NEW]}, orow, dev)
    pos = {BASE: {i: pos_stored[BASE][i] for i in ids_all}, B43: {i: pos_stored[B43][i] for i in ids_all}, NEW: pos_new[NEW]}
    ids_dt_b = [p["id"] for p in photos_b if p["corpus"] == "datumo"]
    ids_dc_b = [p["id"] for p in photos_b if p["corpus"] == "dc238"]
    res["position"] = dict(n=len(ids_all), n_datumo=len(ids_dt_b), n_dc238=len(ids_dc_b),
                           table={a: dict(all=e39.pos_table(pos[a], ids_all), datumo=e39.pos_table(pos[a], ids_dt_b), dc238=e39.pos_table(pos[a], ids_dc_b)) for a in ARMS},
                           top1_iou_distribution={a: iou_stats([pos[a][i]["cands"][0]["iou"] for i in ids_all]) for a in ARMS},
                           pairs={"Z45M_vs_REF": e39.pos_pairs(pos[BASE], pos[NEW], ids_all), "Z45M_vs_Z43B": e39.pos_pairs(pos[B43], pos[NEW], ids_all)},
                           note="주 지표 = top1 IoU>=0.50 (게이트 전·후 따로). 명목·실제 크롭 엄격 포함은 별도 진단. REF·Z43B 는 43차 저장 후보.")
    mism = sum(1 for i in ids_all if i in rowm[NEW] and rowm[NEW][i]["crop_ok"] and (pos[NEW][i]["cands"][0]["gate"] != (rowm[NEW][i]["score_pass"] and rowm[NEW][i]["area_pass"])
                                                                                      or abs(pos[NEW][i]["cands"][0]["score"] - rowm[NEW][i]["detector_score"]) > 1e-5))
    res["position"]["top1_gate_score_matches_real_rows_Z45M"] = f"{len(ids_all) - mism}/{len(ids_all)}"
    dump(out / "position_candidates_new.json", dict(n=len(ids_all), rows=pos_new))
    print("position top1", json.dumps({a: {k: v for k, v in res["position"]["table"][a]["all"].items() if k.startswith("top1")} for a in ARMS}), flush=True)

    # ── 5) 판정(Codex 09:14 고정 기준, 전부 고정 기준 REF 대비) ──
    dtN, dtR = res["real"][NEW]["datumo"], res["real"][BASE]["datumo"]
    dpN, dpR = res["real"][NEW]["dc238"]["positives"], res["real"][BASE]["dc238"]["positives"]
    mx = lambda a: res["real"][a]["dc238"]["unlabeled"]["confirmed"]
    pt = {a: res["position"]["table"][a]["all"] for a in ARMS}
    vN, vR = res["synthetic"][NEW]["val280"], res["synthetic"][BASE]["val280"]
    c = dict(datumo_correct_increases=dtN["correct"] > dtR["correct"],
             position_top1_iou50_increases=pt[NEW]["top1:iou50"] > pt[BASE]["top1:iou50"],
             position_top1_iou50_gated_increases=pt[NEW]["top1:iou50:gated"] > pt[BASE]["top1:iou50:gated"],
             datumo_wrong_not_increases=dtN["wrong"] <= dtR["wrong"],
             dc238_positive_wrong_not_increases=dpN["wrong"] <= dpR["wrong"],
             dc238_mixed_confirmed_not_increases=mx(NEW) <= mx(BASE),
             dc238_positive_correct_not_decreases=dpN["correct"] >= dpR["correct"],
             protected_correct_not_decreases=vN["final_exact"] >= vR["final_exact"],
             protected_wrong_not_increases=vN["final_wrong"] <= vR["final_wrong"])
    res["candidate"] = dict(conditions=c, passed=bool(all(c.values())), decision=("판정 조건 전부 충족" if all(c.values()) else "판정 조건 미충족"),
                            note="고정 기준 = 25차 REF(24차 B 4K × r5k). 실제 크롭 엄격 포함은 진단(position.table 의 actual 항목)으로만.")
    print("candidate", json.dumps(c, ensure_ascii=False), res["candidate"]["decision"], flush=True)

    # ── 6) 독립 사건 수(같은 원본 파일 중복 분리) ──
    fz = {r["id"]: r for r in ctx["fz"]["rows"]}
    for cname in ("datumo", "dc238_positive"):
        t = res["transitions"][f"{cname}:Z45M_vs_REF"]
        res["incidents"][cname] = {k: incidents(t[k], fz) for k in ("new_wrong_ids", "regressed_ids", "recovered_ids", "resolved_wrong_ids")}

    # ── 7) 대표 새 오확정의 실제 입력(REF 대비, 해시 순 최대 24) ──
    qids = sorted(set(res["transitions"]["datumo:Z45M_vs_REF"]["new_wrong_ids"]) | set(res["transitions"]["dc238_positive:Z45M_vs_REF"]["new_wrong_ids"]),
                  key=lambda i: hashlib.sha256(f"45q:{i}".encode()).hexdigest())[:24]
    if args.limit and not qids:
        qids = ids_dt[:4]                                   # 연기 검사: 큐 판 조립 분기를 태운다(전량 실행에는 없는 강제)
    res["queue"] = make_queue(out, qids, rowm, by_id, sels, rdr, dev) if qids else dict(n=0)
    res["queue"]["forced_smoke_queue"] = bool(args.limit and not (res["transitions"]["datumo:Z45M_vs_REF"]["new_wrong_ids"] or res["transitions"]["dc238_positive:Z45M_vs_REF"]["new_wrong_ids"]))
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), eval_confuse_39_sha256=sha_file(Path(e39.__file__)), eval_zoom_43_sha256=sha_file(Path(e43.__file__)),
                                score_w_real_sha256=sha_file(Path(sw.__file__)), train45_json_sha256=sha_file(args.train45 / "train45.json"),
                                mix45_json_sha256=sha_file(args.mix / "mix45.json"), eval43_json_sha256=sha_file(args.eval43 / "eval43.json"),
                                stored_rows={f"{c}_{a}": sha_file(args.eval43 / f"rows_{c}_{a}.jsonl") for c in ("datumo", "dc238") for a in (BASE, B43)},
                                new_rows={f"rows_{c}_{NEW}.jsonl": sha_file(out / f"rows_{c}_{NEW}.jsonl") for c in ("datumo", "dc238")})
    res["seconds"] = round(time.perf_counter() - T0, 1)
    dump(out / "eval45.json", res)
    first = {a: dict(datumo=f"{res['real'][a]['datumo']['correct']}·{res['real'][a]['datumo']['wrong']}·{res['real'][a]['datumo']['unconfirmed']}",
                     dc238=f"{res['real'][a]['dc238']['positives']['correct']}/{res['real'][a]['dc238']['positives']['wrong']}", mixed=res["real"][a]["dc238"]["unlabeled"]["confirmed"],
                     val280=res["synthetic"][a]["val280"]["final_exact"]) for a in ARMS}
    print(json.dumps(dict(first_line=first, candidate=res["candidate"]["decision"], queue=res["queue"].get("n"), sha256=sha_file(out / "eval45.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
