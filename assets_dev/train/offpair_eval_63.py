"""63차 — 오프 짝 음성 감독 후보 B 끝단 A/B 평가 (2026-11-27).

Codex 2026-11-27 11:43 RESUMED(원문은 카드): "보호 합성 val280 및 음성 288, 실촬 위치 553, Datumo 2,507·DC238 238(양성·함정 분리)을 기존 REF/r5k와
전량 비교. 위치 관문과 값 정답 순증 및 양성 오답 확정·함정 통과 증가 없음, 보호 합성 정답 비열화 금지. 운영 채택은 별도 판단. GLM은
이미지/판을 열지 않고 자동 검수 및 최대 6장 경로만 인계." 16:50 RESUMED: 쿼터 회복 뒤 빠진 단계만 이어간다.

A(REF) = 25차 B 4K×고정 r5k — 43차 저장 행 그대로(재추론 0, 행 해시 관문). B = offpair_train_63.py 의 SEL_offB_4000.pt × 같은 r5k,
순전파 장면당 1회, 상자 선택은 A 식(car.predict_box) 그대로. 채점·요약 도우미는 lcd_eval_62(score_val·score_neg·score_real·load_b) 와
eval_zoom_43/eval_confuse_39 의 함수를 그대로 쓰고, 판정 조건은 offpair_63.py 가 학습 전에 봉인한 prereg63.json eval_criteria(c1~c5) 다.

사용(assets_dev/train, melotts python -B -u):
  offpair_eval_63.py --pairs _diag/offpair63_20261127 --out _diag/offpair63_20261127/eval [--limit 20 --train63 _diag/offpair63_20261127/train_smoke3]
"""
import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_selector_loss_ab as dab
import eval_confuse_39 as e39
import eval_zoom_43 as e43
import eval_zoom_45 as e45
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, IN_SIZE, frame_tensor, set_deterministic
from lcd_eval_60 import _load_cache, build_negatives_lcd, dump, sha_file, state_sha
from lcd_eval_62 import B, NEG_KINDS, REF, load_b, score_neg, score_real, score_val

HERE = Path(__file__).resolve().parent
ARMS = (REF, B)
GAINS_MAX, LOSSES_MAX = 3, 3                                   # 합계 ≤ 6 — 지시값
T0 = time.perf_counter()
CYAN, RED, GREEN = (0, 230, 255), (255, 60, 60), (60, 255, 90)


def make_panels(out, ids_by_kind, by_id, rowm, hb_map, ref_pos):
    """이득·손실 대표 판 — 한 사진 = [실제 416 입력 ×2 + 사람 밴드(청록) + REF top1 상자(빨강) | 같은 입력 + B top1 상자(초록)].
    숫자·상자는 저장 행. 그린 테두리 색이 판에 있는지 픽셀로 확인한다(이미지를 열지 않는다)."""
    from train_band import letterbox
    pd = out / "panels"
    pd.mkdir(exist_ok=True)
    public, checks = [], []
    n = 0
    for kind in ("gain", "loss"):
        for i in ids_by_kind[kind]:
            n += 1
            p, rb, r0 = by_id[i], rowm[B][i], rowm[REF][i]
            arr, _meta = sw.load_display(p["path"])
            lb416, r, dx, dy = letterbox(arr, IN_SIZE)
            to416 = lambda b: None if b is None else [b[0] * r + dx, b[1] * r + dy, b[2] * r + dx, b[3] * r + dy]
            S = 2
            tiles = []
            for title, box, col in (("REF top1", r0.get("pred_box_display"), RED), ("B top1", rb.get("pred_box_display"), GREEN)):
                im = Image.fromarray(lb416).convert("RGB").resize((IN_SIZE * S, IN_SIZE * S), Image.NEAREST)
                d = ImageDraw.Draw(im)
                drawn = []
                if i in hb_map:
                    hb4 = to416([float(v) for v in hb_map[i]])
                    d.rectangle([v * S for v in hb4], outline=CYAN, width=2)
                    drawn.append((hb4, CYAN))
                b = to416(box)
                if b is not None:
                    d.rectangle([b[0] * S, b[1] * S, b[2] * S, b[3] * S], outline=col, width=2)
                    drawn.append((b, col))
                tiles.append((title, im, drawn))
            W = IN_SIZE * S
            HEAD = 96
            canvas = Image.new("RGB", (2 * W + 8, HEAD + W + 16), (16, 16, 16))
            for k_, (title, im, _d) in enumerate(tiles):
                canvas.paste(im, (k_ * (W + 8), HEAD))
            dr = ImageDraw.Draw(canvas)
            try:
                f_big, f_small = ImageFont.truetype("arial.ttf", 18), ImageFont.truetype("arial.ttf", 13)
            except OSError:
                f_big = f_small = ImageFont.load_default()
            tf = lambda v: "T" if v else "F"
            dr.text((10, 4), f"63 {kind} #{n}  {p['corpus']}  id ...{i[-28:]}  gt {p['gt']}", fill=(255, 255, 255), font=f_big)
            dr.text((10, 30), f"REF  (A)     {r0['outcome']:<12} '{r0['reader_text']}' score {r0['detector_score']:.4f}", fill=(255, 255, 255), font=f_small)
            dr.text((10, 50), f"B    off-pair {rb['outcome']:<12} '{rb['reader_text']}' score {rb['detector_score']:.4f}", fill=(255, 255, 255), font=f_small)
            posb = rb.get("position")
            dr.text((10, 72), "band IoU REF top1 " + (f"{ref_pos[i]['cands'][0]['iou']:.2f}" if i in ref_pos else "n/a")
                    + " | B top1 " + (f"{posb['iou']:.2f} gated {tf(posb['gate'])}" if posb else "n/a"), fill=(255, 230, 0), font=f_small)
            for k_, (title, _im, _d) in enumerate(tiles):
                dr.text((k_ * (W + 8) + 10, HEAD - 20), title, fill=CYAN, font=f_small)
            px_bad = []                                         # 픽셀 검사: 그린 테두리 색이 자기 상자의 네 변에 있는지
            for title, im, drawn in tiles:
                for b, col in drawn:
                    x0, y0, x1, y1 = int(round(b[0] * S)), int(round(b[1] * S)), int(round(b[2] * S)), int(round(b[3] * S))
                    pts = ([(x, y0) for x in range(x0, x1 + 1, 3)] + [(x, y1) for x in range(x0, x1 + 1, 3)]
                           + [(x0, y) for y in range(y0, y1 + 1, 3)] + [(x1, y) for y in range(y0, y1 + 1, 3)])
                    pts = [(x, y) for x, y in pts if 0 <= x < im.width and 0 <= y < im.height]
                    if not pts or not any(im.getpixel(pt) == col for pt in pts):
                        px_bad.append(dict(tile=title, color=list(col), box416=[round(v, 2) for v in b]))
            assert not px_bad, ("그린 상자 테두리 색이 판에 없다", kind, i, px_bad)
            name = f"{'g' if kind == 'gain' else 'l'}{n:02d}_{p['corpus']}.png"
            png = pd / name
            canvas.save(png)
            back = np.asarray(Image.open(png).convert("RGB"))
            assert back.shape == (HEAD + W + 16, 2 * W + 8, 3), back.shape
            checks.append(dict(panel=name, kind=kind, id=i, corpus=p["corpus"], size=list(back.shape), sha256=sha_file(png), overlay_pixels_found=True))
            public.append(dict(anon=name, png=name, sha256=sha_file(png), kind=kind, n=1))
    (pd / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(checks), gains=len(ids_by_kind["gain"]), losses=len(ids_by_kind["loss"]), checks=checks,
                public_sha256=sha_file(pd / "manifest_public.json"),
                note="왼쪽부터 [REF top1 상자(빨강)] [B top1 상자(초록)], cyan=사람 밴드, 같은 실제 416 입력 2배. ASCII 라벨. GLM 은 열지 않았다(테두리 픽셀 자동 검사만).")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=Path, required=True, help="offpair_63.py 의 정본 폴더(pairs63.json·off_frames.npz·prereg63.json)")
    ap.add_argument("--train63", type=Path, default=None, help="학습 폴더(기본 <pairs>/train). 연기 검사는 train_smoke3 등")
    ap.add_argument("--eval43", type=Path, default=HERE / "_diag" / "zoom_43_eval_20261126", help="43차 저장(REF 행·위치 후보·합성)")
    for a in ("three", "run", "rank", "rb", "hm47", "oracle", "pool"):
        ap.add_argument(f"--{a}", type=Path, default=HERE / "_diag" / {"three": "w_3seed_20261124", "run": "scale_2k_20261123", "rank": "rank_ab_20261125",
                                                                        "rb": "reader_budget_20261125", "hm47": "heatmap_47_b_20261126",
                                                                        "oracle": "oracle_split_20261124", "pool": "scale_pool_20261123"}[a])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 실촬·보호 양성 앞 N장, 음성 4그룹, 250 update 학습본")
    ap.add_argument("--workers", type=int, default=16, help="음성 렌더 워커")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    for a in ("pairs", "eval43", "three", "run", "rank", "rb", "hm47", "oracle", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
    args.train63 = (args.train63 or args.pairs / "train").resolve()
    out = args.out
    if out.exists():
        allowed = {"val_cache.jsonl", "real_cache.jsonl"}
        assert out.is_dir() and all(f.name in allowed for f in out.iterdir()), ("--out 폴더에 다른 파일이 있다", [f.name for f in out.iterdir()])
    else:
        out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    g, ctx = sw.gate(args)
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    rb = json.loads((args.rb / "reader_budget.json").read_text(encoding="utf-8"))
    t63 = json.loads((args.train63 / "train63.json").read_text(encoding="utf-8"))
    ev43 = json.loads((args.eval43 / "eval43.json").read_text(encoding="utf-8"))
    pre63 = json.loads((args.pairs / "prereg63.json").read_text(encoding="utf-8"))
    pairs63 = json.loads((args.pairs / "pairs63.json").read_text(encoding="utf-8"))
    STEP = 250 if args.limit else 4000                      # 연기 검사는 250 update 학습본, 정본은 4,000
    sel_path = args.train63 / "ckpt" / f"SEL_offB_{STEP}.pt"
    rdr_path = args.rb / "ckpt" / "RDR_j50_5000.pt"
    tr, par, hb63 = t63["arms"]["B"]["training"], t63["gate"]["parity_control"], t63["hash_bindings"]
    sl = pre63["slots"]
    gb = dict(
        ref_sha_ok=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt") == rank["arms"]["B"]["checkpoint_sha256"]["4000"] == ev43["model"]["sels"]["REF"],
        rdr_5k_sha_ok=sha_file(rdr_path) == rb["training"]["checkpoint_sha256"]["5000"] == ev43["model"]["rdr_r5k"],
        b_sha_ok=sha_file(sel_path) == t63["arms"]["B"]["checkpoint_sha256"][str(STEP)],
        b_tensor_sha_ok=t63["arms"]["B"]["checkpoint_tensor_sha256"][str(STEP)] == state_sha(torch.load(sel_path, map_location="cpu")),
        train63_gate_ok=bool(t63["gate"]["passed"] and par["tensors_identical_to_25th_B_250"] and t63["gate"]["fixtures"]["passed"]),
        train63_nonsmoke_ok=bool(not t63["smoke"]),
        train63_full_4k_ok=bool(tr["updates"] == 4000 and tr["n_off_items_in_run"] == sl["n_selected"] == int(np.floor(0.10 * sl["n_total"]))),
        init_sha_ok=tr["init_params_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"],
        seal_nonsmoke_ok=bool(not pre63["smoke"] and pre63["training_done_before_seal"] is False),
        seal_exact_share_ok=bool(sl["enough_for_exact_share"] and sl["n_selected"] == sl["n_target"] == int(np.floor(0.10 * sl["n_total"]))),
        pairs_gate_ok=bool(pairs63["summary"]["n_eligible"] == len({r["i"] for r in pairs63["rows"] if r["ok"]}) and pairs63["summary"]["a_restore_all"]),
        frames_same_as_train_ok=sha_file(args.pairs / "off_frames.npz") == hb63["off_frames_npz_sha256"] == pairs63["files"]["off_frames_sha256"] == pre63["inputs"]["off_frames_sha256"],
        eval43_nonsmoke_ok=bool(not ev43["smoke"]),
        stored_rows_sha_ok={f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") == ev43["hash_bindings"]["rows"][f"{c}_REF"] for c in ("datumo", "dc238")},
        shas=dict(B=sha_file(sel_path)[:12], REF=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt")[:12], rdr=sha_file(rdr_path)[:12]))
    strict = not args.limit                                  # 연기 검사에서는 '정본 학습·정본 봉인' 조건만 건너뛴다(나머지는 그대로 검사)
    skip = {"train63_nonsmoke_ok", "train63_full_4k_ok", "seal_nonsmoke_ok", "seal_exact_share_ok"} if not strict else set()
    flags = {k: v for k, v in gb.items() if k.endswith("_ok") and k != "stored_rows_sha_ok" and k not in skip}
    gb["passed"] = bool(g["passed"] and all(flags.values()) and all(gb["stored_rows_sha_ok"].values()))
    dump(out / "gate.json", dict(round16_assertions=g, assets=gb))
    print(f"gate round16={g['passed']} assets={gb['passed']} {gb['shas']}", flush=True)
    if not (g["passed"] and gb["passed"]):
        raise SystemExit("관문 미통과 (gate.json 참조)")
    sel = load_b(sel_path)
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(rdr_path, map_location=dev)["state"])
    photos, lists, mismatch, missing = sw.build_lists(ctx["fz"], None)
    assert not (mismatch or missing) and lists["datumo_denominator"] == 2507 and lists["dc238_denominator"] == 238, (len(photos), bool(mismatch), bool(missing))
    if not args.limit:
        assert not sw.verify_images(photos), "원본 SHA 불일치"
    by_id = {p["id"]: p for p in photos}
    bands = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            if b.get("source") == "human":
                bands[b["id"]] = b
    orow = {r["id"]: r for r in e39.jsonl(args.oracle / "rows_oracle.jsonl") if r.get("limit") and r.get("verify", {}).get("band_box")}
    hb_map = {i_: r_["verify"]["band_box"] for i_, r_ in orow.items()}
    res = dict(scope="63차 오프 짝 음성 감독 후보 B 끝단 A/B — B 만 채점(순전파 장면당 한 번, A 식 top1), A(REF 25차 B 4K×r5k)는 43차 저장 행",
               device=dev, smoke=bool(args.limit), step=STEP,
               arms=dict(REF="A: 25차 B 4K 전체 프레임 top1(43차 저장 행)", B="B: 같은 레시피 + train plan 노출 10% 슬롯을 동일 장면 오프 짝으로 교체(object 0) — 같은 상자 선택·리더"),
               training=dict(off_slots=sl["n_selected"], total_slots=sl["n_total"], positive_exclusion_share=sl["n_selected"] / sl["n_total"],
                             scenes_replaced=sl["scenes_replaced"], n_eligible_pairs=pre63["inputs"]["n_eligible_pairs"], exclusion_reasons=pairs63["summary"]["exclusion_reasons"]),
               gate=dict(round16_assertions=g, assets=gb), model=dict(thresholds=g["thresholds"], B=sha_file(sel_path), REF=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt"), rdr_r5k=sha_file(rdr_path)),
               synthetic={}, real={}, parity={}, transitions={}, position={}, fixed_groups_47={}, candidate={}, incidents={}, panels={},
               not_claimed=["앱 변경·채택(운영 채택은 별도 판단)", "실촬 학습·신규 라벨·문턱 튜닝", "리더·해상도·게이트 변경", "다른 교체 비율·다른 음성"])
    # ── 1) 보호 양성 val280 — B 순전파 장면당 한 번 ──
    pool = cs.Pool(args.pool)
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    if args.limit:
        va_idx = va_idx[:args.limit]
    entry, n_val, n_cached = score_val(pool, va_idx, sel, rdr, out / "val_cache.jsonl")
    res["synthetic"][B] = entry
    if not args.limit:
        res["synthetic"][REF] = ev43["synthetic"][REF]
    for a in ARMS:
        if a in res["synthetic"]:
            v = res["synthetic"][a]["val280"]
            print(f"[{a}] val280 final {v['final_exact']}/{v['final_wrong']}/gate {v['final_gate_rejected']} IoU0 {v['iou0']} IoU≥.5 {v['iou_ge_05']}", flush=True)
    # ── 2) 보호 음성 288 — 25차 평가와 같은 프레임 ──
    groups, neg_meta = build_negatives_lcd(args.workers, (4 if args.limit else None))
    assert neg_meta["rerender_identical_all"], neg_meta["mismatches"][:3]
    neg = score_neg(sel, rdr, groups)
    res["synthetic"]["negatives_meta"] = neg_meta
    res["synthetic"][B]["negatives"] = {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in neg.items()}
    dump(out / "neg_rows.json", neg)
    if not args.limit:
        assert all(k in res["synthetic"][REF]["negatives"] for k in NEG_KINDS), list(res["synthetic"][REF]["negatives"])
        raw = _load_cache(out / "val_cache.jsonl")
        res["transitions"]["val280:B_vs_REF"] = e39.transitions(e45.stored_val_rows(res["synthetic"][REF]), e39.to_rows([o["row"] for o in raw], "val280"))
    print("[B · neg] " + " · ".join(f"{k} pass {v['gate_pass']}/{v['n']} conf {len(v['confirmed'])}" for k, v in res["synthetic"][B]["negatives"].items()), flush=True)
    # ── 3) 실촬 — B 전량 채점(순전파 장면당 한 번), REF 는 43차 저장 행 ──
    photos_f = photos if not args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.limit] + [p for p in photos if p["corpus"] == "dc238"][:args.limit])
    rows_b, n_new = score_real(photos_f, sel, rdr, bands, orow, out / "real_cache.jsonl")
    stored = {(REF, c): e45.jrows(args.eval43 / f"rows_{c}_REF.jsonl") for c in ("datumo", "dc238")}
    R = {}
    for c in ("datumo", "dc238"):
        R[(B, c)] = [r for i_, r in rows_b.items() if by_id[i_]["corpus"] == c]
        with open(out / f"rows_{c}_B.jsonl", "w", encoding="utf-8") as f:
            for r in R[(B, c)]:
                f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
        R[(REF, c)] = list(stored[(REF, c)].values())
    res["parity"] = dict(real_scored_this_run=n_new, real_rows_B=len(rows_b), real_rows_cached_before=n_cached, ref_rows_from_43rd={c: len(R[(REF, c)]) for c in ("datumo", "dc238")},
                         a_model_calls=0, b_forward_passes=dict(real=len(rows_b), val=n_val, negatives=neg_meta["n_items"]))
    for a in ARMS:
        res["real"][a] = e43.real_summary(R[(a, "dc238")], R[(a, "datumo")])
        x = res["real"][a]
        print(f"[{a}] Datumo {x['datumo']['correct']}·{x['datumo']['wrong']}·{x['datumo']['unconfirmed']} | DC238 pos {x['dc238']['positives']['correct']}/{x['dc238']['positives']['wrong']} mixed conf {x['dc238']['unlabeled']['confirmed']}", flush=True)
    rowm = {a: {r["id"]: r for r in R[(a, "datumo")] + R[(a, "dc238")]} for a in ARMS}
    ids_dt = [i for i in stored[(REF, "datumo")] if i in rowm[B]]
    ids_dcp = [r["id"] for r in R[(REF, "dc238")] if r["positive"] and r["id"] in rowm[B]]
    ids_dcm = [r["id"] for r in R[(REF, "dc238")] if not r["positive"] and r["id"] in rowm[B]]
    for cname, ids in (("datumo", ids_dt), ("dc238_positive", ids_dcp), ("dc238_mixed31", ids_dcm)):
        res["transitions"][f"{cname}:B_vs_REF"] = e39.transitions([rowm[REF][i] for i in ids], [rowm[B][i] for i in ids])
    fz = {r["id"]: r for r in ctx["fz"]["rows"]}
    for cname in ("datumo", "dc238_positive"):
        t = res["transitions"][f"{cname}:B_vs_REF"]
        res["incidents"][cname] = {k: e45.incidents(t[k], fz) for k in ("new_wrong_ids", "regressed_ids", "recovered_ids", "resolved_wrong_ids")}
    # ── 4) 사람 밴드 553 위치 — 주 지표 IoU≥.50 게이트 통과. REF 는 43차 저장 후보 ──
    pos_stored = json.loads((args.eval43 / "position_candidates.json").read_text(encoding="utf-8"))["rows"][REF]
    ids_all = [i for i in pos_stored if i in rowm[B]]
    cand = lambda row: dict(rank=1, **row["position"])
    pos = {REF: {i: pos_stored[i] for i in ids_all}, B: {i: dict(corpus=rowm[B][i]["corpus"], cands=[cand(rowm[B][i])]) for i in ids_all}}
    pt = {a: e39.pos_table(pos[a], ids_all) for a in ARMS}
    dt_b = [i for i in ids_all if rowm[B][i]["corpus"] == "datumo"]
    dc_b = [i for i in ids_all if rowm[B][i]["corpus"] == "dc238"]
    res["position"] = dict(
        n=len(ids_all), n_datumo=len(dt_b), n_dc238=len(dc_b),
        table={a: dict(all=pt[a], datumo=e39.pos_table(pos[a], dt_b), dc238=e39.pos_table(pos[a], dc_b)) for a in ARMS},
        pairs={"B_vs_REF": e39.pos_pairs(pos[REF], pos[B], ids_all)},
        note="주 지표 = top1 IoU≥.50 게이트 통과. REF·B top1 = 전체 프레임 최고점(A 식). 사람 밴드가 있는 553장.")
    print("position top1:iou50:gated", {a: pt[a]["top1:iou50:gated"] for a in ARMS}, "| top1:iou50", {a: pt[a]["top1:iou50"] for a in ARMS}, flush=True)
    # ── 5) 47차 고정 ID 군(339·132·82) 재비교 — 분모 고정 ──
    gp = args.hm47 / "groups.json"
    if gp.is_file() and not args.limit:
        g47 = json.loads(gp.read_text(encoding="utf-8"))

        def state(arm, i):
            c = pos[arm][i]["cands"][0]
            return "top1 IoU≥.5·게이트 통과" if c["iou"] >= .5 and c["gate"] else "top1 IoU≥.5·게이트 미통과" if c["iou"] >= .5 else "그 밖"
        for gname, short in (("목록 5개 안에 혈당 영역 후보 없음", "339(목록에 없음)"), ("혈당 후보가 목록 2~5번째(점수에 밀림)", "132(목록 2~5번째)"), ("top1 이 혈당 영역", "82(top1 이 혈당 영역)")):
            ids = [i for i in pos[REF] if g47.get(i, {}).get("group") == gname]
            fg = dict(n_47=len([1 for v in g47.values() if v["group"] == gname]), n_compared=len(ids))
            for a in ARMS:
                c1 = [pos[a][i]["cands"][0] for i in ids]
                fg[a] = dict(top1_iou50_gated=sum(c["iou"] >= .5 and c["gate"] for c in c1), top1_iou50=sum(c["iou"] >= .5 for c in c1),
                             outcomes=dict(Counter(rowm[a][i]["outcome"] for i in ids)), states=dict(Counter(state(a, i) for i in ids)))
            fg["state_move_REF_to_B"] = dict(Counter(f"{state(REF, i)} → {state(B, i)}" for i in ids))
            fg["outcome_move_REF_to_B"] = dict(Counter(f"{rowm[REF][i]['outcome']} → {rowm[B][i]['outcome']}" for i in ids))
            res["fixed_groups_47"][short] = fg
    # ── 6) 판정 — offpair_63.py 가 학습 전에 봉인한 eval_criteria(c1~c5) 그대로 ──
    if not args.limit:
        sy = res["synthetic"]
        dtN, dtR = res["real"][B]["datumo"], res["real"][REF]["datumo"]
        dpN, dpR = res["real"][B]["dc238"]["positives"], res["real"][REF]["dc238"]["positives"]
        negB, negR = sy[B]["negatives"], sy[REF]["negatives"]
        conf = lambda neg: sum(len(v["confirmed"]) for v in neg.values())
        gate_kind = {k: bool(negB[k]["gate_pass"] <= negR[k]["gate_pass"]) for k in NEG_KINDS}
        c = dict(
            c1_position_top1_iou50_gated_increases=pt[B]["top1:iou50:gated"] > pt[REF]["top1:iou50:gated"],
            c2_value_correct=(dtN["correct"] > dtR["correct"] and dpN["correct"] >= dpR["correct"]),
            c3_positive_wrong_not_increases=(dtN["wrong"] <= dtR["wrong"] and dpN["wrong"] <= dpR["wrong"]),
            c4_negatives_not_increases=(all(gate_kind.values()) and conf(negB) <= conf(negR)),
            c5_protected_correct_not_decreases=sy[B]["val280"]["final_exact"] >= sy[REF]["val280"]["final_exact"])
        parts = dict(c1_position_top1_iou50_gated_increases=dict(B=pt[B]["top1:iou50:gated"], REF=pt[REF]["top1:iou50:gated"]),
                     c2_value_correct=dict(datumo_correct=dict(B=dtN["correct"], REF=dtR["correct"]), dc238_positive_correct=dict(B=dpN["correct"], REF=dpR["correct"])),
                     c3_positive_wrong_not_increases=dict(datumo_wrong=dict(B=dtN["wrong"], REF=dtR["wrong"]), dc238_positive_wrong=dict(B=dpN["wrong"], REF=dpR["wrong"])),
                     c4_negatives_not_increases=dict(gate_pass_per_kind={k: dict(B=negB[k]["gate_pass"], REF=negR[k]["gate_pass"]) for k in NEG_KINDS},
                                                     gate_pass_ok_each=gate_kind, confirmed=dict(B=conf(negB), REF=conf(negR))),
                     c5_protected_correct_not_decreases=dict(val280_final_exact=dict(B=sy[B]["val280"]["final_exact"], REF=sy[REF]["val280"]["final_exact"])))
        res["candidate"] = dict(criteria=pre63["eval_criteria"], conditions=c, parts=parts, passed=bool(all(c.values())), failed=[k for k, v in c.items() if not v],
                                decision=("채택 후보 조건 전부 충족" if all(c.values()) else "채택 후보 조건 미충족"),
                                reported_only=dict(protected_wrong_not_increases=sy[B]["val280"]["final_wrong"] <= sy[REF]["val280"]["final_wrong"],
                                                   dc238_mixed_confirmed_not_increases=res["real"][B]["dc238"]["unlabeled"]["confirmed"] <= res["real"][REF]["dc238"]["unlabeled"]["confirmed"],
                                                   val280_B=sy[B]["val280"]["final_exact"], val280_REF=sy[REF]["val280"]["final_exact"],
                                                   val280_wrong_B=sy[B]["val280"]["final_wrong"], val280_wrong_REF=sy[REF]["val280"]["final_wrong"]))
    # ── 7) 이득·손실 대표 판(각 ≤3, 해시 순서, 숫자·상자는 저장 행) ──
    tg = res["transitions"]
    gain_ids = set(tg.get("datumo:B_vs_REF", {}).get("recovered_ids", [])) | set(tg.get("dc238_positive:B_vs_REF", {}).get("recovered_ids", [])) | set(res["position"]["pairs"]["B_vs_REF"]["top1:iou50:gated"]["gained_ids"])
    loss_ids = (set(tg.get("datumo:B_vs_REF", {}).get("regressed_ids", [])) | set(tg.get("datumo:B_vs_REF", {}).get("new_wrong_ids", []))
                | set(tg.get("dc238_positive:B_vs_REF", {}).get("regressed_ids", [])) | set(tg.get("dc238_positive:B_vs_REF", {}).get("new_wrong_ids", []))
                | set(res["position"]["pairs"]["B_vs_REF"]["top1:iou50:gated"]["lost_ids"]))
    gain_ids -= loss_ids
    gains = sorted(gain_ids, key=lambda i: hashlib.sha256(f"63g:{i}".encode()).hexdigest())[:GAINS_MAX]
    losses = sorted(loss_ids, key=lambda i: hashlib.sha256(f"63l:{i}".encode()).hexdigest())[:LOSSES_MAX]
    forced = False
    if args.limit and not gains and not losses:
        picks = ids_dt[:3]
        gains, losses, forced = picks[:2], picks[2:], True
    res["panels"] = (make_panels(out, dict(gain=gains, loss=losses), by_id, rowm, {i: orow[i]["verify"]["band_box"] for i in ids_all}, pos_stored)
                     if (gains or losses) else dict(n=0))
    res["panels"]["forced_smoke_queue"] = forced
    res["panels"]["candidate_pool"] = dict(gain_ids=len(gain_ids), loss_ids=len(loss_ids))
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), offpair_train_63_sha256=sha_file(HERE / "offpair_train_63.py"), offpair_63_sha256=sha_file(HERE / "offpair_63.py"),
                                lcd_eval_62_sha256=sha_file(HERE / "lcd_eval_62.py"), lcd_eval_60_sha256=sha_file(HERE / "lcd_eval_60.py"),
                                train63_json_sha256=sha_file(args.train63 / "train63.json"), pairs63_json_sha256=sha_file(args.pairs / "pairs63.json"),
                                prereg63_sha256=sha_file(args.pairs / "prereg63.json"), off_frames_npz_sha256=sha_file(args.pairs / "off_frames.npz"),
                                eval43_json_sha256=sha_file(args.eval43 / "eval43.json"),
                                stored_rows={f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") for c in ("datumo", "dc238")},
                                new_rows={f"rows_{c}_{B}": sha_file(out / f"rows_{c}_{B}.jsonl") for c in ("datumo", "dc238")},
                                val_cache_sha256=sha_file(out / "val_cache.jsonl"), real_cache_sha256=sha_file(out / "real_cache.jsonl"), neg_rows_sha256=sha_file(out / "neg_rows.json"))
    res["seconds"] = round(time.perf_counter() - T0, 1)
    name = "eval63_smoke.json" if args.limit else "eval63.json"
    dump(out / name, res)
    print(json.dumps(dict(smoke=res["smoke"], candidate=res["candidate"].get("decision"), failed=res["candidate"].get("failed"),
                          position={a: pt[a]["top1:iou50:gated"] for a in ARMS}, panels=res["panels"].get("n"), seconds=res["seconds"], sha256=sha_file(out / name)),
                     ensure_ascii=False), flush=True)
    print("out", out / name, flush=True)


if __name__ == "__main__":
    main()
