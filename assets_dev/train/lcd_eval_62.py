"""62차 — LCD 내부 미세 명암 진폭 축 후보 B 끝단 A/B 평가 (2026-11-27).

Codex 2026-11-27 10:52 RESUMED(원문은 카드): "Datumo 2,507·DC238 238(양성/함정)과 위치 553장, 보호 합성 val280/음성288로 같은 판독기를 사용하는
끝단 A/B를 완결한다. 채택 후보는 실촬 위치 IoU≥.50 게이트 및 값 정답의 순증, 양성 오답 확정·함정 통과 증가 없음, 보호 합성 정답 비열화.
같은 입력 및 코드 경로의 저장 해시·실제 A/B 유효 n·짝 변화를 포함한다. GLM은 판을 열지 않는다. 검수판 최대 6장 자동 생성 후 경로만."

A(REF) = 25차 B 4K×고정 r5k — 43차 저장 행 그대로(재추론 0, 행 해시 관문). B = lcd_train_62.py 의 SEL_noiseB_4000.pt × 같은 r5k, 순전파 장면당
1회, 상자 선택은 A 식(car.predict_box) 그대로. 행 만들기·요약은 60차 평가 자의 도우미(lcd_eval_60.read_crop·synth_row·real_row_two·
build_negatives_lcd)와 eval_zoom_43/eval_confuse_39 의 함수를 그대로 쓴다. 판정 조건은 lcd_noise_62.py 가 변형 전에 봉인한
prereg62.json eval_criteria(c1~c5) 를 쓴다 — 여기서 정하지 않는다.

사용(assets_dev/train, melotts python -B -u):
  lcd_eval_62.py --train62 _diag/noise62_20261127/train --noise _diag/noise62_20261127 --out _diag/noise62_20261127/eval [--limit 20]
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
import diagnose_selector_wide_ab as dw
import eval_confuse_39 as e39
import eval_zoom_43 as e43
import eval_zoom_45 as e45
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, IN_SIZE, classify_v2, frame_tensor, set_deterministic
from lcd_eval_60 import _load_cache, build_negatives_lcd, dump, read_crop, real_row_two, sha_file, state_sha, synth_row

HERE = Path(__file__).resolve().parent
REF, B = "REF", "B"
ARMS = (REF, B)
GAINS_MAX, LOSSES_MAX = 3, 3                                   # 합계 ≤ 6 — 지시값
T0 = time.perf_counter()
CYAN, RED, GREEN = (0, 230, 255), (255, 60, 60), (60, 255, 90)
NEG_KINDS = ("no_meter", "off_lcd", "code")


def load_b(path):
    """25차 load_sel 과 같은 식 — 가중치는 바로 덮어써서 생성자 난수와 무관."""
    torch.manual_seed(0)
    m = dw.SelectorWide(CandidateBSelector().to(car.DEVICE).eval(), (4, 4), (4, 4)).to(car.DEVICE)
    m.load_state_dict(torch.load(path, map_location=car.DEVICE)["state"])
    return m.eval()


def output(sel, rdr, im, x, r, dx, dy):
    """B 순전파 한 번 → A 식 top1 상자 → 원본 상자 → 144×96 크롭 → 리더. car.run_b 와 같은 경로."""
    with torch.no_grad():
        obj, size = sel(x.unsqueeze(0).to(car.DEVICE))
        p = car.predict_box(obj, size)
        orig, crop, text, conf = read_crop(im, r, dx, dy, p["lbx"], rdr)
    return dict(p, orig_box=orig, crop=crop, crop_ok=crop is not None, text=text, confidence=conf), obj


def score_val(pool, idxs, sel, rdr, cache):
    """보호 양성 val280 — B 순전파 장면당 한 번(캐시). 43차 REF entry 와 같은 껍데기."""
    done = {o["i"] for o in _load_cache(cache)}
    with torch.no_grad(), open(cache, "a", encoding="utf-8") as f:
        for i in [v for v in idxs if v not in done]:
            x, r, dx, dy = frame_tensor(pool.gray(i))
            pb, obj = output(sel, rdr, pool.gray(i), x, r, dx, dy)
            f.write(json.dumps(vpc.jsonable(dict(i=i, row=synth_row(pool, i, obj, pb, rdr))), ensure_ascii=False) + "\n")
    rr = [o["row"] for o in _load_cache(cache)]
    e = dw.summarize(rr)
    e.update(iou0=sum(r["iou"] == 0 for r in rr), iou_ge_05=sum(r["iou"] >= .5 for r in rr))
    return dict(val280=e, rows_val280={r["i"]: dict(iou=r["iou"], stroke_full=r["stroke_full"], score=r["score"], gate_pass=r["gate_pass"],
                                                   raw_exact=r["raw_exact"], outcome=r["outcome"]) for r in rr}), len(rr), len(done)


def score_neg(sel, rdr, groups):
    """보호 음성 288 — 25차 평가와 같은 프레임(dab.build_negatives)·B 순전파 장면당 한 번."""
    out = {}
    with torch.no_grad():
        for kind, items in groups.items():
            rows = []
            for it in items:
                pb, _ = output(sel, rdr, it["gray"], it["x"], it["r"], it["dx"], it["dy"])
                v = classify_v2(pb["score"], pb["fraction"], pb["text"], pb["confidence"], dict(source="synthetic_negative", value=None))
                rows.append(dict(seed=it["seed"], score=pb["score"], fraction=pb["fraction"], text=pb["text"], confidence=pb["confidence"],
                                 stage=v["stage"], outcome=v["outcome"], crop_ok=pb["crop_ok"]))
            out[kind] = dict(n=len(rows), gate_pass=sum(r["stage"] != "detector_gate" for r in rows),
                             stage=dict(Counter(r["stage"] for r in rows)), outcome=dict(Counter(r["outcome"] for r in rows)),
                             score_median=dab.q([r["score"] for r in rows], 50), score_max=dab.q([r["score"] for r in rows], 100),
                             area_median=dab.q([r["fraction"] for r in rows], 50),
                             confirmed=[dict(seed=r["seed"], text=r["text"], confidence=r["confidence"]) for r in rows if r["stage"] == "confirmed"],
                             rows=rows)
    return out


def score_real(photos, sel, rdr, bands, orow, cache):
    """실촬 — B 전량 채점(순전파 장면당 한 번). 행은 캐시에 붙인다(같은 폴더를 다시 돌리면 이미 채점한 장면은 추론하지 않는다)."""
    done = {o["id"] for o in _load_cache(cache)}
    todo = [p for p in photos if p["id"] not in done]
    with torch.no_grad(), open(cache, "a", encoding="utf-8") as f:
        for k, p in enumerate(todo, 1):
            arr, meta = sw.load_display(p["path"])
            x, r, dx, dy = frame_tensor(arr)
            pb, _ = output(sel, rdr, arr, x, r, dx, dy)
            row, _d = real_row_two(p, pb, None, bands, meta, arr, orow.get(p["id"]))
            f.write(json.dumps(vpc.jsonable(dict(id=p["id"], row=row)), ensure_ascii=False) + "\n")
            if k % 50 == 0 or k == len(todo):
                f.flush()
            if k % 250 == 0:
                print(f"  real {k}/{len(todo)} {round(time.perf_counter() - T0, 1)}s", flush=True)
    rows = {o["id"]: o["row"] for o in _load_cache(cache)}
    return rows, len(todo)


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
            dr.text((10, 4), f"62 {kind} #{n}  {p['corpus']}  id ...{i[-28:]}  gt {p['gt']}", fill=(255, 255, 255), font=f_big)
            dr.text((10, 30), f"REF  (A)  {r0['outcome']:<12} '{r0['reader_text']}' score {r0['detector_score']:.4f}", fill=(255, 255, 255), font=f_small)
            dr.text((10, 50), f"B   noise  {rb['outcome']:<12} '{rb['reader_text']}' score {rb['detector_score']:.4f}", fill=(255, 255, 255), font=f_small)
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
    ap.add_argument("--train62", type=Path, required=True, help="lcd_train_62.py 의 폴더(train62.json·ckpt/SEL_noiseB_<STEP>.pt)")
    ap.add_argument("--noise", type=Path, required=True, help="lcd_noise_62.py 의 정본 폴더(noise62.json·prereg62.json)")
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
    for a in ("train62", "noise", "eval43", "three", "run", "rank", "rb", "hm47", "oracle", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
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
    t62 = json.loads((args.train62 / "train62.json").read_text(encoding="utf-8"))
    ev43 = json.loads((args.eval43 / "eval43.json").read_text(encoding="utf-8"))
    nz = json.loads((args.noise / "noise62.json").read_text(encoding="utf-8"))
    pre62 = json.loads((args.noise / "prereg62.json").read_text(encoding="utf-8"))
    STEP = 250 if args.limit else 4000                      # 연기 검사는 250 update 학습본, 정본은 4,000
    sel_path = args.train62 / "ckpt" / f"SEL_noiseB_{STEP}.pt"
    rdr_path = args.rb / "ckpt" / "RDR_j50_5000.pt"
    tr, par = t62["arms"]["B"]["training"], t62["gate"]["parity_control"]
    gb = dict(
        ref_sha_ok=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt") == rank["arms"]["B"]["checkpoint_sha256"]["4000"] == ev43["model"]["sels"]["REF"],
        rdr_5k_sha_ok=sha_file(rdr_path) == rb["training"]["checkpoint_sha256"]["5000"] == ev43["model"]["rdr_r5k"],
        b_sha_ok=sha_file(sel_path) == t62["arms"]["B"]["checkpoint_sha256"][str(STEP)],
        b_tensor_sha_ok=t62["arms"]["B"]["checkpoint_tensor_sha256"][str(STEP)] == state_sha(torch.load(sel_path, map_location="cpu")),
        train62_gate_ok=bool(t62["gate"]["passed"] and par["tensors_identical_to_25th_B_250"]),
        train62_nonsmoke_ok=bool(not t62["smoke"]),
        train62_full_4k_ok=bool(tr["updates"] == 4000 and t62["design"]["n_noise_scenes"] == pre62["selection"]["n_selected"] == int(np.floor(0.25 * t62["gate"]["n_train"]))),
        init_sha_ok=tr["init_params_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"],
        noise_gate_ok=bool(nz["gate"]["passed"] and not nz["smoke"]),
        noise_frames_same_as_train_ok=t62["hash_bindings"]["noise_frames_npz_sha256"] == nz["hash_bindings"]["noise_frames_npz_sha256"],
        eval43_nonsmoke_ok=bool(not ev43["smoke"]),
        stored_rows_sha_ok={f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") == ev43["hash_bindings"]["rows"][f"{c}_REF"] for c in ("datumo", "dc238")},
        shas=dict(B=sha_file(sel_path)[:12], REF=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt")[:12], rdr=sha_file(rdr_path)[:12]))
    strict = not args.limit                                  # 연기 검사에서는 '정본 학습' 조건만 건너뛴다(나머지는 그대로 검사)
    skip = {"train62_nonsmoke_ok", "train62_full_4k_ok"} if not strict else set()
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
    res = dict(scope="62차 LCD 내부 미세 명암 진폭 축 후보 B 끝단 A/B — B 만 채점(순전파 장면당 한 번, A 식 top1), A(REF 25차 B 4K×r5k)는 43차 저장 행",
               device=dev, smoke=bool(args.limit), step=STEP,
               arms=dict(REF="A: 25차 B 4K 전체 프레임 top1(43차 저장 행)", B="B: 같은 레시피 + train 25% 장면 416 입력에 σ=2.0 잡음 — 같은 상자 선택·리더"),
               gate=dict(round16_assertions=g, assets=gb), model=dict(thresholds=g["thresholds"], B=sha_file(sel_path), REF=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt"), rdr_r5k=sha_file(rdr_path)),
               synthetic={}, real={}, parity={}, transitions={}, position={}, fixed_groups_47={}, candidate={}, incidents={}, panels={},
               not_claimed=["앱 변경·채택", "실촬 학습·신규 라벨·문턱 튜닝", "리더·해상도·게이트 변경", "다른 σ·비율·시드"])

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

    # ── 6) 판정 — lcd_noise_62.py 가 변형 전에 봉인한 eval_criteria(c1~c5) 그대로 ──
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
        res["candidate"] = dict(criteria=pre62["eval_criteria"], conditions=c, parts=parts, passed=bool(all(c.values())), failed=[k for k, v in c.items() if not v],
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
    gains = sorted(gain_ids, key=lambda i: hashlib.sha256(f"62g:{i}".encode()).hexdigest())[:GAINS_MAX]
    losses = sorted(loss_ids, key=lambda i: hashlib.sha256(f"62l:{i}".encode()).hexdigest())[:LOSSES_MAX]
    forced = False
    if args.limit and not gains and not losses:
        picks = ids_dt[:3]
        gains, losses, forced = picks[:2], picks[2:], True
    res["panels"] = (make_panels(out, dict(gain=gains, loss=losses), by_id, rowm, {i: orow[i]["verify"]["band_box"] for i in ids_all}, pos_stored)
                     if (gains or losses) else dict(n=0))
    res["panels"]["forced_smoke_queue"] = forced
    res["panels"]["candidate_pool"] = dict(gain_ids=len(gain_ids), loss_ids=len(loss_ids))

    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), lcd_train_62_sha256=sha_file(HERE / "lcd_train_62.py"), lcd_noise_62_sha256=sha_file(HERE / "lcd_noise_62.py"),
                                lcd_eval_60_sha256=sha_file(HERE / "lcd_eval_60.py"), train62_json_sha256=sha_file(args.train62 / "train62.json"),
                                noise62_json_sha256=sha_file(args.noise / "noise62.json"), prereg62_sha256=sha_file(args.noise / "prereg62.json"),
                                eval43_json_sha256=sha_file(args.eval43 / "eval43.json"),
                                stored_rows={f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") for c in ("datumo", "dc238")},
                                new_rows={f"rows_{c}_{B}": sha_file(out / f"rows_{c}_{B}.jsonl") for c in ("datumo", "dc238")},
                                val_cache_sha256=sha_file(out / "val_cache.jsonl"), real_cache_sha256=sha_file(out / "real_cache.jsonl"), neg_rows_sha256=sha_file(out / "neg_rows.json"))
    res["seconds"] = round(time.perf_counter() - T0, 1)
    name = "eval62_smoke.json" if args.limit else "eval62.json"
    dump(out / name, res)
    print(json.dumps(dict(smoke=res["smoke"], candidate=res["candidate"].get("decision"), failed=res["candidate"].get("failed"),
                          position={a: pt[a]["top1:iou50:gated"] for a in ARMS}, panels=res["panels"].get("n"), seconds=res["seconds"], sha256=sha_file(out / name)),
                     ensure_ascii=False), flush=True)
    print("out", out / name, flush=True)


if __name__ == "__main__":
    main()
