"""64차 — 원래 양성 32,000개 보존 + 추가 슬롯 ON/OFF 교체 두 팔 끝단 평가 (2026-11-27).

Codex 2026-11-27 19:23 RESUMED(원문은 카드): "63차 동일 평가 자/코호트/좌표·실경로를 써서 A64/B64와 REF의 Datumo·DC238 exact/오답/거절, 553 IoU≥.50
위치 관문, val280 exact·오답, 보호 음성의 종류별 관문·오확정 및 짝 전이 저장 행을 보고한다. 후보 조건은 63차 기존 c1~c5 전부 통과에 추가로 B64가
A64 대비 Datumo exact와 위치 관문 모두 개선, Datumo 오답·보호 음성 오확정 증가 없음. 조건 통과 여부와 별개로 양 팔 차이 및 REF 대비 차이를
각각 보고하고 새 축은 시작하지 않는다. … 시각 판은 정량 선정 ≤6장만 만들고 GLM은 이미지를 열거나 비전 판독하지 않는다."

A64·B64 = offpair_train_64.py 의 SEL_add{A64,B64}_4000.pt × 같은 r5k — 순전파 장면당 1회, 상자 선택은 A 식(car.predict_box) 그대로.
REF = 25차 B 4K×r5k 의 43차 저장 행(재추론 0, 행 해시 관문) — 운영 비교선.
B63 = 63차 B 의 63차 저장 행(재추론 0, 행 해시 관문) — 역사 비교선.
채점·요약 도우미는 lcd_eval_62(score_val·score_neg·score_real·load_b) 와 eval_confuse_39/eval_zoom_43/eval_zoom_45 의 함수를 그대로 쓰고,
판정 조건은 offpair_train_64.py 가 학습 전에 봉인한 prereg64.json eval_criteria(c1~c5 + d1~d4)다.

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  offpair_eval_64.py --pairs _diag/offpair63_20261127 --add64 _diag/offpair_add64_20261127 --out _diag/offpair_add64_20261127/eval
  (연기) --seal64 _diag/offpair_add64_20261127/seal_smoke/prereg64.json --train64 _diag/offpair_add64_20261127/train_smoke --out .../eval_smoke --limit 20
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
import eval_confuse_39 as e39
import eval_zoom_43 as e43
import eval_zoom_45 as e45
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, IN_SIZE, frame_tensor, set_deterministic
from lcd_eval_60 import _load_cache, build_negatives_lcd, dump, sha_file, state_sha
from lcd_eval_62 import NEG_KINDS, load_b, score_neg, score_real, score_val

HERE = Path(__file__).resolve().parent
REF, B63, A64, B64 = "REF", "B63", "A64", "B64"
NEW, ARMS, ALL4 = (A64, B64), (REF, A64, B64), (REF, B63, A64, B64)
PAIRS = ((A64, B64), (REF, B64), (REF, A64))             # (기준 팔, 새 팔) — 같은 예산 대비를 먼저
GAINS_MAX, LOSSES_MAX = 3, 3                               # 합계 ≤ 6 — 지시값
T0 = time.perf_counter()
CYAN, RED, BLUE, GREEN = (0, 230, 255), (255, 60, 60), (70, 130, 255), (60, 255, 90)


def make_panels(out, picks, by_id, rowm, hb_map, pos):
    """대표 판 — 한 사진 = [같은 실제 416 입력 ×3 + 사람 밴드(청록) + 각 팔 top1 상자: REF 빨강 | A64 파랑 | B64 초록].
    숫자·상자는 저장 행. 그린 테두리 색이 판에 있는지 픽셀로 확인한다(이미지를 열지 않는다)."""
    from train_band import letterbox
    pd = out / "panels"
    pd.mkdir(exist_ok=True)
    public, checks = [], []
    for n, pk in enumerate(picks, 1):
        i = pk["id"]
        p = by_id[i]
        arr, _meta = sw.load_display(p["path"])
        lb416, r, dx, dy = letterbox(arr, IN_SIZE)
        to416 = lambda b: None if b is None else [b[0] * r + dx, b[1] * r + dy, b[2] * r + dx, b[3] * r + dy]
        S = 2
        tiles = []
        for arm, col in ((REF, RED), (A64, BLUE), (B64, GREEN)):
            im = Image.fromarray(lb416).convert("RGB").resize((IN_SIZE * S, IN_SIZE * S), Image.NEAREST)
            d = ImageDraw.Draw(im)
            drawn = []
            if i in hb_map:
                hb4 = to416([float(v) for v in hb_map[i]])
                d.rectangle([v * S for v in hb4], outline=CYAN, width=2)
                drawn.append((hb4, CYAN))
            b = to416(rowm[arm][i].get("pred_box_display"))
            if b is not None:
                d.rectangle([b[0] * S, b[1] * S, b[2] * S, b[3] * S], outline=col, width=2)
                drawn.append((b, col))
            tiles.append((arm, im, drawn))
        W = IN_SIZE * S
        HEAD = 96
        canvas = Image.new("RGB", (3 * W + 16, HEAD + W + 16), (16, 16, 16))
        for k_, (title, im, _d) in enumerate(tiles):
            canvas.paste(im, (k_ * (W + 8), HEAD))
        dr = ImageDraw.Draw(canvas)
        try:
            f_big, f_small = ImageFont.truetype("arial.ttf", 18), ImageFont.truetype("arial.ttf", 13)
        except OSError:
            f_big = f_small = ImageFont.load_default()
        tf = lambda v: "T" if v else "F"
        c0 = lambda arm: (pos[arm][i]["cands"][0] if i in pos[arm] and pos[arm][i]["cands"] else None)
        dr.text((10, 4), f"64 {pk['kind']} #{n} [{pk['basis']}]  {p['corpus']}  id ...{i[-28:]}  gt {p['gt']}", fill=(255, 255, 255), font=f_big)
        for q, (label, arm) in enumerate((("REF  25th B 4K ", REF), ("A64 +ON extra  ", A64), ("B64 +OFF extra ", B64))):
            x = rowm[arm][i]
            dr.text((10, 30 + 20 * q), f"{label} {x['outcome']:<12} '{x['reader_text']}' score {x['detector_score']:.4f}", fill=(255, 255, 255), font=f_small)
        for k_, (title, _im, _d) in enumerate(tiles):
            c = c0(title)
            lab = f"{title} top1 IoU {c['iou']:.2f} gated {tf(c['gate'])}" if c else f"{title} top1 n/a"
            dr.text((k_ * (W + 8) + 10, HEAD - 18), lab, fill=CYAN, font=f_small)
        px_bad = []                                         # 픽셀 검사: 그린 상자 테두리 색이 자기 상자의 네 변에 있는지
        for title, im, drawn in tiles:
            for b, col in drawn:
                x0, y0, x1, y1 = int(round(b[0] * S)), int(round(b[1] * S)), int(round(b[2] * S)), int(round(b[3] * S))
                pts = ([(x, y0) for x in range(x0, x1 + 1, 3)] + [(x, y1) for x in range(x0, x1 + 1, 3)]
                       + [(x0, y) for y in range(y0, y1 + 1, 3)] + [(x1, y) for y in range(y0, y1 + 1, 3)])
                pts = [(x, y) for x, y in pts if 0 <= x < im.width and 0 <= y < im.height]
                if not pts or not any(im.getpixel(pt) == col for pt in pts):
                    px_bad.append(dict(tile=title, color=list(col), box416=[round(v, 2) for v in b]))
        assert not px_bad, ("그린 상자 테두리 색이 판에 없다", pk, px_bad)
        name = f"{'g' if pk['kind'] == 'gain' else 'l'}{n:02d}_{pk['basis']}.png"
        png = pd / name
        canvas.save(png)
        back = np.asarray(Image.open(png).convert("RGB"))
        assert back.shape == (HEAD + W + 16, 3 * W + 16, 3), back.shape
        checks.append(dict(panel=name, kind=pk["kind"], basis=pk["basis"], id=i, corpus=p["corpus"], size=list(back.shape), sha256=sha_file(png), overlay_pixels_found=True))
        public.append(dict(anon=name, png=name, sha256=sha_file(png), kind=pk["kind"], basis=pk["basis"], n=1))
    (pd / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(checks), gains=sum(1 for q in picks if q["kind"] == "gain"), losses=sum(1 for q in picks if q["kind"] == "loss"), checks=checks,
                by_basis=dict(Counter(q["basis"] for q in picks)), public_sha256=sha_file(pd / "manifest_public.json"),
                note="왼쪽부터 [REF top1 상자(빨강)] [A64 top1 상자(파랑)] [B64 top1 상자(초록)], cyan=사람 밴드, 같은 실제 416 입력 2배. ASCII 라벨. GLM 은 열지 않았다(테두리 픽셀 자동 검사만).")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=Path, required=True, help="63차 정본 폴더(pairs63.json·prereg63.json·train/·eval/)")
    ap.add_argument("--add64", type=Path, required=True, help="64차 정본 폴더(prereg64.json·train/)")
    ap.add_argument("--seal64", type=Path, default=None, help="학습 전 봉인(기본 <add64>/prereg64.json)")
    ap.add_argument("--train64", type=Path, default=None, help="학습 폴더(기본 <add64>/train)")
    ap.add_argument("--eval63", type=Path, default=None, help="63차 평가 폴더(기본 <pairs>/eval)")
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
    for a in ("pairs", "add64", "eval43", "three", "run", "rank", "rb", "hm47", "oracle", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
    args.seal64 = (args.seal64 or args.add64 / "prereg64.json").resolve()
    args.train64 = (args.train64 or args.add64 / "train").resolve()
    args.eval63 = (args.eval63 or args.pairs / "eval").resolve()
    out = args.out
    name = "eval64_smoke.json" if args.limit else "eval64.json"
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 완료된 평가를 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)                  # 중단 뒤 재실행 — 캐시는 이어 쓴다(이미 채점한 장면은 추론하지 않는다)
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    g, ctx = sw.gate(args)
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    rb = json.loads((args.rb / "reader_budget.json").read_text(encoding="utf-8"))
    t64 = json.loads((args.train64 / "train64.json").read_text(encoding="utf-8"))
    pre64 = json.loads(args.seal64.read_text(encoding="utf-8"))
    pre63 = json.loads((args.pairs / "prereg63.json").read_text(encoding="utf-8"))
    pairs63 = json.loads((args.pairs / "pairs63.json").read_text(encoding="utf-8"))
    t63 = json.loads((args.pairs / "train" / "train63.json").read_text(encoding="utf-8"))
    ev43 = json.loads((args.eval43 / "eval43.json").read_text(encoding="utf-8"))
    ev63 = json.loads((args.eval63 / "eval63.json").read_text(encoding="utf-8"))
    STEP = 250 if args.limit else 4000                      # 연기 검사는 250 update 학습본, 정본은 4,000
    ck = lambda arm: args.train64 / "ckpt" / f"SEL_add{arm}_{STEP}.pt"
    rdr_path = args.rb / "ckpt" / "RDR_j50_5000.pt"
    hb64, d64 = t64["hash_bindings"], t64["design"]
    gb = dict(
        ref_sha_ok=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt") == rank["arms"]["B"]["checkpoint_sha256"]["4000"] == ev43["model"]["sels"]["REF"],
        rdr_5k_sha_ok=sha_file(rdr_path) == rb["training"]["checkpoint_sha256"]["5000"] == ev43["model"]["rdr_r5k"],
        arm_sha_ok={a: sha_file(ck(a)) == t64["arms"][a]["checkpoint_sha256"][str(STEP)] for a in NEW},
        arm_tensor_sha_ok={a: t64["arms"][a]["checkpoint_tensor_sha256"][str(STEP)] == state_sha(torch.load(ck(a), map_location="cpu")) for a in NEW},
        train64_gate_ok=bool(t64["gate"]["passed"] and t64["seal"]["checks"]["passed"]),
        train64_budget_ok=bool(t64["steps"] == STEP and all(t64["arms"][a]["training"]["updates"] == STEP for a in NEW)
                               and t64["arms"][A64]["training"]["n_extra_off_items_in_run"] == 0
                               and t64["arms"][A64]["training"]["total_items_in_run"] == t64["arms"][B64]["training"]["total_items_in_run"] == d64["common"]["exposures_per_arm"]
                               and t64["arms"][B64]["training"]["n_extra_off_items_in_run"] == d64["common"]["extra_slots_in_run"] == t64["arms"][A64]["training"]["n_extra_on_items_in_run"]),
        train64_full_4k_ok=bool(not t64["smoke"] and t64["steps"] == 4000 and d64["common"]["exposures_per_arm"] == 35200
                                and d64["common"]["base_exposures"] == 32000 and d64["common"]["extra_slots_in_run"] == 3200),
        init_sha_ok=all(t64["arms"][a]["training"]["init_params_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"] for a in NEW),
        arms_differ_ok=t64["tensor_identity"][str(STEP)]["A64_vs_B64"] is False,
        seal64_ok=bool(pre64["passed"] is True and pre64["training_done_before_seal"] is False and pre64["n_steps"] == STEP),
        seal64_bound_ok=bool(t64["seal"]["sha256"] == sha_file(args.seal64)
                             and pre64["inputs"]["script_sha256"] == hb64["script_sha256"] == sha_file(HERE / "offpair_train_64.py")),
        seal64_inputs_ok=bool(all(hb64.get(k) == v for k, v in pre64["inputs"].items())),
        seal63_ok=bool(not pre63["smoke"] and pre63["training_done_before_seal"] is False
                       and pre63["slots"]["n_selected"] == pre63["slots"]["n_target"] == int(np.floor(0.10 * pre63["slots"]["n_total"]))),
        pairs_gate_ok=bool(pairs63["summary"]["n_eligible"] == len({r["i"] for r in pairs63["rows"] if r["ok"]}) and pairs63["summary"]["a_restore_all"]),
        frames_same_as_train_ok=sha_file(args.pairs / "off_frames.npz") == hb64["off_frames_sha256"] == pairs63["files"]["off_frames_sha256"],
        b63_sha_ok=sha_file(args.pairs / "train" / "ckpt" / "SEL_offB_4000.pt") == t63["arms"]["B"]["checkpoint_sha256"]["4000"] == ev63["model"]["B"],
        b63_rows_sha_ok={f"rows_{c}_B": sha_file(args.eval63 / f"rows_{c}_B.jsonl") == ev63["hash_bindings"]["new_rows"][f"rows_{c}_B"] for c in ("datumo", "dc238")},
        eval43_nonsmoke_ok=bool(not ev43["smoke"]),
        eval63_nonsmoke_ok=bool(not ev63["smoke"]),
        stored_rows_sha_ok={f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") == ev43["hash_bindings"]["rows"][f"{c}_REF"] for c in ("datumo", "dc238")},
        shas=dict(A64=sha_file(ck(A64))[:12], B64=sha_file(ck(B64))[:12], REF=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt")[:12],
                  B63=sha_file(args.pairs / "train" / "ckpt" / "SEL_offB_4000.pt")[:12], rdr=sha_file(rdr_path)[:12]))
    strict = not args.limit                                  # 연기 검사(250 update·연기 봉인)는 '정본 4,000' 조건만 건너뛴다(나머지는 그대로 검사)
    skip = {"train64_full_4k_ok"} if not strict else set()
    nested = ("arm_sha_ok", "arm_tensor_sha_ok", "b63_rows_sha_ok", "stored_rows_sha_ok")
    flags = {k: v for k, v in gb.items() if k.endswith("_ok") and k not in nested and k not in skip}
    gb["passed"] = bool(g["passed"] and all(flags.values()) and all(all(gb[k].values()) for k in nested))
    dump(out / "gate.json", dict(round16_assertions=g, assets=gb))
    print(f"gate round16={g['passed']} assets={gb['passed']} {gb['shas']}", flush=True)
    if not (g["passed"] and gb["passed"]):
        raise SystemExit("관문 미통과 (gate.json 참조)")
    # 평가 전 잠금 — 모델·리더·자료·저장 행·평가 자 해시와 판정 조건을 채점 전에 기록한다
    lock = out / ("eval_prereg_smoke.json" if args.limit else "eval_prereg.json")
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8"))["script_sha256"] != sha_file(Path(__file__)):
        raise SystemExit("평가 전 잠금 파일의 스크립트 해시가 지금 스크립트와 다르다 — 같은 폴더에서 다시 돌리지 않는다(새 폴더).")
    if not lock.exists():
        dump(lock, dict(sealed_at=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=bool(args.limit), step=STEP, script_sha256=sha_file(Path(__file__)),
                        eval_helpers={n: sha_file(HERE / n) for n in ("lcd_eval_62.py", "lcd_eval_60.py", "eval_confuse_39.py", "eval_zoom_43.py", "eval_zoom_45.py", "score_w_real.py")},
                        checkpoints={a: sha_file(ck(a)) for a in NEW}, reader_r5k=sha_file(rdr_path),
                        stored_rows=dict(REF={f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") for c in ("datumo", "dc238")},
                                         B63={f"rows_{c}_B": sha_file(args.eval63 / f"rows_{c}_B.jsonl") for c in ("datumo", "dc238")}),
                        criteria=pre64["eval_criteria"], thresholds=g["thresholds"],
                        cohorts=dict(datumo=2507, dc238=238, position_labels=553, val280=280, negatives=288, negatives_kinds=list(NEG_KINDS)),
                        new_forward=dict(A64="장면당 1회(실촬·val280·음성)", B64="장면당 1회(실촬·val280·음성)"), REF="43차 저장 행 재사용(재추론 0)", B63="63차 저장 행 재사용(재추론 0)"))
    sels = {a: load_b(ck(a)) for a in NEW}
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
    res = dict(scope="64차 원래 양성 32,000개 보존 + 추가 슬롯 ON/OFF 교체 두 팔 끝단 평가 — A64·B64 만 채점(순전파 장면당 한 번, A 식 top1), "
                     "REF(25차 B 4K×r5k)는 43차 저장 행, 63차 B 는 63차 저장 행",
               device=dev, smoke=bool(args.limit), step=STEP,
               arms=dict(REF="25차 B 4K 전체 프레임 top1(43차 저장 행) — 운영 비교선",
                         A64="원래 8 양성 + 63차 봉인 슬롯 양성 ON(같은 예산 제어) — 이번 실행",
                         B64="원래 8 양성 + 63차 봉인 슬롯 음성 OFF(object 0) — 이번 실행",
                         B63="63차 B: train 노출 10% 를 오프 짝으로 교체(양성 3,200 개 빠짐) — 역사 비교선, 63차 저장 행"),
               training=dict(d64, arms={a: t64["arms"][a]["training"] for a in NEW}),
               gate=dict(round16_assertions=g, assets=gb),
               model=dict(thresholds=g["thresholds"], **{a: sha_file(ck(a)) for a in NEW}, REF=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt"),
                          B63=sha_file(args.pairs / "train" / "ckpt" / "SEL_offB_4000.pt"), rdr_r5k=sha_file(rdr_path)),
               eval_lock_sha256=sha_file(lock),
               synthetic={}, real={}, parity={}, transitions={}, position={}, fixed_groups_47={}, candidate={}, metrics=[], incidents={}, panels={},
               not_claimed=["앱 변경·채택(운영 채택은 별도 판단)", "실촬 학습·신규 라벨·문턱 튜닝", "리더·해상도·게이트 변경", "다른 교체 비율·다른 음성", "후속 실험(별도 카드가 있을 때만)"])
    # ── 1) 보호 양성 val280 — 두 팔 순전파 장면당 한 번. REF·63차 B 는 저장 요약 ──
    pool = cs.Pool(args.pool)
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    if args.limit:
        va_idx = va_idx[:args.limit]
    nval, cache = {}, {}
    for a in NEW:
        res["synthetic"][a], nval[a], _nc = score_val(pool, va_idx, sels[a], rdr, out / f"val_cache_{a}.jsonl")
        cache[a] = out / f"val_cache_{a}.jsonl"
    if not args.limit:
        res["synthetic"][REF] = ev43["synthetic"][REF]
        res["synthetic"][B63] = ev63["synthetic"]["B"]
    for a in ALL4:
        if a in res["synthetic"]:
            v = res["synthetic"][a]["val280"]
            print(f"[{a}] val280 final {v['final_exact']}/{v['final_wrong']}/gate {v['final_gate_rejected']} IoU0 {v['iou0']} IoU>=.5 {v['iou_ge_05']}", flush=True)
    # ── 2) 보호 음성 288 — 25차 평가와 같은 프레임 ──
    groups, neg_meta = build_negatives_lcd(args.workers, (4 if args.limit else None))
    assert neg_meta["rerender_identical_all"], neg_meta["mismatches"][:3]
    res["synthetic"]["negatives_meta"] = neg_meta
    for a in NEW:
        neg = score_neg(sels[a], rdr, groups)
        res["synthetic"][a]["negatives"] = {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in neg.items()}
        dump(out / f"neg_rows_{a}.json", neg)
        print(f"[{a} · neg] " + " · ".join(f"{k} pass {v['gate_pass']}/{v['n']} conf {len(v['confirmed'])}" for k, v in res["synthetic"][a]["negatives"].items()), flush=True)
    if not args.limit:
        assert all(k in res["synthetic"][REF]["negatives"] and k in res["synthetic"][B63]["negatives"] for k in NEG_KINDS)
    # ── 3) 실촬 — 두 팔 전량 채점(순전파 장면당 한 번), REF 는 43차·63차 B 는 63차 저장 행 ──
    photos_f = photos if not args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.limit] + [p for p in photos if p["corpus"] == "dc238"][:args.limit])
    R, new_inf = {}, {}
    for a in NEW:
        rows_a, n_new = score_real(photos_f, sels[a], rdr, bands, orow, out / f"real_cache_{a}.jsonl")
        new_inf[a] = n_new
        for c in ("datumo", "dc238"):
            R[(a, c)] = [r for i_, r in rows_a.items() if by_id[i_]["corpus"] == c]
            with open(out / f"rows_{c}_{a}.jsonl", "w", encoding="utf-8") as f:
                for r in R[(a, c)]:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
    for c in ("datumo", "dc238"):
        R[(REF, c)] = list(e45.jrows(args.eval43 / f"rows_{c}_REF.jsonl").values())
        R[(B63, c)] = list(e45.jrows(args.eval63 / f"rows_{c}_B.jsonl").values())
    COH = ("datumo", "dc238")
    res["parity"] = dict(ref_rows_from_43rd={c: len(R[(REF, c)]) for c in COH}, b63_rows_from_63rd={c: len(R[(B63, c)]) for c in COH},
                         real_scored_this_run=new_inf, ref_model_calls=0, b63_model_calls=0,
                         new_forward_passes={a: dict(real=len(R[(a, "datumo")]) + len(R[(a, "dc238")]), val=nval[a], negatives=neg_meta["n_items"]) for a in NEW})
    for a in ALL4:
        res["real"][a] = e43.real_summary(R[(a, "dc238")], R[(a, "datumo")])
        x = res["real"][a]
        print(f"[{a}] Datumo {x['datumo']['correct']}·{x['datumo']['wrong']}·{x['datumo']['unconfirmed']} | DC238 pos {x['dc238']['positives']['correct']}/{x['dc238']['positives']['wrong']} mixed conf {x['dc238']['unlabeled']['confirmed']}", flush=True)
    rowm = {a: {r["id"]: r for r in R[(a, "datumo")] + R[(a, "dc238")]} for a in ALL4}
    inall = lambda i: all(i in rowm[a] for a in NEW)
    ids_dt = [r["id"] for r in R[(REF, "datumo")] if inall(r["id"])]
    ids_dcp = [r["id"] for r in R[(REF, "dc238")] if r["positive"] and inall(r["id"])]
    ids_dcm = [r["id"] for r in R[(REF, "dc238")] if not r["positive"] and inall(r["id"])]
    for ra, na in PAIRS:
        for cname, ids in (("datumo", ids_dt), ("dc238_positive", ids_dcp), ("dc238_mixed31", ids_dcm)):
            res["transitions"][f"{cname}:{na}_vs_{ra}"] = e39.transitions([rowm[ra][i] for i in ids], [rowm[na][i] for i in ids])
    fz = {r["id"]: r for r in ctx["fz"]["rows"]}
    for ra, na in PAIRS:
        for cname in ("datumo", "dc238_positive"):
            t = res["transitions"][f"{cname}:{na}_vs_{ra}"]
            res["incidents"][f"{cname}:{na}_vs_{ra}"] = {k: e45.incidents(t[k], fz) for k in ("new_wrong_ids", "regressed_ids", "recovered_ids", "resolved_wrong_ids")}
    if not args.limit:
        vraw = {a: e39.to_rows([o["row"] for o in _load_cache(cache[a])], "val280") for a in NEW}
        vrows = {REF: e45.stored_val_rows(res["synthetic"][REF]), A64: vraw[A64], B64: vraw[B64]}
        for ra, na in PAIRS:
            res["transitions"][f"val280:{na}_vs_{ra}"] = e39.transitions(vrows[ra], vrows[na])
    # ── 4) 사람 밴드 553 위치 — 주 지표 IoU≥.50 게이트 통과. REF 는 43차 저장 후보 ──
    pos_stored = json.loads((args.eval43 / "position_candidates.json").read_text(encoding="utf-8"))["rows"][REF]
    has_pos = lambda a, i: i in rowm[a] and bool(rowm[a][i].get("position"))
    ids_all = [i for i in pos_stored if all(has_pos(a, i) for a in NEW)]
    cand = lambda row: dict(rank=1, **row["position"])
    pos = {REF: {i: pos_stored[i] for i in ids_all}}
    for a in NEW:
        pos[a] = {i: dict(corpus=rowm[a][i]["corpus"], cands=[cand(rowm[a][i])]) for i in ids_all}
    pt = {a: e39.pos_table(pos[a], ids_all) for a in ARMS}
    dt_b = [i for i in ids_all if rowm[REF][i]["corpus"] == "datumo"]
    dc_b = [i for i in ids_all if rowm[REF][i]["corpus"] == "dc238"]
    tab = {a: dict(all=pt[a], datumo=e39.pos_table(pos[a], dt_b), dc238=e39.pos_table(pos[a], dc_b)) for a in ARMS}
    res["position"] = dict(
        n=len(ids_all), n_stored=len(pos_stored), n_missing_position={a: sum(1 for i in pos_stored if not has_pos(a, i)) for a in NEW},
        n_datumo=len(dt_b), n_dc238=len(dc_b), table=tab,
        table_B63_stored=(None if args.limit else ev63["position"]["table"]["B"]),
        pairs={f"{na}_vs_{ra}": e39.pos_pairs(pos[ra], pos[na], ids_all) for ra, na in PAIRS},
        note="주 지표 = top1 IoU≥.50 게이트 통과. REF top1 = 43차 저장 후보, A64·B64 top1 = 전체 프레임 최고점(A 식). 사람 밴드가 있는 장면.")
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
            for ra, na in PAIRS:
                fg[f"state_move_{ra}_to_{na}"] = dict(Counter(f"{state(ra, i)} → {state(na, i)}" for i in ids))
                fg[f"outcome_move_{ra}_to_{na}"] = dict(Counter(f"{rowm[ra][i]['outcome']} → {rowm[na][i]['outcome']}" for i in ids))
            res["fixed_groups_47"][short] = fg
    # ── 6) 판정 — 학습 전에 봉인한 prereg64.json eval_criteria(c1~c5 + d1~d4) 그대로. 조건과 별개로 네 줄(REF·63차 B·A64·B64) 차이를 따로 적는다 ──
    if not args.limit:
        sy = res["synthetic"]
        dt = {a: res["real"][a]["datumo"] for a in ALL4}
        dp = {a: res["real"][a]["dc238"]["positives"] for a in ALL4}
        neg = {a: sy[a]["negatives"] for a in ALL4}
        conf = lambda a: sum(len(v["confirmed"]) for v in neg[a].values())
        gk = lambda a, b: {k: bool(neg[a][k]["gate_pass"] <= neg[b][k]["gate_pass"]) for k in NEG_KINDS}
        p63 = res["position"]["table_B63_stored"]
        posg = {a: tab[a]["all"]["top1:iou50:gated"] for a in ARMS}
        posg[B63] = p63["all"]["top1:iou50:gated"]
        v280 = lambda a, k: sy[a]["val280"][k]
        c = dict(
            c1_position_top1_iou50_gated_increases=posg[B64] > posg[REF],
            c2_value_correct=(dt[B64]["correct"] > dt[REF]["correct"] and dp[B64]["correct"] >= dp[REF]["correct"]),
            c3_positive_wrong_not_increases=(dt[B64]["wrong"] <= dt[REF]["wrong"] and dp[B64]["wrong"] <= dp[REF]["wrong"]),
            c4_negatives_not_increases=(all(gk(B64, REF).values()) and conf(B64) <= conf(REF)),
            c5_protected_correct_not_decreases=v280(B64, "final_exact") >= v280(REF, "final_exact"),
            d1_same_budget_datumo_correct_increases=dt[B64]["correct"] > dt[A64]["correct"],
            d2_same_budget_position_increases=posg[B64] > posg[A64],
            d3_same_budget_datumo_wrong_not_increases=dt[B64]["wrong"] <= dt[A64]["wrong"],
            d4_same_budget_negative_confirmed_not_increases=conf(B64) <= conf(A64))
        parts = dict(
            c1=dict(position_top1_iou50_gated=posg),
            c2=dict(datumo_correct={a: dt[a]["correct"] for a in ALL4}, dc238_positive_correct={a: dp[a]["correct"] for a in ALL4}),
            c3=dict(datumo_wrong={a: dt[a]["wrong"] for a in ALL4}, dc238_positive_wrong={a: dp[a]["wrong"] for a in ALL4}),
            c4=dict(gate_pass_per_kind={k: {a: neg[a][k]["gate_pass"] for a in ALL4} for k in NEG_KINDS}, gate_pass_ok_each_B64_le_REF=gk(B64, REF),
                    gate_pass_ok_each_B64_le_A64=gk(B64, A64), confirmed={a: conf(a) for a in ALL4}),
            c5=dict(val280_final_exact={a: v280(a, "final_exact") for a in ALL4}),
            d1=dict(datumo_correct={a: dt[a]["correct"] for a in ARMS}), d2=dict(position_top1_iou50_gated={a: posg[a] for a in ARMS}),
            d3=dict(datumo_wrong={a: dt[a]["wrong"] for a in ARMS}), d4=dict(negative_confirmed={a: conf(a) for a in ARMS}, gate_pass_ok_each_B64_le_A64=gk(B64, A64)))
        res["candidate"] = dict(criteria=pre64["eval_criteria"], conditions=c, parts=parts, passed=bool(all(c.values())), failed=[k for k, v in c.items() if not v],
                                decision=("채택 후보 조건 9개 전부 충족" if all(c.values()) else "채택 후보 조건 미충족"),
                                comparators=dict(REF="운영 비교선(25차 B 4,000, 43차 저장 행)", A64="같은 예산 제어(원래 32,000 + 추가 3,200 양성)", B63="역사 비교선(양성 10% 교체)"))

        def mt(metric, f):
            v = {a: f(a) for a in ALL4}
            return dict(metric=metric, **v, A64_minus_REF=v[A64] - v[REF], B64_minus_REF=v[B64] - v[REF], B64_minus_A64=v[B64] - v[A64], B63_minus_REF=v[B63] - v[REF])
        res["metrics"] = [
            mt(f"Datumo 정답 확정(n={dt[REF]['n']:,})", lambda a: dt[a]["correct"]), mt("Datumo 오답 확정", lambda a: dt[a]["wrong"]), mt("Datumo 미확정", lambda a: dt[a]["unconfirmed"]),
            mt(f"DC238 양성 정답 확정(n={dp[REF]['n']})", lambda a: dp[a]["correct"]), mt("DC238 양성 오답 확정", lambda a: dp[a]["wrong"]),
            mt("DC238 혼합(무라벨) 확정", lambda a: res["real"][a]["dc238"]["unlabeled"]["confirmed"]),
            mt("위치 553 top1 IoU>=.50 게이트 통과", lambda a: posg[a]),
            mt("위치 553 top1 IoU>=.50(게이트 전)", lambda a: (p63 if a == B63 else tab[a])["all"]["top1:iou50"]),
            mt("val280 정답 확정", lambda a: v280(a, "final_exact")), mt("val280 오답 확정", lambda a: v280(a, "final_wrong")), mt("val280 관문 거절", lambda a: v280(a, "final_gate_rejected")),
            mt("보호 음성 확정 합(288)", conf)] + [mt(f"보호 음성 {k} 검출 관문 통과(n={neg[REF][k]['n']})", (lambda k: lambda a: neg[a][k]["gate_pass"])(k)) for k in NEG_KINDS]
        for m in res["metrics"]:
            assert m["A64_minus_REF"] == m[A64] - m[REF] and m["B64_minus_A64"] == m[B64] - m[A64] and m["B64_minus_REF"] == m[B64] - m[REF], m["metric"]
        print("candidate", json.dumps(dict(passed=res["candidate"]["passed"], failed=res["candidate"]["failed"]), ensure_ascii=False), flush=True)
    # ── 7) 대표 판(이득 ≤3·손실 ≤3 = 최대 6, 해시 순서, 숫자·상자는 저장 행) — 같은 예산 대비(B64 vs A64)를 먼저, 그 다음 REF 대비 ──
    tg = res["transitions"]

    def gl(ra, na):
        gain = set(tg.get(f"datumo:{na}_vs_{ra}", {}).get("recovered_ids", [])) | set(tg.get(f"dc238_positive:{na}_vs_{ra}", {}).get("recovered_ids", []))
        loss = set(tg.get(f"datumo:{na}_vs_{ra}", {}).get("regressed_ids", [])) | set(tg.get(f"datumo:{na}_vs_{ra}", {}).get("new_wrong_ids", []))
        loss |= set(tg.get(f"dc238_positive:{na}_vs_{ra}", {}).get("regressed_ids", [])) | set(tg.get(f"dc238_positive:{na}_vs_{ra}", {}).get("new_wrong_ids", []))
        pp = res["position"]["pairs"][f"{na}_vs_{ra}"]["top1:iou50:gated"]
        return gain | set(pp["gained_ids"]), loss | set(pp["lost_ids"])
    POOL = (("B64_vs_A64", (A64, B64)), ("B64_vs_REF", (REF, B64)), ("A64_vs_REF", (REF, A64)))
    sets = {b: gl(ra, na) for b, (ra, na) in POOL}
    gx = set().union(*(s[0] for s in sets.values()))
    lx = set().union(*(s[1] for s in sets.values()))
    picks, forced = [], False
    for kind, cap in (("gain", GAINS_MAX), ("loss", LOSSES_MAX)):
        seen, cands = set(), []
        for b, _pn in POOL:
            ids = sorted((sets[b][0] if kind == "gain" else sets[b][1]) - seen - (lx if kind == "gain" else gx),
                         key=lambda i: hashlib.sha256(f"64{'g' if kind == 'gain' else 'l'}:{i}".encode()).hexdigest())
            seen |= set(ids)
            cands += [dict(id=i, kind=kind, basis=b) for i in ids]
        picks += cands[:cap]
    if args.limit and not picks:
        picks = [dict(id=i, kind=("gain" if q < 2 else "loss"), basis="smoke") for q, i in enumerate(ids_dt[:3])]
        forced = True
    res["panels"] = (make_panels(out, picks, by_id, rowm, {i: orow[i]["verify"]["band_box"] for i in ids_all}, pos) if picks else dict(n=0))
    res["panels"]["forced_smoke_queue"] = forced
    res["panels"]["candidate_pool"] = dict(gain_ids=len(gx - lx), loss_ids=len(lx - gx), by_basis={b: dict(gain=len(s[0] - lx), loss=len(s[1] - gx)) for b, s in sets.items()})
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), offpair_train_64_sha256=sha_file(HERE / "offpair_train_64.py"), offpair_63_sha256=sha_file(HERE / "offpair_63.py"),
                                lcd_eval_62_sha256=sha_file(HERE / "lcd_eval_62.py"), lcd_eval_60_sha256=sha_file(HERE / "lcd_eval_60.py"),
                                train64_json_sha256=sha_file(args.train64 / "train64.json"), prereg64_sha256=sha_file(args.seal64),
                                pairs63_json_sha256=sha_file(args.pairs / "pairs63.json"), prereg63_sha256=sha_file(args.pairs / "prereg63.json"), train63_json_sha256=sha_file(args.pairs / "train" / "train63.json"),
                                eval43_json_sha256=sha_file(args.eval43 / "eval43.json"), eval63_json_sha256=sha_file(args.eval63 / "eval63.json"), eval_lock_sha256=sha_file(lock),
                                stored_rows=dict(**{f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") for c in COH}, **{f"rows_{c}_B63": sha_file(args.eval63 / f"rows_{c}_B.jsonl") for c in COH}),
                                new_rows={f"rows_{c}_{a}": sha_file(out / f"rows_{c}_{a}.jsonl") for c in COH for a in NEW},
                                val_cache={a: sha_file(cache[a]) for a in NEW}, real_cache={a: sha_file(out / f"real_cache_{a}.jsonl") for a in NEW}, neg_rows={a: sha_file(out / f"neg_rows_{a}.json") for a in NEW})
    res["seconds"] = round(time.perf_counter() - T0, 1)
    dump(out / name, res)
    print(json.dumps(dict(smoke=res["smoke"], candidate=res["candidate"].get("decision"), failed=res["candidate"].get("failed"),
                          position={a: pt[a]["top1:iou50:gated"] for a in ARMS}, panels=res["panels"].get("n"), seconds=res["seconds"], sha256=sha_file(out / name)),
                     ensure_ascii=False), flush=True)
    print("out", out / name, flush=True)


if __name__ == "__main__":
    main()
