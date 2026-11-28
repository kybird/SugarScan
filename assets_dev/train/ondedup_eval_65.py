"""65차 — 64차 A64 의 추가 양성 슬롯을 배치 내 중복 없이 재배치한 C 팔 끝단 평가 (2026-11-27).

검토자 발급 카드 "같은 배치의 합성 장면 중복 노출 효과를 평가한다": "Datumo 2,507·DC238 238·위치 553·val280 및 보호 음성 288의 같은 64차 실경로와
짝 전이 검사. 주 비교는 C 대 A64이며 REF는 운영 비교선이다. C의 Datumo 정확 확정과 위치 관문이 모두 A64보다 증가하고 Datumo 오확정이 늘지
않는지를 판정하고, DC238·val280·보호 음성 회귀 및 REF 도달 여부를 별도로 적는다. … A64/B64/REF는 저장 행만 재사용하고 새 학습 C 1회."

C = ondedup_train_65.py 의 SEL_C_4000.pt × 같은 r5k — 순전파 장면당 1회, 상자 선택은 A 식(car.predict_box). A64·B64 = 64차 저장 행(재추론 0),
REF = 25차 B 4K×r5k 의 43차 저장 행. 채점·요약 도우미는 lcd_eval_62·eval_confuse_39/eval_zoom_43/eval_zoom_45 와 64차 평가와 같다.
판정 조건은 ondedup_train_65.py 가 학습 전에 봉인한 prereg65.json eval_criteria(e1~e3)다.

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  ondedup_eval_65.py --pairs _diag/offpair63_20261127 --add64 _diag/offpair_add64_20261127 --out _diag/on_dedup65_20261127/eval
  (연기) --train65 _diag/on_dedup65_20261127/train_smoke2 --seal65 _diag/on_dedup65_20261127/seal_smoke2/prereg65.json --out .../eval_smoke --limit 20
"""
import argparse
import hashlib
import json
import platform
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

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
ROOT65 = HERE / "_diag" / "on_dedup65_20261127"
REF, A64, B64, C = "REF", "A64", "B64", "C"
NEW, ARMS, ALL4 = (C,), (REF, A64, B64, C), (REF, A64, B64, C)
COH = ("datumo", "dc238")
PAIRS = ((A64, C), (REF, C), (B64, C))                        # (기준 팔, 새 팔) — 주 비교 C 대 A64 를 먼저
HELPER_FILES = ("lcd_eval_62.py", "lcd_eval_60.py", "eval_confuse_39.py", "eval_zoom_43.py", "eval_zoom_45.py", "score_w_real.py")
CACHE_FILES = ("val_cache_C.jsonl", "real_cache_C.jsonl", "neg_rows_C.json")   # C 의 채점 행 — 이미 있으면 다시 추론하지 않는다
GAINS_MAX, LOSSES_MAX = 3, 3                                   # 합계 ≤ 6 — 지시값
T0 = time.perf_counter()
CYAN, RED, BLUE, GREEN = (0, 230, 255), (255, 60, 60), (70, 130, 255), (60, 255, 90)


def make_panels(out, picks, by_id, rowm, hb_map, pos):
    """대표 판 — 한 사진 = [같은 실제 416 입력 ×3 + 사람 밴드(청록) + 각 팔 top1 상자: REF 빨강 | A64 파랑 | C 초록].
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
        for arm, col in ((REF, RED), (A64, BLUE), (C, GREEN)):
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
        dr.text((10, 4), f"65 {pk['kind']} #{n} [{pk['basis']}]  {p['corpus']}  id ...{i[-28:]}  gt {p['gt']}", fill=(255, 255, 255), font=f_big)
        for q, (label, arm) in enumerate((("REF  25th B 4K ", REF), ("A64 dup-in-batch", A64), ("C   dedup-in-batch", C))):
            x = rowm[arm][i]
            dr.text((10, 30 + 20 * q), f"{label} {x['outcome']:<12} '{x['reader_text']}' score {x['detector_score']:.4f}", fill=(255, 255, 255), font=f_small)
        for k_, (title, _im, _d) in enumerate(tiles):
            cc = c0(title)
            lab = f"{title} top1 IoU {cc['iou']:.2f} gated {tf(cc['gate'])}" if cc else f"{title} top1 n/a"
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
                note="왼쪽부터 [REF top1 상자(빨강)] [A64 top1 상자(파랑)] [C top1 상자(초록)], cyan=사람 밴드, 같은 실제 416 입력 2배. ASCII 라벨. GLM 은 열지 않았다(테두리 픽셀 자동 검사만).")

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=Path, required=True, help="63차 정본 폴더")
    ap.add_argument("--add64", type=Path, required=True, help="64차 정본 폴더(train/·eval/)")
    ap.add_argument("--train65", type=Path, default=ROOT65 / "train", help="65차 학습 폴더(train65.json·ckpt/SEL_C_*.pt)")
    ap.add_argument("--seal65", type=Path, default=ROOT65 / "prereg65.json", help="65차 학습 전 봉인")
    ap.add_argument("--eval43", type=Path, default=HERE / "_diag" / "zoom_43_eval_20261126", help="43차 저장(REF 행·위치 후보·합성)")
    for a in ("three", "run", "rank", "rb", "hm47", "oracle", "pool"):
        ap.add_argument(f"--{a}", type=Path, default=HERE / "_diag" / {"three": "w_3seed_20261124", "run": "scale_2k_20261123", "rank": "rank_ab_20261125",
                                                                        "rb": "reader_budget_20261125", "hm47": "heatmap_47_b_20261126",
                                                                        "oracle": "oracle_split_20261124", "pool": "scale_pool_20261123"}[a])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 실촬·보호 양성 앞 N장, 음성 4그룹, 250 update 학습본")
    ap.add_argument("--workers", type=int, default=16, help="음성 렌더 워커")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--rows-from", type=Path, default=None, help="같은 C 체크포인트·같은 채점 함수로 이미 채점한 폴더 — C 행 3종을 가져와 다시 추론하지 않는다")
    args = ap.parse_args()
    args.rows_from = args.rows_from.resolve() if args.rows_from else None
    for a in ("pairs", "add64", "train65", "seal65", "eval43", "three", "run", "rank", "rb", "hm47", "oracle", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
    args.eval64 = (args.add64 / "eval").resolve()
    out = args.out
    name = "eval65_smoke.json" if args.limit else "eval65.json"
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 완료된 평가를 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)                  # 중단 뒤 재실행 — 캐시는 이어 쓴다
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    g, ctx = sw.gate(args)
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    rb = json.loads((args.rb / "reader_budget.json").read_text(encoding="utf-8"))
    t65 = json.loads((args.train65 / "train65.json").read_text(encoding="utf-8"))
    pre65 = json.loads(args.seal65.read_text(encoding="utf-8"))
    ev64 = json.loads((args.eval64 / "eval64.json").read_text(encoding="utf-8"))
    ev43 = json.loads((args.eval43 / "eval43.json").read_text(encoding="utf-8"))
    STEP = 250 if args.limit else 4000                      # 연기 검사는 250 update 학습본, 정본은 4,000
    ck = lambda arm, s: args.train65 / "ckpt" / f"SEL_{arm}_{s}.pt"
    rdr_path = args.rb / "ckpt" / "RDR_j50_5000.pt"
    a64 = pre65["assignment"]["checks"]
    tc = t65["arms"][C]["training"]
    gb = dict(
        ref_sha_ok=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt") == rank["arms"]["B"]["checkpoint_sha256"]["4000"] == ev43["model"]["sels"]["REF"],
        rdr_5k_sha_ok=sha_file(rdr_path) == rb["training"]["checkpoint_sha256"]["5000"] == ev43["model"]["rdr_r5k"],
        c_sha_ok=sha_file(ck(C, STEP)) == t65["arms"][C]["checkpoint_sha256"][str(STEP)],
        c_tensor_sha_ok=t65["arms"][C]["checkpoint_tensor_sha256"][str(STEP)] == state_sha(torch.load(ck(C, STEP), map_location="cpu")),
        train65_gate_ok=bool(t65["gate"]["round64"]["passed"] and t65["seal"]["checks"]["passed"]),
        train65_budget_ok=bool(t65["steps"] == STEP and tc["updates"] == STEP and tc["n_extra_off_items_in_run"] == 0
                               and tc["total_items_in_run"] == tc["base_items_in_run"] + tc["n_extra_on_items_in_run"]
                               and tc["n_extra_on_items_in_run"] == t65["assignment"]["n_extra_slots_in_run"]
                               and (bool(args.limit) or (tc["total_items_in_run"] == pre65["settings"]["exposures"] and tc["n_extra_on_items_in_run"] == pre65["settings"]["extra_slots"]))),
        train65_full_4k_ok=bool(not t65["smoke"] and t65["steps"] == 4000 and t65["arms"][C]["training"]["total_items_in_run"] == 35200 and t65["arms"][C]["training"]["n_extra_on_items_in_run"] == 3200),
        init_sha_ok=t65["arms"][C]["training"]["init_params_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"],
        seal65_ok=bool(pre65["passed"] is True and pre65["training_done_before_seal"] is False and pre65["n_train_steps"] == STEP),
        seal65_bound_ok=bool(t65["seal"]["sha256"] == sha_file(args.seal65)
                             and pre65["inputs"]["script_sha256"] == t65["hash_bindings"]["script_sha256"] == sha_file(HERE / "ondedup_train_65.py")
                             and pre65["inputs"]["assign_py_sha256"] == sha_file(HERE / "ondedup_assign_65.py")),
        seal65_inputs_ok=bool(all(t65["hash_bindings"].get(k) == v for k, v in pre65["inputs"].items())),
        assign_ok=bool(a64["c_in_batch_duplicates"] == 0 and a64["a64_in_batch_duplicates"] == 3200 and a64["extra_multiset_equal"] and a64["batch_size_per_step_equal"]
                       and a64["per_scene_exposure_hist_equal"] and a64["steps_with_extras_equal"] and a64["c_extras_inside_base"] == 0 and a64["c_extras_repeated_in_step"] == 0
                       and a64["c_total_exposures"] == a64["a64_total_exposures"] == 35200 and pre65["assignment"]["sha256"] == t65["assignment"]["sha256"]
                       and pre65["control"]["tensors_identical_to_64th_A64_250"] is True),
        a64_b64_rows_sha_ok={f"rows_{c}_{a}": sha_file(args.eval64 / f"rows_{c}_{a}.jsonl") == ev64["hash_bindings"]["new_rows"][f"rows_{c}_{a}"] for c in COH for a in (A64, B64)},
        a64_b64_model_sha_ok=all(sha_file(args.add64 / "train" / "ckpt" / f"SEL_add{a}_4000.pt") == ev64["model"][a] for a in (A64, B64)),
        eval64_nonsmoke_ok=bool(not ev64["smoke"]),
        eval43_nonsmoke_ok=bool(not ev43["smoke"]),
        stored_rows_sha_ok={f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") == ev43["hash_bindings"]["rows"][f"{c}_REF"] for c in COH},
        shas=dict(C=sha_file(ck(C, STEP))[:12], A64=sha_file(args.add64 / "train" / "ckpt" / "SEL_addA64_4000.pt")[:12], B64=sha_file(args.add64 / "train" / "ckpt" / "SEL_addB64_4000.pt")[:12],
                  REF=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt")[:12], rdr=sha_file(rdr_path)[:12]))
    skip = {"train65_full_4k_ok"} if args.limit else set()  # 연기 검사(250 update)는 '정본 4,000' 조건만 건너뛴다
    nested = ("a64_b64_rows_sha_ok", "stored_rows_sha_ok")
    flags = {k: v for k, v in gb.items() if k.endswith("_ok") and k not in nested and k not in skip}
    gb["passed"] = bool(g["passed"] and all(flags.values()) and all(all(gb[k].values()) for k in nested))
    dump(out / "gate.json", dict(round16_assertions=g, assets=gb))
    print(f"gate round16={g['passed']} assets={gb['passed']} {gb['shas']}", flush=True)
    if not (g["passed"] and gb["passed"]):
        raise SystemExit("관문 미통과 (gate.json 참조)")
    lock = out / ("eval_prereg_smoke.json" if args.limit else "eval_prereg.json")   # 평가 전 잠금
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8"))["script_sha256"] != sha_file(Path(__file__)):
        raise SystemExit("잠금 파일의 스크립트 해시가 지금 스크립트와 다르다 — 같은 폴더에서 다시 돌리지 않는다(새 폴더).")
    if not lock.exists():
        dump(lock, dict(sealed_at=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=bool(args.limit), step=STEP, script_sha256=sha_file(Path(__file__)),
                        eval_helpers={n: sha_file(HERE / n) for n in HELPER_FILES},
                        checkpoints={C: sha_file(ck(C, STEP))}, reader_r5k=sha_file(rdr_path),
                        stored_rows=dict(REF={f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") for c in COH},
                                         **{a: {f"rows_{c}_{a}": sha_file(args.eval64 / f"rows_{c}_{a}.jsonl") for c in COH} for a in (A64, B64)}),
                        criteria=pre65["eval_criteria"], thresholds=g["thresholds"],
                        cohorts=dict(datumo=2507, dc238=238, position_labels=553, val280=280, negatives=288, negatives_kinds=list(NEG_KINDS)),
                        new_forward=dict(C="장면당 1회(실촬·val280·음성)"), REF="43차 저장 행 재사용(재추론 0)", A64="64차 저장 행 재사용(재추론 0)", B64="64차 저장 행 재사용(재추론 0)"))
    sel = load_b(ck(C, STEP))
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
    res = dict(scope="65차 64차 A64 의 추가 양성 슬롯을 배치 내 중복 없이 재배치한 C 팔 끝단 평가 — C 만 채점(순전파 장면당 한 번, A 식 top1), "
                     "REF(43차 저장 행)·A64·B64(64차 저장 행)은 재사용",
               device=dev, smoke=bool(args.limit), step=STEP,
               arms=dict(REF="25차 B 4K 전체 프레임 top1(43차 저장 행) — 운영 비교선", A64="원래 8 양성 + 봉인 슬롯 양성 ON(같은 step 기본 슬롯의 중복 3,200) — 주 비교",
                         B64="원래 8 양성 + 봉인 슬롯 음성 OFF(64차 저장 행) — 참조", C="원래 8 양성 + 추가 양성 3,200(같은 장면 멀티셋, 배치 내 중복 0) — 이번 실행"),
               training=dict(pre65["settings"], assignment=dict(sha256=pre65["assignment"]["sha256"], seed=pre65["assignment"]["seed"], stats=pre65["assignment"]["stats"]), arms={C: t65["arms"][C]["training"]}),
               gate=dict(round16_assertions=g, assets=gb),
               model=dict(thresholds=g["thresholds"], C=sha_file(ck(C, STEP)), A64=ev64["model"][A64], B64=ev64["model"][B64], REF=ev64["model"]["REF"], rdr_r5k=sha_file(rdr_path)),
               eval_lock_sha256=sha_file(lock),
               synthetic={}, real={}, parity={}, transitions={}, position={}, fixed_groups_47={}, candidate={}, metrics=[], incidents={}, panels={},
               not_claimed=["앱 변경·채택(운영 채택은 별도 판단)", "실촬 학습·신규 라벨·문턱 튜닝", "리더·해상도·게이트 변경", "REF 미회복의 원인 확정(배치 크기·LR 등)", "후속 실험(별도 카드가 있을 때만)"])
        # ── 1) 보호 양성 val280 — C 순전파 장면당 한 번(이미 채점한 캐시가 있으면 추론하지 않는다). REF·A64·B64 는 저장 요약 ──
    origin = None
    if args.rows_from is not None:                         # 같은 C 체크포인트·같은 채점 함수로 채점된 행을 가져온다(재추론 0)
        lo = json.loads((args.rows_from / "eval_prereg.json").read_text(encoding="utf-8"))
        assert lo["checkpoints"] == {C: sha_file(ck(C, STEP))} and lo["eval_helpers"] == {n: sha_file(HERE / n) for n in HELPER_FILES}, "가져올 행의 모델·채점 함수 해시가 다르다"
        for fn in CACHE_FILES:
            shutil.copyfile(args.rows_from / fn, out / fn)
        origin = dict(folder=str(args.rows_from), files={fn: sha_file(out / fn) for fn in CACHE_FILES}, prereg_of_that_run=sha_file(args.rows_from / "eval_prereg.json"))
    pool = cs.Pool(args.pool)
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    if args.limit:
        va_idx = va_idx[:args.limit]
    res["synthetic"][C], n_val, _nc = score_val(pool, va_idx, sel, rdr, out / "val_cache_C.jsonl")
    cache = out / "val_cache_C.jsonl"
    if not args.limit:
        for a in (REF, A64, B64):
            res["synthetic"][a] = ev64["synthetic"][a]
    for a in ALL4:
        if a in res["synthetic"]:
            v = res["synthetic"][a]["val280"]
            print(f"[{a}] val280 final {v['final_exact']}/{v['final_wrong']}/gate {v['final_gate_rejected']} IoU0 {v['iou0']} IoU>=.5 {v['iou_ge_05']}", flush=True)
    # ── 2) 보호 음성 288 — 25차 평가와 같은 프레임 ──
    groups, neg_meta = build_negatives_lcd(args.workers, (4 if args.limit else None))
    assert neg_meta["rerender_identical_all"], neg_meta["mismatches"][:3]
    res["synthetic"]["negatives_meta"] = neg_meta
    negp = out / "neg_rows_C.json"
    neg_reused = negp.exists()                             # 이미 채점한 음성 행(같은 시드·같은 수)이 있으면 다시 추론하지 않는다
    if neg_reused:
        neg = json.loads(negp.read_text(encoding="utf-8"))
        assert all(len(neg[k]["rows"]) == len(groups[k]) for k in NEG_KINDS) and all(r["seed"] == it["seed"] for k in NEG_KINDS for r, it in zip(neg[k]["rows"], groups[k])), "음성 캐시가 이번 렌더와 다르다"
    else:
        neg = score_neg(sel, rdr, groups)
        dump(negp, neg)
    res["synthetic"][C]["negatives"] = {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in neg.items()}
    print(f"[{C} · neg] " + " · ".join(f"{k} pass {v['gate_pass']}/{v['n']} conf {len(v['confirmed'])}" for k, v in res["synthetic"][C]["negatives"].items()), flush=True)
    if not args.limit:
        assert all(k in res["synthetic"][a]["negatives"] for a in (REF, A64, B64) for k in NEG_KINDS)
    # ── 3) 실촬 — C 전량 채점(순전파 장면당 한 번), REF 는 43차·A64·B64 는 64차 저장 행 ──
    photos_f = photos if not args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.limit] + [p for p in photos if p["corpus"] == "dc238"][:args.limit])
    rows_c, n_new = score_real(photos_f, sel, rdr, bands, orow, out / "real_cache_C.jsonl")
    R = {}
    for c in COH:
        R[(C, c)] = [r for i_, r in rows_c.items() if by_id[i_]["corpus"] == c]
        with open(out / f"rows_{c}_C.jsonl", "w", encoding="utf-8") as f:
            for r in R[(C, c)]:
                f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
        R[(REF, c)] = list(e45.jrows(args.eval43 / f"rows_{c}_REF.jsonl").values())
        for a in (A64, B64):
            R[(a, c)] = list(e45.jrows(args.eval64 / f"rows_{c}_{a}.jsonl").values())
    res["parity"] = dict(ref_rows_from_43rd={c: len(R[(REF, c)]) for c in COH}, a64_b64_rows_from_64th={a: {c: len(R[(a, c)]) for c in COH} for a in (A64, B64)},
                         real_scored_this_run=n_new, negatives_scored_this_run=(0 if neg_reused else neg_meta["n_items"]), other_model_calls=0, rows_origin=origin,
                         new_forward_passes=dict(C=dict(real=len(R[(C, "datumo")]) + len(R[(C, "dc238")]), val=n_val, negatives=neg_meta["n_items"])))
    for a in ALL4:
        res["real"][a] = e43.real_summary(R[(a, "dc238")], R[(a, "datumo")])
        x = res["real"][a]
        print(f"[{a}] Datumo {x['datumo']['correct']}·{x['datumo']['wrong']}·{x['datumo']['unconfirmed']} | DC238 pos {x['dc238']['positives']['correct']}/{x['dc238']['positives']['wrong']} mixed conf {x['dc238']['unlabeled']['confirmed']}", flush=True)
    rowm = {a: {r["id"]: r for r in R[(a, "datumo")] + R[(a, "dc238")]} for a in ALL4}
    inc = lambda i: i in rowm[C]
    ids_dt = [r["id"] for r in R[(REF, "datumo")] if inc(r["id"])]
    ids_dcp = [r["id"] for r in R[(REF, "dc238")] if r["positive"] and inc(r["id"])]
    ids_dcm = [r["id"] for r in R[(REF, "dc238")] if not r["positive"] and inc(r["id"])]
    for ra, na in PAIRS:
        for cname, ids in (("datumo", ids_dt), ("dc238_positive", ids_dcp), ("dc238_mixed31", ids_dcm)):
            res["transitions"][f"{cname}:{na}_vs_{ra}"] = e39.transitions([rowm[ra][i] for i in ids], [rowm[na][i] for i in ids])
    fz = {r["id"]: r for r in ctx["fz"]["rows"]}
    for ra, na in PAIRS:
        for cname in ("datumo", "dc238_positive"):
            t = res["transitions"][f"{cname}:{na}_vs_{ra}"]
            res["incidents"][f"{cname}:{na}_vs_{ra}"] = {k: e45.incidents(t[k], fz) for k in ("new_wrong_ids", "regressed_ids", "recovered_ids", "resolved_wrong_ids")}
    if not args.limit:
        vrows = {a: e45.stored_val_rows(res["synthetic"][a]) for a in (REF, A64, B64)}
        vrows[C] = e39.to_rows([o["row"] for o in _load_cache(cache)], "val280")
        for ra, na in PAIRS:
            res["transitions"][f"val280:{na}_vs_{ra}"] = e39.transitions(vrows[ra], vrows[na])
    # ── 4) 사람 밴드 553 위치 — 주 지표 IoU≥.50 게이트 통과. REF 는 43차 저장 후보 ──
    pos_stored = json.loads((args.eval43 / "position_candidates.json").read_text(encoding="utf-8"))["rows"][REF]
    # REF 저장 행(43차)에는 position 필드가 없다 — REF 의 위치는 43차 후보 파일에 있으므로 거기에 있는지로 판단한다
    has_pos = lambda a, i: (i in pos_stored) if a == REF else (i in rowm[a] and bool(rowm[a][i].get("position")))
    ids_all = [i for i in pos_stored if all(has_pos(a, i) for a in ARMS)]
    cand = lambda row: dict(rank=1, **row["position"])
    pos = {REF: {i: pos_stored[i] for i in ids_all}}
    for a in (A64, B64, C):
        pos[a] = {i: dict(corpus=rowm[a][i]["corpus"], cands=[cand(rowm[a][i])]) for i in ids_all if has_pos(a, i)}
    pt = {a: e39.pos_table(pos[a], ids_all) for a in ARMS}
    dt_b = [i for i in ids_all if rowm[REF][i]["corpus"] == "datumo"]
    dc_b = [i for i in ids_all if rowm[REF][i]["corpus"] == "dc238"]
    tab = {a: dict(all=pt[a], datumo=e39.pos_table(pos[a], dt_b), dc238=e39.pos_table(pos[a], dc_b)) for a in ARMS}
    res["position"] = dict(
        n=len(ids_all), n_stored=len(pos_stored), n_missing_position={a: sum(1 for i in pos_stored if not has_pos(a, i)) for a in ARMS},
        n_datumo=len(dt_b), n_dc238=len(dc_b), table=tab,
        pairs={f"{na}_vs_{ra}": e39.pos_pairs(pos[ra], pos[na], ids_all) for ra, na in PAIRS},
        note="주 지표 = top1 IoU≥.50 게이트 통과. REF top1 = 43차 저장 후보, 나머지 top1 = 전체 프레임 최고점(A 식). 사람 밴드가 있는 장면.")
    print("position top1:iou50:gated", {a: pt[a]["top1:iou50:gated"] for a in ARMS}, "| top1:iou50", {a: pt[a]["top1:iou50"] for a in ARMS}, flush=True)
    # ── 5) 47차 고정 ID 군(339·132·82) 재비교 — 분모 고정 ──
    gp = args.hm47 / "groups.json"
    if gp.is_file() and not args.limit:
        g47 = json.loads(gp.read_text(encoding="utf-8"))

        def state(arm, i):
            cc = pos[arm][i]["cands"][0]
            return "top1 IoU≥.5·게이트 통과" if cc["iou"] >= .5 and cc["gate"] else "top1 IoU≥.5·게이트 미통과" if cc["iou"] >= .5 else "그 밖"
        for gname, short in (("목록 5개 안에 혈당 영역 후보 없음", "339(목록에 없음)"), ("혈당 후보가 목록 2~5번째(점수에 밀림)", "132(목록 2~5번째)"), ("top1 이 혈당 영역", "82(top1 이 혈당 영역)")):
            ids = [i for i in pos[REF] if g47.get(i, {}).get("group") == gname]
            fg = dict(n_47=len([1 for v in g47.values() if v["group"] == gname]), n_compared=len(ids))
            for a in ARMS:
                c1 = [pos[a][i]["cands"][0] for i in ids]
                fg[a] = dict(top1_iou50_gated=sum(cc["iou"] >= .5 and cc["gate"] for cc in c1), top1_iou50=sum(cc["iou"] >= .5 for cc in c1),
                             outcomes=dict(Counter(rowm[a][i]["outcome"] for i in ids)), states=dict(Counter(state(a, i) for i in ids)))
            for ra, na in PAIRS:
                fg[f"state_move_{ra}_to_{na}"] = dict(Counter(f"{state(ra, i)} → {state(na, i)}" for i in ids))
                fg[f"outcome_move_{ra}_to_{na}"] = dict(Counter(f"{rowm[ra][i]['outcome']} → {rowm[na][i]['outcome']}" for i in ids))
            res["fixed_groups_47"][short] = fg
        # ── 6) 판정 — 학습 전에 봉인한 prereg65.json eval_criteria(e1~e3) 그대로. 회귀·REF 도달은 조건과 별도로 적는다 ──
    if not args.limit:
        sy = res["synthetic"]
        dt = {a: res["real"][a]["datumo"] for a in ALL4}
        dp = {a: res["real"][a]["dc238"]["positives"] for a in ALL4}
        ng = {a: sy[a]["negatives"] for a in ALL4}
        conf = lambda a: sum(len(v["confirmed"]) for v in ng[a].values())
        gk = lambda a, b: {k: bool(ng[a][k]["gate_pass"] <= ng[b][k]["gate_pass"]) for k in NEG_KINDS}
        posg = {a: tab[a]["all"]["top1:iou50:gated"] for a in ARMS}
        v280 = lambda a, k: sy[a]["val280"][k]
        mix = lambda a: res["real"][a]["dc238"]["unlabeled"]["confirmed"]
        c = dict(e1_datumo_correct_increases=dt[C]["correct"] > dt[A64]["correct"],
                 e2_position_increases=posg[C] > posg[A64],
                 e3_datumo_wrong_not_increases=dt[C]["wrong"] <= dt[A64]["wrong"])
        parts = dict(e1=dict(datumo_correct={a: dt[a]["correct"] for a in ALL4}), e2=dict(position_top1_iou50_gated=posg), e3=dict(datumo_wrong={a: dt[a]["wrong"] for a in ALL4}))
        reported = dict(
            dc238=dict(positive_correct={a: dp[a]["correct"] for a in ALL4}, positive_wrong={a: dp[a]["wrong"] for a in ALL4}, mixed_confirmed={a: mix(a) for a in ALL4},
                       c_vs_a64=dict(positive_correct_not_decreases=dp[C]["correct"] >= dp[A64]["correct"], positive_wrong_not_increased=dp[C]["wrong"] <= dp[A64]["wrong"],
                                     mixed_confirmed_not_increased=mix(C) <= mix(A64))),
            val280=dict(final_exact={a: v280(a, "final_exact") for a in ALL4}, final_wrong={a: v280(a, "final_wrong") for a in ALL4},
                        final_gate_rejected={a: v280(a, "final_gate_rejected") for a in ALL4},
                        c_vs_a64=dict(exact_not_decreases=v280(C, "final_exact") >= v280(A64, "final_exact"), wrong_not_increased=v280(C, "final_wrong") <= v280(A64, "final_wrong"))),
            negatives=dict(gate_pass_per_kind={k: {a: ng[a][k]["gate_pass"] for a in ALL4} for k in NEG_KINDS}, confirmed={a: conf(a) for a in ALL4},
                           c_vs_a64=dict(gate_pass_not_increased_each=gk(C, A64), confirmed_not_increased=conf(C) <= conf(A64))),
            ref_reach=dict(datumo_correct=dt[C]["correct"] >= dt[REF]["correct"], datumo_wrong_not_increased=dt[C]["wrong"] <= dt[REF]["wrong"], position=posg[C] >= posg[REF],
                           dc238_positive_correct=dp[C]["correct"] >= dp[REF]["correct"], val280_exact=v280(C, "final_exact") >= v280(REF, "final_exact"),
                           val280_wrong_not_increased=v280(C, "final_wrong") <= v280(REF, "final_wrong"), negatives_gate_pass_not_increased_each=gk(C, REF),
                           negatives_confirmed_not_increased=conf(C) <= conf(REF)))
        reported["ref_reach"]["main_three"] = bool(reported["ref_reach"]["datumo_correct"] and reported["ref_reach"]["datumo_wrong_not_increased"] and reported["ref_reach"]["position"])
        res["candidate"] = dict(criteria=pre65["eval_criteria"], conditions=c, parts=parts, reported_separately=reported, passed=bool(all(c.values())),
                                failed=[k for k, v in c.items() if not v], decision=("주 비교(C 대 A64) 조건 3개 전부 충족" if all(c.values()) else "주 비교(C 대 A64) 조건 미충족"),
                                comparators=dict(A64="주 비교(같은 35,200 노출·같은 장면 멀티셋, 배치 내 중복 3,200)", REF="운영 비교선(25차 B 4,000, 43차 저장 행)", B64="참조(같은 예산, 추가 슬롯 OFF)"))

        def mt(metric, f):
            v = {a: f(a) for a in ALL4}
            return dict(metric=metric, **v, A64_minus_REF=v[A64] - v[REF], B64_minus_A64=v[B64] - v[A64], C_minus_A64=v[C] - v[A64], C_minus_REF=v[C] - v[REF])
        res["metrics"] = [
            mt(f"Datumo 정답 확정(n={dt[REF]['n']:,})", lambda a: dt[a]["correct"]), mt("Datumo 오답 확정", lambda a: dt[a]["wrong"]), mt("Datumo 미확정", lambda a: dt[a]["unconfirmed"]),
            mt(f"DC238 양성 정답 확정(n={dp[REF]['n']})", lambda a: dp[a]["correct"]), mt("DC238 양성 오답 확정", lambda a: dp[a]["wrong"]), mt("DC238 혼합(무라벨) 확정", mix),
            mt("위치 553 top1 IoU>=.50 게이트 통과", lambda a: posg[a]), mt("위치 553 top1 IoU>=.50(게이트 전)", lambda a: tab[a]["all"]["top1:iou50"]),
            mt("val280 정답 확정", lambda a: v280(a, "final_exact")), mt("val280 오답 확정", lambda a: v280(a, "final_wrong")), mt("val280 관문 거절", lambda a: v280(a, "final_gate_rejected")),
            mt("보호 음성 확정 합(288)", conf)] + [mt(f"보호 음성 {k} 검출 관문 통과(n={ng[REF][k]['n']})", (lambda k: lambda a: ng[a][k]["gate_pass"])(k)) for k in NEG_KINDS]
        for m in res["metrics"]:
            assert m["C_minus_A64"] == m[C] - m[A64] and m["C_minus_REF"] == m[C] - m[REF] and m["A64_minus_REF"] == m[A64] - m[REF], m["metric"]
        print("candidate", json.dumps(dict(passed=res["candidate"]["passed"], failed=res["candidate"]["failed"], ref_reach=reported["ref_reach"]), ensure_ascii=False), flush=True)
    # ── 7) 대표 판(이득 ≤3·손실 ≤3 = 최대 6, 해시 순서, 숫자·상자는 저장 행) — 주 비교(C vs A64)를 먼저 ──
    tg = res["transitions"]

    def gl(ra, na):
        gain = set(tg.get(f"datumo:{na}_vs_{ra}", {}).get("recovered_ids", [])) | set(tg.get(f"dc238_positive:{na}_vs_{ra}", {}).get("recovered_ids", []))
        loss = set(tg.get(f"datumo:{na}_vs_{ra}", {}).get("regressed_ids", [])) | set(tg.get(f"datumo:{na}_vs_{ra}", {}).get("new_wrong_ids", []))
        loss |= set(tg.get(f"dc238_positive:{na}_vs_{ra}", {}).get("regressed_ids", [])) | set(tg.get(f"dc238_positive:{na}_vs_{ra}", {}).get("new_wrong_ids", []))
        pp = res["position"]["pairs"][f"{na}_vs_{ra}"]["top1:iou50:gated"]
        return gain | set(pp["gained_ids"]), loss | set(pp["lost_ids"])
    POOL = (("C_vs_A64", (A64, C)), ("C_vs_REF", (REF, C)), ("C_vs_B64", (B64, C)))
    sets = {b: gl(ra, na) for b, (ra, na) in POOL}
    gx = set().union(*(s[0] for s in sets.values()))
    lx = set().union(*(s[1] for s in sets.values()))
    picks, forced = [], False
    for kind, cap in (("gain", GAINS_MAX), ("loss", LOSSES_MAX)):
        seen, cands = set(), []
        for b, _pn in POOL:
            ids = sorted((sets[b][0] if kind == "gain" else sets[b][1]) - seen - (lx if kind == "gain" else gx),
                         key=lambda i: hashlib.sha256(f"65{'g' if kind == 'gain' else 'l'}:{i}".encode()).hexdigest())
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
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), ondedup_train_65_sha256=sha_file(HERE / "ondedup_train_65.py"), ondedup_assign_65_sha256=sha_file(HERE / "ondedup_assign_65.py"),
                                lcd_eval_62_sha256=sha_file(HERE / "lcd_eval_62.py"), lcd_eval_60_sha256=sha_file(HERE / "lcd_eval_60.py"),
                                train65_json_sha256=sha_file(args.train65 / "train65.json"), prereg65_sha256=sha_file(args.seal65), eval64_json_sha256=sha_file(args.eval64 / "eval64.json"),
                                eval43_json_sha256=sha_file(args.eval43 / "eval43.json"), eval_lock_sha256=sha_file(lock),
                                stored_rows=dict(REF={f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") for c in COH},
                                                 **{a: {f"rows_{c}_{a}": sha_file(args.eval64 / f"rows_{c}_{a}.jsonl") for c in COH} for a in (A64, B64)}),
                                new_rows={f"rows_{c}_{C}": sha_file(out / f"rows_{c}_{C}.jsonl") for c in COH},
                                val_cache_sha256=sha_file(cache), real_cache_sha256=sha_file(out / "real_cache_C.jsonl"), neg_rows_sha256=sha_file(out / "neg_rows_C.json"))
    res["seconds"] = round(time.perf_counter() - T0, 1)
    dump(out / name, res)
    print(json.dumps(dict(smoke=res["smoke"], candidate=res["candidate"].get("decision"), failed=res["candidate"].get("failed"),
                          position={a: pt[a]["top1:iou50:gated"] for a in ARMS}, panels=res["panels"].get("n"), seconds=res["seconds"], sha256=sha_file(out / name)),
                     ensure_ascii=False), flush=True)
    print("out", out / name, flush=True)


if __name__ == "__main__":
    main()
