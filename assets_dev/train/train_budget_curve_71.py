"""71차 — 학습량을 늘려 합성 리더의 실촬 일반화 곡선을 비교한다 (2026-11-28).

검토자 발급 카드 "학습량을 늘려 합성 리더의 실촬 일반화 곡선을 비교한다"(2026-11-28 11:44). 70차 코드 거절 팔은 기각(Datumo 정답 71→0).
그 음성 손실 없이, 같은 합성 코퍼스의 기준 리더 A(국소 대비 0% = 22차 r5k 계보)와 68차 계보 B(국소 대비 명목 12.5%)를 각각 20,000 update
까지 학습해 낮은 학습 예산 때문에 실촬 판독이 정체했는지 본다. 두 팔의 차이는 국소 대비 증강뿐이다.

- AC#1 기존 22(cs.train_reader)·55·68차 학습 자의 함수를 재사용한다. 시드·train 코퍼스·입력/해상도/라벨·초기화·optimizer·LR(상수)·
  배치 8·GT/지터 배치 고정. 첫 5K 는 기존 계획과 같아야 한다 — 1K·2.5K(A)·5K(두 팔) 체크포인트 텐서가 기존 r5k·r12 와 일치하는지 학습 중에
  바로 대조하고(기존 파일에 optimizer/RNG 가 없어 처음부터 연속 학습), 어긋나면 그 자리에서 멈추고 handoff한다.
  5K 이후는 사전 봉인한 하나의 15K 계획(make_plan(tr, 20000)[5000:] — 앞 5K 가 기존 계획과 동치)을 양쪽에 쓰되 B 만 68차 와 같은
  강도·좌우·자릿수·GT/지터 층 비율 규칙(train_reader_ratio_68.build_assign55 → down_select)을 적용한다.
  1K·2.5K·5K·7.5K·10K·15K·20K 체크포인트를 저장하고 update·학습 시간을 기록한다.
- AC#2 곡선 척도는 학습 전 봉인한다(prereg71.json): 학습 장면 고정 train slice(전체 train GT 크롭)의 CTC loss·raw exact, 보호 280(GT 크롭)의
  loss·raw exact·오답, 위치 라벨 553 실촬의 기존 사람 크롭(oracle_split_real 의 사람 밴드 AABB 크롭 — rows_oracle 의 crop_sha 대조)의
  raw exact·자릿수 누락. 합성 학습/보호의 장면 ID·seed·크롭·회색 SHA·장면 그룹 분리를 확인한다. 실촬은 훈련·모델 선택·문턱에 쓰지 않는다.
- AC#3 실경로(5K·10K·20K)·재집계는 eval_budget_curve_71.py·recount_71.py 가 맡는다(검출기 재추론 0·재렌더 0).
- AC#4 실촬 학습·새 데이터 생성·다른 loss·문턱 수정·기존 라벨/산출/앱 변경·커밋·푸시 없음.

정본: assets_dev/train/_diag/reader_budget_curve71_20261128
사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  train_budget_curve_71.py [--out _diag/reader_budget_curve71_20261128] [--tag <접미사>]
"""
import argparse
import hashlib
import json
import platform
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_geometry as dsg
import diagnose_w_3seed as d3
import score_w_real as sw
import train_reader_codeblank_69 as t69
import train_reader_lowsided_55 as t55
import train_reader_ratio_68 as t68
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, crop_loader_path, set_deterministic

HERE = Path(__file__).resolve().parent
D71 = HERE / "_diag" / "reader_budget_curve71_20261128"
D69, D68 = t69.D69, t69.D68
RB = HERE / "_diag" / "reader_budget_20261125"
ORACLE = HERE / "_diag" / "oracle_split_20261124"
A, B = "b0", "b12"
ARM_NAME = {A: "기준 리더 A(국소 대비 0%) — 22차 r5k 계보", B: "68차 계보 B(국소 대비 명목 12.5%) — r12 계보"}
STEPS, K5 = 20000, 5000
CKPTS = [1000, 2500, 5000, 7500, 10000, 15000, 20000]
RUN = (A, B)                                             # 학습 순서
REF = {A: {1000: RB / "ckpt" / "RDR_j50_1000.pt", 2500: RB / "ckpt" / "RDR_j50_2500.pt", 5000: RB / "ckpt" / "RDR_j50_5000.pt"},
       B: {1000: D68 / "train" / "ckpt" / "RDR_r12_1000.pt", 5000: D68 / "train" / "ckpt" / "RDR_r12_5000.pt"}}
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def sha_file(p):
    return d3.sha_file(p)


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2, default=lambda o: f"<{type(o).__name__}>"), encoding="utf-8")


def digest(items):
    return hashlib.sha256("\n".join(str(x) for x in items).encode()).hexdigest()


def bindings():
    return dict(script_sha256=sha_file(Path(__file__)), train_reader_codeblank_69=sha_file(HERE / "train_reader_codeblank_69.py"),
                train_reader_ratio_68=sha_file(HERE / "train_reader_ratio_68.py"), train_reader_lowsided_55=sha_file(HERE / "train_reader_lowsided_55.py"),
                compare_scale_2k=sha_file(HERE / "compare_scale_2k.py"), certify_glyph_masks=sha_file(HERE / "certify_glyph_masks.py"),
                candidate_paths_smoke=sha_file(HERE / "candidate_paths_smoke.py"), verify_path_contract_32=sha_file(HERE / "verify_path_contract_32.py"),
                score_w_real=sha_file(HERE / "score_w_real.py"),
                reader_budget_json=sha_file(RB / "reader_budget.json"), reader_ratio68_json=sha_file(D68 / "train" / "reader_ratio68.json"),
                rows_oracle=sha_file(ORACLE / "rows_oracle.jsonl"), rows_real69=sha_file(D69 / "eval" / "rows_real69.jsonl"),
                val_rows69=sha_file(D69 / "eval" / "val_rows69.json"), neg_rows69=sha_file(D69 / "eval" / "neg_rows69.json"),
                protected_crops69_npz=sha_file(D69 / "eval" / "protected_crops69.npz"), protected_cache69=sha_file(D69 / "eval" / "protected_cache69.json"),
                rows_datumo_C=sha_file(HERE / "_diag" / "on_dedup65_20261127" / "eval" / "rows_datumo_C.jsonl"),
                rows_dc238_C=sha_file(HERE / "_diag" / "on_dedup65_20261127" / "eval" / "rows_dc238_C.jsonl"))


def separation(pool, tr_idx, va_idx):
    g = lambda k: {pool.rows[i][k] for i in tr_idx} & {pool.rows[i][k] for i in va_idx}
    return dict(n_train=len(tr_idx), n_val=len(va_idx), id_overlap=len(set(tr_idx) & set(va_idx)), seed_overlap=len(g("seed")),
                near_group_overlap=len(g("near_group")), crop_sha_overlap=len(g("crop_tensor_sha256")), gray_sha_overlap=len(g("gray_sha256")),
                near_group_rule=str(pool.meta["summary"]["rules"].get("near_group"))[:200])


def human_crops(out):
    """위치 라벨 553 실촬의 기존 사람 크롭 — oracle_split_real 과 같은 식(사람 밴드 AABB → crop_loader_path, 표시 프레임). rows_oracle 의 res.gt.crop_sha 와 대조."""
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _info, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing
    by_id = {p["id"]: p for p in photos}
    rows = [json.loads(l) for l in (ORACLE / "rows_oracle.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("limit") and r.get("verify", {}).get("band_box")]
    items, bad = [], []
    for r in rows:
        arr, _meta = sw.load_display(by_id[r["id"]]["path"])
        crop = crop_loader_path(arr, [float(v) for v in r["verify"]["band_box"]])
        s = sw.tensor_sha(crop) if crop is not None else None
        if s is None or s != r["res"]["gt"]["crop_sha"]:
            bad.append(dict(id=r["id"], stored=r["res"]["gt"]["crop_sha"], mine=s))
            continue
        items.append(dict(id=r["id"], corpus=r["corpus"], gt=str(r["gt"]), digit_n=int(r["digit_n"]), crop_sha=s, crop=np.asarray(crop, np.float32)))
    np.savez(out / "human553_crops.npz", crops=np.stack([x["crop"] for x in items]) if items else np.zeros((0, 96, 144), np.float32),
             crop_sha=np.array([x["crop_sha"] for x in items]), id=np.array([x["id"] for x in items]))
    return [dict(id=x["id"], corpus=x["corpus"], gt=x["gt"], digit_n=x["digit_n"], crop_sha=x["crop_sha"]) for x in items], bad


def setup71(dev, out):
    """68차 와 같은 A 재현 관문·5K 배정·배경(t69.stage_gate) + 20K 계획(앞 5K 동치)과 5K 이후 15K 의 B 배정(68차 규칙)."""
    ctx, bg_of, sp_cache, _stroke = t69.stage_gate(dev, out, None, K5)
    pool = ctx["pool"]
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    plan5, plan20 = ctx["plan"], cs.make_plan(tr_idx, STEPS)
    assert plan20[:K5] == plan5 and len(plan20) == STEPS, "20K 계획의 앞 5K 가 기존 5K 계획과 다르다"
    a55, per55, _expo = t68.build_assign55(plan20[K5:], pool)
    a_ext, seal_ext = t68.down_select(a55, pool)
    a_ext = {(s + K5, sl): v for (s, sl), v in a_ext.items()}
    assert all(pool.rows[i]["split"] == "train" for _d, i in a_ext.values()), "보호 장면 노출 발견"
    bg_bad = []
    for i in sorted({i for _d, i in a_ext.values()} - set(bg_of)):
        bg, sp_small, reg = t55.scene_bg(pool, ctx["zg"], i)
        if bg is None:
            bg_bad.append(i)
            continue
        bg_of[i], sp_cache[i] = bg, (sp_small, reg)
    if bg_bad:
        write_json(out / "bg_failed.json", dict(gray_bad=bg_bad))
        raise SystemExit(f"재렌더 회색 불일치 {len(bg_bad)}건 — 학습하지 않는다 (bg_failed.json)")
    return dict(ctx=ctx, bg_of=bg_of, sp_cache=sp_cache, pool=pool, tr_idx=tr_idx, va_idx=va_idx, plan=plan20, plan5=plan5,
                assign5=ctx["assign"], assign_ext=a_ext, seal_ext=seal_ext, per55_ext=per55)


def run_arm(arm, S, dev, ck_dir, record_path):
    """양성 루프는 22차(cs.train_reader)·68차(train_reader_ratio_68 4단계)와 같은 코드·같은 RNG 소비 순서. A 는 배정 없음, B 는 5K+15K 배정."""
    pool, plan, bg_of = S["pool"], S["plan"], S["bg_of"]
    assign = {} if arm == A else {**S["assign5"], **S["assign_ext"]}
    fb, fr = t55.field_arrays()
    assert np.allclose(fr, fb[::-1]) and abs(fb[0] - t55.LEFT_C) < 1e-12 and abs(fb[-1] - t55.RIGHT_C) < 1e-12
    rdr = CandidateBReader().to(dev)
    rdr.load_state_dict(S["ctx"]["rdr_init"])
    opt = torch.optim.Adam(rdr.parameters(), lr=cs.LR)
    rng = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    stats, ck, losses, replaced = Counter(), {}, [], []
    t0 = time.perf_counter()
    t_prev = t0
    for step, idx in enumerate(plan, 1):
        batch = []
        for slot, i in enumerate(idx):
            if slot >= cs.BATCH - cs.JIT_SLOTS:
                crop, info = cs.jitter_crop(rng, S["ctx"]["pool_e"], i, pool, pool.rows[i]["crop_tensor_sha256"])
                stats["fallback_gt" if info.get("fallback") else "jitter_kept"] += 1
            else:
                crop = pool.crops[i]
                stats["gt"] += 1
            d = assign.get((step, slot))
            if d is None:
                batch.append(crop)
                stats["untransformed"] += 1
                continue
            u8 = t55.to_u8(crop)
            att = t55.attenuate(u8, bg_of[i], fb if d[0] == "L" else fr)
            if not np.any(att != bg_of[i]) or not t55.stroke_survives(u8, att, bg_of[i]):
                batch.append(crop)
                replaced.append(dict(step=step, slot=slot, i=i, dir=d[0]))
                stats["replaced_untransformed"] += 1
                continue
            batch.append(t55.to_tensor(att))
            stats[f"transformed_{d[0]}"] += 1
        rdr.train()
        loss = vpc.ctc_batch(rdr(torch.from_numpy(np.stack(batch)).to(dev).unsqueeze(1)), pool.values(idx))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
        if step in CKPTS:
            rec = dict(step=step, updates=step, seconds_since_start=round(time.perf_counter() - t0, 1),
                       seconds_since_prev_ckpt=round(time.perf_counter() - t_prev, 1))
            t_prev = time.perf_counter()
            if step in REF.get(arm, {}):
                ref = torch.load(REF[arm][step], map_location=dev)["state"]
                rec["reference"] = dict(path=str(REF[arm][step]), file_sha256=sha_file(REF[arm][step]), **t69.cmp_state(rdr.state_dict(), ref))
            rec["ckpt_sha256"] = cs.save_ckpt(ck_dir / f"RDR_{arm}_{step}.pt", rdr, dict(arm=f"reader_{arm}", step=step, updates=step))
            rec["loss_window_mean_1000"] = round(float(np.mean(losses[-1000:])), 6)
            ck[step] = rec
            print(f"  {arm} step {step} loss1000 {rec['loss_window_mean_1000']:.4f} {rec['seconds_since_prev_ckpt']}s"
                  + (f" | ref equal {rec['reference']['all_equal']} maxdiff {rec['reference']['max_abs_diff']:.3g}" if "reference" in rec else ""), flush=True)
            if "reference" in rec and not rec["reference"]["all_equal"]:
                write_json(record_path, dict(arm=arm, aborted_at=step, checkpoints={str(k): v for k, v in ck.items()}, reason="기존 r5k/r12 체크포인트와 텐서 비동치"))
                raise SystemExit(f"{arm} {step} update 체크포인트가 기존 r5k/r12 와 텐서 비동치 — 변경 없이 멈춘다 ({record_path})")
        if step % 5000 == 0:
            print(f"  {arm} step {step} stats {dict(stats)} {round(time.perf_counter() - t0, 1)}s", flush=True)
    return dict(arm=arm, name=ARM_NAME[arm], updates=len(losses), exposures=dict(stats), replaced=len(replaced), replaced_rows=replaced[:20],
                checkpoints={str(k): v for k, v in ck.items()}, loss_window_means_1000=cs.window_means(losses, 1000),
                final_state_sha=t69.state_sha(rdr.state_dict()), seconds=round(time.perf_counter() - t0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=D71)
    ap.add_argument("--tag", default="", help="재실행용 접미사(기존 산출을 덮어쓰지 않는다)")
    ap.add_argument("--smoke", action="store_true", help="연기 — A 팔만 2,500 update(1K·2.5K 기존 r5k 대조)·봉인·기록 경로 점검(정본 아님)")
    args = ap.parse_args()
    global STEPS, K5, CKPTS, RUN, REF
    if args.smoke:
        STEPS, K5, CKPTS, RUN = 2500, 2500, [1000, 2500], (A,)
        REF = {A: {1000: RB / "ckpt" / "RDR_j50_1000.pt", 2500: RB / "ckpt" / "RDR_j50_2500.pt"}, B: {}}
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} 이(가) 비어 있지 않다 — 덮어쓰지 않는다(tag 나 다른 폴더를 쓸 것)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "ckpt").mkdir()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dsg.DEVICE = sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    t_start = time.perf_counter()
    # ── 1) 관문·계획·배정 ──
    S = setup71(dev, out)
    ctx, pool = S["ctx"], S["pool"]
    rb, tr68 = J(RB / "reader_budget.json"), J(D68 / "train" / "reader_ratio68.json")
    sha5 = hashlib.sha256(json.dumps(S["plan5"]).encode()).hexdigest()
    sha20 = hashlib.sha256(json.dumps(S["plan"]).encode()).hexdigest()
    sha_ext = hashlib.sha256(json.dumps(S["plan"][K5:]).encode()).hexdigest()
    cnt5, cnt_ext = Counter(d for d, _ in S["assign5"].values()), Counter(d for d, _ in S["assign_ext"].values())
    smoke = args.smoke
    ref_rec = {arm: {str(s): sha_file(p) for s, p in REF[arm].items()} for arm in REF}
    rec_sha = {A: rb["training"]["checkpoint_sha256"], B: tr68["training"]["checkpoint_sha256"]}
    ref_ok = bool(all(ref_rec[arm][str(s)] == rec_sha[arm][str(s)] for arm in REF for s in REF[arm]))         and (smoke or all(str(s) in ref_rec[arm] for arm, s in ((A, 5000), (A, 2500), (B, 5000))))
    smoke = args.smoke
    gate0 = dict(setup_gate_passed=ctx["gate"]["passed"] is True,
                 plan5k_sha_eq_22=(S["plan5"] == cs.make_plan(S["tr_idx"], 5000)[:K5] if smoke else sha5 == rb["repro"]["plan_sha256_full"]),
                 assign5_eq_68=(len(S["assign5"]) > 0 if smoke else dict(cnt5) == {"L": 2501, "R": 2501} and len(S["assign5"]) == 5002),
                 ext_assign_only_train=True, reference_ckpt_sha_ok=ref_ok)
    # ── 2) 척도 봉인 전 확인: 사람 크롭 553·장면 분리 ──
    sep = separation(pool, S["tr_idx"], S["va_idx"])
    humans, human_bad = human_crops(out)
    gate0["separation_ok"] = all(sep[k] == 0 for k in ("id_overlap", "seed_overlap", "near_group_overlap", "crop_sha_overlap", "gray_sha_overlap"))
    gate0["human553_ok"] = bool(len(humans) == 553 and not human_bad)
    write_json(out / "seal_gate.json", dict(gate0, human_bad=human_bad[:20], n_human=len(humans)))
    print("seal gate", json.dumps(gate0), "| human", len(humans), "bad", len(human_bad), flush=True)
    if not all(v is True for v in gate0.values()):
        raise SystemExit("봉인 전 관문 미통과 — 학습하지 않는다 (seal_gate.json)")
    # ── 3) 학습 전 봉인 ──
    prereg = dict(
        scope="71차 학습 전 봉인 — 계획·배정·척도·판정 규칙(AC#4)", smoke=smoke,
        arms=ARM_NAME, constants=dict(steps=STEPS, k5=K5, ckpts=CKPTS, batch=cs.BATCH, jit_slots=cs.JIT_SLOTS, lr=cs.LR, seed=cs.SEED,
                                      plan_seed=cs.PLAN_SEED, jitter_seed=cs.JITTER_SEED, optimizer="Adam(lr 상수) — 20K 까지 연속(같은 인스턴스)"),
        plan=dict(sha20k=sha20, sha5k=sha5, sha_ext15k=sha_ext, prefix5k_equal_5k_plan=bool(S["plan"][:K5] == S["plan5"]), ext_steps=len(S["plan"]) - K5),
        assignment=dict(A="변형 없음(0%) — 22차 r5k 경로", B_5k=dict(counts=dict(cnt5), n=len(S["assign5"]), rule="68차 down_select(build_assign55(plan5k)) — 68차 기록과 동치(관문)"),
                        B_ext15k=dict(counts=dict(cnt_ext), n=len(S["assign_ext"]), strata=S["seal_ext"],
                                      rule="train_reader_ratio_68.build_assign55(plan20k[5000:]) → down_select(층×방향 half-up) — 68차 와 같은 강도·비율 규칙, step +5000")),
        reference_checkpoints=ref_rec,
        reference_rule="학습 중 1K·2.5K(A)·5K(두 팔) 에서 기존 r5k·r12 체크포인트와 텐서 동치 — 어긋나면 그 자리에서 멈추고 handoff",
        curves=dict(
            train_slice=dict(n=len(S["tr_idx"]), idx_digest=digest(S["tr_idx"]), crop_sha_digest=digest(pool.rows[i]["crop_tensor_sha256"] for i in S["tr_idx"]),
                             definition="train 전체 장면의 GT 크롭(pool.crops) — CTC loss(vpc.ctc_batch 평균, eval 모드)·raw exact(greedy == 값)"),
            val280=dict(n=len(S["va_idx"]), idx_digest=digest(S["va_idx"]), crop_sha_digest=digest(pool.rows[i]["crop_tensor_sha256"] for i in S["va_idx"]),
                        definition="보호 280 GT 크롭 — loss·raw exact·오답(비어 있지 않고 값과 다름)"),
            human553=dict(n=len(humans), id_digest=digest(x["id"] for x in humans), crop_sha_digest=digest(x["crop_sha"] for x in humans),
                          crops_npz_sha256=sha_file(out / "human553_crops.npz"), rows=list(humans),
                          definition="위치 라벨 553 실촬의 기존 사람 크롭(oracle_split_real 의 사람 밴드 AABB·crop_loader_path, rows_oracle res.gt.crop_sha 와 전부 동일) — raw exact·자릿수 누락(첫·끝)"),
            separation=sep,
            real_not_used="실촬은 훈련·모델 선택·문턱 조정에 쓰지 않는다 — 같은 개발 코호트이므로 독립 실촬 일반화 성적이 아니다",
        ),
        real_path=dict(points=[5000, 10000, 20000], reuse_5k="5K 저장 채점행 재사용(입력/체크포인트 동일성 확인 뒤) — A: 69차 행의 r5k 열, B: r12 열",
                       sources=dict(real="rows_real69.jsonl 의 pred_box_display·65차 C 행 reader_input_sha256 로 복원(검출기 재추론 0)",
                                    val_neg="protected_crops69.npz·protected_cache69.json (재렌더 0)", judge="classify_v2(0.25·0.02·0.85·10..600) 고정"),
                       sets="Datumo 2,507·DC238 238(양성 207·함정 31)·보호 양성 280·음성 288",
                       rule="같은 팔의 10K·20K 가 5K 보다 실촬 정답 확정 증가·오확정 비증가·보호 양성 정답 비열화·보호 음성 오확정 비증가인지 보고",
                       classification="늦은 상승(미사용 합성·실촬 사람 크롭) / 미사용 합성만 / 실경로만 막힘 / 평평 — 넷을 가름. 단일 시드·20K 밖은 미확인, grokking·배포 우위 확정 금지"),
        gate=ctx["gate"], seal_gate=gate0, environment=dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None),
                                                             python=platform.python_version(), torch=torch.__version__),
        hash_bindings=bindings(), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(out / "prereg71.json", prereg)
    print("prereg", out / "prereg71.json", sha_file(out / "prereg71.json")[:16], flush=True)
    # ── 4) 학습 A → B ──
    arms = {}
    for arm in RUN:
        arms[arm] = run_arm(arm, S, dev, out / "ckpt", out / f"train_{arm}_aborted.json")
        write_json(out / f"train_{arm}.json", arms[arm])
    gate = dict(prefix_identity_A=(A not in arms or all(arms[A]["checkpoints"][str(s)]["reference"]["all_equal"] for s in REF[A])),
                prefix_identity_B=(B not in arms or all(arms[B]["checkpoints"][str(s)]["reference"]["all_equal"] for s in REF[B])),
                updates_full=all(a["updates"] == STEPS for a in arms.values()), ckpts_saved=all(str(c) in a["checkpoints"] for a in arms.values() for c in CKPTS),
                seal_gate_passed=True)
    gate["passed"] = bool(all(gate.values()))
    res = dict(scope="71차 — 기준 A(0%)·68차 계보 B(12.5%) 각 20,000 update 연속 학습", smoke=smoke, device=dev, gate=gate, arms=arms,
               prereg_sha256=sha_file(out / "prereg71.json"), hash_bindings=bindings(),
               seconds=dict(total=round(time.perf_counter() - t_start, 1),
                            setup=round(time.perf_counter() - t_start - sum(a["seconds"] for a in arms.values()), 1), **{f"train_{a}": x["seconds"] for a, x in arms.items()}))
    write_json(out / "train71.json", res)
    print(json.dumps(dict(gate=gate, per_arm={a: dict(updates=x["updates"], seconds=x["seconds"], transformed=x["exposures"].get("transformed_L", 0) + x["exposures"].get("transformed_R", 0),
                                                        ckpt={k: v["ckpt_sha256"][:12] for k, v in x["checkpoints"].items()}) for a, x in arms.items()},
                          seconds=res["seconds"], sha=sha_file(out / "train71.json")[:16]), ensure_ascii=False), flush=True)
    if not gate["passed"]:
        raise SystemExit("학습 뒤 관문 미통과 (train71.json)")


if __name__ == "__main__":
    main()
