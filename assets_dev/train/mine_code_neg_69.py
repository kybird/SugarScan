"""69차 AC#1 — 학습 전용 코드 음성 크롭 채굴·봉인 (2026-11-28).

검토자 발급 카드 "코드 크롭을 거절하도록 합성 리더를 학습한다"(2026-11-27 23:42) AC#1:
  - 기존 코드 음성 생성기(diagnose_selector_loss_ab.render_neg_group — 65~68차 보호 음성 288 을 만든 조리본)의 code 조리문을
    그대로 재사용하되 seed 는 학습 전용 새 영역("cb69-code:{k}")이다. 한 그룹의 세 변형(no_meter·off_lcd·code) 중 **code 종만**
    가져오고 나머지 두 프레임은 만들지도 쓰지도 않는다. 적격 크롭은 전부 기존 생성기 함수(render_neg_group)로 다시 돌려
    프레임·크롭 SHA 바이트 동치를 검증한다. 실촬·합성 보호 이미지는 음성 재료가 아니다.
  - 고정 C 검출기(65차 SEL_C_4000.pt)를 학습 장면당 정확히 한 번 돌려 A 식 top1 상자(car.predict_box — 평가 경로와 같은 함수)가
    기존 점수·면적 관문(GATE_SCORE 0.25·GATE_AREA 0.02)을 통과하면 그 상자의 실제 리더 입력 크롭(crop_loader_path 144×96)을 봉인한다.
    리더는 부르지 않는다 — 리더 출력은 채굴 기준이 아니다.
  - 보호집합(음성 288·val280·풀 크롭)과 seed·원본 프레임 SHA·입력(크롭) SHA 충돌을 검사한다. 서로 다른 적격 크롭이 128 개 미만이면
    필터·문턱을 바꾸지 않고 n 과 원인을 기록하고 비정상 종료한다(handoff).

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  mine_code_neg_69.py --out _diag/reader_codeblank69_20261127/seal [--n-scenes 1024] [--smoke]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_selector_loss_ab as dab
import diagnose_w_3seed as d3
import lcd_eval_60 as l60
import lcd_eval_62 as e62
import verify_path_contract_32 as vpc
from candidate_paths_smoke import GATE_AREA, GATE_SCORE, crop_loader_path, frame_tensor, set_deterministic

HERE = Path(__file__).resolve().parent
D69 = HERE / "_diag" / "reader_codeblank69_20261127"
D65 = HERE / "_diag" / "on_dedup65_20261127"
D68 = HERE / "_diag" / "reader_ratio68_20261127"
POOL = HERE / "_diag" / "scale_pool_20261123"
SEL_C = D65 / "train" / "ckpt" / "SEL_C_4000.pt"
NEG_SEED_BASE = "cb69-code"            # 학습 전용 새 seed 영역 — 보호 음성("selab-neg")과 문자열부터 다르다
N_SCENES = 1024
MIN_DISTINCT = 128                     # 카드 AC#1 의 최소 적격 크롭 수
NEG_KINDS = ("no_meter", "off_lcd", "code")
T0 = time.perf_counter()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gray_sha(g):
    """lcd_eval_60.build_negatives_lcd 의 gray_sha256 와 같은 식."""
    return hashlib.sha256(np.ascontiguousarray(g).tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


# ── 워커(반드시 .py 파일 안 — stdin 실행에서 mp.Pool 은 Windows spawn 이 걸린다) ──
def _code_scene(seed):
    """render_neg_group 의 code 조리문만 그대로(1 렌더) — 설정·RNG 소비 순서가 diagnose_selector_loss_ab.render_neg_group 의
    code 분기와 같다. 봉인 크롭은 전부 _group_code(기존 생성기 함수 그 자체)와 바이트 동치로 검증한다."""
    import cv2
    import synth_panel as synth
    cv2.setNumThreads(1)
    synth.STROKE_IDS = False
    old = synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng_c = random.Random(seed)
        cr = random.Random(f"{seed}:code")
        code_val = cr.randint(601, 999) if cr.random() < 0.7 else cr.randint(1, 9)
        s_code = synth.render_panel(code_val, rng_c, scene="device", screen_mode="code")
    finally:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old
    panel = s_code["panel"]
    gray = panel if panel.ndim == 2 else cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    q = np.asarray(s_code["glass_quad"], float)
    glass = [float(min(p[0] for p in q)), float(min(p[1] for p in q)), float(max(p[0] for p in q)), float(max(p[1] for p in q))]
    return dict(seed=seed, gray=np.ascontiguousarray(gray), glass=glass, code_value=int(code_val))


def _group_code(seed):
    """기존 코드 음성 생성기 그 자체(diagnose_selector_loss_ab.render_neg_group) — code 종 프레임만 돌려준다(검증용)."""
    import cv2
    cv2.setNumThreads(1)
    frames, info = dab.render_neg_group(seed)
    return dict(seed=seed, gray=np.ascontiguousarray(frames["code"]), code_value=int(info["code_value"]))


def _neg_shas(seed):
    """보호 음성 한 그룹을 다시 돌려 세 종 프레임의 SHA 만 돌려준다(충돌 검사용 — 프레임 자체는 내보내지 않는다)."""
    o = l60._neg_worker(seed)
    return dict(seed=seed, sha={k: gray_sha(g) for k, g in o["frames"].items()}, same_all=bool(all(o["same"].values())))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=D69 / "seal")
    ap.add_argument("--n-scenes", type=int, default=N_SCENES)
    ap.add_argument("--seed-base", default=NEG_SEED_BASE)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--smoke", action="store_true", help="8 장면만 — 정본 아님(최소 개수 관문은 건너뛴다)")
    args = ap.parse_args()
    out = args.out.resolve()
    if (out / "code_seal69.json").exists():
        raise SystemExit("code_seal69.json 이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    n = 8 if args.smoke else args.n_scenes
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()

    # ── 0) 고정 C 검출기·보호집합 참조(68차 정본 캐시) ──
    tr65 = json.loads((D65 / "train" / "train65.json").read_text(encoding="utf-8"))
    sel_sha = sha_file(SEL_C)
    assert sel_sha == tr65["arms"]["C"]["checkpoint_sha256"]["4000"], "C 검출기 체크포인트가 65차 기록과 다르다"
    sel = e62.load_b(SEL_C)
    pool_rows = json.loads((POOL / "pool.json").read_text(encoding="utf-8"))["rows"]
    cache68 = json.loads((D68 / "eval" / "protected_cache68.json").read_text(encoding="utf-8"))
    prot_seeds = [f"{dab.NEG_SEED_BASE}:{k}" for k in range(dab.NEG_GROUPS)]
    for kind in NEG_KINDS:
        assert [x["seed"] for x in cache68["neg"][kind]] == prot_seeds, ("68차 캐시 음성 seed 순서", kind)
    # ── 1) 보호 음성 288 프레임 SHA — 같은 함수로 다시 돌려 SHA 만 받는다(프레임은 입력·선택에 쓰지 않는다) ──
    with mp.Pool(args.workers) as mpp:
        prot = list(mpp.imap_unordered(_neg_shas, prot_seeds, chunksize=4))
    assert len(prot) == len(prot_seeds) and all(o["same_all"] for o in prot)
    prot_frame = {kind: {o["sha"][kind] for o in prot} for kind in NEG_KINDS}
    prot_frame_sha = {o["seed"]: o["sha"] for o in sorted(prot, key=lambda o: o["seed"])}
    # ── 2) 학습 전용 새 장면 생성 + 3) 고정 C 검출기(학습 장면당 한 번) — 프레임은 흘려 보내고 크롭만 남긴다 ──
    seeds = [f"{args.seed_base}:{k}" for k in range(n)]
    k_of = {s: k for k, s in enumerate(seeds)}
    rows, crop_of = [], {}
    t1 = time.perf_counter()
    with mp.Pool(args.workers) as mpp, torch.no_grad():
        for o in mpp.imap_unordered(_code_scene, seeds, chunksize=2):
            seed, k, g = o["seed"], k_of[o["seed"]], o["gray"]
            x, r, dx, dy = frame_tensor(g)
            obj, size = sel(x.unsqueeze(0).to(dev))
            p = car.predict_box(obj, size)                               # 평가 경로(e62.output)와 같은 A 식 top1
            orig = car.letterbox_to_original(p["lbx"], r, dx, dy)
            crop = crop_loader_path(g, orig)                            # 실제 리더 입력 경로
            score_ok, area_ok = bool(p["score"] >= GATE_SCORE), bool(p["fraction"] >= GATE_AREA)
            eligible = bool(score_ok and area_ok and crop is not None)
            reason = ("pass" if eligible else "no_crop" if (score_ok and area_ok)
                      else "score" if (not score_ok and area_ok) else "area" if score_ok else "score+area")
            cv = int(o["code_value"])
            gl = o["glass"]
            gl_lb = [gl[0] * r + dx, gl[1] * r + dy, gl[2] * r + dx, gl[3] * r + dy]
            cx, cy = (p["cell"][0] + .5) / p["grid"] * 416, (p["cell"][1] + .5) / p["grid"] * 416
            row = dict(k=k, seed=seed, code_value=cv, code_label3=f"{cv:03d}", frame_sha=gray_sha(g),
                       frame_hw=[int(g.shape[0]), int(g.shape[1])], score=float(p["score"]), fraction=float(p["fraction"]),
                       cell=list(p["cell"]), grid=p["grid"], box_orig=[float(v) for v in orig], box_letterbox=[float(v) for v in p["lbx"]],
                       score_pass=score_ok, area_pass=area_ok, crop_ok=crop is not None, gate_reason=reason,
                       crop_sha=(cs.tensor_sha(crop) if crop is not None else None), eligible=eligible,
                       glass_box_orig=[float(v) for v in gl], glass_box_letterbox=gl_lb,
                       iou_top1_glass=float(vpc.box_iou(orig, [float(v) for v in gl])),
                       top1_center_in_glass=bool(gl_lb[0] <= cx <= gl_lb[2] and gl_lb[1] <= cy <= gl_lb[3]))
            rows.append(row)
            if eligible:
                crop_of[seed] = crop
            del o
    t_render = time.perf_counter() - t1
    assert len(rows) == n and [row["k"] for row in sorted(rows, key=lambda x: x["k"])] == list(range(n))
    rows.sort(key=lambda x: x["k"])
    # ── 4) 적격 장면 전부를 기존 생성기 함수(render_neg_group)로 다시 돌려 프레임·크롭 SHA 바이트 동치 검증 ──
    row_by = {row["seed"]: row for row in rows}
    elig_seeds = [row["seed"] for row in rows if row["eligible"]]
    rerender_bad = []
    with mp.Pool(args.workers) as mpp:
        for o in mpp.imap_unordered(_group_code, elig_seeds, chunksize=2):
            row = row_by[o["seed"]]
            c2 = crop_loader_path(o["gray"], row["box_orig"])
            if (o["code_value"] != row["code_value"]) or gray_sha(o["gray"]) != row["frame_sha"] or c2 is None or cs.tensor_sha(c2) != row["crop_sha"]:
                rerender_bad.append(o["seed"])
            del o
    # ── 5) 충돌 검사(보호집합 대 seed·원본 프레임 SHA·입력 크롭 SHA) + 서로 다른 크롭 수 ──
    elig = [row for row in rows if row["eligible"]]
    sealed, seen = [], set()
    for row in elig:
        if row["crop_sha"] not in seen:
            seen.add(row["crop_sha"])
            sealed.append(row)
    by_split = lambda key, split: {r_[key] for r_ in pool_rows if r_["split"] == split}
    new_frame, new_crop = [row["frame_sha"] for row in rows], [row["crop_sha"] for row in sealed]
    collisions = dict(
        seed_vs_protected_neg=len(set(seeds) & set(prot_seeds)),
        seed_vs_pool=len(set(seeds) & {str(r_["seed"]) for r_ in pool_rows}),
        frame_vs_protected_neg=sum(s in set().union(*prot_frame.values()) for s in new_frame),
        frame_vs_val280_cache=sum(s in {v["frame_sha"] for v in cache68["val"].values()} for s in new_frame),
        frame_vs_pool_val=sum(s in by_split("gray_sha256", "val") for s in new_frame),
        frame_duplicates_within=sum(v - 1 for v in Counter(new_frame).values()),
        crop_vs_val280_cache=sum(s in {v["crop_sha"] for v in cache68["val"].values() if v["crop_sha"]} for s in new_crop),
        crop_vs_protected_neg_cache=sum(s in {x["crop_sha"] for kind in NEG_KINDS for x in cache68["neg"][kind] if x["crop_sha"]} for s in new_crop),
        crop_vs_pool_val=sum(s in by_split("crop_tensor_sha256", "val") for s in new_crop),
        crop_vs_pool_train_positive=sum(s in by_split("crop_tensor_sha256", "train") for s in new_crop),
    )
    gate = dict(
        detector_sha_ok=True, protected_rerender_identical=True,
        generator_identical=not rerender_bad,
        collisions_zero=all(v == 0 for v in collisions.values()),
        distinct_min_ok=bool(sealed) and (len(sealed) >= MIN_DISTINCT or args.smoke),
    )
    gate["passed"] = bool(all(gate.values()))
    # ── 6) 봉인 ──
    crops = np.stack([crop_of[row["seed"]] for row in sealed]).astype(np.float32) if sealed else np.zeros((0, 96, 144), np.float32)
    np.savez(out / "code_crops69.npz", crops=crops, crop_sha=np.array([row["crop_sha"] for row in sealed]),
             k=np.array([row["k"] for row in sealed], dtype=np.int64))
    q = lambda v, p_: (float(np.percentile(v, p_)) if len(v) else None)
    kind = lambda row: "d3" if row["code_value"] >= 100 else "d1"
    rec = dict(
        scope="69차 AC#1 — 학습 전용 코드 음성 크롭 채굴·봉인(리더 무관) — 코드 크롭을 거절하도록 합성 리더를 학습한다",
        smoke=bool(args.smoke), device=dev, gate=gate,
        rule=dict(
            generator="diagnose_selector_loss_ab.render_neg_group 의 code 조리문(1 렌더) — 65~68차 보호 음성 288 과 같은 조리본. 적격 장면 전부를 render_neg_group 으로 다시 돌려 프레임·크롭 SHA 바이트 동치 검증",
            variant="한 그룹의 세 변형 중 code 종(screen_mode='code')만 — no_meter·off_lcd 는 만들지도 쓰지도 않는다",
            seed_base=args.seed_base, n_scenes=n, seeds=f"{args.seed_base}:{{0..{n - 1}}}",
            code_value="cr=random.Random(f'{seed}:code'); 70% cr.randint(601,999) · 30% cr.randint(1,9) — 기존 생성기 그대로",
            detector=dict(path=str(SEL_C), sha256=sel_sha, passes="학습 장면당 정확히 1회 순전파"),
            candidate="car.predict_box — 평가 경로(lcd_eval_62.output)와 같은 A 식 top1 상자 1개",
            gates=dict(score=GATE_SCORE, area=GATE_AREA),
            crop="car.letterbox_to_original → crop_loader_path(144×96 float32) — 실제 리더 입력",
            reader="부르지 않았다 — 채굴 기준에 리더 출력이 없다",
            protected_excluded="음성 288·val280·모든 합성 보호집합은 입력과 선택에서 제외 — 보호 프레임은 SHA 대조용으로만 다시 돌렸다",
            min_distinct=MIN_DISTINCT,
        ),
        counts=dict(n_scenes=n, eligible=len(elig), distinct=len(sealed), duplicate_crops=len(elig) - len(sealed),
                    gate_reasons=dict(Counter(row["gate_reason"] for row in rows))),
        collisions=collisions, rerender_bad=rerender_bad,
        protected=dict(neg_seeds=prot_seeds, neg_frames=sum(len(v) for v in prot_frame.values()), neg_frame_sha=prot_frame_sha,
                       val280_frames=len(cache68["val"]), val280_crops=sum(1 for v in cache68["val"].values() if v["crop_sha"]),
                       neg_crops=sum(1 for kind_ in NEG_KINDS for x in cache68["neg"][kind_] if x["crop_sha"]),
                       pool=dict(train=len(by_split("crop_tensor_sha256", "train")), val=len(by_split("crop_tensor_sha256", "val")))),
        distributions=dict(
            code_kind_all=dict(Counter(kind(row) for row in rows)), code_kind_eligible=dict(Counter(kind(row) for row in elig)),
            score_all=dict(min=q([row["score"] for row in rows], 0), median=q([row["score"] for row in rows], 50), max=q([row["score"] for row in rows], 100)),
            score_eligible=dict(min=q([row["score"] for row in elig], 0), median=q([row["score"] for row in elig], 50), max=q([row["score"] for row in elig], 100)),
            fraction_eligible=dict(min=q([row["fraction"] for row in elig], 0), median=q([row["fraction"] for row in elig], 50), max=q([row["fraction"] for row in elig], 100)),
            top1_center_in_glass=dict(all=dict(Counter(str(row["top1_center_in_glass"]) for row in rows)),
                                      eligible=dict(Counter(str(row["top1_center_in_glass"]) for row in elig))),
            iou_top1_glass_eligible=dict(median=q([row["iou_top1_glass"] for row in elig], 50), ge_05=sum(row["iou_top1_glass"] >= .5 for row in elig)),
        ),
        sealed=[dict(k=row["k"], seed=row["seed"], crop_sha=row["crop_sha"], code_value=row["code_value"],
                     score=round(row["score"], 6), fraction=round(row["fraction"], 6)) for row in sealed],
        rows=rows,
        files=dict(crops_npz=str(out / "code_crops69.npz"), crops_npz_sha256=sha_file(out / "code_crops69.npz"), crops_shape=list(crops.shape)),
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), lcd_eval_60=sha_file(HERE / "lcd_eval_60.py"),
                           diagnose_selector_loss_ab=sha_file(HERE / "diagnose_selector_loss_ab.py"),
                           synth_panel=sha_file(HERE / "synth_panel.py"), candidate_paths_smoke=sha_file(HERE / "candidate_paths_smoke.py"),
                           compare_ab_real_path=sha_file(HERE / "compare_ab_real_path.py"), lcd_eval_62=sha_file(HERE / "lcd_eval_62.py"),
                           pool_json=sha_file(POOL / "pool.json"), protected_cache68=sha_file(D68 / "eval" / "protected_cache68.json"),
                           train65_json=sha_file(D65 / "train" / "train65.json")),
        environment=dict(python=platform.python_version(), torch=torch.__version__,
                         gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), workers=args.workers),
        seconds=dict(new_scenes_render_and_detector=round(t_render, 1), total=None),
    )
    rec["seconds"]["total"] = round(time.perf_counter() - T0, 1)
    write_json(out / "code_seal69.json", rec)
    print(json.dumps(dict(smoke=args.smoke, out=str(out), counts=rec["counts"], collisions=collisions, rerender_bad=len(rerender_bad),
                          gate=gate, seconds=rec["seconds"], seal_sha=sha_file(out / "code_seal69.json")[:16],
                          npz_sha=rec["files"]["crops_npz_sha256"][:16]), ensure_ascii=False), flush=True)
    if not gate["passed"]:
        raise SystemExit(f"채굴 관문 미통과 — n 과 원인을 기록했다(code_seal69.json). gate={ {k: v for k, v in gate.items() if v is not True} } reasons={rec['counts']['gate_reasons']}")


if __name__ == "__main__":
    main()
