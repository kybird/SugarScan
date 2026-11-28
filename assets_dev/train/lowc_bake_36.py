"""36차 2단계 — 저대비 신규 합성 원천 목표 생성 (2026-11-25).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 14:21 판정(원문):
"(다) 채택. 독립 저대비 train 35/val 4에 노출마다 새 잡음을 더해도 기기·값·광학 다양성은 늘지 않는다. 원천이 499장
생성돼도 40장만 인증되는 경로는 최종 r5k 풀 기준의 선택 편향이다. … 실행: 기존 train/val/실촬/보호 원천과 겹치지
않는 신규 합성 시드 목록을 먼저 고정. c_deg<0.40 후보를 목표 생성해서 OFF 상태에서 동일 기존 인증 및 실제 144×96
획/가독성 QA를 통과한 신규 원천을 train 160·synthetic val 64 정도 확보할 목표로 진행. 수요 분포(2/3자리·프로필·
극성·낮은 c_deg)와 성공·탈락 수를 보고. 인증 통과에 필요한 대비를 인위적으로 올리거나 기준을 조용히 완화하지
않는다. 수가 부족하면 이미 확인한 실현 분모로 양팔 실행 가능한지 기록하고, 적은 층은 결론 범위를 제한한다.
동일 장면·원래 crop·마스크·값의 OFF 및 기존 LOWC_GRAIN ON 생성. 선별은 OFF로 한 번만 해서 양팔에 동일 적용하고
ON에서 획이 진짜 가려진 행은 양팔 공통 별도 집계. ON은 기존 결정적 장면 잡음으로 고정해 노출별 잡음 변경과
혼합하지 않는다. 정상 대비와 위치·값·크롭 SHA의 대응은 이전 지시대로. 기기/시드 중복과 교차 split 검증. 대표 큐
≤12, 신규 낮은 대비·2자리·어려운 광학 포함."

이 파일은 계획 우선(35차 와 같은 방식): `--stage plan` 이 신규 시드·목표 c_deg·사전 등록 상수를 먼저 굳힌다.
시드 블록은 12자리 202636000000 부터다 — 11자리 20263600000 은 35차 재시도 시드(기본 20263500000 + 1,000,000)
와 겹쳐 쓸 수 없다(14:27 겹침 검사에서 확인).
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
import random
import re
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

import build_certified_pool as bcp
import certify_glyph_masks as cgm
import compare_ab_real_path as car
import synth_panel as synth
from candidate_paths_smoke import crop_loader_path

HERE = Path(__file__).resolve().parent
SEED_BASE, N = 202636000000, 6000          # 후보 6,000장 (자연 저대비의 인증 통과율 40/499 에 여유)
PLAN_SEED = 20263601                       # 목표 c_deg 를 뽑는 난수흐름
LOWC_LO, LOWC_HI, LOWC = 0.15, 0.40, 0.40  # 합성기 저대비 분지와 같은 구간(synth_panel.build_plan 과 동일)
BANDS = ((0.15, 0.25), (0.25, 0.30), (0.30, 0.35), (0.35, 0.40))
TARGET = dict(train=160, val=64)
SELECTION_SEED, SPLIT_SEED_36 = 20263602, 20263603   # 선별·분할용 난수흐름(생성과 분리)
EXISTING = dict(pool="_diag/scale_pool_20261123/pool.json",
                cert="_diag/glyph_mask_cert_device_scale_20261123/cert.json",
                frozen32="_diag/path_contract_32_final_20261123/frozen32.json",
                protected127="_diag/bn_stats_20261123/protected_val.json",
                pairs35_plan="_diag/pairs_35_20261125/plan.jsonl")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def band(c):
    return next(f"[{lo:.2f},{hi:.2f})" for lo, hi in BANDS if lo <= c < hi)


def existing_seeds():
    """기존에 쓰인 합성 시드 — 파일에서 읽은 집합과 소스의 10자리 이상 정수 리터럴."""
    load = lambda k: json.loads((HERE / EXISTING[k]).read_text(encoding="utf-8"))
    seeds = dict(pool_train_val={r["seed"] for r in load("pool")["rows"]},
                 cert={r["seed"] for r in load("cert")["rows"]},
                 frozen32={r["seed"] for r in load("frozen32")["rows"]},
                 protected127={r["seed"] for r in load("protected127")["rows"]},
                 held=set(car.HELD_SEEDS), pairs35_plan=set())
    for line in (HERE / EXISTING["pairs35_plan"]).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        seeds["pairs35_plan"] |= {row["seed_cut"], row["seed_norm"]}
    lits = set()
    for py in sorted(HERE.glob("*.py")):
        if py.name == Path(__file__).name:
            continue
        lits |= {int(m) for m in re.findall(r"(?<![\d.])(\d{10,12})(?![\d.])", py.read_text(encoding="utf-8", errors="ignore"))}
    return seeds, lits


def stage_plan(args, out):
    """신규 시드 목록·목표 c_deg 계획·사전 등록을 굳힌다. 생성은 이 뒤에만 한다."""
    seeds, lits = existing_seeds()
    new = set(range(SEED_BASE, SEED_BASE + N))
    overlap = {k: sorted(new & v) for k, v in seeds.items()}
    overlap["source_literals"] = sorted(new & lits)
    near = min((abs(s - SEED_BASE) for s in lits), default=None)
    assert not any(overlap.values()), ("신규 시드가 기존 시드와 겹친다", {k: v[:3] for k, v in overlap.items() if v})
    rng = random.Random(PLAN_SEED)
    rows = []
    for k in range(N):
        c = round(rng.uniform(LOWC_LO, LOWC_HI), 4)
        rows.append(dict(k=k, seed=SEED_BASE + k, c_deg=round(min(c, LOWC_HI - 1e-4), 4)))   # 반올림해 0.4000 이 되지 않게
    assert all(LOWC_LO <= r["c_deg"] < LOWC_HI for r in rows)
    (out / "plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    import build_certified_pool as bcp
    prereg = dict(
        scope="36차 2단계 사전 등록 — 생성 전에 굳힌 규칙과 상수", version=1,
        seed_base=SEED_BASE, n=N, plan_seed=PLAN_SEED, c_deg_range=[LOWC_LO, LOWC_HI], bands=[list(b) for b in BANDS], target=TARGET,
        certification=dict(min_sep=cgm.MIN_SEP, min_stroke_px=cgm.MIN_STROKE_PX, pad=cgm.PAD, scene="device",
                           rule="certify_glyph_masks.certify 를 코드 경로 그대로 돌린다(렌더 함수만 목표 c_deg 로 끼움). 문턱·식 변경 없음."),
        admission="인증 통과 + 훼손 획(kill/subtle) 없음 — build_certified_pool 의 풀 규칙과 같다. 보류 시드는 새 블록에 없다.",
        selection="admitted 중 (c_deg 밴드×자릿수) 층별 admitted 수에 비례해 224(train 160+val 64)를 배분(최대 나머지법)하고 "
                  "층 안에서 SELECTION_SEED 로 섞어 앞에서부터. admitted 이 224 미만이면 전부 쓰고 val 은 round(n×64/224).",
        selection_seed=SELECTION_SEED,
        split="선택된 신규 행 + 기존 풀 전체의 32×32 letterbox 썸네일(장별 표준화) 상관 ≥ NEAR_CORR 그룹. 기존 val(보호 127 포함)과 "
              "한 그룹인 신규 행은 val, 기존 train 과 한 그룹이면 train. 남은 신규 그룹은 자릿수×distractor family 층별 몫으로 "
              "val 이 64 가 되도록 SPLIT_SEED_36 으로 섞어 그룹 단위로 배정. 같은 그룹이 split 을 넘으면 중단. "
              "시드·회색·크롭 SHA 의 split 간 중복을 검증한다.",
        split_seed=SPLIT_SEED_36, near_corr=bcp.NEAR_CORR,
        on_hidden="ON(기존 결정적 장면 그레인) 144×96 크롭에 같은 인증 식을 적용해 어느 획이든 contrast_ambiguous(min_sep<30)·"
                  "stroke_lost(px<8) 인 행을 'ON 가려짐' 으로 양팔 공통 따로 센다(두 팔에서 빼지 않는다). ON 은 노출마다 바꾸지 않는다.",
        training="확장 풀(기존 1,865 + 신규)에서 cs.make_plan(train, 5000) — 샘플러·계획 시드·지터 시드·초기 시드·배치 8·학습률 0.002·"
                 "지터 슬롯 4 는 r5k 와 같다. 팔 A 는 모든 행 OFF, 팔 B 는 저대비 행(기존+신규)만 ON. 두 팔이 같은 계획·같은 슬롯·"
                 "같은 크롭 상자를 쓴다. 최종 5,000스텝을 실촬 전에 고정(선택 없음). r5k 는 참고 수치.",
        plan_sha256=sha_file(out / "plan.jsonl"),
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), certify_glyph_masks_sha256=sha_file(HERE / "certify_glyph_masks.py"),
                           synth_panel_sha256=sha_file(HERE / "synth_panel.py"), build_certified_pool_sha256=sha_file(HERE / "build_certified_pool.py")))
    write_json(out / "prereg_36.json", prereg)
    meta = dict(scope="36차 2단계 신규 저대비 후보 계획 — 시드·목표 c_deg (생성 전)", seed_base=SEED_BASE, n=N, plan_seed=PLAN_SEED,
                c_deg_range=[LOWC_LO, LOWC_HI], by_band=dict(Counter(band(r["c_deg"]) for r in rows)),
                seed_overlap=overlap, nearest_source_literal_distance=near,
                existing_counts={k: len(v) for k, v in seeds.items()} | dict(source_literals=len(lits)),
                existing_file_sha256={k: sha_file(HERE / p) for k, p in EXISTING.items()},
                prereg_sha256=sha_file(out / "prereg_36.json"), plan_sha256=sha_file(out / "plan.jsonl"))
    write_json(out / "plan_meta.json", meta)
    return meta


def stage_funnel(args, out):
    """기존 인증 기록의 시드를 다시 렌더해 저대비(c_deg<0.40) 장면의 행방을 장면 단위로 기록한다.
    Codex 14:21: "r3에서 c_deg<0.40 필터·장면 분모와 사유(획 수)를 분리해 확인" — 장면 수와 사유별 장면 수·획 수를 따로 낸다."""
    import lowc_grain_evidence_36 as ev
    cert = json.loads((args.cert / "cert.json").read_text(encoding="utf-8"))
    poolj = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))
    split = {r["seed"]: r["split"] for r in poolj["rows"]}
    damaged, held = set(poolj["ignored"]["damaged"]), set(poolj["ignored"]["held"])
    rows = []
    for k, row in enumerate(cert["rows"][: args.limit or None], 1):
        c = float(ev.render_pool_scene(row["seed"], False)["c_deg"])
        seed = row["seed"]
        st = (f"pool_{split[seed]}" if seed in split else "damaged_ignored" if seed in damaged
              else "held_ignored" if seed in held else "cert_failed")
        rows.append(dict(seed=seed, c_deg=round(c, 4), lowc=bool(c < LOWC), status=st, certified=bool(row["certified"]),
                         fail_reasons=list(row["fail_reasons"])))
        if k % 1000 == 0:
            print(f"funnel {k}", flush=True)
    (out / "funnel_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    bands = [f"[{lo:.2f},{hi:.2f})" for lo, hi in BANDS]
    low = [r for r in rows if r["lowc"]]
    failed = [r for r in low if r["status"] == "cert_failed"]
    res = dict(scope="저대비 합성 원천 깔때기 — 기존 인증 기록 전 시드 재렌더(장면 단위 기록)", n=len(rows),
               table=dict(sorted(Counter(f"{'lowc' if r['lowc'] else 'normal'}:{r['status']}" for r in rows).items())),
               lowc=dict(n=len(low), c_deg=dict(min=min(r["c_deg"] for r in low), median=sorted(r["c_deg"] for r in low)[len(low) // 2],
                                                 max=max(r["c_deg"] for r in low)),
                         status_by_band={b: dict(Counter(r["status"] for r in low if band(r["c_deg"]) == b)) for b in bands},
                         failed_scenes=len(failed),
                         failed_scene_reason_presence=dict(Counter(fr for r in failed for fr in set(r["fail_reasons"]))),
                         failed_reason_strokes=dict(Counter(fr for r in failed for fr in r["fail_reasons"])),
                         failed_scene_reason_sets=dict(Counter("+".join(sorted(set(r["fail_reasons"]))) or "none" for r in failed))),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), evidence_script_sha256=sha_file(HERE / "lowc_grain_evidence_36.py"),
                                  cert_json_sha256=sha_file(args.cert / "cert.json"), pool_json_sha256=sha_file(args.pool / "pool.json"),
                                  rows_sha256=sha_file(out / "funnel_rows.jsonl")))
    write_json(out / "funnel.json", res)
    print(json.dumps(res, ensure_ascii=False), flush=True)


# ── 생성·인증 ─────────────────────────────────────────────────────────────
def _worker_init():
    cv2.setNumThreads(1)


def render_forced(seed, c_deg, grain=False):
    """cgm.render_cert 와 같은 조리 + 목표 c_deg(trait). 2026-11-25 14:28 기존 저대비 39행에서
    c_deg 를 그 행 값으로 주면 자연 렌더와 회색 SHA 가 39/39 같았다. LOWC_GRAIN 은 호출 중에만 켠다."""
    synth.STROKE_IDS = True
    old = (synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY, synth.LOWC_GRAIN)
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        synth.LOWC_GRAIN = bool(grain)
        rng = random.Random(seed)
        return synth.render_panel(synth.sample_value(rng), rng, scene="device", trait=dict(c_deg=c_deg))
    finally:
        (synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY, synth.LOWC_GRAIN) = old
        synth.STROKE_IDS = False


def certify_forced(seed, c_deg, grain=False):
    """기존 인증(certify_glyph_masks.certify)을 코드 경로 그대로 태운다 — 렌더 함수만 잠시 끼운다.
    문턱(MIN_SEP·MIN_STROKE_PX·PAD)과 식은 그 소스의 것을 베끼지 않고 쓴다. 반환 (인증 기록, 렌더)."""
    keep = {}

    def patched(s, _c=c_deg, _g=grain):
        keep["o"] = render_forced(s, _c, _g)
        return keep["o"]

    real = cgm.render_cert
    cgm.render_cert = patched
    try:
        r = cgm.certify(seed)
    finally:
        cgm.render_cert = real
    r.pop("crop_u8", None)
    return r, keep["o"]


def certify_job(row):
    cv2.setNumThreads(1)
    r, o = certify_forced(row["seed"], row["c_deg"])
    return dict(k=row["k"], seed=row["seed"], c_deg_plan=row["c_deg"], c_deg=round(float(o["c_deg"]), 4), value=r["value"],
                digit_n=r["digit_n"], profile=o["profile"], family=o["distractor_family"], inverted=bool(o["inverted"]),
                certified=bool(r["certified"]), dimmed=bool(any(s.get("dimmed") for s in r["strokes"])),
                offghost_row=bool(r["offghost_row"]), fail_reasons=list(r["fail_reasons"]), min_sep=r["min_sep"], min_px=r["min_px"],
                stroke_n=r["stroke_n"], tensor_sha256=r["tensor_sha256"])


def selftest_existing(pool_dir):
    """강제 c_deg + 인증 경로가 기존 풀의 저대비 행을 재현하는지 — 크롭·회색 SHA 가 풀 기록과 같아야 한다."""
    import lowc_grain_evidence_36 as ev
    pool = json.loads((pool_dir / "pool.json").read_text(encoding="utf-8"))
    lowc = [r for r in pool["rows"] if r["c_deg"] < LOWC]
    ok = 0
    for row in lowc:
        r, o = certify_forced(row["seed"], row["c_deg"])
        ok += int(r["tensor_sha256"] == row["crop_tensor_sha256"] and r["certified"]
                  and ev.gray_sha(np.ascontiguousarray(o["panel"])) == row["gray_sha256"])
    return dict(rows=len(lowc), reproduced=ok)
def cstats(rows):
    """행 목록의 c_deg 요약 — 비어 있으면 빈 딕셔너리."""
    if not rows:
        return {}
    v = sorted(r["c_deg"] for r in rows)
    return dict(min=v[0], median=v[len(v) // 2], max=v[-1])


def stage_generate(args, out):
    """계획 행마다 OFF 로 렌더해 기존 인증을 그대로 돌린다. 선별은 여기서 한 번(OFF)만 한다."""
    import multiprocessing as mp
    plan = [json.loads(l) for l in (args.plan / "plan.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pre = json.loads((args.plan / "prereg_36.json").read_text(encoding="utf-8"))
    assert sha_file(args.plan / "plan.jsonl") == pre["plan_sha256"], "계획이 사전 등록과 다르다"
    assert sha_file(HERE / "certify_glyph_masks.py") == pre["hash_bindings"]["certify_glyph_masks_sha256"], "인증 소스가 사전 등록 뒤 바뀌었다"
    assert sha_file(HERE / "synth_panel.py") == pre["hash_bindings"]["synth_panel_sha256"], "합성기가 사전 등록 뒤 바뀌었다"
    assert (cgm.MIN_SEP, cgm.MIN_STROKE_PX, cgm.PAD) == tuple(pre["certification"][k] for k in ("min_sep", "min_stroke_px", "pad"))
    st = selftest_existing(args.pool)
    assert st["rows"] > 0 and st["reproduced"] == st["rows"], ("강제 c_deg 경로가 기존 저대비 행을 재현하지 못한다", st)
    print(f"selftest {st}", flush=True)
    rows = plan[: args.limit or None]
    t0 = time.perf_counter()
    res = []
    with mp.Pool(args.workers, initializer=_worker_init) as pool:
        for n, r in enumerate(pool.imap_unordered(certify_job, rows, chunksize=16), 1):
            res.append(r)
            if n % 500 == 0 or n == len(rows):
                print(f"certified {n}/{len(rows)} {round(time.perf_counter() - t0, 1)}s", flush=True)
    res.sort(key=lambda r: r["k"])
    for r in res:
        r["band"] = band(r["c_deg"])
        r["status"] = "admitted" if r["certified"] and not r["dimmed"] else "certified_damaged" if r["certified"] else "cert_failed"
    (out / "candidates.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res), encoding="utf-8")
    bands = [f"[{lo:.2f},{hi:.2f})" for lo, hi in BANDS]
    by = lambda rs, key: {str(k): dict(Counter(r["status"] for r in rs if r[key] == k)) for k in sorted({r[key] for r in rs}, key=str)}
    comp = lambda rs: dict(n=len(rs), c_deg=cstats(rs), by_band={b: sum(1 for r in rs if r["band"] == b) for b in bands},
                           by_digit_n=dict(Counter(str(r["digit_n"]) for r in rs)), by_inverted=dict(Counter(str(r["inverted"]) for r in rs)),
                           by_profile=dict(Counter(r["profile"] for r in rs)))
    adm = [r for r in res if r["status"] == "admitted"]
    failed = [r for r in res if r["status"] == "cert_failed"]
    summary = dict(scope="36차 2단계 — 신규 저대비 후보 생성·인증(OFF)", n=len(res), status=dict(Counter(r["status"] for r in res)),
                   by_band={b: dict(Counter(r["status"] for r in res if r["band"] == b)) for b in bands},
                   by_digit_n=by(res, "digit_n"), by_profile=by(res, "profile"), by_inverted=by(res, "inverted"),
                   admitted=comp(adm), certified_damaged=comp([r for r in res if r["status"] == "certified_damaged"]),
                   cert_failed=dict(comp(failed), scene_reason_presence=dict(Counter(fr for r in failed for fr in set(r["fail_reasons"]))),
                                    reason_strokes=dict(Counter(fr for r in failed for fr in r["fail_reasons"])),
                                    scene_reason_sets=dict(Counter("+".join(sorted(set(r["fail_reasons"]))) or "none" for r in failed))),
                   selftest=st, seconds=round(time.perf_counter() - t0, 1),
                   hash_bindings=dict(script_sha256=sha_file(Path(__file__)), plan_sha256=pre["plan_sha256"],
                                      candidates_sha256=sha_file(out / "candidates.jsonl")))
    write_json(out / "gen_summary.json", summary)
    print(json.dumps(dict(n=summary["n"], status=summary["status"], by_band=summary["by_band"], admitted_c_deg=summary["admitted"].get("c_deg"),
                          seconds=summary["seconds"]), ensure_ascii=False), flush=True)


# ── 선별·분할 v2 (Codex 2026-11-25 14:53) ────────────────────────────────
WIDE = "wide_unknown"


def proportional(counts, total):
    """층별 몫 — 비례(내림)+최대 나머지법. 층의 수를 넘기지 않는다."""
    n = sum(counts.values())
    take = {k: 0 for k in counts}
    if total <= 0 or n == 0:
        return take
    total = min(total, n)
    raw = {k: total * v / n for k, v in counts.items()}
    for k in counts:
        take[k] = min(int(raw[k]), counts[k])
    order = sorted(counts, key=lambda k: (-(raw[k] - int(raw[k])), str(k)))
    while sum(take.values()) < total:
        room = [k for k in order if take[k] < counts[k]]
        if not room:
            break
        for k in room:
            if sum(take.values()) >= total:
                break
            take[k] += 1
    assert sum(take.values()) == total, (take, total)
    return take


def norm_rows(a):
    """장별 표준화 썸네일 — bcp.near_groups 와 같은 정규화."""
    a = a - a.mean(axis=1, keepdims=True)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return a / n


class Anchored:
    """순차 앵커 합집합 — 노드 0..n-1 은 기존 행(앵커 = 그 행의 split), 신규 행은 하나씩 add 된다.
    직접 이웃이 속한 성분들의 앵커 split 합집합에 train 과 val 이 함께 있으면 그 신규 행은 붙이지 않는다."""

    def __init__(self, ex_split):
        self.parent = list(range(len(ex_split)))
        self.anchors = [{s} for s in ex_split]

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def add(self, neighbor_ids):
        """신규 노드를 붙인다. 반환 (붙였는가, 직접 이웃 성분들의 앵커 split 합집합)."""
        me = len(self.parent)
        roots = sorted({self.find(v) for v in neighbor_ids})
        union_anchors = set()
        for r in roots:
            union_anchors |= self.anchors[r]
        if "train" in union_anchors and "val" in union_anchors:
            return False, sorted(union_anchors)
        self.parent.append(me)
        self.anchors.append(union_anchors)
        for r in roots:
            self.parent[r] = me
            self.anchors[r] = set()
        return True, sorted(union_anchors)

    def anchor_of(self, x):
        return sorted(self.anchors[self.find(x)])

    def component_of(self, x):
        return self.find(x)


def chain_proof():
    """train(0)↔신규A↔신규B↔val(1) 사슬이 어느 순서로 추가해도 막히는지 — 기존 0·1 은 서로 이웃이 아니다."""
    out = {}
    for name, first, second in (("A_then_B", [0], [2, 1]), ("B_then_A", [1], [0, 2])):
        a = Anchored(["train", "val"])
        ok1, anc1 = a.add(first)
        ok2, anc2 = a.add(second)
        assert ok1 and not ok2, (name, ok1, ok2)
        out[name] = dict(first=dict(accepted=ok1, anchors=anc1), second=dict(accepted=ok2, anchors=anc2))
    a = Anchored(["train", "val"])
    assert a.add([0])[0] and a.add([1])[0] and a.component_of(2) != a.component_of(3)
    out["independent_new_ok"] = True
    return out


def thumb_job(row):
    """상관 계산용 32×32 썸네일만 굽는다 — bcp.bake 코드 경로(렌더만 목표 c_deg 로 끼움)."""
    cv2.setNumThreads(1)
    real = cgm.render_cert
    cgm.render_cert = lambda s, _c=row["c_deg_plan"]: render_forced(s, _c)
    try:
        return bcp.bake(row["seed"])["thumb"]
    finally:
        cgm.render_cert = real


def bake_job(row):
    """bcp.bake 를 코드 경로 그대로 태운다(렌더만 목표 c_deg 로 끼움) + 같은 상자의 ON 회색·크롭 + ON 상태 인증."""
    cv2.setNumThreads(1)
    real = cgm.render_cert
    cgm.render_cert = lambda s, _c=row["c_deg_plan"]: render_forced(s, _c)
    try:
        b = bcp.bake(row["seed"])
    finally:
        cgm.render_cert = real
    o = render_forced(row["seed"], row["c_deg_plan"], grain=True)
    assert o["label"] == b["label"] and bcp.quad_box(o["quad"]) == b["box"], ("OFF·ON 상자가 다르다", row["seed"])
    ids = [sid for entry in o["stroke_registry"] for sid in entry["ids"]]
    ys, xs = np.nonzero(np.isin(o["stroke_plane"], ids))
    assert np.array_equal(ys, b["ys"]) and np.array_equal(xs, b["xs"]), ("OFF·ON 획 좌표가 다르다", row["seed"])
    g_on = np.ascontiguousarray(o["panel"])
    r_on, _ = certify_forced(row["seed"], row["c_deg_plan"], grain=True)
    return dict(k=row["k"], b=b, g_on=g_on, c_on=crop_loader_path(g_on, b["box"]),
                on_reasons=[s["reason"] for s in r_on["strokes"] if s.get("reason")], on_min_sep=r_on["min_sep"], on_min_px=r_on["min_px"])


def cross_count(groups, splits):
    """같은 연결 성분 안에 split 이 둘 이상인 성분 수."""
    return sum(1 for c in sorted(set(groups.tolist())) if len({splits[m] for m in np.nonzero(groups == c)[0]}) > 1)


def stage_select(args, out):
    """선별 v2(밴드×자릿수 배분 → 프로필 선호) + 순차 앵커 합집합 분할(Codex 14:53). 확장 풀 조립은 build 단계다."""
    pre = json.loads((args.plan / "prereg_36.json").read_text(encoding="utf-8"))
    gen = json.loads((args.gen / "gen_summary.json").read_text(encoding="utf-8"))
    assert sha_file(args.gen / "candidates.jsonl") == gen["hash_bindings"]["candidates_sha256"], "후보 기록이 생성 요약과 다르다"
    assert gen["hash_bindings"]["plan_sha256"] == pre["plan_sha256"], "생성이 다른 계획으로 돌았다"
    target, val_goal, near = sum(pre["target"].values()), pre["target"]["val"], pre["near_corr"]
    t0 = time.perf_counter()
    write_json(out / "prereg_36_v2.json", dict(
        version=2, replaces="prereg_36.json 의 selection·split(v1 은 전량에서 가교로 중단)",
        selection="밴드×자릿수 층별 admitted 수에 비례한 배분(최대 나머지법)을 먼저 하고, 층 안에서는 wide_unknown 보다 적게 선택된 "
                  "프로필을 먼저, 그 안에서는 시드 순. 가교로 제외된 자리는 같은 층의 다음 후보로 채운다.",
        split="기존 풀만 먼저 같은 문턱에서 검사해 교차 0 확인. 신규를 순서대로 하나씩 추가하며 직접 이웃 성분의 앵커 split "
              "합집합에 train·val 이 함께 있으면 그 행만 제외. 앵커 없는 새 성분은 통째로 한 split(자릿수×family 층별 몫으로 "
              "val 목표). 최종 전체 그래프에서 간접 연결까지 교차 0 과 시드/gray/crop SHA 누수를 검증한다.",
        near_corr=near, target=pre["target"], selection_seed=pre["selection_seed"], split_seed=pre["split_seed"],
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), v1_prereg_sha256=sha_file(args.plan / "prereg_36.json"))))
    proof = chain_proof()
    cand = [json.loads(l) for l in (args.gen / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    admitted = sorted((r for r in cand if r["status"] == "admitted"), key=lambda r: r["seed"])[: args.limit or None]
    with mp.Pool(args.workers, initializer=_worker_init) as pool:
        thumbs = np.stack(pool.map(thumb_job, admitted, chunksize=8))
    z = np.load(args.pool / "pool_inputs.npz")
    ex_rows = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
    ex_thumbs, n_ex = z["thumbs"], len(ex_rows)
    ex_split = [r["split"] for r in ex_rows]
    ex_cross = cross_count(bcp.near_groups(ex_thumbs.reshape(n_ex, -1), near)[0], ex_split)      # ① 기존 풀만 먼저
    assert ex_cross == 0, ("기존 풀의 근접 그룹이 split 을 넘는다", ex_cross)
    strata = defaultdict(list)                                                                    # ② 선별
    for u, r in enumerate(admitted):
        strata[(r["band"], r["digit_n"])].append(u)
    quota = proportional({k: len(v) for k, v in strata.items()}, min(target, len(admitted)))
    nt = norm_rows(thumbs.reshape(len(admitted), -1))
    vecs, anc, accepted, excluded, counts, got = [norm_rows(ex_thumbs.reshape(n_ex, -1))], Anchored(ex_split), [], [], Counter(), {}
    for k in sorted(strata):                                                                      # ③ 하나씩 추가
        remaining, got[k] = list(strata[k]), 0
        while got[k] < quota[k] and remaining:
            fewer = [u for u in remaining if counts[admitted[u]["profile"]] < counts[WIDE]]
            u = (fewer or remaining)[0]
            remaining.remove(u)
            nb = [int(v) for v in np.nonzero(nt[u] @ np.vstack(vecs).T >= near)[0]]
            ok, anchors = anc.add(nb)
            if ok:
                accepted.append(u)
                got[k] += 1
                counts[admitted[u]["profile"]] += 1
                vecs.append(nt[u:u + 1])
            else:
                excluded.append(dict(seed=admitted[u]["seed"], stratum="|".join(map(str, k)), anchors=anchors))
    anchored = [anc.anchor_of(n_ex + j) for j in range(len(accepted))]
    assert all(len(a) <= 1 for a in anchored), "받아들인 신규 성분의 앵커가 둘 이상이다"
    split = [a[0] if a else "" for a in anchored]
    val_target = val_goal if len(accepted) == target else int(round(len(accepted) * val_goal / target))
    unanch = defaultdict(list)
    for j in range(len(accepted)):
        if not split[j]:
            unanch[anc.component_of(n_ex + j)].append(j)
    need = val_target - split.count("val")
    fam = defaultdict(list)
    for c, js in unanch.items():
        fam[(admitted[js[0]]["digit_n"], admitted[js[0]]["family"])].append(c)
    fq = proportional({k: sum(len(unanch[c]) for c in comps) for k, comps in fam.items()}, need)
    rng = random.Random(pre["split_seed"])
    for k in sorted(fam, key=str):
        comps = list(fam[k])
        rng.shuffle(comps)
        g_ = 0
        for c in comps:
            if g_ + len(unanch[c]) <= fq[k]:
                for j in unanch[c]:
                    split[j] = "val"
                g_ += len(unanch[c])
    split = [s or "train" for s in split]
    rows_c = [admitted[u] for u in accepted]
    with mp.Pool(args.workers, initializer=_worker_init) as pool:
        bakes = list(pool.imap(bake_job, rows_c, chunksize=4))
    assert [b["b"]["seed"] for b in bakes] == [r["seed"] for r in rows_c]
    all_thumbs = np.concatenate([ex_thumbs, np.stack([b["b"]["thumb"] for b in bakes])])          # ④ 전체 그래프 검증
    full_cross = cross_count(bcp.near_groups(all_thumbs.reshape(len(all_thumbs), -1), near)[0], ex_split + split)
    assert full_cross == 0, ("최종 전체 그래프에서 split 교차", full_cross)
    tsha = lambda t: hashlib.sha256(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes()).hexdigest()
    by_sha = dict(gray=defaultdict(set), crop=defaultdict(set))
    for r in ex_rows:
        by_sha["gray"][r["gray_sha256"]].add(r["split"])
        by_sha["crop"][r["crop_tensor_sha256"]].add(r["split"])
    rows, hidden = [], []
    for j, (b, sp, c) in enumerate(zip(bakes, split, rows_c)):
        gs, cp = hashlib.sha256(b["b"]["gray"].tobytes()).hexdigest(), tsha(b["b"]["crop"])
        by_sha["gray"][gs].add(sp)
        by_sha["crop"][cp].add(sp)
        if b["on_reasons"]:
            hidden.append(c["seed"])
        rows.append(dict(j=j, k=b["k"], seed=c["seed"], split=sp, value=c["value"], digit_n=c["digit_n"], c_deg=c["c_deg"],
                         band=c["band"], profile=c["profile"], family=c["family"], inverted=c["inverted"], min_sep=c["min_sep"],
                         min_px=c["min_px"], anchors=anchored[j], on_reasons=b["on_reasons"], on_min_sep=b["on_min_sep"],
                         on_min_px=b["on_min_px"], gray_sha256=gs, crop_tensor_sha256=cp, component=anc.component_of(n_ex + j),
                         box=b["b"]["box"], letterbox=dict(r=b["b"]["r"], dx=b["b"]["dx"], dy=b["b"]["dy"]), meta=b["b"]["meta"],
                         n_strokes=b["b"]["n_strokes"], stroke_px=len(b["b"]["ys"]), label=b["b"]["label"],
                         gray_hw=list(b["b"]["gray"].shape)))
    leak = dict(gray_cross_split=sum(1 for v in by_sha["gray"].values() if len(v) > 1),
                crop_cross_split=sum(1 for v in by_sha["crop"].values() if len(v) > 1),
                seed_dup_with_existing=sum(1 for c in rows_c if c["seed"] in {r["seed"] for r in ex_rows}))
    assert not any(leak.values()), ("시드·SHA 누수", leak)
    lens = [len(b["b"]["ys"]) for b in bakes]
    np.savez_compressed(out / "selected_off.npz", frames_u8=np.stack([b["b"]["lb"] for b in bakes]),
                        crops=np.stack([b["b"]["crop"] for b in bakes]), thumbs=np.stack([b["b"]["thumb"] for b in bakes]),
                        stroke_ys=np.concatenate([b["b"]["ys"] for b in bakes]), stroke_xs=np.concatenate([b["b"]["xs"] for b in bakes]),
                        stroke_offsets=np.asarray([0] + lens, np.int64).cumsum(),
                        **{f"g{j:04d}": b["b"]["gray"] for j, b in enumerate(bakes)})
    np.savez_compressed(out / "selected_on.npz", **{f"g{j:04d}": b["g_on"] for j, b in enumerate(bakes)},
                        **{f"c{j:04d}": b["c_on"] for j, b in enumerate(bakes)})
    res = dict(scope="36차 2단계 — 선별 v2·순차 앵커 합집합 분할", admitted=len(admitted), quota={"|".join(map(str, k)): v for k, v in quota.items()},
               got={"|".join(map(str, k)): v for k, v in got.items()}, accepted=len(rows), excluded=dict(n=len(excluded), rows=excluded),
               val_target=val_target, split=dict(Counter(split)), by_split_band={s: dict(Counter(r["band"] for r in rows if r["split"] == s)) for s in ("train", "val")},
               by_profile=dict(admitted=dict(Counter(r["profile"] for r in admitted)), accepted=dict(Counter(r["profile"] for r in rows)),
                               train=dict(Counter(r["profile"] for r in rows if r["split"] == "train")), val=dict(Counter(r["profile"] for r in rows if r["split"] == "val"))),
               by_inverted=dict(Counter(str(r["inverted"]) for r in rows)), by_digit_n=dict(Counter(str(r["digit_n"]) for r in rows)),
               by_split_inverted={s: dict(Counter(str(r["inverted"]) for r in rows if r["split"] == s)) for s in ("train", "val")},
               c_deg=dict(min=min(r["c_deg"] for r in rows), median=sorted(r["c_deg"] for r in rows)[len(rows) // 2], max=max(r["c_deg"] for r in rows)),
               checks=dict(existing_pool_cross=ex_cross, full_graph_cross=full_cross, leak=leak, chain_proof=proof),
               on_hidden=dict(n=len(hidden), seeds=hidden, reason_sets=dict(Counter("+".join(sorted(set(r["on_reasons"]))) for r in rows if r["on_reasons"]))),
               seconds=round(time.perf_counter() - t0, 1), rows=rows,
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), candidates_sha256=gen["hash_bindings"]["candidates_sha256"],
                                  selected_off_sha256=sha_file(out / "selected_off.npz"), selected_on_sha256=sha_file(out / "selected_on.npz")))
    write_json(out / "selection.json", res)
    print(json.dumps(dict(admitted=res["admitted"], accepted=res["accepted"], excluded=len(excluded), split=res["split"], val_target=val_target,
                          by_split_band=res["by_split_band"], by_profile_accepted=res["by_profile"]["accepted"], checks=res["checks"],
                          on_hidden_n=res["on_hidden"]["n"], seconds=res["seconds"]), ensure_ascii=False), flush=True)


# ── 확장 풀 조립 ──────────────────────────────────────────────────────────
def read_npz(path):
    """npz 를 멤버별로 한 번씩만 읽는다 — NpzFile[key] 는 접근할 때마다 아카이브를 다시 푼다."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in sorted(zf.namelist(), key=lambda s: (len(s), s)):
            with zf.open(name) as f:
                out[name[:-4]] = np.lib.format.read_array(f)
    return out


def gray_sha(g):
    return hashlib.sha256(np.ascontiguousarray(g).tobytes()).hexdigest()


def tsha(t):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes()).hexdigest()


def dup_by_split(rows, key):
    """같은 SHA 가 둘 이상 split 에 나타나는 수 / 두 번 이상 나타나는 수."""
    by = defaultdict(set)
    cnt = Counter()
    for r in rows:
        by[r[key]].add(r["split"])
        cnt[r[key]] += 1
    return dict(cross_split=sum(1 for v in by.values() if len(v) > 1), duplicated=sum(1 for v in cnt.values() if v > 1))


def stage_build(args, out):
    """확장 풀 — 기존 1,865 행의 배열·기록을 그대로 두고 선택된 신규 행을 뒤에 붙인다. 기존 풀 파일은 읽기만 한다.
    ON 입력(저대비 행만)은 별도 파일에 둔다 — 팔 A 는 이 풀 그대로, 팔 B 는 ON 파일을 덮어써 쓴다."""
    import compare_scale_2k as cs
    import lowc_grain_evidence_36 as ev
    sel = json.loads((args.sel / "selection.json").read_text(encoding="utf-8"))
    hb = sel["hash_bindings"]
    assert sha_file(args.sel / "selected_off.npz") == hb["selected_off_sha256"] and sha_file(args.sel / "selected_on.npz") == hb["selected_on_sha256"], "select 산출이 기록과 다르다"
    evd = args.ev.resolve()
    evj = json.loads((evd / "evidence.json").read_text(encoding="utf-8"))
    assert sha_file(evd / "lowc_on.npz") == evj["hash_bindings"]["lowc_on_npz_sha256"], "1단계 ON 파일이 기록과 다르다"
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))["hash_bindings"]
    pool_dir = args.pool.resolve()
    gate = dict(pool_files_ok=all(sha_file(pool_dir / n) == prev[k] for n, k in (("pool.json", "pool_json_sha256"), ("pool_inputs.npz", "pool_inputs_sha256"), ("pool_grays.npz", "pool_grays_sha256"))))
    assert gate["pool_files_ok"], "기존 풀 파일이 r5k 기록과 다르다"
    t0 = time.perf_counter()
    ex_meta = json.loads((pool_dir / "pool.json").read_text(encoding="utf-8"))
    ex_rows = ex_meta["rows"]
    n_ex = len(ex_rows)
    ex_in, ex_gray = read_npz(pool_dir / "pool_inputs.npz"), read_npz(pool_dir / "pool_grays.npz")
    off, on, ex_on = read_npz(args.sel / "selected_off.npz"), read_npz(args.sel / "selected_on.npz"), read_npz(evd / "lowc_on.npz")
    n_new = len(sel["rows"])
    assert ex_in["frames_u8"].shape[0] == n_ex == len(ex_in["stroke_offsets"]) - 1 == len(ex_gray) and off["frames_u8"].shape[0] == n_new
    assert all(ex_in[k].shape[0] == n_ex for k in ("crops", "thumbs")) and off["crops"].shape[0] == n_new
    lowc_ex = [r for r in ex_rows if r["c_deg"] < LOWC]
    assert set(ex_on) == {f"{p}{r['i']}" for r in lowc_ex for p in "gc"}, "1단계 ON 파일의 키가 기존 저대비 행과 다르다"
    # 기존 저대비 39행: ON 상태를 같은 인증 식으로 재고 가려짐을 새 행과 같은 기준으로 적는다
    ex_on_info = {}
    for r in lowc_ex:
        g_on = np.ascontiguousarray(ex_on[f"g{r['i']}"])
        c_on = ex_on[f"c{r['i']}"]
        assert tsha(c_on) != r["crop_tensor_sha256"] and gray_sha(g_on) != r["gray_sha256"]
        assert tsha(crop_loader_path(g_on, r["gt_box_orig"])) == tsha(c_on), ("1단계 ON 크롭이 상자에서 재현되지 않는다", r["i"])
        r_on, o = certify_forced(r["seed"], r["c_deg"], grain=True)
        ids = [sid for entry in o["stroke_registry"] for sid in entry["ids"]]
        ex_on_info[r["i"]] = dict(crop_tensor_sha256_on=tsha(c_on), gray_sha256_on=gray_sha(g_on),
                                  on_reasons=[s["reason"] for s in r_on["strokes"] if s.get("reason")], on_min_sep=r_on["min_sep"])
    import torch
    rows = [dict(r, new36=False, **ex_on_info.get(r["i"], {})) for r in ex_rows]
    for r in rows:
        r.setdefault("on_reasons", [])
        r["on_hidden"] = bool(r["on_reasons"])
        if r["c_deg"] < LOWC:
            r.setdefault("band", band(r["c_deg"]))
    train_values = {r["value"] for r in sel["rows"] if r["split"] == "train"} | {r["value"] for r in ex_rows if r["split"] == "train"}
    for j, c in enumerate(sel["rows"]):
        i, b = n_ex + j, c["box"]
        lb, ys_, xs_ = off["frames_u8"][j], off["stroke_ys"][off["stroke_offsets"][j]:off["stroke_offsets"][j + 1]], off["stroke_xs"][off["stroke_offsets"][j]:off["stroke_offsets"][j + 1]]
        assert tsha(off["crops"][j]) == c["crop_tensor_sha256"] and gray_sha(off[f"g{j:04d}"]) == c["gray_sha256"]
        rows.append(dict(
            i=i, seed=c["seed"], value=c["value"], digit_n=c["digit_n"], min_sep=c["min_sep"], stroke_px=c["stroke_px"], n_strokes=c["n_strokes"],
            gt_box_orig=b, gt_box_letterbox=[b[0] * c["letterbox"]["r"] + c["letterbox"]["dx"], b[1] * c["letterbox"]["r"] + c["letterbox"]["dy"],
                                              b[2] * c["letterbox"]["r"] + c["letterbox"]["dx"], b[3] * c["letterbox"]["r"] + c["letterbox"]["dy"]],
            letterbox=c["letterbox"], gray_hw=c["gray_hw"], frozen=False, protected127=False, **c["meta"],
            gray_sha256=c["gray_sha256"], frame_u8_sha256=gray_sha(lb),
            frame_tensor_sha256=tsha(torch.from_numpy(np.ascontiguousarray(lb)).float().div(255).numpy()),
            crop_tensor_sha256=c["crop_tensor_sha256"], stroke_coords_sha256=hashlib.sha256(ys_.astype(np.int32).tobytes() + xs_.astype(np.int32).tobytes()).hexdigest(),
            split=c["split"], near_group=None, component=c["component"], value_seen_in_train=c["value"] in train_values if c["split"] == "val" else None,
            new36=True, band=c["band"], crop_tensor_sha256_on=tsha(on[f"c{j:04d}"]), gray_sha256_on=gray_sha(on[f"g{j:04d}"]),
            on_reasons=c["on_reasons"], on_hidden=bool(c["on_reasons"]), on_min_sep=c["on_min_sep"], on_min_px=c["on_min_px"]))
    lens = np.diff(off["stroke_offsets"])
    np.savez_compressed(out / "pool_inputs.npz", frames_u8=np.concatenate([ex_in["frames_u8"], off["frames_u8"]]),
                        crops=np.concatenate([ex_in["crops"], off["crops"]]), thumbs=np.concatenate([ex_in["thumbs"], off["thumbs"]]),
                        stroke_ys=np.concatenate([ex_in["stroke_ys"], off["stroke_ys"]]), stroke_xs=np.concatenate([ex_in["stroke_xs"], off["stroke_xs"]]),
                        stroke_offsets=np.concatenate([ex_in["stroke_offsets"], ex_in["stroke_offsets"][-1] + off["stroke_offsets"][1:]]).astype(np.int64))
    grays = {f"g{i:04d}": ex_gray[f"g{i:04d}"] for i in range(n_ex)}
    grays.update({f"g{n_ex + j:04d}": off[f"g{j:04d}"] for j in range(n_new)})
    np.savez_compressed(out / "pool_grays.npz", **grays)
    lowc_rows = [r for r in rows if r["c_deg"] < LOWC]
    on_gray = {f"g{r['i']:04d}": (ex_on[f"g{r['i']}"] if not r["new36"] else on[f"g{r['i'] - n_ex:04d}"]) for r in lowc_rows}
    on_crop = {f"c{r['i']:04d}": (ex_on[f"c{r['i']}"] if not r["new36"] else on[f"c{r['i'] - n_ex:04d}"]) for r in lowc_rows}
    np.savez_compressed(out / "pool_on_lowc.npz", **on_gray, **on_crop)
    # ── 검증 ──
    ver = dict(existing_rows_unchanged=all(tsha(ex_in["crops"][i]) == ex_rows[i]["crop_tensor_sha256"] and gray_sha(ex_gray[f"g{i:04d}"]) == ex_rows[i]["gray_sha256"]
                                            and gray_sha(ex_in["frames_u8"][i]) == ex_rows[i]["frame_u8_sha256"] for i in range(n_ex)),
               on_gray_differs=all(r["gray_sha256_on"] != r["gray_sha256"] for r in lowc_rows),
               on_crop_differs=all(r["crop_tensor_sha256_on"] != r["crop_tensor_sha256"] for r in lowc_rows),
               normal_rows_have_no_on=all("crop_tensor_sha256_on" not in r for r in rows if r["c_deg"] >= LOWC),
               seed_dup=len(rows) - len({r["seed"] for r in rows}),
               gray=dup_by_split(rows, "gray_sha256"), crop=dup_by_split(rows, "crop_tensor_sha256"))
    assert all(v is True for k, v in ver.items() if k.endswith(("unchanged", "differs", "no_on"))) and ver["seed_dup"] == 0 and ver["gray"]["cross_split"] == 0 and ver["crop"]["cross_split"] == 0, ver
    tr = [r["i"] for r in rows if r["split"] == "train"]
    va = [r["i"] for r in rows if r["split"] == "val"]
    plan = cs.make_plan(tr, 5000)
    expo = Counter()
    for batch in plan:
        for slot, i in enumerate(batch):
            if rows[i]["c_deg"] < LOWC:
                expo["gt_slot" if slot < cs.BATCH - cs.JIT_SLOTS else "jitter_slot"] += 1
    lc = lambda rs, f: int(sum(1 for r in rs if f(r)))
    lowc_train = [r for r in rows if r["split"] == "train" and r["c_deg"] < LOWC]
    summary = dict(
        scope="36차 확장 풀 — 기존 1,865 행 + 신규 저대비 224 행(선별 v2·순차 앵커 합집합 분할)", counts=dict(pool=len(rows), train=len(tr), val=len(va)),
        lowc=dict(train=len(lowc_train), train_new=sum(r["new36"] for r in lowc_train), train_existing=sum(not r["new36"] for r in lowc_train),
                  val=lc([r for r in rows if r["split"] == "val"], lambda r: r["c_deg"] < LOWC),
                  all=len(lowc_rows), normal=len(rows) - len(lowc_rows), train_share=round(len(lowc_train) / len(tr), 4),
                  exposures_per_arm=dict(steps=len(plan), batch=cs.BATCH, total=len(plan) * cs.BATCH, **expo, lowc_total=sum(expo.values()),
                                         lowc_share=round(sum(expo.values()) / (len(plan) * cs.BATCH), 4)),
                  by_split_band={s: dict(Counter(r["band"] for r in lowc_rows if r["split"] == s)) for s in ("train", "val")},
                  by_split_profile={s: dict(Counter(r["profile"] for r in lowc_rows if r["split"] == s)) for s in ("train", "val")},
                  by_split_inverted={s: dict(Counter(str(r["inverted"]) for r in lowc_rows if r["split"] == s)) for s in ("train", "val")},
                  by_split_digit={s: dict(Counter(str(r["digit_n"]) for r in lowc_rows if r["split"] == s)) for s in ("train", "val")},
                  c_deg=dict(min=min(r["c_deg"] for r in lowc_rows), median=sorted(r["c_deg"] for r in lowc_rows)[len(lowc_rows) // 2], max=max(r["c_deg"] for r in lowc_rows)),
                  on_hidden=dict(n=lc(lowc_rows, lambda r: r["on_hidden"]), by_split={s: lc([r for r in lowc_rows if r["split"] == s], lambda r: r["on_hidden"]) for s in ("train", "val")},
                                 reason_sets=dict(Counter("+".join(sorted(set(r["on_reasons"]))) for r in lowc_rows if r["on_reasons"])))),
        plan_sha256=hashlib.sha256(json.dumps(plan).encode()).hexdigest(), verification=ver, seconds=None,
        ignored=ex_meta.get("ignored"))
    # ── 대표 큐 ≤12: 신규 저대비 중 가장 낮은 c_deg 2·2자리 2·가장 어려운 광학(최저 마진) 2, 나머지는 시드 순 ──
    from types import SimpleNamespace
    new_rows = [r for r in lowc_rows if r["new36"]]
    pick = []

    def take(rs, n, key):
        for r in sorted((x for x in rs if x not in pick), key=key)[:n]:
            pick.append(r)
    take(new_rows, 2, lambda r: r["c_deg"])
    take([r for r in new_rows if r["digit_n"] == 2], 2, lambda r: r["seed"])
    take(new_rows, 2, lambda r: r["min_sep"])
    take(new_rows, 6, lambda r: r["seed"])
    queue = ev.make_queue(out, SimpleNamespace(gray=lambda i: grays[f"g{i:04d}"], rows=rows),
                          [dict(kind="new_lowc", i=r["i"], c_off=off["crops"][r["i"] - n_ex], c_on=on_crop[f"c{r['i']:04d}"], decode_off=None, decode_on=None)
                           for r in pick[:12]])
    summary["queue"] = queue
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    summary["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), selection_json_sha256=sha_file(args.sel / "selection.json"),
                                    stage1_lowc_on_npz_sha256=sha_file(evd / "lowc_on.npz"),
                                    orig_pool_json_sha256=sha_file(pool_dir / "pool.json"), orig_pool_inputs_sha256=sha_file(pool_dir / "pool_inputs.npz"),
                                    orig_pool_grays_sha256=sha_file(pool_dir / "pool_grays.npz"),
                                    pool_inputs_sha256=sha_file(out / "pool_inputs.npz"), pool_grays_sha256=sha_file(out / "pool_grays.npz"),
                                    pool_on_lowc_sha256=sha_file(out / "pool_on_lowc.npz"))
    write_json(out / "pool.json", dict(summary=summary, ignored=ex_meta.get("ignored", {}), rows=rows))
    print(json.dumps(dict(counts=summary["counts"], lowc={k: v for k, v in summary["lowc"].items() if k in ("train", "train_new", "val", "all", "normal", "train_share", "exposures_per_arm", "on_hidden")},
                          verification=ver, queue=queue["n"], seconds=summary["seconds"], pool_json_sha256=sha_file(out / "pool.json")), ensure_ascii=False), flush=True)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=("plan", "funnel", "generate", "select", "build"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cert", type=Path, help="--stage funnel: 인증 기록 폴더(cert.json)")
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123", help="기존 풀 폴더")
    ap.add_argument("--plan", type=Path, help="--stage generate/select: 계획 폴더(plan.jsonl·prereg_36.json)")
    ap.add_argument("--gen", type=Path, help="--stage select: 생성 폴더(candidates.jsonl·gen_summary.json)")
    ap.add_argument("--sel", type=Path, help="--stage build: select 폴더(selection.json·selected_*.npz)")
    ap.add_argument("--ev", type=Path, help="--stage build: 1단계 증거 폴더(evidence.json·lowc_on.npz)")
    ap.add_argument("--run", type=Path, default=HERE / "_diag" / "scale_2k_20261123", help="9차 2K 실행(scale_2k.json)")
    ap.add_argument("--workers", type=int, default=max(1, min(12, (mp.cpu_count() or 2) - 4)))
    ap.add_argument("--limit", type=int, default=0, help="연기 검사 — 앞 N행만")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    if args.stage == "funnel":
        stage_funnel(args, out)
        return
    for p in ("pool", "plan", "gen", "sel", "ev", "run"):
        if getattr(args, p) is not None:
            setattr(args, p, getattr(args, p).resolve())
    if args.stage == "generate":
        stage_generate(args, out)
        return
    if args.stage == "select":
        stage_select(args, out)
        return
    if args.stage == "build":
        stage_build(args, out)
        return
    meta = stage_plan(args, out)
    meta["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "plan_meta.json", meta)
    print(json.dumps(dict(seed_base=SEED_BASE, n=N, by_band=meta["by_band"], overlap={k: len(v) for k, v in meta["seed_overlap"].items()},
                          nearest_literal_distance=meta["nearest_source_literal_distance"], existing_counts=meta["existing_counts"],
                          plan_sha256=sha_file(out / "plan.jsonl"), seconds=meta["seconds"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
