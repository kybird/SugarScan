"""35차 QA — 생성된 쌍의 재검사·층별 집계·누수 검사·val 배치 변수 분포와 단일 변수 AUC·34차 대비 전/후·대표 큐
(2026-11-25, 학습 없음).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 09:23 판정 중 QA 문단(원문):
"사용하지 않은 원천·불일치값·층별 실패 수를 표로 낸다. 두 split 각각 양 클래스의 저대비, 30–<45°, ≥45°를 목표
생성·분리 집계. … 34차 임의 crop에 남아 있는 바이어스와 새 데이터의 분포를 전/후로 보고. 폭·높이·중심·확대
클립량·LCD 면적·보조문자량 등 화면 내용 배치 변수의 val 쌍별 분포를 비교하고, 학습 없이 각 단일 변수로 어느
쪽이 절단인지 고르는 AUC 방향 대칭(max(AUC,1−AUC), 동점 0.5)과 0.60 초과를 표시한다. 면적은 A 픽셀 크기를
프레임 면적으로 정규화. label mask 기반 정답 기하·seed·파일명은 이 검사에서도 분류 단서로 쓰지 않는다.
검증에서 매칭 규칙/문턱 재조정 금지. 혼합 프로필·극성·저대비·각도·고각도 실패와 미복구 대표 큐 최대 24판."

이 파일은 아무 것도 매칭하지 않는다 — build_pairs_35.py 가 남긴 plan.jsonl·prereg_35.json·
pairs_<split>.jsonl 을 읽고, 모든 쌍을 다시 렌더해 저장 SHA·픽셀 범위·획 조건을 확인하고, 세기만 한다.

AUC(방향 대칭): Mann–Whitney U 를 평균 순위(동점 처리)로 계산해 n1·n2 로 나눈다. 두 클래스가 완전히 겹치면
0.5, 한 클래스가 항상 크면 1.0. max(AUC, 1−AUC) 로 방향을 없애고 0.60 초과를 표시한다.
34차(전)는 _diag/pairs_34_20261125 의 main 쌍을 같은 함수로 다시 렌더해 같은 변수로 잰다.
분류 단서로 쓰는 변수는 뷰의 상자·픽셀 범위·유리 쿼드·보조 줄 기하에서 온 것뿐이다 — 숫자 라벨의 슬롯
bbox·획 픽셀, seed, 파일 이름은 변수에 넣지 않는다.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

import pilot_two_view_v3_32 as v3
import pilot_two_view_xexp_33 as p33
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CROP_H, CROP_W, crop_loader_path, crop_pixel_range
import build_pairs_35 as b

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "val")
AUC_FLAG = 0.60
QUEUE_OK, QUEUE_STRESS, ZOOM = 18, 6, 4
VARS = [("aw", "A 폭/프레임 폭"), ("ah", "A 높이/프레임 높이"), ("cx", "A 중심 x/프레임 폭"), ("cy", "A 중심 y/프레임 높이"),
        ("area_rel", "A 면적/프레임 면적"), ("b75_contact_n", "B75 프레임 접촉 변 수"), ("b75_clip", "B75 클립량/(W+H)"),
        ("b50_contact_n", "B50 프레임 접촉 변 수"), ("b50_clip", "B50 클립량/(W+H)"), ("lcd_a", "A 안 LCD 면적 비율"),
        ("lcd_b75", "B75 안 LCD 면적 비율"), ("aux_a", "A 안 보조 텍스트 비율"), ("aux_b75", "B75 안 보조 텍스트 비율"),
        ("a_time", "A 안 시간 줄 유무"), ("a_date", "A 안 날짜 줄 유무"), ("a_unit", "A 안 단위 유무"),
        ("b_time", "B75 안 시간 줄 유무"), ("b_date", "B75 안 날짜 줄 유무"), ("b_unit", "B75 안 단위 유무")]
STRESS_ORDER = [("middle_digit_sliced_both_sides", ">=45"), ("middle_digit_sliced_both_sides", "30-45"),
                ("middle_digit_sliced_both_sides", "<30"), ("b75_incomplete", ""), ("unmatched_layout", ""),
                ("no_normal_candidate", ""), ("band_out_of_frame_cut", ""), ("cut_no_valid_view", ""), ("cut_stratum_miss", "")]


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hkey(text):
    return hashlib.sha256(text.encode()).hexdigest()


def beat(path, text):
    if path is not None:
        with path.open("a", encoding="utf-8") as h:
            h.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} 35ch QA: {text}\n")


# ── 변수·분포·AUC ───────────────────────────────────────────────────────
def vars_of(v):
    """뷰 기록 한 개 → 화면 내용 배치 변수."""
    return dict(aw=v["aw"], ah=v["ah"], cx=v["cx"], cy=v["cy"], area_rel=v["area_rel"],
                b75_contact_n=len(v["b75"]["contact"]), b75_clip=v["b75"]["clip_norm"],
                b50_contact_n=len(v["b50"]["contact"]), b50_clip=v["b50"]["clip_norm"],
                lcd_a=v["lcd"], lcd_b75=v["b75"]["lcd"], aux_a=v["aux_frac"], aux_b75=v["b75"]["aux_frac"],
                a_time=int(v["aux"]["time"]), a_date=int(v["aux"]["date"]), a_unit=int(v["aux"]["unit"]),
                b_time=int(v["b75"]["aux"]["time"]), b_date=int(v["b75"]["aux"]["date"]), b_unit=int(v["b75"]["aux"]["unit"]))


def dist(vals):
    vals = [float(v) for v in vals]
    if not vals:
        return dict(n=0)
    q = np.percentile(vals, [10, 25, 50, 75, 90])
    return dict(n=len(vals), min=round(min(vals), 4), p10=round(float(q[0]), 4), p25=round(float(q[1]), 4),
                median=round(float(q[2]), 4), p75=round(float(q[3]), 4), p90=round(float(q[4]), 4), max=round(max(vals), 4))


def auc_sym(x, y):
    """절단 클래스 값 x, 정상 클래스 값 y → (AUC, 방향 대칭값). 동점은 평균 순위로 0.5 취급."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(x) == 0 or len(y) == 0:
        return None, None
    allv = np.concatenate([x, y])
    order = np.argsort(allv, kind="mergesort")
    ranks, sv, i = np.empty(len(allv)), allv[order], 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1            # 동점 구간은 평균 순위
        i = j + 1
    u = ranks[: len(x)].sum() - len(x) * (len(x) + 1) / 2
    auc = float(u / (len(x) * len(y)))
    return round(auc, 4), round(max(auc, 1 - auc), 4)


def self_test():
    """AUC 의 작은 단위 증명."""
    assert auc_sym([1, 2, 3, 4], [5, 6, 7, 8]) == (0.0, 1.0)        # 정상이 항상 크면 AUC 0 → 방향 대칭 1.0
    assert auc_sym([5, 6, 7, 8], [1, 2, 3, 4]) == (1.0, 1.0)
    assert auc_sym([1, 2], [1, 2]) == (0.5, 0.5)                      # 같은 값들 → 0.5
    assert auc_sym([1, 1, 1], [1, 1]) == (0.5, 0.5)                    # 전부 동점 → 0.5
    assert auc_sym([1, 2, 3, 10, 11, 12], [4, 5, 6]) == (0.5, 0.5)     # 절단 절반은 항상 작고 절반은 항상 큼 → 9/18
    got = auc_sym([1, 1, 0, 0], [1, 0, 0, 0])                         # 손계산: 1 두 개가 3.5씩, 0 두 개가 1.5씩 → 10/16
    assert got == (0.625, 0.625), got
    assert dist([]) == dict(n=0) and dist([1, 2, 3])["median"] == 2.0
    return dict(auc_cases=6, vars=len(VARS))


def layout_table(pairs):
    """pairs: [(절단 변수, 정상 변수)] → (변수별 분포·AUC 사전, 0.60 초과 변수 목록). 0건 변수도 행으로 남긴다."""
    table, flagged = {}, []
    for key, label in VARS:
        x, y = [p[0][key] for p in pairs], [p[1][key] for p in pairs]
        auc, sym = auc_sym(x, y)
        table[key] = dict(label=label, cut=dist(x), normal=dist(y), auc=auc, sym=sym, flag=bool(sym is not None and sym > AUC_FLAG))
        if table[key]["flag"]:
            flagged.append(key)
    return table, flagged


# ── 다시 렌더 ────────────────────────────────────────────────────────────
def roll_of(row):
    return b.ROLL[row["angle_cell"]]


def render_cut_scene(row, seed):
    """절단 장면 다시 렌더 — 생성 때와 같이 셀의 롤만 주고 줌은 주지 않는다."""
    return b.prep(b.render_targeted(seed, row["value_cut"], row["profile"], row["c_deg"], row["inverted"], roll_of(row)))


def render_normal_scene(row, seed, visible, zoom):
    return b.prep(b.render_targeted(seed, visible, row["profile"], row["c_deg"], row["inverted"], roll_of(row), zoom))


def slot_px(sc, rng):
    ws = v3.slot_px_in_range(sc["sp"], sc["slots"], tuple(rng))
    return [ws[i] for i in range(len(ws))]


def verify_pair(row, r):
    """저장된 상자로 쌍을 다시 만들어 gray·줌·SHA·픽셀 범위·획 조건을 확인한다. 반환: 불일치 사유 리스트(비면 통과)."""
    bad = []
    cut_sc = render_cut_scene(row, r["cut"]["seed"])
    nrm_sc = render_normal_scene(row, r["normal"]["seed"], r["visible"], r["zoom"]["cut"])
    for side, sc in (("cut", cut_sc), ("normal", nrm_sc)):
        if hashlib.sha256(sc["gray"].tobytes()).hexdigest() != r[side]["gray_sha256"]:
            bad.append(f"{side}_gray")
    if abs(cut_sc["requested_zoom"] - r["zoom"]["cut"]) > 1e-9 or abs(nrm_sc["requested_zoom"] - r["zoom"]["normal"]) > 1e-9:
        bad.append("zoom")
    target, keep = r["target"], [i for i in range(3) if i != r["target"]]
    for side, sc in (("cut", cut_sc), ("normal", nrm_sc)):
        v, fp = r[side], sc["fp"]
        for name in ("a", "b75", "b50"):
            box, rng = (v["box"], v["rng"]) if name == "a" else (v[name]["box"], v[name]["rng"])
            if list(crop_pixel_range(sc["gray"].shape, box)) != list(rng):
                bad.append(f"{side}_{name}_rng")
            if p33.tensor_sha(crop_loader_path(sc["gray"], box)) != (v["a_sha"] if name == "a" else v[name]["sha"]):
                bad.append(f"{side}_{name}_sha")
        ns, ws75 = slot_px(sc, v["rng"]), slot_px(sc, v["b75"]["rng"])
        if ns != list(v["ns"]) or ws75 != list(v["b75"]["ws"]):
            bad.append(f"{side}_px")
        if side == "normal":
            if not (all(ns[i] == fp[i] > 0 for i in range(2)) and all(ws75[i] == fp[i] > 0 for i in range(2))):
                bad.append("normal_strokes")                  # 정상: A·B75 모든 획 완전
        else:
            if not all(ns[i] == fp[i] > 0 for i in keep):
                bad.append("cut_keep")                        # 남은 두 자리 완전
            if r["kind"] == "main" and ns[target] != 0:
                bad.append("cut_target_not_zero")             # main: 대상 자리 0px
            if r["kind"] == "partial" and not 0 < ns[target] < fp[target]:
                bad.append("cut_target_partial")              # partial: 0 < 대상 < full
            if not all(ws75[i] == fp[i] > 0 for i in range(3)):
                bad.append("cut_b75")                         # B75 전체 획 보존
    return bad


def before_pairs34(root, pool_rows, heartbeat):
    """34차 main 쌍을 다시 렌더해 같은 변수로 잰다(전/후의 '전'). 반환 (분할 → [(절단 변수, 정상 변수)], 건너뜀 수)."""
    by_seed = {r["seed"]: r for r in pool_rows}
    rows = [r for r in json.loads((root / "pairs_34.json").read_text(encoding="utf-8"))["rows"] if r["stratum"] == "main"]
    out, skipped = {sp: [] for sp in SPLITS}, Counter()
    for i, r in enumerate(rows, 1):
        pair, ok = [], True
        for side, cls, target, keep in (("cut", "main", 0 if r["cut"]["side"] == "left" else 2, [1, 2] if r["cut"]["side"] == "left" else [0, 1]),
                                        ("normal", "normal", None, [0, 1])):
            rec = r[side]
            c = b.view_candidate(b.prep(p33.render_scene(rec["seed"], by_seed[rec["seed"]]["gray_sha256"])[0]), cls, target, keep, rec["box"])
            if c is None:
                skipped[side] += 1
                ok = False
                break
            pair.append(vars_of(c))
        if ok:
            out[r["split"]].append((pair[0], pair[1]))
        if i % 200 == 0:
            beat(heartbeat, f"before34 {i}/{len(rows)}")
    return out, dict(skipped)


# ── 집계 ─────────────────────────────────────────────────────────────────
def compliance(pre, out):
    c = pre["constants"]
    comp = dict(
        thresholds=pre["thresholds"] == b.TH, plan=pre["plan_sha256"] == sha_file(out / "plan.jsonl"),
        script=pre["script_sha256"] == sha_file(HERE / "build_pairs_35.py"),
        quota=c["quota"] == {sp: {f"{a}:{cc}": n for (a, cc), n in q.items()} for sp, q in b.QUOTA.items()},
        partial_quota=c["partial_quota"] == b.PARTIAL_QUOTA, target=c["target"] == b.TARGET, roll=c["roll"] == b.ROLL,
        jit=(c["jit_margin"], c["jit_shift"], c["k_jitter"], c["n_normal_cand"], c["max_normal_renders"], c["center_tol"])
            == (b.JIT_MARGIN, b.JIT_SHIFT, b.K_JITTER, b.N_NORMAL_CAND, b.MAX_NORMAL_RENDERS, b.CENTER_TOL),
        misc=(c["max_attempts"], tuple(c["lowc_range"]), tuple(c["normc_range"]), c["opt_main"], c["opt_cmp"], c["fy"])
            == (b.MAX_ATTEMPTS, b.LOWC_RANGE, b.NORMC_RANGE, b.OPT_MAIN, b.OPT_CMP, b.FY))
    assert all(comp.values()), comp
    comp["prereg_sha256"] = sha_file(out / "prereg_35.json")
    return comp


def leak_checks(pairs):
    """원천 재사용(클래스별 한 쌍에 한 번)·교차 split·gray/텐서 중복."""
    use, seed_split, grays, tens, gray_seed, views = tuple(defaultdict(set) for _ in range(5)) + (Counter(),)
    for p in pairs:
        for side in ("cut", "normal"):
            v = p[side]
            use[(side, v["seed"])].add(p["pair_id"])
            seed_split[v["seed"]].add(p["split"])
            grays[v["gray_sha256"]].add(p["split"])
            gray_seed[v["gray_sha256"]].add(v["seed"])
            for name, sha in (("A", v["a_sha"]), ("B75", v["b75"]["sha"]), ("B50", v["b50"]["sha"])):
                tens[(sha, name)].add(p["split"])
                views[(sha, name)] += 1
    return dict(source_scenes=len(use), reused_sources=sum(1 for v in use.values() if len(v) > 1),
                cross_split_seeds=sum(1 for v in seed_split.values() if len(v) > 1),
                cross_split_gray=sum(1 for v in grays.values() if len(v) > 1),
                cross_split_tensor=sum(1 for v in tens.values() if len(v) > 1),
                gray_same_split_dup=sum(1 for v in gray_seed.values() if len(v) > 1),
                tensor_dup_views=sum(1 for v in views.values() if v > 1))


def summarize(pairs):
    cells = Counter((r["split"], r["kind"], r["cell_measured"]["cut"], r["cell_measured"]["normal"],
                     "lowc" if r["cell_measured"]["lowc"] else "normal") for r in pairs)
    main_n = {sp: sum(1 for r in pairs if r["split"] == sp and r["kind"] == "main") for sp in SPLITS}
    partial_n = {sp: sum(1 for r in pairs if r["split"] == sp and r["kind"] == "partial") for sp in SPLITS}
    strata = {}
    for sp in SPLITS:
        for cls in ("cut", "normal"):
            rs = [r for r in pairs if r["split"] == sp]
            ang = Counter(b.ang_stratum(r[cls]["angle"]) for r in rs)
            strata[f"{sp}:{cls}"] = dict(lowc=sum(1 for r in rs if r[cls]["c_deg"] < p33.LOWC),
                                         angle_lt30=ang["<30"], angle_30_45=ang["30-45"], angle_ge45=ang[">=45"],
                                         inverted=sum(1 for r in rs if r[cls]["inverted"]), profiles=len({r[cls]["profile"] for r in rs}))
    return dict(
        pairs=len(pairs), main=main_n, partial=partial_n,
        target_met=dict(train_main=main_n["train"] >= b.TARGET["train"], val_main=main_n["val"] >= b.TARGET["val"]),
        by_cell=[dict(split=k[0], kind=k[1], angle_cut=k[2], angle_normal=k[3], contrast=k[4], pairs=v) for k, v in sorted(cells.items())],
        by_side={f"{k[0]}:{k[1]}:{k[2]}": v for k, v in sorted(Counter((r["split"], r["kind"], r["side"]) for r in pairs).items())},
        b75_eq_b50={f"{k[0]}:cut={k[1]},normal={k[2]}": v for k, v in sorted(Counter((r["split"], r["b75_eq_b50"]["cut"], r["b75_eq_b50"]["normal"]) for r in pairs).items())},
        strata=strata,
        visible_values={sp: len({r["visible"] for r in pairs if r["split"] == sp and r["kind"] == "main"}) for sp in SPLITS},
        zoom_equal=sum(1 for r in pairs if abs(r["zoom"]["cut"] - r["zoom"]["normal"]) < 1e-9),
        match_cost=dist([r["match"]["cost"] for r in pairs]))


def failures_table(recs, fails):
    allr = [r for sp in SPLITS for r in recs[sp]]
    sliced = [r for r in fails if r["reason"] == "middle_digit_sliced_both_sides"]
    ang_bin = lambda a: ">=45" if a >= 45 else ("30-45" if a >= 30 else ("15-30" if a >= 15 else "<15"))
    unused = Counter((r["split"], t.get("why") or "accepted") for r in allr for t in r.get("normal_tries", []))
    miss = Counter((r["split"], r["angle_cell"], t["stratum"]) for r in allr for t in r["cut_tries"] if t["stratum"] != r["angle_cell"])
    out_frame = sum(1 for r in allr for t in r.get("normal_tries", []) if t.get("out_of_frame"))
    return dict(
        by_reason_cell={f"{k[0]}:{k[1]}:{k[2]}:{k[3]}:{k[4]}": v for k, v in sorted(Counter(
            (r["split"], r["kind"], r["reason"], r["angle_cell"], r["contrast_cell"]) for r in fails).items())},
        middle_sliced=dict(n=len(sliced), by_angle=dict(Counter(ang_bin(r["cut_angle"]) for r in sliced)),
                           by_split=dict(Counter(r["split"] for r in sliced)), by_profile=dict(Counter(r["profile"] for r in sliced)),
                           by_kind=dict(Counter(r["kind"] for r in sliced))),
        normal_renders={f"{k[0]}:{k[1]}": v for k, v in sorted(unused.items(), key=lambda kv: str(kv[0]))},
        normal_out_of_frame=out_frame,
        accepted_but_unchosen_normals=sum(len(r["unused_normal_seeds"]) for r in allr if r["status"] == "ok"),
        cut_stratum_miss={f"{k[0]}:{k[1]}→{k[2]}": v for k, v in sorted(miss.items(), key=lambda kv: str(kv[0]))},
        value_mismatch=0,
        stress=[dict(split=r["split"], seed=r["cut_seed"], profile=r["profile"], kind=r["kind"], cell=r["angle_cell"],
                     angle=r["cut_angle"], overlap_px=r["overlap_px"], value=r["value_cut"]) for r in sliced])


# ── 큐 ───────────────────────────────────────────────────────────────────
def tile(sc, box):
    t = crop_loader_path(sc["gray"], box)
    return v3.panel_img(v3.denorm(t), CROP_H) if t is not None else np.full((CROP_H, CROP_W, 3), 40, np.uint8)


def scene_thumb(sc):
    g = sc["gray"]
    w = max(1, int(round(g.shape[1] * CROP_H / g.shape[0])))
    return cv2.cvtColor(cv2.resize(g, (w, CROP_H), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)


def stress_box(r, sc):
    """실패 사진의 절단 A — 사유에 side 가 있으면 그쪽(없으면 좌), v3 계약(main) 또는 29차 겹침(partial)."""
    slots, band, shape = sc["slots"], sc["band"], sc["gray"].shape
    if slots is None or len(slots) != 3:
        return None
    side = r.get("side") or "left"
    if side == "left":
        return b.clip_box([slots[0]["bbox"][2] + (2.0 if r["kind"] == "main" else -2.0), band[1], slots[2]["bbox"][2], band[3]], shape)
    return b.clip_box([slots[0]["bbox"][0], band[1], slots[2]["bbox"][0] + (-3.0 if r["kind"] == "main" else 2.0), band[3]], shape)


def pick_ok(pairs):
    """성공 쌍 중 QUEUE_OK 개 — (분할, 종류, 측정 각도층, 저대비, 극성) 통에서 돌아가며, 프로필은 하나에 최대 2개."""
    buckets = defaultdict(list)
    for r in pairs:
        buckets[(r["split"], r["kind"], r["cell_measured"]["cut"], r["cell_measured"]["lowc"], r["cut"]["inverted"])].append(r)
    for k in buckets:
        buckets[k].sort(key=lambda r: hkey(r["pair_id"]))
    keys, picked, prof_n = sorted(buckets, key=str), [], Counter()
    while len(picked) < QUEUE_OK and any(buckets[k] for k in keys):
        for k in keys:
            while buckets[k] and prof_n[buckets[k][0]["cut"]["profile"]] >= 2:
                buckets[k].pop(0)
            if buckets[k] and len(picked) < QUEUE_OK:
                r = buckets[k].pop(0)
                picked.append(r)
                prof_n[r["cut"]["profile"]] += 1
    return picked


def pick_stress(fails):
    """실패 사진 — STRESS_ORDER 순서로 이유(고각도는 각도대별)마다 1개, 이유 안에서는 해시 순."""
    spicked = []
    for reason, band in STRESS_ORDER:
        if len(spicked) >= QUEUE_STRESS:
            break
        grp = [r for r in fails if r["reason"] == reason]
        if band:
            grp = [r for r in grp if ((">=45" if r["cut_angle"] >= 45 else "30-45" if r["cut_angle"] >= 30 else "<30") == band)]
        if grp:
            spicked.append(sorted(grp, key=lambda r: hkey(r["pair_id"]))[0])
    return spicked


def make_queue(out, pairs, fails, plan_by_id):
    qdir, zdir = out / "qa" / "queue", out / "qa" / "queue" / f"zoom{ZOOM}x"
    qdir.mkdir(parents=True, exist_ok=True)
    zdir.mkdir(exist_ok=True)
    sep = np.full((CROP_H, 4, 3), 90, np.uint8)

    def join(ts):
        img = ts[0]
        for t in ts[1:]:
            img = np.hstack([img, sep, t])
        return img

    pub, sealed, items = [], [], [("ok", r) for r in pick_ok(pairs)] + [("stress", r) for r in pick_stress(fails)]
    for n, (kind, r) in enumerate(items, 1):
        anon, row = f"t{n:03d}", plan_by_id[r["pair_id"]]
        if kind == "ok":
            ts = []
            for side in ("cut", "normal"):
                sc = render_cut_scene(row, r[side]["seed"]) if side == "cut" else render_normal_scene(row, r[side]["seed"], r["visible"], r["zoom"]["cut"])
                ts += [tile(sc, r[side]["box"]), tile(sc, r[side]["b75"]["box"])]
            img = join(ts)
            note = dict(kind="ok", split=r["split"], pair_kind=r["kind"], side=r["side"], visible=r["visible"], cut_value=r["value_cut"],
                        profile=r["cut"]["profile"], inverted=r["cut"]["inverted"], c_deg=r["cut"]["c_deg"], lowc=r["cut"]["c_deg"] < p33.LOWC,
                        angle_cut=r["cut"]["angle"], angle_normal=r["normal"]["angle"],
                        target_kept_px=r["cut"]["ns"][r["target"]], target_full_px=r["cut"]["fp"][r["target"]],
                        cut_a_sha=r["cut"]["a_sha"], cut_b75_sha=r["cut"]["b75"]["sha"], normal_a_sha=r["normal"]["a_sha"], normal_b75_sha=r["normal"]["b75"]["sha"],
                        cut_box=r["cut"]["box"], normal_box=r["normal"]["box"], cut_b75_box=r["cut"]["b75"]["box"], normal_b75_box=r["normal"]["b75"]["box"],
                        cut_b75_contact=r["cut"]["b75"]["contact"], normal_b75_contact=r["normal"]["b75"]["contact"],
                        cut_b75_aux=r["cut"]["b75"]["aux"], normal_b75_aux=r["normal"]["b75"]["aux"], match_cost=r["match"]["cost"])
        else:
            seed = r.get("cut_seed") or row["seed_cut"]
            sc = render_cut_scene(row, seed)
            box = stress_box(r, sc)
            img = scene_thumb(sc) if box is None else join([scene_thumb(sc), tile(sc, box), tile(sc, p33.expand_xy(box, b.OPT_MAIN, b.FY, sc["gray"].shape)[1])])
            note = dict(kind="stress", split=r["split"], pair_kind=r["kind"], reason=r["reason"], seed=seed, profile=row["profile"],
                        cell=r["angle_cell"], angle=r.get("cut_angle"), overlap_px=r.get("overlap_px"), value=row["value_cut"], side=r.get("side"),
                        best_any=r.get("best_any"))
        for png, im in ((qdir / f"{anon}.png", img), (zdir / f"{anon}.png", cv2.resize(img, (img.shape[1] * ZOOM, img.shape[0] * ZOOM), interpolation=cv2.INTER_NEAREST))):
            if not cv2.imwrite(str(png), im):
                raise RuntimeError(f"imwrite failed: {png}")
        pub.append(dict(anon_id=anon, png=f"{anon}.png", zoom_png=f"zoom{ZOOM}x/{anon}.png", sha256=sha_file(qdir / f"{anon}.png"), zoom_sha256=sha_file(zdir / f"{anon}.png")))
        sealed.append(dict(anon=anon, **note, visual_fields_to_fill=dict(cut_a_shows_two_digits=None, cut_b75_shows_full_value=None,
                                                                         normal_a_shows_same_two_digits=None, normal_b75_shows_no_extra_digit=None)))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=pub), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(items), ok=sum(1 for k, _ in items if k == "ok"), stress=sum(1 for k, _ in items if k == "stress"),
                by_split=dict(Counter(r["split"] for _, r in items)), by_pair_kind=dict(Counter(r["kind"] for _, r in items)),
                stress_reasons=dict(Counter(r["reason"] for k, r in items if k == "stress")),
                public_sha256=sha_file(qdir / "manifest_public.json"), sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                note="성공 쌍: 한 줄 = [잘린 A | 잘린 B75 | 정상 A | 정상 B75](리더 실제 144×96). 실패: [장면 | 시도한 절단 A | 그 B75]. zoom4x/ 는 같은 판의 최근접 4배.")


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pairs34", type=Path, default=HERE / "_diag" / "pairs_34_20261125")
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--heartbeat", type=Path)
    ap.add_argument("--skip-before", action="store_true", help="34차 전(前) 비교 생략(연기 검사용)")
    args = ap.parse_args()
    out = args.out.resolve()
    t0 = time.perf_counter()
    print("self_test", json.dumps(self_test()), flush=True)
    pre = json.loads((out / "prereg_35.json").read_text(encoding="utf-8"))
    plan = [json.loads(l) for l in (out / "plan.jsonl").read_text(encoding="utf-8").splitlines()]
    recs = {sp: [json.loads(l) for l in (out / f"pairs_{sp}.jsonl").read_text(encoding="utf-8").splitlines()] for sp in SPLITS}
    if sum(len(v) for v in recs.values()) != len(plan):
        print(f"NOTE records {sum(len(v) for v in recs.values())} != plan {len(plan)} (부분 생성)", flush=True)
    plan_by_id = {r["pair_id"]: r for r in plan}
    comp = compliance(pre, out)

    pairs = [r for sp in SPLITS for r in recs[sp] if r["status"] == "ok"]
    fails = [r for sp in SPLITS for r in recs[sp] if r["status"] != "ok"]
    bad = Counter()
    for i, r in enumerate(pairs, 1):
        bad.update(verify_pair(plan_by_id[r["pair_id"]], r))
        if i % 200 == 0:
            beat(args.heartbeat, f"verify {i}/{len(pairs)}")
    verify = dict(pairs=len(pairs), mismatches=dict(bad))
    print("verify", json.dumps(verify, ensure_ascii=False), flush=True)

    counts, failures, checks = summarize(pairs), failures_table(recs, fails), leak_checks(pairs)
    after, flagged = {}, {}
    for sp in SPLITS:
        after[sp], flagged[sp] = layout_table([(vars_of(r["cut"]), vars_of(r["normal"])) for r in pairs if r["split"] == sp and r["kind"] == "main"])
    before, before_flagged, before_skipped = None, None, None
    if not args.skip_before:
        pool_rows = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
        b34, before_skipped = before_pairs34(args.pairs34, pool_rows, args.heartbeat)
        before, before_flagged = {}, {}
        for sp in SPLITS:
            before[sp], before_flagged[sp] = layout_table(b34[sp])
    queue = make_queue(out, pairs, fails, plan_by_id)

    res = dict(scope="35차 QA — 목표 생성 쌍의 재검사·집계·누수 검사·배치 변수 분포·단일 변수 AUC·34차 대비·큐 (학습 없음)",
               prereg_compliance=comp, verify=verify, counts=counts, failures=failures, checks=checks,
               layout=dict(flag_threshold=AUC_FLAG, after=after, after_flagged=flagged, before_34=before, before_flagged=before_flagged, before_skipped=before_skipped),
               queue=queue,
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), build_script_sha256=sha_file(HERE / "build_pairs_35.py"),
                                  plan_sha256=sha_file(out / "plan.jsonl"), prereg_sha256=sha_file(out / "prereg_35.json"),
                                  pairs_train_sha256=sha_file(out / "pairs_train.jsonl"), pairs_val_sha256=sha_file(out / "pairs_val.jsonl")),
               environment=dict(seconds=round(time.perf_counter() - t0, 1)),
               not_claimed=["학습·모델 추론", "실촬·앱", "검증에서의 매칭 규칙·문턱 재조정", "OCR 점수"])
    (out / "qa").mkdir(exist_ok=True)
    (out / "qa" / "pairs_35_qa.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=res["environment"]["seconds"], pairs=len(pairs), main=counts["main"], partial=counts["partial"],
                          target_met=counts["target_met"], verify=dict(bad), checks=checks, flagged_after=flagged, flagged_before=before_flagged,
                          queue=queue["n"], sha256=sha_file(out / "qa" / "pairs_35_qa.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
