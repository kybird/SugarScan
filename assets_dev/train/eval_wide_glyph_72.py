"""72차 평가 — 넓은 LCD 입력 리더 A(보조 가중치 0)·B(0.10), 5K/10K/20K (AC#3, 2026-11-28).
카드 "넓은 LCD 입력에서 혈당 숫자 획을 구별하도록 학습한다". 20K 가 고정 주 비교, 5K/10K 는 학습 곡선.

1) 보호 합성 val280 — 입력 집합의 GT 넓은 크롭(256×160). raw exact·오답·빈·자릿수 누락/추가, 분모 고정 층(회전·주변 표시 포함).
   train slice 256 은 곡선 참고. 보조 헤드 위치 결과(예측 획 확률 vs 타깃, IoU)도 기록.
2) 71차 사람 밴드 위치 553 실촬 — 사람 밴드 상자를 같은 규칙(좌우 각 너비 0.35배·위아래 각 높이 0.75배, 원본 경계 내)으로
   넓힌 진단용 크롭을 A/B 에 준다(위치를 제공한 평가 — 자동 검출 성적이 아니다).
3) 실경로 진단 — 71차 저장 C 검출 상자(pred_box_display·score·fraction)에 같은 확장 규칙, 기존 문턱·반환 규칙(classify_v2)
   으로 Datumo 2,507·DC238 238(양성 207·함정 31) 채점. 검출기 재추론 0.
4) 보호 음성 288 — 69차 보호 캐시의 C 검출 상자·점수·면적(검출기 재추론 0), 장면은 build_negatives_lcd 재렌더(픽셀 동치 확인).
사람 crop 과 C crop 지표는 합치지 않는다. 후보 조건(20K B 대 A, 사후 변경 없음): ① 넓은 실촬 진단 crop raw exact 증가
② 실경로 Datumo 정답 증가·오확정 비증가 ③ DC238 양성·보호 합성 exact 비열화 ④ 함정·음성 오확정 비증가.

사용(assets_dev/train, melotts): python -B -u eval_wide_glyph_72.py [--smoke --limit N]
출력 _diag/wide_lcd_glyph72_20261128/eval/ — reader72.json·val_rows72.json·human_rows72.jsonl·rows_real72_{arm}_{step}.jsonl·
neg_rows72.json·curve_rows72.jsonl·human553_wide.npz·real_wide_crops.npz·neg_wide_crops.npz
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
D71 = HERE / "_diag" / "reader_budget_curve71_20261128"
D70 = HERE / "_diag" / "reader_codebn70_20261128"
D69 = HERE / "_diag" / "reader_codeblank69_20261127"
D65 = HERE / "_diag" / "on_dedup65_20261127"
ORACLE = HERE / "_diag" / "oracle_split_20261124"
import wide_lcd_pool_72 as wp

A, B = "A", "B"
ARMS = (A, B)
POINTS = [5000, 10000, 20000]
KINDS = ("no_meter", "off_lcd", "code")
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def sha_file(p):
    h = hashlib.sha256()
    with Path(p) .open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    import verify_path_contract_32 as vpc
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def read_wide(rdr, crops, dev):
    """한 장씩 순전파(greedy·ctc_conf) — (texts, confs). 입력 (N,160,256) float32."""
    import compare_ab_real_path as car
    import diagnose_bn_stats as dbn
    texts, confs = [], []
    with torch.no_grad():
        for crop in crops:
            seq = rdr(torch.from_numpy(np.ascontiguousarray(crop, np.float32)).to(dev).reshape(1, 1, wp.H_IN, wp.W_IN))
            s_ = seq[0].cpu().numpy()
            texts.append(car.greedy(s_))
            confs.append(float(dbn.ctc_conf(s_)))
    return texts, confs


TM_BATCH = 64


def read_wide_trainmode(rdr, crops, dev, bs=TM_BATCH):
    """보조 진단(판정·선택에 쓰지 않음) — 배치 통계로 읽기: 복제한 모델을 train 모드로 두고 BN running 통계 갱신은 막는다.
    묶음 통계를 쓰므로 결과는 배치 크기(TM_BATCH)·저장 순서에 달려 있다 — 배포 성적이 아니다."""
    import copy
    import compare_ab_real_path as car
    import diagnose_bn_stats as dbn
    m = copy.deepcopy(rdr).train()
    for p_ in m.parameters():
        p_.requires_grad_(False)
    texts, confs = [], []
    with torch.no_grad():
        for s in range(0, len(crops), bs):
            seq = m(torch.from_numpy(np.ascontiguousarray(crops[s:s + bs], np.float32)).to(dev).unsqueeze(1))
            for row in seq.cpu().numpy():
                texts.append(car.greedy(row))
                confs.append(float(dbn.ctc_conf(row)))
    return texts, confs


def cls(raw, gt):
    """원판독 분류 — raw exact·오답·빈·첫/끝자리 누락·자리 추가(값보다 길이가 긴 판독)."""
    raw = "" if raw is None else str(raw).strip()
    g = "" if gt is None else str(gt)
    d = dict(blank=raw == "", exact=raw == g, wrong=(raw != "" and raw != g), more_digits=(len(raw) > len(g)), fewer_digits=(raw != "" and len(raw) < len(g)))
    if raw and g and raw != g:
        d["first_missing"] = (len(raw) == len(g) - 1 and raw == g[1:])
        d["last_missing"] = (len(raw) == len(g) - 1 and raw == g[:-1])
    else:
        d["first_missing"] = d["last_missing"] = False
    return d


def metrics(flags, values):
    keys = ("blank", "exact", "wrong", "more_digits", "fewer_digits", "first_missing", "last_missing")
    return dict(n=len(flags), **{k: sum(1 for f in flags if f[k]) for k in keys})


def load_reader(arm, step, dev):
    from train_wide_glyph_72 import WideReader
    rdr = WideReader().to(dev).eval()
    ck = torch.load(D72 / "ckpt" / f"RDR_{arm}_{step}.pt", map_location=dev)
    rdr.load_state_dict(ck["state"])
    return rdr, ck


def strat(rows, flags, keyf):
    """분모 고정 층 — keyf(row) → 층 이름. 층별 n·exact·wrong·blank."""
    out = {}
    for r, f in zip(rows, flags):
        k = str(keyf(r))
        d = out.setdefault(k, dict(n=0, exact=0, wrong=0, blank=0))
        d["n"] += 1
        d["exact"] += int(f["exact"])
        d["wrong"] += int(f["wrong"])
        d["blank"] += int(f["blank"])
    return dict(sorted(out.items()))
def td_of(r):
    return any(("time" in e["kind"] or "date" in e["kind"]) and e["included"] for e in r["elements"])


def clipped_of(shape, rng):
    PX0, PY0, PX1, PY1, X0, Y0, X1, Y1 = rng
    return [bool(X0 < 0), bool(Y0 < 0), bool(X1 > shape[1]), bool(Y1 > shape[0])]


def build_human_wide():
    """71차 사람 밴드 위치 553 — 사람 밴드 AABB(verify.band_box) 를 같은 규칙으로 넓힌 진단용 크롭.
    먼저 밴드 크롭 SHA 가 oracle 기록(res.gt.crop_sha) 과 같은지 본다(같은 프레임·같은 상자)."""
    import score_w_real as sw
    from candidate_paths_smoke import crop_loader_path
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _i, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing
    by_id = {p["id"]: p for p in photos}
    rows = [json.loads(l) for l in (ORACLE / "rows_oracle.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("limit") and r.get("verify", {}).get("band_box")]
    items, bad = [], []
    for r in rows:
        arr, _m = sw.load_display(by_id[r["id"]]["path"])
        bb = [float(v) for v in r["verify"]["band_box"]]
        band = crop_loader_path(arr, bb)
        rng = wp.wide_range(arr.shape, bb)
        if band is None or sw.tensor_sha(band) != r["res"]["gt"]["crop_sha"] or rng is None:
            bad.append(dict(id=r["id"], band_ok=band is not None and sw.tensor_sha(band) == r["res"]["gt"]["crop_sha"]))
            continue
        crop = wp.wide_crop(arr, rng)
        items.append(dict(id=r["id"], corpus=r["corpus"], gt=str(r["gt"]), digit_n=int(r["digit_n"]), band_box=bb, range=list(rng[:4]),
                          clipped=clipped_of(arr.shape, rng), anisotropy=round(float((wp.W_IN / (rng[2] - rng[0])) / (wp.H_IN / (rng[3] - rng[1]))), 4),
                          crop_sha=sw.tensor_sha(crop), crop=np.asarray(crop, np.float32)))
    return items, bad


def build_real_wide(limit=0):
    """실경로 진단 — 71차 저장 C 검출 상자(pred_box_display) 를 같은 규칙으로 넓힌다. 프레임·상자가 71차/65차 입력과 같은지
    밴드 크롭 SHA(reader_input_sha256, ±1px 탐색 포함) 로 먼저 확인한다(검출기 재추론 0)."""
    import score_w_real as sw
    import eval_budget_curve_71 as e71
    rows71 = [json.loads(l) for l in (D71 / "eval" / "rows_real71_b0_5000.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    crow = {r["id"]: r for c in ("datumo", "dc238") for r in (json.loads(l) for l in (D65 / "eval" / f"rows_{c}_C.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _i, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745
    by_id = {p["id"]: p for p in photos}
    items, sha_fail, status = [], [], Counter()
    for r in rows71[: (limit or len(rows71))]:
        arr, _meta = sw.load_display(by_id[r["id"]]["path"])
        box = [float(v) for v in r["pred_box_display"]]
        band, st = e71.restore_crop(arr, box, crow[r["id"]]["reader_input_sha256"])
        if band is None:
            sha_fail.append(dict(id=r["id"]))
            continue
        rng = wp.wide_range(arr.shape, box)
        if rng is None:
            sha_fail.append(dict(id=r["id"], reason="empty_range"))
            continue
        status[st] += 1
        items.append(dict(row=r, crop=wp.wide_crop(arr, rng), status=st, range=list(rng[:4]), clipped=clipped_of(arr.shape, rng)))
    return items, sha_fail, dict(status)


def build_neg_wide(workers):
    """보호 음성 288 — 69차 보호 캐시의 C 검출 상자·점수·면적(검출기 재추론 0). 장면은 build_negatives_lcd 재렌더(픽셀 동치 확인),
    밴드 크롭 SHA 가 캐시 crop_sha 와 같은지 본다."""
    import score_w_real as sw
    from candidate_paths_smoke import crop_loader_path
    from lcd_eval_60 import build_negatives_lcd
    cache = J(D69 / "eval" / "protected_cache69.json")["neg"]
    groups, meta = build_negatives_lcd(workers)
    assert meta["rerender_identical_all"], meta["mismatches"][:3]
    items, bad = {}, []
    for kind in KINDS:
        assert len(groups[kind]) == len(cache[kind]) == 96, (kind, len(groups[kind]), len(cache[kind]))
        items[kind] = []
        for j, it in enumerate(groups[kind]):
            cc = cache[kind][j]
            assert it["seed"] == cc["seed"], (kind, j, it["seed"], cc["seed"])
            gray = it["gray"]
            band = crop_loader_path(gray, cc["box_orig"]) if cc["crop_sha"] else None
            ok = (cc["crop_sha"] is None) or (band is not None and sw.tensor_sha(band) == cc["crop_sha"])
            if not ok:
                bad.append(dict(kind=kind, seed=cc["seed"]))
            rng = wp.wide_range(gray.shape, cc["box_orig"])
            items[kind].append(dict(seed=cc["seed"], score=cc["score"], fraction=cc["fraction"], band_ok=bool(ok),
                                    crop=(wp.wide_crop(gray, rng) if rng else None), range=(list(rng[:4]) if rng else None)))
    return items, bad, meta


def agg_real(real):
    """실경로 집계 — classify_v2(0.25·0.02·0.85·10~600). real 행: corpus·positive·gt·source·detector_score·detector_fraction·text·conf.
    positive = 관문·반환 규칙 뒤 확정 정답·확정 오답·미확정, raw = 게이트 없는 원판독 지표(둘을 섞지 않는다)."""
    import candidate_paths_smoke as cps
    jr = lambda r: cps.classify_v2(r["detector_score"], r["detector_fraction"], r["text"], r["conf"], dict(source=r["source"], value=r["gt"]))
    out = {}
    for c in ("datumo", "dc238"):
        rs = [r for r in real if r["corpus"] == c]
        pos, trap = [r for r in rs if r["positive"]], [r for r in rs if not r["positive"]]
        jj = [jr(r) for r in pos]
        out[c] = dict(n=len(rs), positive=dict(n=len(pos), correct=sum(x["outcome"] == "correct" for x in jj), wrong=sum(x["outcome"] == "wrong" for x in jj),
                                               unconfirmed=sum(x["outcome"] == "unconfirmed" for x in jj), stage=dict(Counter(x["stage"] for x in jj))),
                      raw=metrics([cls(r["text"], r["gt"]) for r in pos], None),
                      trap=dict(n=len(trap), confirmed=sum(jr(r)["stage"] == "confirmed" for r in trap)))
    out["real"] = dict(correct=out["datumo"]["positive"]["correct"] + out["dc238"]["positive"]["correct"],
                       wrong=out["datumo"]["positive"]["wrong"] + out["dc238"]["positive"]["wrong"])
    return out


def agg_neg(neg):
    """보호 음성 — 종별 확정·거절·관문 통과. neg: kind → 행(seed·score·fraction·text·conf)."""
    import candidate_paths_smoke as cps
    out = {}
    for kind, rr in neg.items():
        jj = [cps.classify_v2(r["score"], r["fraction"], r["text"], r["conf"], dict(source="synthetic_negative", value=None)) for r in rr]
        out[kind] = dict(n=len(jj), confirmed=sum(x["stage"] == "confirmed" for x in jj), rejected=sum(x["outcome"] == "rejected" for x in jj),
                         gate_pass=sum(x["stage"] != "detector_gate" for x in jj), stage=dict(Counter(x["stage"] for x in jj)),
                         confirmed_seeds=[r["seed"] for r, x in zip(rr, jj) if x["stage"] == "confirmed"])
    out["total_confirmed"] = sum(v["confirmed"] for k, v in out.items() if k != "total_confirmed")
    return out


def trans(base, cur, key, exact_of):
    """같은 팔의 5K 대비 짝 — 정답 획득·상실(확정·raw exact 겸용: exact_of(row) → bool)."""
    b = {key(r): exact_of(r) for r in base}
    c = {key(r): exact_of(r) for r in cur}
    return dict(n=len(b), gained=sum(c[k] and not b[k] for k in b), lost=sum(b[k] and not c[k] for k in b))


def judge(res):
    """후보 조건(20K B 대 A) — 카드 문구 그대로, 사후 변경 없음."""
    h = {a: res["human553"][a]["20000"]["raw"] for a in ARMS}
    rp = {a: res["real_path"][a]["20000"] for a in ARMS}
    v = {a: res["synthetic_val280"][a]["20000"]["raw"] for a in ARMS}
    ng = {a: res["negatives"][a]["20000"]["total_confirmed"] for a in ARMS}
    c = dict(
        c1_human_wide_raw_exact_increases=bool(h[B]["exact"] > h[A]["exact"]),
        c2a_realpath_datumo_correct_increases=bool(rp[B]["datumo"]["positive"]["correct"] > rp[A]["datumo"]["positive"]["correct"]),
        c2b_realpath_datumo_wrong_not_increases=bool(rp[B]["datumo"]["positive"]["wrong"] <= rp[A]["datumo"]["positive"]["wrong"]),
        c3a_realpath_dc238_positive_correct_not_decreases=bool(rp[B]["dc238"]["positive"]["correct"] >= rp[A]["dc238"]["positive"]["correct"]),
        c3b_protected_synthetic_exact_not_decreases=bool(v[B]["exact"] >= v[A]["exact"]),
        c4a_trap_confirmed_not_increases=bool(rp[B]["dc238"]["trap"]["confirmed"] <= rp[A]["dc238"]["trap"]["confirmed"]),
        c4b_negatives_confirmed_not_increases=bool(ng[B] <= ng[A]))
    c["all_pass"] = bool(all(c.values()))
    return c
def q(v):
    return {k: round(float(x), 4) for k, x in zip(("min", "p5", "p50", "p95", "max"), np.quantile(v, [0, .05, .5, .95, 1]))} if len(v) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="연기 — val·train slice 앞 40장·사람 553 앞 40장·실경로 앞 60장·음성 종별 앞 40장")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6, help="보호 음성 재렌더 워커 수")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = (args.out or (D72 / ("eval_smoke" if args.smoke else "eval"))).resolve()
    if args.smoke and out.name == "eval":
        raise SystemExit("연기(smoke) 는 정본 폴더 eval/ 에 쓰지 않는다.")
    name = "reader72_smoke.json" if args.smoke else "reader72.json"
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    import score_w_real as sw
    import compare_ab_real_path as car
    import compare_scale_2k as cs
    import diagnose_bn_stats as dbn
    import candidate_paths_smoke as cps
    import verify_path_contract_32 as vpc
    from candidate_paths_smoke import set_deterministic
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = dev
    set_deterministic()
    tr, pre, wpj = J(D72 / "train72.json"), J(D72 / "prereg72.json"), J(D72 / "pool" / "wide_pool.json")
    g = dict(train_gate_ok=bool(tr["gate"]["passed"] is True and tr["smoke"] is False), prereg_ok=sha_file(D72 / "prereg72.json") == tr["prereg_sha256"],
             input_set_ok=bool(wpj["gate"]["passed"] is True and wpj["smoke"] is False),
             input_set_hash_ok=bool(sha_file(D72 / "pool" / "wide_pool.json") == tr["hash_bindings"]["wide_pool_json"]
                                    and sha_file(D72 / "pool" / "wide_inputs.npz") == tr["hash_bindings"]["wide_inputs_npz"]),
             ckpt_sha_ok=all(sha_file(D72 / "ckpt" / f"RDR_{a}_{p}.pt") == tr["arms"][a]["checkpoints"][str(p)]["sha256"] for a in ARMS for p in POINTS),
             arms_same=bool(all(tr["gate"]["arms_same"].values())))
    g["passed"] = bool(all(v is True for v in g.values()))
    write_json(out / "gate.json", g)
    print("gate", json.dumps(g), flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 평가를 시작하지 않는다 (gate.json)")
    z = np.load(D72 / "pool" / "wide_inputs.npz")
    crops, heads, idx = np.ascontiguousarray(z["crops"]).astype(np.float32), z["heads"], z["idx"]
    pos = {int(i): k for k, i in enumerate(idx)}
    wrows = {r["i"]: r for r in wpj["rows"]}
    va_idx = [int(i) for i in idx if wrows[int(i)]["split"] == "val"]
    tr_slice = [int(i) for i in idx if wrows[int(i)]["split"] == "train"][:cs.READOUT_N]
    lim = args.limit or 0
    if lim:
        va_idx, tr_slice = va_idx[:lim], tr_slice[:lim]
    # ── 실측 입력(사람 553·실경로·음성)의 넓은 크롭 — 같은 규칙, 동일성 확인 ──
    hum, hum_bad = build_human_wide()
    ritems, sha_fail, status = build_real_wide(lim)
    nitems, nbad, nmeta = build_neg_wide(args.workers)
    if lim:
        hum, nitems = hum[:lim], {k: v[:lim] for k, v in nitems.items()}
    hum_c = np.stack([h["crop"] for h in hum]) if hum else np.zeros((0, wp.H_IN, wp.W_IN), np.float32)
    real_c = np.stack([x["crop"] for x in ritems]) if ritems else np.zeros((0, wp.H_IN, wp.W_IN), np.float32)
    print(f"inputs — human {len(hum)}(밴드 SHA 불일치 {len(hum_bad)}) · real {len(ritems)}(SHA 불일치 {len(sha_fail)}, status {dict(status)}) · "
          f"neg {sum(len(v) for v in nitems.values())}(밴드 SHA 불일치 {len(nbad)})", flush=True)
    input_ok = bool(not hum_bad and not sha_fail and not nbad and len(hum) == (553 if not lim else lim) and len(ritems) == (2745 if not lim else lim)
                    and sum(len(v) for v in nitems.values()) == (288 if not lim else 3 * lim) and nmeta["rerender_identical_all"])
    write_json(out / "input_gate.json", dict(passed=input_ok, human_bad=hum_bad[:10], real_sha_fail=sha_fail[:10], neg_bad=nbad[:10], real_status=dict(status), neg_meta=nmeta))
    if not input_ok:
        raise SystemExit("실측 입력 동일성 미통과 — 평가를 시작하지 않는다 (input_gate.json)")
    np.savez_compressed(out / "human553_wide.npz", crops=hum_c, id=np.array([h["id"] for h in hum]), gt=np.array([h["gt"] for h in hum]),
                        crop_sha=np.array([h["crop_sha"] for h in hum]), rng=np.array([h["range"] for h in hum], np.int64).reshape(-1, 4) if hum else np.zeros((0, 4), np.int64))
    np.savez_compressed(out / "real_wide_crops.npz", crops=real_c, id=np.array([x["row"]["id"] for x in ritems]),
                        crop_sha=np.array([sw.tensor_sha(c) for c in real_c]) if len(real_c) else np.zeros(0))
    np.savez_compressed(out / "neg_wide_crops.npz", **{f"crops_{k}": (np.stack([q["crop"] for q in v if q["crop"] is not None])
                                                                     if any(q["crop"] is not None for q in v) else np.zeros((0, wp.H_IN, wp.W_IN), np.float32)) for k, v in nitems.items()})
    res = dict(scope="72차 평가 — 넓은 LCD 입력(256×160) 리더 A(보조 가중치 0)·B(0.10), 5K/10K/20K. 20K 고정 주 비교.", device=dev, smoke=bool(args.smoke),
               gate=g, input_gate=dict(passed=input_ok, real_crop_status=dict(status)), synthetic_val280={}, human553={}, real_path={}, negatives={}, diag_bn_train_mode={},
               human_input=dict(n=len(hum), clipped=sum(any(h["clipped"]) for h in hum), anisotropy=q([h["anisotropy"] for h in hum])),
               real_input=dict(n=len(ritems), clipped=sum(any(x["clipped"]) for x in ritems)),
               diag_bn_train_mode_note=f"보조 진단(판정·선택에 쓰지 않음) — 같은 체크포인트를 배치 통계(train 모드, 묶음 {TM_BATCH}·저장 순서)로 읽은 값. 묶음 통계를 쓰므로 배치 크기·순서에 달려 있고 배포 성적이 아니다.")
    curve_rows, hum_rows, neg_out, tm_rows = [], [], {}, []
    for a in ARMS:
        for p in POINTS:
            rdr, ck = load_reader(a, p, dev)
            # 1) 보호 합성 val280(GT 넓은 크롭) + train slice 256
            for sname, idxs in (("val280", va_idx), ("train256", tr_slice)):
                t, c = read_wide(rdr, np.stack([crops[pos[i]] for i in idxs]), dev) if idxs else ([], [])
                fl = [cls(t_, wrows[i]["value"]) for i, t_ in zip(idxs, t)]
                curve_rows += [dict(arm=a, step=p, set=sname, k=i, value=wrows[i]["value"], text=t_, conf=round(c_, 6)) for i, t_, c_ in zip(idxs, t, c)]
                if sname == "train256":
                    res["synthetic_val280"][a][str(p)]["train256"] = metrics(fl, None)
                    continue
                res["synthetic_val280"].setdefault(a, {})[str(p)] = dict(
                    raw=metrics(fl, None),
                    by_rot=strat(idxs, fl, lambda i: wrows[i]["rot"]), by_time_date=strat(idxs, fl, lambda i: "time_or_date_included" if td_of(wrows[i]) else "without"),
                    by_profile=strat(idxs, fl, lambda i: wrows[i]["profile"]), by_digit_n=strat(idxs, fl, lambda i: len(str(wrows[i]["value"]))),
                    by_clipped=strat(idxs, fl, lambda i: "clipped" if any(wrows[i]["clipped"]) else "unclipped"))
                with torch.no_grad():                                   # 보조 헤드 위치 결과(진단) — val280 은 타깃이 있다
                    x = torch.from_numpy(np.stack([crops[pos[i]] for i in idxs])).to(dev).unsqueeze(1) if idxs else None
                    prob = torch.sigmoid(rdr.aux(rdr.features(x))).squeeze(1).cpu().numpy() if x is not None else np.zeros((0, *wp.HEAD))
                    hx = torch.from_numpy(hum_c).to(dev).unsqueeze(1) if len(hum_c) else None
                    hprob = torch.sigmoid(rdr.aux(rdr.features(hx))).squeeze(1).cpu().numpy() if hx is not None else np.zeros((0, *wp.HEAD))
                tg = np.stack([heads[pos[i]] for i in idxs]) > 0 if idxs else np.zeros((0, *wp.HEAD), bool)
                pr = prob > .5
                inter, union = (pr & tg).sum(axis=(1, 2)), (pr | tg).sum(axis=(1, 2))
                iou = inter / np.maximum(union, 1)
                res["synthetic_val280"][a][str(p)]["aux_head"] = dict(
                    val280_mean_iou=(float(iou.mean()) if len(iou) else None), val280_median_iou=(float(np.median(iou)) if len(iou) else None),
                    val280_iou_ge_0_5=int((iou >= .5).sum()), val280_mean_cells_pred=(float(pr.sum(axis=(1, 2)).mean()) if len(iou) else None),
                    val280_mean_cells_target=(float(tg.sum(axis=(1, 2)).mean()) if len(iou) else None),
                    val280_mean_prob_in_target=(float(prob[tg].mean()) if tg.any() else None), val280_mean_prob_outside=(float(prob[~tg].mean()) if (~tg).any() else None),
                    human553_mean_cells_pred_0_5=(float((hprob > .5).sum(axis=(1, 2)).mean()) if len(hprob) else None),
                    human553_mean_prob=(float(hprob.mean()) if hprob.size else None))   # A 의 헤드는 학습되지 않았다(가중치 0) — 대조군 값
            # 2) 사람 밴드 위치 553 — 넓은 진단 crop(위치를 제공한 평가)
            t, c = read_wide(rdr, hum_c, dev) if len(hum_c) else ([], [])
            fl = [cls(t_, h["gt"]) for h, t_ in zip(hum, t)]
            hum_rows += [dict(arm=a, step=p, id=h["id"], corpus=h["corpus"], gt=h["gt"], text=t_, conf=c_) for h, t_, c_ in zip(hum, t, c)]
            res["human553"].setdefault(a, {})[str(p)] = dict(
                raw=metrics(fl, None), by_corpus=strat(hum, fl, lambda h: h["corpus"]), by_digit_n=strat(hum, fl, lambda h: len(h["gt"])),
                by_clipped=strat(hum, fl, lambda h: "clipped" if any(h["clipped"]) else "unclipped"))
            # 3) 실경로 진단 — 71차 저장 C 검출 상자에 같은 확장 규칙·기존 문턱·반환 규칙
            t, c = read_wide(rdr, real_c, dev) if len(real_c) else ([], [])
            rr = []
            for x, t_, c_ in zip(ritems, t, c):
                r = x["row"]
                jj = cps.classify_v2(r["detector_score"], r["detector_fraction"], t_, c_, dict(source=r["source"], value=r["gt"]))
                rr.append(dict(id=r["id"], corpus=r["corpus"], positive=r["positive"], gt=r["gt"], source=r["source"], detector_score=r["detector_score"],
                               detector_fraction=r["detector_fraction"], pred_box_display=r["pred_box_display"], text=t_, conf=c_, stage=jj["stage"], outcome=jj["outcome"],
                               raw_correct=bool(jj["raw_correct"]), crop_status=x["status"], **cls(t_, r["gt"])))
            with open(out / f"rows_real72_{a}_{p}.jsonl", "w", encoding="utf-8") as f:
                for r in rr:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
            ag = agg_real(rr)
            pos_rows = [r for r in rr if r["positive"]]
            ag["raw_exact"] = dict(real_pos=sum(r["raw_correct"] for r in pos_rows), first_missing=sum(r["first_missing"] for r in pos_rows),
                                  last_missing=sum(r["last_missing"] for r in pos_rows), more_digits=sum(r["more_digits"] for r in pos_rows), blank=sum(r["blank"] for r in pos_rows))
            res["real_path"].setdefault(a, {})[str(p)] = ag
            # 4) 보호 음성 — 종별로 한 번에 읽는다(크롭 없는 1장은 빈 판독·확신도 0)
            neg_rows = {}
            for kind in KINDS:
                cc = [qi["crop"] for qi in nitems[kind] if qi["crop"] is not None]
                tc, cf = read_wide(rdr, np.stack(cc), dev) if cc else ([], [])
                it = iter(zip(tc, cf))
                neg_rows[kind] = []
                for qi in nitems[kind]:
                    t_, c_ = next(it) if qi["crop"] is not None else ("", 0.0)
                    jj = cps.classify_v2(qi["score"], qi["fraction"], t_, c_, dict(source="synthetic_negative", value=None))
                    neg_rows[kind].append(dict(seed=qi["seed"], score=qi["score"], fraction=qi["fraction"], text=t_, conf=round(float(c_), 6), stage=jj["stage"], outcome=jj["outcome"]))
                    neg_out.setdefault(kind, [dict(seed=q2["seed"], score=q2["score"], fraction=q2["fraction"]) for q2 in nitems[kind]])[len(neg_rows[kind]) - 1][f"{a}_{p}"] = dict(text=t_, conf=round(float(c_), 6), stage=jj["stage"], outcome=jj["outcome"])
            res["negatives"].setdefault(a, {})[str(p)] = agg_neg(neg_rows)
            # 5) 보조 진단 — 같은 체크포인트를 배치 통계(train 모드, 묶음 64·저장 순서)로 읽기. 판정·선택에 쓰지 않는다
            tm = {}
            if va_idx:
                t, c = read_wide_trainmode(rdr, np.stack([crops[pos[i]] for i in va_idx]), dev)
                tm["val280"] = metrics([cls(t_, wrows[i]["value"]) for i, t_ in zip(va_idx, t)], None)
                tm_rows += [dict(arm=a, step=p, set="val280", k=i, text=t_, conf=c_) for i, t_, c_ in zip(va_idx, t, c)]
            if len(hum_c):
                t, c = read_wide_trainmode(rdr, hum_c, dev)
                tm["human553"] = metrics([cls(t_, h["gt"]) for h, t_ in zip(hum, t)], None)
                tm_rows += [dict(arm=a, step=p, set="human553", id=h["id"], text=t_, conf=c_) for h, t_, c_ in zip(hum, t, c)]
            if len(real_c):
                t, c = read_wide_trainmode(rdr, real_c, dev)
                tm["real"] = dict(
                    correct=sum(j_["outcome"] == "correct" for j_ in (cps.classify_v2(x["row"]["detector_score"], x["row"]["detector_fraction"], t_, c_, dict(source=x["row"]["source"], value=x["row"]["gt"]))
                                                                    for x, t_, c_ in zip(ritems, t, c) if x["row"]["positive"])),
                    wrong=sum(j_["outcome"] == "wrong" for j_ in (cps.classify_v2(x["row"]["detector_score"], x["row"]["detector_fraction"], t_, c_, dict(source=x["row"]["source"], value=x["row"]["gt"]))
                                                                  for x, t_, c_ in zip(ritems, t, c) if x["row"]["positive"])),
                    trap_confirmed=sum(j_["stage"] == "confirmed" for j_ in (cps.classify_v2(x["row"]["detector_score"], x["row"]["detector_fraction"], t_, c_, dict(source=x["row"]["source"], value=x["row"]["gt"]))
                                           for x, t_, c_ in zip(ritems, t, c) if not x["row"]["positive"])))
                tm_rows += [dict(arm=a, step=p, set="real", id=x["row"]["id"], text=t_, conf=c_) for x, t_, c_ in zip(ritems, t, c)]
            res["diag_bn_train_mode"].setdefault(a, {})[str(p)] = tm
            print(f"  {a} {p}: val280 {res['synthetic_val280'][a][str(p)]['raw']['exact']}/{len(va_idx)} (train256 {res['synthetic_val280'][a][str(p)]['train256']['exact']}/{len(tr_slice)})"
                  f" · human {res['human553'][a][str(p)]['raw']['exact']}/{len(hum)} · real {ag['real']['correct']}/{ag['real']['wrong']} · neg {res['negatives'][a][str(p)]['total_confirmed']}"
                  f" | train-mode: val280 {tm['val280']['exact']}/{len(va_idx)} · human {tm['human553']['exact']}/{len(hum)} · real {tm['real']['correct']}/{tm['real']['wrong']}", flush=True)
    write_json(out / "neg_rows72.json", dict(neg_out=neg_out))
    with open(out / "tm_rows72.jsonl", "w", encoding="utf-8") as f:
        for r in tm_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "human_rows72.jsonl", "w", encoding="utf-8") as f:
        for r in hum_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "curve_rows72.jsonl", "w", encoding="utf-8") as f:
        for r in curve_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # ── 짝 전이(같은 팔의 5K 대비)·후보 조건(20K B 대 A)·71차 사전 고정 사례 ──
    jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    real_rows = {(a, p): jsonl(out / f"rows_real72_{a}_{p}.jsonl") for a in ARMS for p in POINTS}
    hrows = {(a, p): [r for r in hum_rows if r["arm"] == a and r["step"] == p] for a in ARMS for p in POINTS}
    vrows = {(a, p): [r for r in curve_rows if r["arm"] == a and r["step"] == p and r["set"] == "val280"] for a in ARMS for p in POINTS}
    paired = {}
    for a in ARMS:
        paired[a] = {}
        for p in POINTS[1:]:
            paired[a][str(p)] = dict(
                human_exact=trans(hrows[(a, POINTS[0])], hrows[(a, p)], lambda r: r["id"], lambda r: r["text"] == r["gt"]),
                real_correct=trans(real_rows[(a, POINTS[0])], real_rows[(a, p)], lambda r: r["id"], lambda r: r["outcome"] == "correct"),
                real_wrong=trans(real_rows[(a, POINTS[0])], real_rows[(a, p)], lambda r: r["id"], lambda r: r["outcome"] == "wrong"),
                val280_exact=trans(vrows[(a, POINTS[0])], vrows[(a, p)], lambda r: r["k"], lambda r: r["text"] == r["value"]))
    res["paired_vs_5k"] = paired
    res["candidate"] = judge(res)
    pre_fixed = {"glucose_batch2/2503": "204", "glucose_batch1/1050": "119", "glucose_batch1/1066": "158"}
    res["prefixed_cases_71"] = {}
    for i, v in pre_fixed.items():
        if i not in {h["id"] for h in hum}:
            continue
        res["prefixed_cases_71"][i] = dict(
            gt=v, human_wide={f"{a}_{p}": next((dict(text=r["text"], conf=r["conf"]) for r in hrows[(a, p)] if r["id"] == i), None) for a in ARMS for p in POINTS},
            c_crop={f"{a}_{p}": next(({k: r[k] for k in ("text", "conf", "stage", "outcome")} for r in real_rows[(a, p)] if r["id"] == i), None) for a in ARMS for p in POINTS})
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), train72_json=sha_file(D72 / "train72.json"), prereg72_json=sha_file(D72 / "prereg72.json"),
                                wide_pool_json=sha_file(D72 / "pool" / "wide_pool.json"), wide_inputs_npz=sha_file(D72 / "pool" / "wide_inputs.npz"),
                                rows_oracle=sha_file(ORACLE / "rows_oracle.jsonl"), rows_real71=sha_file(D71 / "eval" / "rows_real71_b0_5000.jsonl"),
                                rows_datumo_C=sha_file(D65 / "eval" / "rows_datumo_C.jsonl"), rows_dc238_C=sha_file(D65 / "eval" / "rows_dc238_C.jsonl"),
                                protected_cache69=sha_file(D69 / "eval" / "protected_cache69.json"),
                                **{f"RDR_{a}_{p}": sha_file(D72 / "ckpt" / f"RDR_{a}_{p}.pt") for a in ARMS for p in POINTS},
                                **{f"rows_real72_{a}_{p}": sha_file(out / f"rows_real72_{a}_{p}.jsonl") for a in ARMS for p in POINTS},
                                human553_wide_npz=sha_file(out / "human553_wide.npz"), real_wide_crops_npz=sha_file(out / "real_wide_crops.npz"),
                                neg_wide_crops_npz=sha_file(out / "neg_wide_crops.npz"), human_rows72=sha_file(out / "human_rows72.jsonl"),
                                curve_rows72=sha_file(out / "curve_rows72.jsonl"), neg_rows72=sha_file(out / "neg_rows72.json"), tm_rows72=sha_file(out / "tm_rows72.jsonl"))
    res["environment"] = dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__)
    res["reproduce"] = ["cd assets_dev/train", "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_wide_glyph_72.py",
                        "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_72.py _diag/wide_lcd_glyph72_20261128/eval"]
    res["not_claimed"] = ["사람 밴드 위치 553 의 넓은 crop 은 위치를 제공한 진단 평가다 — 자동 검출 성적이 아니다.",
                          "실경로 진단은 71차 저장 C 검출 상자(같은 검출기·같은 크롭)에 확장 규칙만 적용한 값이다. 검출기 재추론 0.",
                          "독립 실촬 일반화 성적이 아니다 — 69~71차와 같은 개발 코호트다. 단일 시드."]
    res["seconds"] = round(time.perf_counter() - T0, 1)
    res["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(out / name, res)
    print("candidate", json.dumps(res["candidate"], ensure_ascii=False), "| sha", sha_file(out / name)[:16], f"{res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
