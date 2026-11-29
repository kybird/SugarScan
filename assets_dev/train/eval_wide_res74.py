"""74차 평가 — 같은 원본 범위를 384×240 직접 샘플링한 팔 R(5K/10K/20K) 대 72차 B20K 저장 행 + B20K 의 256→384 선형 확대 짝 대조 (AC#3, 2026-11-29).
카드 "넓은 LCD를 원본에서 더 높은 해상도로 읽도록 학습한다".

입력: 보호 합성 280 은 wide_inputs74.npz(val 슬라이스)의 384 직접 크롭, 사람 위치 실촬 553·C 검출 상자 실경로 2,745 는
72차 저장 rng·상자에서 같은 규칙으로 다시 만들되 256 복원 SHA 가 72차 저장과 같음을 먼저 검증하고 384 크롭을 만든다.
보호 음성 288 은 pool74 의 neg_wide_crops74.npz(256 동치 검증은 pool74 관문). 검출기 재추론 0·재렌더 0·분모·게이트·후처리 동일.
대조 72차 B20K 는 저장 행 그대로(B256). 짝 대조 B384up 은 같은 저장 256 크롭을 (384,240) 으로 선형(bilinear) 확대해
같은 B20K 체크포인트에 넣은 추론이다 — B 는 256 으로만 학습됐으므로 이 대조는 학습 분포와 다를 수 있다(기록에 명시).
주 판정(20K R 대 B256, 사후 변경 없음): ① 사람 553 raw exact 증가 ② Datumo 확정 정답 증가 ③ Datumo·DC238 오확정 비증가
④ DC238 양성 정답·보호 합성 exact 비열화 ⑤ 보호 음성 오확정 비증가. 71차 좁은 리더 참고선. CTC 시간축 32→48 변화를 기록한다.
사전 고정 6장: 204·119·158·114(73차 봉인)+211·194 — 정답·오독·빈 출력과 두 대조의 판독을 기록. 개별 사진 원인 확정 금지.

사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_wide_res74.py [--smoke --limit N]
출력 _diag/wide_lcd_resolution74_20261128/eval/ — reader74.json·curve_rows74.jsonl·human_rows74.jsonl·rows_real74_R_{step}.jsonl·
rows_real74_B384up.jsonl·neg_rows74.json·human553_wide74.npz·real_wide_crops74.npz
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import eval_wide_glyph_72 as e72
import wide_lcd_pool_72 as wp
import wide_lcd_pool_74 as w74

D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
E72 = D72 / "eval"
D74 = HERE / "_diag" / "wide_lcd_resolution74_20261128"
D71 = HERE / "_diag" / "reader_budget_curve71_20261128"
E71 = D71 / "eval"
ORACLE = HERE / "_diag" / "oracle_split_20261124" / "rows_oracle.jsonl"
B, R, UP = "B256", "R", "B384up"
PT = [5000, 10000, 20000]
KINDS = e72.KINDS
T0 = time.perf_counter()
J = e72.J
sha_file = e72.sha_file
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()
write_json = e72.write_json
eq_json = lambda a, b: json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
h16 = lambda p: sha_file(p)[:16]


def _crop384_worker(job):
    """384 크롭 워커 — 장 단위 순수 함수(디코드·256 SHA 검증·384 resize). 결과는 직렬 경로와 동일하다."""
    import cv2
    cv2.setNumThreads(1)
    import score_w_real as sw
    i, path, rng, sha_expect = job
    arr, _m = sw.load_display(path)
    c256 = wp.wide_crop(arr, rng)
    ok = hashlib.sha256(np.ascontiguousarray(c256, np.float32).tobytes()).hexdigest() == str(sha_expect)
    c384 = w74.crop74(arr, rng)
    return int(i), bool(ok), np.ascontiguousarray(c384, np.float32), [int(v) for v in rng]


def _crop384_real_worker(job):
    """실경로 384 크롭 워커 — 71차 저장 상자 복원 검증(±1px) + 256 SHA 검증 + 384 resize. 결과는 직렬 경로와 동일하다."""
    import cv2
    cv2.setNumThreads(1)
    import score_w_real as sw
    import eval_budget_curve_71 as e71
    import wide_lcd_pool_72 as wp
    import wide_lcd_pool_74 as w74
    k, path, box, sha_expect, _id, reader_sha = job
    arr, _m = sw.load_display(path)
    band, st = e71.restore_crop(arr, box, reader_sha)
    if band is None:
        return int(k), False, np.zeros((240, 384), np.float32), None
    rng = wp.wide_range(arr.shape, box)
    c256 = wp.wide_crop(arr, rng)
    ok = hashlib.sha256(np.ascontiguousarray(c256, np.float32).tobytes()).hexdigest() == str(sha_expect)
    return int(k), bool(ok), np.ascontiguousarray(w74.crop74(arr, rng), np.float32), [int(v) for v in rng[:4]]


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{round(time.perf_counter() - T0, 1)}s] {msg}", flush=True)


def load_B(step, dev):
    from train_wide_glyph_72 import WideReader
    m = WideReader().to(dev).eval()
    ck = torch.load(D72 / "ckpt" / f"RDR_B_{step}.pt", map_location=dev)
    m.load_state_dict(ck["state"])
    assert ck["step"] == step
    return m, ck


def load_R(step, dev):
    from train_wide_glyph_72 import WideReader
    m = WideReader().to(dev).eval()
    ck = torch.load(D74 / "ckpt74" / f"RDR_R_{step}.pt", map_location=dev)
    m.load_state_dict(ck["state"])
    assert ck["step"] == step
    return m, ck


def read(m, crops, dev, label=""):
    """직렬 한 장씩 forward — 72·73차 와 같은 경로(비트 동일). 배치화는 cuDNN 알고리즘 선택이 달라져 conf 가 4째 자리에서 흔들린다(smoke2 대조로 확인)."""
    import compare_ab_real_path as car
    import diagnose_bn_stats as dbn
    ts, cs_ = [], []
    with torch.no_grad():
        for j2, crop in enumerate(crops):
            seq = m.forward(torch.from_numpy(np.ascontiguousarray(crop, np.float32)).to(dev).reshape(1, 1, *crop.shape))
            s_ = seq[0].cpu().numpy()
            ts.append(car.greedy(s_))
            cs_.append(float(dbn.ctc_conf(s_)))
            if label and (j2 + 1) % 500 == 0:
                stamp(f"{label} {j2 + 1}/{len(crops)} forward")
    return ts, np.array(cs_, np.float64)


def up74(c256):
    """256×160 저장 크롭을 (384,240) 으로 선형(bilinear) 확대 — B384up 짝 대조 입력."""
    return cv2.resize(c256, (384, 240)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = (args.out or (D74 / ("eval_smoke" if args.smoke else "eval"))).resolve()
    name = "reader74_smoke.json" if args.smoke else "reader74.json"
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    import candidate_paths_smoke as cps
    from candidate_paths_smoke import set_deterministic
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr74 = J(D74 / "train74.json")
    pre74 = J(D74 / "prereg74.json")
    r72 = J(E72 / "reader72.json")
    hb = r72["hash_bindings"]
    g73 = tr74["gate"]
    reuse = dict(human553_wide_npz=E72 / "human553_wide.npz", real_wide_crops_npz=E72 / "real_wide_crops.npz", neg_wide_crops_npz=E72 / "neg_wide_crops.npz",
                 wide_inputs_npz=D72 / "pool" / "wide_inputs.npz", curve_rows72=E72 / "curve_rows72.jsonl", human_rows72=E72 / "human_rows72.jsonl",
                 rows_real72_B_20000=E72 / "rows_real72_B_20000.jsonl", neg_rows72=E72 / "neg_rows72.json")
    # exposures_eq_72B 는 gt 카운터 기록 누락(학습 자 작성 오류 — 양팔 모두 gt 키 없음)으로 dict 비교가 false 다.
    # 노출 순서 동일성은 ①지터 수락·거절 수 전부 일치 ②target 해시 일치 ③제어 5K 텐서 동치 34/34 로 증명된다 — 그 조건들로 직접 검사.
    b72exp = J(D72 / "train72.json")["arms"]["B"]["exposures"]
    g = dict(train_gate_subchecks_ok=bool(all(g73[k] is True for k in
                                              ("setup", "fixtures_ok", "init_eq_72B", "target_eq_72B", "ckpts_saved"))
                                          and g73["control_status"] == "identical" and g73["control_tensor_identity"] is True
                                          and tr74["control"]["n_equal"] == tr74["control"]["n"] == 34 and tr74["control"]["max_abs"] == 0.0
                                          and all(tr74["arm_R"]["exposures"].get(k2) == v2 for k2, v2 in b72exp.items() if k2 != "gt")
                                          and "gt" not in tr74["arm_R"]["exposures"] and tr74["smoke"] is False),
             prereg_ok=sha_file(D74 / "prereg74.json") == tr74["prereg_sha256"],
             ckpt_sha_ok=bool(all(sha_file(D74 / "ckpt74" / f"RDR_R_{p}.pt") == tr74["arm_R"]["checkpoints"][str(p)]["sha256"] for p in PT)),
             pool74_hash_ok=bool(all(sha_file(p) == pre74["input_set"][k] for k, p in
                                     (("wide_inputs74_npz", D74 / "pool" / "wide_inputs74.npz"), ("pool74_json", D74 / "pool" / "pool74.json")))),
             inputs72_hash_ok=bool(all(sha_file(p) == hb[k] for k, p in reuse.items())),
             train72_73_json_ok=bool(sha_file(D72 / "train72.json") == pre74["hash_bindings"]["train72_json"]
                                     and sha_file(HERE / "_diag" / "wide_lcd_weighted73_20261128" / "train73.json") == pre74["hash_bindings"]["train73_json"]))
    g["passed"] = bool(all(g.values()))
    write_json(out / "gate.json", g)
    print("gate", json.dumps(g, ensure_ascii=False), flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 평가를 시작하지 않는다 (gate.json)")

    lim = args.limit or 0
    # ── 72차 B256 저장 행(대조) ──
    hum72_rows = [x for x in jsonl(E72 / "human_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000]
    hum72 = {x["id"]: x for x in hum72_rows}
    val72 = {x["k"]: x for x in jsonl(E72 / "curve_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000 and x["set"] == "val280"}
    real72_rows = jsonl(E72 / "rows_real72_B_20000.jsonl")
    real72 = {x["id"]: x for x in real72_rows}
    neg72 = J(E72 / "neg_rows72.json")["neg_out"]
    wrows = {r["i"]: r for r in J(D72 / "pool" / "wide_pool.json")["rows"]}
    # ── 384 입력(72차 장면의 동일 범위) ──
    z74 = np.load(D74 / "pool" / "wide_inputs74.npz")
    z74 = np.load(D74 / "pool" / "wide_inputs74.npz")
    pos74 = {int(i): k for k, i in enumerate(z74["idx"])}
    va_idx = [int(i) for i in z74["idx"] if wrows[int(i)]["split"] == "val"]
    va_idx = va_idx[:lim] if lim else va_idx
    hz = np.load(E72 / "human553_wide.npz")
    hz_n = lim or len(hz["id"])
    hum_id = [str(s) for s in hz["id"][:hz_n]]
    hum_gt = [str(s) for s in hz["gt"][:hz_n]]
    assert hum_id == [x["id"] for x in hum72_rows][:hz_n], "사람 553 행 순서가 72차 npz 와 다르다"
    orc = {x["id"]: x for x in jsonl(ORACLE) if x.get("limit") and x.get("verify", {}).get("band_box")}

    def clipped_h(i):
        x0, y0, x1, y1 = orc[i]["verify"]["band_box"]
        w_, h_ = x1 - x0, y1 - y0
        return "clipped" if (x0 - .35 * w_ < 0 or y0 - .75 * h_ < 0 or x1 + .35 * w_ > orc[i]["disp_w"] or y1 + .75 * h_ > orc[i]["disp_h"]) else "unclipped"
    rz = np.load(E72 / "real_wide_crops.npz")
    rz_n = lim or len(rz["id"])
    real_meta = real72_rows[:rz_n]
    assert [str(s) for s in rz["id"]] == [x["id"] for x in real72_rows], "실경로 npz id 순서가 72차 행과 다르다"
    neg_n = lim or 96
    nz74 = np.load(D74 / "pool" / "neg_wide_crops74.npz")
    neg_c = {k: np.ascontiguousarray(nz74[f"crops_{k}"][:neg_n]).astype(np.float32) for k in KINDS}
    neg_meta = {k: [dict(seed=x["seed"], score=x["score"], fraction=x["fraction"]) for x in neg72[k][:neg_n]] for k in KINDS}


    # ── 대조 B256 = 72차 저장 행 재집계 ──
    vb = [val72[i] for i in va_idx]
    fl = [e72.cls(x["text"], x["value"]) for x in vb]
    strat_v = lambda fl_: dict(by_rot=e72.strat(vb, fl_, lambda x: wrows[x["k"]]["rot"]),
                               by_time_date=e72.strat(vb, fl_, lambda x: "time_or_date_included" if e72.td_of(wrows[x["k"]]) else "without"),
                               by_profile=e72.strat(vb, fl_, lambda x: wrows[x["k"]]["profile"]), by_digit_n=e72.strat(vb, fl_, lambda x: len(str(wrows[x["k"]]["value"]))),
                               by_clipped=e72.strat(vb, fl_, lambda x: "clipped" if any(wrows[x["k"]]["clipped"]) else "unclipped"))
    res = dict(scope="74차 평가 — 384×240 직접 샘플링 팔 R(5K/10K/20K) 대 72차 B20K 저장 행(B256) + B256 의 256→384 확대 짝 대조(B384up). 20K 고정 주 비교.",
               device=dev, smoke=bool(args.smoke), gate=g, synthetic_val280={}, human553={}, real_path={}, negatives={},
               up_note="B384up 은 72차 저장 256 크롭를 (384,240) bilinear 확대해 같은 B20K 에 넣은 짝 대조다 — B 는 256 으로만 학습됐으므로 학습 분포와 다를 수 있다.",
               ctc_note="R 팔 CTC 입력 시퀀스 길이 48(8배 다운샘플) — B256 은 32(AC#2 기록).")
    res["synthetic_val280"][B] = dict(raw=e72.metrics(fl, None), **strat_v(fl))
    hb_ = [hum72[i] for i in hum_id]
    flh = [e72.cls(x["text"], x["gt"]) for x in hb_]
    res["human553"][B] = dict(raw=e72.metrics(flh, None), by_corpus=e72.strat(hb_, flh, lambda x: x["corpus"]), by_digit_n=e72.strat(hb_, flh, lambda x: len(x["gt"])),
                              by_clipped=e72.strat(hb_, flh, lambda x: clipped_h(x["id"])))

    def raw_exact_of(rows_):
        posr = [r for r in rows_ if r["positive"]]
        return dict(real_pos=sum(r["raw_correct"] for r in posr), first_missing=sum(r["first_missing"] for r in posr), last_missing=sum(r["last_missing"] for r in posr),
                    more_digits=sum(r["more_digits"] for r in posr), blank=sum(r["blank"] for r in posr))
    import candidate_paths_smoke as cps
    jr = lambda r: cps.classify_v2(r["detector_score"], r["detector_fraction"], r["text"], r["conf"], dict(source=r["source"], value=r["gt"]))
    res["real_path"][B] = dict(e72.agg_real(real72_rows[:rz_n]), raw_exact=raw_exact_of(real72_rows[:rz_n]))
    neg_rows_b = {k: [dict(seed=m["seed"], score=m["score"], fraction=m["fraction"], text=x["B_20000"]["text"], conf=x["B_20000"]["conf"]) for m, x in zip(neg_meta[k], neg72[k][:neg_n])] for k in KINDS}
    res["negatives"][B] = e72.agg_neg(neg_rows_b)
    if not lim:
        chk = dict(val280=eq_json(res["synthetic_val280"][B]["raw"], r72["synthetic_val280"]["B"]["20000"]["raw"]),
                   human=eq_json(res["human553"][B]["raw"], r72["human553"]["B"]["20000"]["raw"]),
                   real=eq_json({k: res["real_path"][B][k] for k in ("datumo", "dc238", "real", "raw_exact")}, {k: r72["real_path"]["B"]["20000"][k] for k in ("datumo", "dc238", "real", "raw_exact")}),
                   negatives=eq_json(res["negatives"][B], r72["negatives"]["B"]["20000"]))
        res["reuse72_check"] = dict(ok=bool(all(chk.values())), **chk)
    for a in (R, UP):
        res["synthetic_val280"][a] = {}
        res["human553"][a] = {}
        res["real_path"][a] = {}
        res["negatives"][a] = {}
    real_pos = [x["id"] for x in real_meta]
    curve_rows, hum_rows = [], []

    # ── 사람 553·실경로 2,745 의 384 직접 크롭 — 256 복원 SHA 검증 뒤 같은 범위에서 재계산 ──
    import score_w_real as sw
    import eval_budget_curve_71 as e71
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _i, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing
    by_id = {p["id"]: p for p in photos}
    stamp(f"사람 553 384 크롭 병렬 빌드 시작(12워커)")
    import multiprocessing as mp
    jobs = [(k, by_id[i]["path"], [int(v) for v in hz["rng"][k]], str(hz["crop_sha"][k])) for k, i in enumerate(hum_id)]
    with mp.Pool(12) as pool:
        res_h = pool.map(_crop384_worker, jobs, chunksize=4)
    h384 = np.zeros((hz_n, w74.H74, w74.W74), np.float32)
    h_verify, h_rngs = [], []
    for k, ok, c384, rng in res_h:
        h384[k] = c384
        h_verify.append(bool(ok))
        h_rngs.append(rng)
    assert all(h_verify), f"사람 256 복원 SHA 불일치 {sum(1 for v in h_verify if not v)}장"
    stamp(f"사람 384 완료 {hz_n}장 — 불일치 0")
    np.savez_compressed(out / "human553_wide74.npz", crops=h384, id=hz["id"], gt=hz["gt"], rng=np.array(h_rngs, np.int64),
                        crop_sha256_384=[sha_bytes(np.ascontiguousarray(h384[k], np.float32).tobytes()) for k in range(hz_n)])
    rows71 = [json.loads(l) for l in (E71 / "rows_real71_b0_5000.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    crow = {r["id"]: r for c in ("datumo", "dc238") for r in (json.loads(l) for l in (HERE / "_diag" / "on_dedup65_20261127" / "eval" / f"rows_{c}_C.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    stamp(f"실경로 2,745 384 크롭 병렬 빌드 시작(12워커)")
    rjobs = []
    for k, x in enumerate(real_meta):
        box = [float(v) for v in x["pred_box_display"]]
        rjobs.append((k, by_id[x["id"]]["path"], box, str(rz["crop_sha"][k]), x["id"], crow[x["id"]]["reader_input_sha256"]))
    res_r = None
    import multiprocessing as mp2
    with mp2.Pool(12) as pool:
        res_r = pool.map(_crop384_real_worker, rjobs, chunksize=4)
    r384 = np.zeros((rz_n, w74.H74, w74.W74), np.float32)
    r_verify, r_rngs = [], []
    for k, ok, c384, rng in res_r:
        r_verify.append(bool(ok))
        r384[k] = c384
        r_rngs.append(rng if rng else None)
    assert all(r_verify), f"실경로 256 복원 SHA 불일치 {sum(1 for v in r_verify if not v)}장"
    stamp(f"실경로 384 완료 {rz_n}장 — 불일치 0")
    np.savez_compressed(out / "real_wide_crops74.npz", crops=r384, id=rz["id"], crop_sha256_384=[sha_bytes(np.ascontiguousarray(r384[k], np.float32).tobytes()) for k in range(rz_n)],
                        rng=np.array([v if v else [-1, -1, -1, -1] for v in r_rngs], np.int64))

    # ── 팔 루프: B384up(20K) + R(5K/10K/20K) — val280·human553·실경로·음성 ──
    mB, _ = load_B(20000, dev)
    z72 = np.load(D72 / "pool" / "wide_inputs.npz")
    pos72 = {int(i): k for k, i in enumerate(z72["idx"])}
    crops74_all = z74["crops"]                             # NpzFile 멤버는 매 접근마다 전체 해제 — 1회만 읽는다(20차 함정)
    crops72_all = z72["crops"]
    hz_crops_all = hz["crops"]
    rz_crops_all = rz["crops"]
    nz72 = np.load(E72 / "neg_wide_crops.npz")
    nz72_all = {k: nz72[f"crops_{k}"] for k in KINDS}
    neg_out = {}
    for arm, p, m in ((UP, 20000, mB), (R, 5000, load_R(5000, dev)[0]), (R, 10000, load_R(10000, dev)[0]), (R, 20000, load_R(20000, dev)[0])):
        arm_key = f"{arm}_{p}" if arm == R else arm
        stamp(f"arm {arm_key} 시작")
        # 1) 보호 합성 val280
        val_c = np.stack([up74(np.ascontiguousarray(crops72_all[pos72[i]], np.float32)) for i in va_idx]) if arm == UP else np.stack([np.ascontiguousarray(crops74_all[pos74[i]], np.float32) for i in va_idx])
        t, c = read(m, val_c, dev, f"{arm_key} val280")
        fl = [e72.cls(t_, wrows[i]["value"]) for i, t_ in zip(va_idx, t)]
        curve_rows += [dict(arm=arm_key, step=p, set="val280", k=i, value=wrows[i]["value"], text=t_, conf=float(c_)) for i, t_, c_ in zip(va_idx, t, c)]
        res["synthetic_val280"][arm_key] = dict(raw=e72.metrics(fl, None), **strat_v(fl))
        # 2) 사람 553
        hum_c = np.stack([up74(np.ascontiguousarray(hz_crops_all[k], np.float32)) for k in range(hz_n)]) if arm == UP else np.ascontiguousarray(h384, np.float32)
        t, c = read(m, hum_c, dev, f"{arm_key} human")
        fl = [e72.cls(t_, g_) for t_, g_ in zip(t, hum_gt)]
        rows_h = [dict(arm=arm_key, step=p, id=i, corpus=hum72[i]["corpus"], gt=g_, text=t_, conf=float(c_)) for i, g_, t_, c_ in zip(hum_id, hum_gt, t, c)]
        hum_rows += rows_h
        res["human553"][arm_key] = dict(raw=e72.metrics(fl, None), by_corpus=e72.strat(rows_h, fl, lambda x: x["corpus"]), by_digit_n=e72.strat(rows_h, fl, lambda x: len(x["gt"])),
                                        by_clipped=e72.strat(rows_h, fl, lambda x: clipped_h(x["id"])))
        # 3) 실경로 2,745 — 저장 검출 상자·문턱·반환 규칙 classify_v2
        real_c = np.stack([up74(np.ascontiguousarray(rz_crops_all[k], np.float32)) for k in range(rz_n)]) if arm == UP else np.ascontiguousarray(r384, np.float32)
        t, c = read(m, real_c, dev, f"{arm_key} real")
        rr = []
        for x, t_, c_ in zip(real_meta, t, c):
            jj = cps.classify_v2(x["detector_score"], x["detector_fraction"], t_, c_, dict(source=x["source"], value=x["gt"]))
            rr.append(dict(id=x["id"], corpus=x["corpus"], positive=x["positive"], gt=x["gt"], source=x["source"], detector_score=x["detector_score"],
                           detector_fraction=x["detector_fraction"], pred_box_display=x["pred_box_display"], text=t_, conf=float(c_), stage=jj["stage"], outcome=jj["outcome"],
                           raw_correct=bool(jj["raw_correct"]), **e72.cls(t_, x["gt"])))
        with open(out / f"rows_real74_{arm_key}.jsonl", "w", encoding="utf-8") as f:
            for r2 in rr:
                f.write(json.dumps(r2, ensure_ascii=False) + chr(10))
        res["real_path"][arm_key] = dict(e72.agg_real(rr), raw_exact=raw_exact_of(rr))
        # 4) 보호 음성 288
        for kind in KINDS:
            neg_c_arm = np.stack([up74(np.ascontiguousarray(nz72_all[kind][j], np.float32)) for j in range(neg_n)]) if arm == UP else neg_c[kind]
            t, c = read(m, neg_c_arm, dev, f"{arm_key} neg")
            neg_out.setdefault(kind, [dict(seed=mt["seed"], score=mt["score"], fraction=mt["fraction"]) for mt in neg_meta[kind]])
            for j, (mt, t_, c_) in enumerate(zip(neg_meta[kind], t, c)):
                jj = cps.classify_v2(mt["score"], mt["fraction"], t_, c_, dict(source="synthetic_negative", value=None))
                neg_out[kind][j][arm_key] = dict(text=t_, conf=round(float(c_), 6), stage=jj["stage"], outcome=jj["outcome"])
        neg_rows_arm = {kind: [dict(seed=mt["seed"], score=mt["score"], fraction=mt["fraction"], text=q[arm_key]["text"], conf=q[arm_key]["conf"]) for mt, q in zip(neg_meta[kind], neg_out[kind][:neg_n])] for kind in KINDS}
        res["negatives"][arm_key] = e72.agg_neg(neg_rows_arm)
        ag = res["real_path"][arm_key]
        print(f"  {arm_key}: val280 {res['synthetic_val280'][arm_key]['raw']['exact']}/{len(va_idx)} · human {res['human553'][arm_key]['raw']['exact']}/{hz_n} · real {ag['real']['correct']}/{ag['real']['wrong']} · neg {res['negatives'][arm_key]['total_confirmed']}", flush=True)
    stamp("전 팔 완료 — 행·npz 저장 시작")
    write_json(out / "neg_rows74.json", dict(neg_in={k: [dict(seed=q["seed"], score=q["score"], fraction=q["fraction"]) for q in neg_meta[k]] for k in KINDS}, neg_out=neg_out))
    with open(out / "human_rows74.jsonl", "w", encoding="utf-8") as f:
        for r2 in hum_rows:
            f.write(json.dumps(r2, ensure_ascii=False) + chr(10))
    with open(out / "curve_rows74.jsonl", "w", encoding="utf-8") as f:
        for r2 in curve_rows:
            f.write(json.dumps(r2, ensure_ascii=False) + chr(10))


    # ── 사전 고정 6장 + 짝 전이 + 판정 ──
    arm_keys = (UP,) + tuple(f"R_{q}" for q in PT)
    real_by = {ak: {r2["id"]: r2 for r2 in jsonl(out / f"rows_real74_{ak}.jsonl")} for ak in arm_keys}
    pfx = {}
    for i, v in pre74["prefixed"].items():
        if i not in hum_id:
            continue
        st = lambda t2, g2: "blank" if not t2 else ("correct" if t2 == g2 else "misread")
        rec = dict(gt=v, human_wide={"B256_20000": dict(text=hum72[i]["text"], conf=hum72[i]["conf"], status=st(hum72[i]["text"], v))}, c_crop={})
        for ak in arm_keys:
            x = next((r2 for r2 in hum_rows if r2["arm"] == ak and r2["id"] == i), None)
            if x is not None:
                rec["human_wide"][ak] = dict(text=x["text"], conf=x["conf"], status=st(x["text"], v))
        if i in real72 and i in real_pos:
            rb_ = real72[i]
            rec["c_crop"]["B256_20000"] = dict(text=rb_["text"], conf=rb_["conf"], stage=rb_["stage"], outcome=rb_["outcome"], status=st(rb_["text"], v),
                                               detector_score=rb_["detector_score"], detector_fraction=rb_["detector_fraction"])
            for ak in arm_keys:
                x = real_by[ak][i]
                rec["c_crop"][ak] = dict(text=x["text"], conf=x["conf"], stage=x["stage"], outcome=x["outcome"], status=st(x["text"], v))
        pfx[i] = rec
    res["prefixed_cases"] = pfx

    hw = {ak: [r2 for r2 in hum_rows if r2["arm"] == ak] for ak in arm_keys}
    vw = {ak: [r2 for r2 in curve_rows if r2["arm"] == ak and r2["set"] == "val280"] for ak in arm_keys}
    sub = lambda rows_, f_: [r2 for r2 in rows_ if f_(r2)]
    isd = lambda r2: r2["corpus"] == "datumo"
    isdc = lambda r2: r2["corpus"] == "dc238" and r2["positive"]
    rw20 = jsonl(out / "rows_real74_R_20000.jsonl")
    negzip = {k: list(zip(neg72[k][:neg_n], neg_out[k][:neg_n])) for k in KINDS}
    paired = dict(
        human_exact=e72.trans(hb_, hw["R_20000"], lambda r2: r2["id"], lambda r2: r2["text"] == r2["gt"]),
        val280_exact=e72.trans(vb, vw["R_20000"], lambda r2: r2["k"], lambda r2: r2["text"] == r2["value"]),
        datumo_correct=e72.trans(sub(real72_rows[:rz_n], isd), sub(rw20, isd), lambda r2: r2["id"], lambda r2: jr(r2)["outcome"] == "correct"),
        datumo_wrong=e72.trans(sub(real72_rows[:rz_n], isd), sub(rw20, isd), lambda r2: r2["id"], lambda r2: jr(r2)["outcome"] == "wrong"),
        dc238_positive_correct=e72.trans(sub(real72_rows[:rz_n], isdc), sub(rw20, isdc), lambda r2: r2["id"], lambda r2: jr(r2)["outcome"] == "correct"),
        dc238_positive_wrong=e72.trans(sub(real72_rows[:rz_n], isdc), sub(rw20, isdc), lambda r2: r2["id"], lambda r2: jr(r2)["outcome"] == "wrong"),
        negatives={k: dict(n=neg_n, new_confirmed=sum(1 for bx, wx in negzip[k] if bx["B_20000"]["stage"] != "confirmed" and wx["R_20000"]["stage"] == "confirmed"),
                           recovered_confirmed=sum(1 for bx, wx in negzip[k] if bx["B_20000"]["stage"] == "confirmed" and wx["R_20000"]["stage"] != "confirmed")) for k in KINDS})
    paired["negatives"]["total"] = dict(new_confirmed=sum(v["new_confirmed"] for k, v in paired["negatives"].items() if k in KINDS),
                                        recovered_confirmed=sum(v["recovered_confirmed"] for k, v in paired["negatives"].items() if k in KINDS))
    res["paired_vs_72B"] = paired
    hB, hR = res["human553"][B]["raw"]["exact"], res["human553"]["R_20000"]["raw"]["exact"]
    rB, rR = res["real_path"][B], res["real_path"]["R_20000"]
    vB, vR = res["synthetic_val280"][B]["raw"]["exact"], res["synthetic_val280"]["R_20000"]["raw"]["exact"]
    nB, nR = res["negatives"][B]["total_confirmed"], res["negatives"]["R_20000"]["total_confirmed"]
    cond = dict(c1_human553_raw_exact_increases=bool(hR > hB),
                c2_datumo_confirmed_correct_increases=bool(rR["datumo"]["positive"]["correct"] > rB["datumo"]["positive"]["correct"]),
                c3a_datumo_misconfirm_not_increases=bool(rR["datumo"]["positive"]["wrong"] <= rB["datumo"]["positive"]["wrong"]),
                c3b_dc238_misconfirm_not_increases=bool(rR["dc238"]["positive"]["wrong"] <= rB["dc238"]["positive"]["wrong"]),
                c4a_dc238_positive_correct_not_decreases=bool(rR["dc238"]["positive"]["correct"] >= rB["dc238"]["positive"]["correct"]),
                c4b_val280_exact_not_decreases=bool(vR >= vB),
                c5_negatives_misconfirm_not_increases=bool(nR <= nB))
    cond["all_pass"] = bool(all(cond.values()))
    res["candidate"] = cond
    res["candidate_B384up"] = dict(note="짝 대조 — 학습 분포와 다를 수 있다(256 으로만 학습한 B20K 에 384 확대 입력). 판정 조건이 아니다.",
        human553_raw=res["human553"][UP]["raw"]["exact"], val280_raw=res["synthetic_val280"][UP]["raw"]["exact"],
        real_correct=res["real_path"][UP]["real"]["correct"], real_wrong=res["real_path"][UP]["real"]["wrong"], neg_confirmed=res["negatives"][UP]["total_confirmed"])
    c71 = J(E71 / "curve71.json")
    s71 = c71["real_path"]["b0"]["20000"]["summary"]
    res["reference_narrow_71"] = dict(note="71차 좁은 밴드 크롭 리더 b0 20K — 참고선일 뿐이다(입력 크기·학습 축이 다른 리더).", val280_exact=c71["curves"]["b0"]["20000"]["val280"]["exact"],
                                      human553_exact=c71["curves"]["b0"]["20000"]["human553"]["exact"], real_correct=s71["real"]["correct"], real_wrong=s71["real"]["wrong"])
    arm_keys2 = (UP,) + tuple(f"R_{q}" for q in PT)
    res["hash_bindings"] = dict(
        script_sha256=sha_file(Path(__file__)), eval_wide_glyph_72=sha_file(HERE / "eval_wide_glyph_72.py"), train74_json=sha_file(D74 / "train74.json"),
        prereg74_json=sha_file(D74 / "prereg74.json"), pool74_json=sha_file(D74 / "pool" / "pool74.json"), wide_inputs74_npz=sha_file(D74 / "pool" / "wide_inputs74.npz"),
        neg_wide_crops74_npz=sha_file(D74 / "pool" / "neg_wide_crops74.npz"),
        human553_wide74_npz=sha_file(out / "human553_wide74.npz"), real_wide_crops74_npz=sha_file(out / "real_wide_crops74.npz"),
        **{f"RDR_R_{q}": sha_file(D74 / "ckpt74" / f"RDR_R_{q}.pt") for q in PT},
        **{f"rows_real74_{ak}": sha_file(out / f"rows_real74_{ak}.jsonl") for ak in arm_keys2},
        curve_rows74=sha_file(out / "curve_rows74.jsonl"), human_rows74=sha_file(out / "human_rows74.jsonl"), neg_rows74=sha_file(out / "neg_rows74.json"),
        reader72_json=sha_file(E72 / "reader72.json"),
        **{k: sha_file(p2) for k, p2 in reuse.items()},
        train72_json=sha_file(D72 / "train72.json"), train73_json=sha_file(HERE / "_diag" / "wide_lcd_weighted73_20261128" / "train73.json"),
        curve71_json=sha_file(E71 / "curve71.json"), rows_oracle=sha_file(ORACLE))
    res["environment"] = dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__)
    res["reproduce"] = ["cd assets_dev/train", "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_wide_res74.py",
                        "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_74.py _diag/wide_lcd_resolution74_20261128/eval"]
    res["not_claimed"] = ["사람 위치 실촬 553 의 넓은 crop 은 위치를 제공한 진단 평가다 — 자동 검출 성적이 아니다.",
                          "대조 72차 B20K 는 72차 저장 행이다(같은 입력·같은 규칙). 검출기 재추론 0·재렌더 0.",
                          "B384up 짝 대조는 학습 분포와 다를 수 있다 — 256 으로만 학습한 모델에 확대 입력을 넣은 것이다.",
                          "R 팔 CTC 시간축은 48 — B256 은 32. 길이 변화가 판독에 미치는 효과는 이 평가로 분리하지 않았다.",
                          "단일 시드·같은 개발 코호트(69~73차)라 독립 실촬 일반화 성적이 아니다."]
    res["seconds"] = round(time.perf_counter() - T0, 1)
    res["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(out / name, res)
    print("candidate", json.dumps(res["candidate"], ensure_ascii=False), "| sha", h16(out / name), f"{res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
