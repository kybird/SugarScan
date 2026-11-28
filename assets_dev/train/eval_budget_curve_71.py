"""71차 — 학습량 20K 곡선 평가 (2026-11-28). 검토자 카드 "학습량을 늘려 합성 리더의 실촬 일반화 곡선을 비교한다" AC#2·AC#3.

학습(train_budget_curve_71.py)은 끝났고 체크포인트는 _diag/reader_budget_curve71_20261128/ckpt/ 에 있다.
- AC#2 세 곡선(22차 자와 같은 식: dbn.decode batch=1 · dbn.text_metrics): ① 학습 장면 고정 train slice 의 CTC loss·raw exact
  — 22차 정의 train_slice(tr_idx[:256]) 와 prereg71 이 봉인한 전체 train GT 크롭(1,585) 둘 다 기록 ② 보호 280(GT 크롭)의
  loss·raw exact·오답 ③ 위치 라벨 553 실촬의 기존 사람 크롭(봉인 human553_crops.npz)의 raw exact·자릿수 누락.
  체크포인트 1K·2.5K·5K·7.5K·10K·15K·20K × 두 팔. A 의 1K·2.5K·5K 는 22차 기록과 대조한다.
- AC#3 실경로는 5K·10K·20K만: 5K 저장 채점행(A=r5k 열, B=r12 열, 70차 평가 행)은 체크포인트 텐서 동치·입력 SHA 동일성을
  확인하고 재사용한다. 10K·20K 는 69~70차 저장 크롭·게이트·입력 SHA·후처리로 새 리더만 판독한다 — 검출기 재추론 0·재렌더 0.
- 실촬은 훈련·모델 선택·문턱 조정에 쓰지 않는다. 같은 개발 코호트이므로 독립 실촬 일반화 성적이 아니다. 단일 시드·20K 밖은 미확인.
- '상승' 읽기 선(이 자 머리에 실행 전 고정, RISE_MIN=5): 5K 대비 raw exact 증가가 +5 장 이상이면 '올랐다'로 읽는다. **잰 잡음 폭이
  아니다** — 리더 시드 반복이 없어 +5 는 읽기 보조 선일 뿐이고 판정은 검토자 몫이다. 원수치(증감)와 선 1·5·10 에서의 라벨을 함께 적는다.

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  eval_budget_curve_71.py [--out _diag/reader_budget_curve71_20261128/eval] [--smoke]
"""
import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D71 = HERE / "_diag" / "reader_budget_curve71_20261128"
D70 = HERE / "_diag" / "reader_codebn70_20261128"
D69 = HERE / "_diag" / "reader_codeblank69_20261127"
D65 = HERE / "_diag" / "on_dedup65_20261127"
ORACLE = HERE / "_diag" / "oracle_split_20261124"
RB = HERE / "_diag" / "reader_budget_20261125"
A, B = "b0", "b12"
ARMS = (A, B)
ARM_NAME = {A: "기준 A(0%)", B: "68차 계보 B(12.5%)"}
COL5 = {A: "r5k", B: "r12"}                                        # 5K 저장 채점행 — 70차 평가의 열
CKPTS = [1000, 2500, 5000, 7500, 10000, 15000, 20000]
POINTS = [5000, 10000, 20000]
RISE_MIN = 5
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    import verify_path_contract_32 as vpc
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def missing_cls(raw, gt):
    raw = "" if raw is None else str(raw).strip()
    g = "" if gt is None else str(gt)
    if not raw or not g or raw == g:
        return None
    if len(raw) == len(g) - 1 and raw == g[1:]:
        return "first_missing"
    if len(raw) == len(g) - 1 and raw == g[:-1]:
        return "last_missing"
    return None


def read_set(rdr, crops, values, with_loss, dev):
    """22차 dbn.decode(batch=1)·text_metrics 와 같은 식 — 한 장씩 순전파해 (text, conf), 같은 순전파에서 CTC loss."""
    import candidate_paths_smoke as cps
    import compare_ab_real_path as car
    import diagnose_bn_stats as dbn
    import verify_path_contract_32 as vpc
    texts, confs, losses = [], [], []
    with torch.no_grad():
        for k, (crop, value) in enumerate(zip(crops, values)):
            seq = rdr(torch.from_numpy(np.asarray(crop, np.float32)).to(dev).reshape(1, 1, *crop.shape))
            s_ = seq[0].cpu().numpy()
            texts.append(car.greedy(s_))
            confs.append(dbn.ctc_conf(s_))
            if with_loss:
                losses.append(float(vpc.ctc_batch(seq, [value])))
    ex = [t == v for t, v in zip(texts, values)]
    wrong = [t != "" and not e for t, e in zip(texts, ex)]
    miss = Counter(x for t, v in zip(texts, values) if (x := missing_cls(t, v)))
    out = dict(n=len(ex), exact=sum(ex), raw_exact_rate=round(sum(ex) / max(1, len(ex)), 4), wrong=wrong.count(True),
               blank=sum(t == "" for t in texts), first_missing=miss.get("first_missing", 0), last_missing=miss.get("last_missing", 0),
               exact_conf=sum(e and c >= cps.READ_CONF for e, c in zip(ex, confs)),
               wrong_conf=sum(w and c >= cps.READ_CONF for w, c in zip(wrong, confs)),
               mean_conf=round(float(np.mean(confs)), 5) if confs else None)
    if with_loss:
        out.update(ctc_loss_mean=round(float(np.mean(losses)), 6), ctc_loss_median=round(float(np.median(losses)), 6))
    return out, texts, confs, losses


def load_ckpt(arm, step, dev):
    from candidate_paths_smoke import CandidateBReader
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(D71 / "ckpt" / f"RDR_{arm}_{step}.pt", map_location=dev)["state"])
    return rdr


def restore_crop(arr, box, want_sha):
    """§56 경로 — 저장 상자로 잘라 SHA 가 맞는지, 어긋나면 네 경계 ±1px 81탐색. (crop, status)."""
    import score_w_real as sw
    from candidate_paths_smoke import crop_loader_path, crop_pixel_range
    crop = crop_loader_path(arr, box)
    if crop is not None and sw.tensor_sha(crop) == want_sha:
        return crop, "same"
    H, W = arr.shape[:2]
    rng0 = crop_pixel_range(arr.shape, box)
    if rng0 is not None:
        PX0, PY0, PX1, PY1 = rng0
        for d0 in (-1, 0, 1):
            for d1 in (-1, 0, 1):
                for d2 in (-1, 0, 1):
                    for d3 in (-1, 0, 1):
                        P = (PX0 + d0, PY0 + d1, PX1 + d2, PY1 + d3)
                        if not (0 <= P[0] < P[2] <= W and 0 <= P[1] < P[3] <= H):
                            continue
                        cand = cv2.resize(arr[P[1]:P[3], P[0]:P[2]], (144, 96)).astype(np.float32) / 255.0 - 0.5
                        if sw.tensor_sha(cand) == want_sha:
                            return cand, "recovered"
    return None, "no_crop"


def restore_real(limit=0):
    """실촬 2,745 크롭을 70차와 같은 경로로 복원(검출기 재추론 0): 70차 저장 행의 pred_box_display → 65차 C 행 reader_input_sha256."""
    import score_w_real as sw
    rows70 = rows_real70()
    crow = {r["id"]: r for c in ("datumo", "dc238") for r in (json.loads(l) for l in (D65 / "eval" / f"rows_{c}_C.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _info, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745
    by_id = {p["id"]: p for p in photos}
    items, sha_fail = [], []
    for r in rows70[: (limit or len(rows70))]:
        arr, _meta = sw.load_display(by_id[r["id"]]["path"])
        crop, status = (None, "no_crop")
        if r["a_crop"]:
            crop, status = restore_crop(arr, [float(v) for v in r["pred_box_display"]], crow[r["id"]]["reader_input_sha256"])
            if crop is None:
                sha_fail.append(dict(id=r["id"]))
                continue
        items.append(dict(row=r, crop=crop, status=status))
    return items, sha_fail


def real_read(rdr, items, val_c, neg_c, dev):
    """새 리더만 판독 — 실촬·val280·음성 288 저장 크롭. classify_v2 는 집계에서 다시 적용한다(70차와 같은 경로)."""
    import diagnose_selector_geometry as dsg
    real, val, neg = [], [], {}
    with torch.no_grad():
        for x in items:
            t, c = dsg.read_one(rdr, x["crop"])
            r = x["row"]
            real.append(dict(id=r["id"], corpus=r["corpus"], positive=r["positive"], gt=r["gt"], source=r["source"],
                             detector_score=r["detector_score"], detector_fraction=r["detector_fraction"], pred_box_display=r["pred_box_display"], text=t, conf=c))
        for v in val_c:
            t, c = dsg.read_one(rdr, v["crop"])
            val.append(dict(i=v["i"], value=v["value"], score=v["score"], fraction=v["fraction"], text=t, conf=c))
        for kind, rr in neg_c.items():
            neg[kind] = []
            for q in rr:
                t, c = dsg.read_one(rdr, q["crop"]) if q["crop"] is not None else ("", 0.0)
                neg[kind].append(dict(seed=q["seed"], score=q["score"], fraction=q["fraction"], text=t, conf=c))
    return real, val, neg


def rows_real70():
    return [json.loads(l) for l in (D70 / "eval" / "rows_real70.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def load_protected(limit=0):
    """보호 양성 280·음성 288 — 69차 보호 캐시(상자·점수·크롭 SHA)·크롭 npz 재사용(70차 평가와 같은 경로, 재렌더 0)."""
    import score_w_real as sw
    cache69 = J(D69 / "eval" / "protected_cache69.json")
    z = np.load(D69 / "eval" / "protected_crops69.npz")
    near = lambda a, b: abs(float(a) - float(b)) <= 1e-9
    val_c, val_i = [], [int(v) for v in z["val_i"]]
    for k_, row in enumerate(J(D70 / "eval" / "val_rows70.json")):
        i, vc = row["i"], cache69["val"][str(row["i"])]
        crop = np.ascontiguousarray(z["val"][k_]).astype(np.float32)
        assert val_i[k_] == i and sw.tensor_sha(crop) == vc["crop_sha"] and near(row["score"], vc["score"]) and near(row["fraction"], vc["fraction"]), ("val", i)
        val_c.append(dict(i=i, value=row["value"], score=vc["score"], fraction=vc["fraction"], crop=crop))
    neg_c, k_npz = {}, 0
    for kind, rr in J(D70 / "eval" / "neg_rows70.json")["neg_out"].items():
        neg_c[kind] = []
        for j, row in enumerate(rr):
            cc, crop = cache69["neg"][kind][j], None
            if cc["crop_sha"] is not None:
                crop = np.ascontiguousarray(z["neg"][k_npz]).astype(np.float32)
                k_npz += 1
                assert sw.tensor_sha(crop) == cc["crop_sha"] and row["seed"] == cc["seed"] and near(row["score"], cc["score"]) and near(row["fraction"], cc["fraction"]), ("neg", kind, cc["seed"])
            neg_c[kind].append(dict(seed=cc["seed"], score=cc["score"], fraction=cc["fraction"], crop=crop))
    assert k_npz == z["neg"].shape[0] == 287 and len(val_c) == 280 and sum(len(v) for v in neg_c.values()) == 288
    if limit:
        val_c = val_c[:limit]
        neg_c = {k: v[:limit] for k, v in neg_c.items()}
    return val_c, neg_c


def stored_5k(arm, limit=0):
    """5K 저장 채점행 — 70차 평가의 r5k(A)·r12(B) 열을 그대로(같은 C 검출기·같은 크롭·같은 classify_v2). conf 는 소수 5자리 반올림 값."""
    col = COL5[arm]
    rows70 = rows_real70()
    real = [dict(id=r["id"], corpus=r["corpus"], positive=r["positive"], gt=r["gt"], source=r["source"], detector_score=r["detector_score"],
                 detector_fraction=r["detector_fraction"], pred_box_display=r["pred_box_display"], text=r[col]["text"], conf=r[col]["conf"], stored=True) for r in rows70]
    val = [dict(i=r["i"], value=r["value"], score=r["score"], fraction=r["fraction"], text=r[col]["text"], conf=r[col]["conf"], stored=True)
           for r in J(D70 / "eval" / "val_rows70.json")]
    neg = {kind: [dict(seed=r["seed"], score=r["score"], fraction=r["fraction"], text=r[col]["text"], conf=r[col]["conf"], stored=True) for r in rr]
           for kind, rr in J(D70 / "eval" / "neg_rows70.json")["neg_out"].items()}
    if limit:
        real, val, neg = real[:limit], val[:limit], {k: v[:limit] for k, v in neg.items()}
    return real, val, neg


def same_read(fresh, stored, key, full=True):
    """같은 체크포인트로 다시 읽은 결과가 저장 행과 같은지 — 판독문 전부 일치·conf 차이 ≤ 1e-5(저장 행은 5자리 반올림).
    full(정본)에서는 키 집합이 같아야 한다 — 연기(smoke)는 앞 부분만 겹친다."""
    f, s = {key(r): r for r in fresh}, {key(r): r for r in stored}
    if full:
        assert set(f) == set(s), ("키 집합이 다르다", len(f), len(s))
    s = {k: s[k] for k in f}
    text_eq = sum(f[k]["text"] == s[k]["text"] for k in f)
    return dict(n=len(f), text_equal=text_eq, max_conf_diff=round(max(abs(float(f[k]["conf"]) - float(s[k]["conf"])) for k in f), 7),
                ok=bool(text_eq == len(f) and all(abs(float(f[k]["conf"]) - float(s[k]["conf"])) <= 1e-5 for k in f)))


def outcome_counts(rows, judge):
    """70차 eval_reader_codebn_70.outcome_counts 와 같은 항목 — 5K 재집계가 70차 기록과 항목별로 같은지 보기 위해."""
    cnt = Counter(judge(r)["outcome"] for r in rows)
    miss = Counter(x for r in rows if (x := missing_cls(r["text"], r.get("gt", r.get("value")))))
    return dict(n=len(rows), correct=cnt["correct"], wrong=cnt["wrong"], unconfirmed=cnt["unconfirmed"],
                blank=sum(1 for r in rows if not str(r["text"] or "").strip()), first_missing=miss["first_missing"], last_missing=miss["last_missing"],
                stage=dict(Counter(judge(r)["stage"] for r in rows)))


def agg(real, val, neg, hb553=None):
    """70차 집계와 같은 정의 — 실촬 양성은 확정(correct/wrong)·나머지 unconfirmed, 함정·음성은 확정 수, 보호 양성은 classify_v2."""
    import candidate_paths_smoke as cps
    import verify_path_contract_32 as vpc
    jr = lambda r: cps.classify_v2(r["detector_score"], r["detector_fraction"], r["text"], r["conf"], dict(source=r["source"], value=r["gt"]))
    jv = lambda r: cps.classify_v2(r["score"], r["fraction"], r["text"], r["conf"], dict(source="human", value=r["value"]))
    jn = lambda r: cps.classify_v2(r["score"], r["fraction"], r["text"], r["conf"], dict(source="synthetic_negative", value=None))
    out = {}
    for c in ("datumo", "dc238"):
        rs = [r for r in real if r["corpus"] == c]
        pos, trap = [r for r in rs if r["positive"]], [r for r in rs if not r["positive"]]
        out[c] = dict(n=len(rs), positive=outcome_counts(pos, jr),
                      trap=dict(n=len(trap), confirmed=sum(jr(r)["stage"] == "confirmed" for r in trap),
                                unlabeled_confirmed=sum(jr(r)["outcome"] == "unlabeled_confirmed" for r in trap)))
        if hb553:
            w553 = [r for r in rs if r["id"] in hb553 and jr(r)["outcome"] == "wrong"]
            iou = lambda r: float(vpc.box_iou([float(v) for v in r["pred_box_display"]], hb553[r["id"]]))
            out[c]["wrong_confirmed_553_position"] = dict(wrong_confirmed_553=len(w553), position_ok=sum(iou(r) >= .5 for r in w553),
                                                         position_mislocated=sum(iou(r) < .5 for r in w553))
    out["val280"] = outcome_counts(val, jv)
    ng = {}
    for kind, rr in neg.items():
        st = [jn(r)["stage"] for r in rr]
        ng[kind] = dict(n=len(rr), confirmed=st.count("confirmed"), rejected=len(rr) - st.count("confirmed"), gate_pass=sum(s != "detector_gate" for s in st),
                        stage=dict(Counter(st)))
    out["negatives"] = dict(kinds=ng, confirmed=sum(v["confirmed"] for v in ng.values()), gate_pass=sum(v["gate_pass"] for v in ng.values()))
    out["real"] = dict(correct=out["datumo"]["positive"]["correct"] + out["dc238"]["positive"]["correct"],
                       wrong=out["datumo"]["positive"]["wrong"] + out["dc238"]["positive"]["wrong"],
                       unconfirmed=out["datumo"]["positive"]["unconfirmed"] + out["dc238"]["positive"]["unconfirmed"])
    out["raw_exact"] = dict(real_pos=sum(jr(r)["raw_correct"] for r in real if r["positive"]), val280=sum(jv(r)["raw_correct"] for r in val))
    return out


def transitions(base, cur, kind):
    """같은 팔의 5K 대비 짝 전이 — 정답 획득·상실, 새 오답·오답 해소(확정 기준 classify_v2)."""
    import candidate_paths_smoke as cps
    if kind == "real":
        oc = lambda rs: {r["id"]: cps.classify_v2(r["detector_score"], r["detector_fraction"], r["text"], r["conf"], dict(source=r["source"], value=r["gt"]))["outcome"] for r in rs}
    elif kind == "val":
        oc = lambda rs: {r["i"]: cps.classify_v2(r["score"], r["fraction"], r["text"], r["conf"], dict(source="human", value=r["value"]))["outcome"] for r in rs}
    else:
        oc = lambda rs: {r["seed"]: cps.classify_v2(r["score"], r["fraction"], r["text"], r["conf"], dict(source="synthetic_negative", value=None))["stage"] == "confirmed" for r in rs}
    b, c = oc(base), oc(cur)
    return dict(n=len(b), gained_correct=sum(o == "correct" and b[k] != "correct" for k, o in c.items()),
                lost_correct=sum(b[k] == "correct" and o != "correct" for k, o in c.items()),
                new_wrong=sum(o == "wrong" and b[k] != "wrong" for k, o in c.items()),
                recovered_wrong=sum(b[k] == "wrong" and o != "wrong" for k, o in c.items()),
                new_confirmed=sum(o is True and b[k] is not True for k, o in c.items()),
                recovered_confirmed=sum(b[k] is True and o is not True for k, o in c.items()))


def judge(a5, a):
    """AC#3 — 같은 팔의 10K·20K 가 5K 보다 나은지. 카드의 네 조건이 전부 참이어야 '개선'(all_pass); 코퍼스별 증가는 따로 적는다."""
    c = dict(real_correct_increases=a["real"]["correct"] > a5["real"]["correct"],
             real_wrong_not_increases=a["real"]["wrong"] <= a5["real"]["wrong"],
             val280_correct_not_decreases=a["val280"]["correct"] >= a5["val280"]["correct"],
             negatives_confirmed_not_increases=a["negatives"]["confirmed"] <= a5["negatives"]["confirmed"])
    c["all_pass"] = bool(all(c.values()))
    inc = lambda k: dict(base=a5[k]["positive"]["correct"], cur=a[k]["positive"]["correct"], increases=a[k]["positive"]["correct"] > a5[k]["positive"]["correct"])
    c["by_corpus"] = dict(datumo_correct=inc("datumo"), dc238_correct=inc("dc238"))
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None, help="기본 _diag/reader_budget_curve71_20261128/eval (연기는 eval_smoke)")
    ap.add_argument("--smoke", action="store_true", help="연기 — 체크포인트 1K·곡선 집합 앞 50장·실경로 5K·10K 앞 30장(정본 아님)")
    args = ap.parse_args()
    out_dir = (args.out or (D71 / ("eval_smoke" if args.smoke else "eval"))).resolve()
    if args.smoke and out_dir.name == "eval":
        raise SystemExit("연기(smoke) 는 정본 폴더 eval/ 에 쓰지 않는다 — --out 으로 다른 이름을 준다.")
    name = "curve71_smoke.json" if args.smoke else "curve71.json"
    if (out_dir / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 덮어쓰지 않는다.")
    out_dir.mkdir(parents=True, exist_ok=True)
    import score_w_real as sw
    import compare_scale_2k as cs
    import diagnose_selector_geometry as dsg
    import verify_path_contract_32 as vpc
    from candidate_paths_smoke import CandidateBReader, set_deterministic
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dsg.DEVICE = vpc.DEVICE = cs.DEVICE = dev
    set_deterministic()
    pre, tr = J(D71 / "prereg71.json"), J(D71 / "train71.json")
    rb = J(RB / "reader_budget.json")
    ckpts = [1000] if args.smoke else CKPTS
    lim = 50 if args.smoke else 0
    g = dict(
        train_gate_ok=tr["gate"]["passed"] is True and tr["gate"]["prefix_identity_A"] is True and tr["gate"]["prefix_identity_B"] is True,
        ckpt_sha_ok=all(sha_file(D71 / "ckpt" / f"RDR_{a}_{c}.pt") == tr["arms"][a]["checkpoints"][str(c)]["ckpt_sha256"] for a in ARMS for c in ckpts),
        prereg_ok=pre["constants"]["steps"] == 20000 and pre["curves"]["human553"]["n"] == 553 and pre["seal_gate"]["human553_ok"] is True,
        human_npz_ok=sha_file(D71 / "human553_crops.npz") == pre["curves"]["human553"]["crops_npz_sha256"],
        separation_ok=all(pre["curves"]["separation"][k] == 0 for k in ("id_overlap", "seed_overlap", "near_group_overlap", "crop_sha_overlap", "gray_sha_overlap")),
    )
    g["passed"] = bool(all(v is True for v in g.values()))
    write_json(out_dir / "gate.json", g)
    print("gate", json.dumps(g), flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 평가를 시작하지 않는다 (gate.json)")
    pool = cs.Pool(HERE / "_diag" / "scale_pool_20261123")
    import train_budget_curve_71 as t71
    import eval_confuse_39 as e39
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    tr22 = tr_idx[:cs.READOUT_N]                                  # 22차 정의 train_slice(256)
    z = np.load(D71 / "human553_crops.npz")
    hum_c = np.ascontiguousarray(z["crops"]).astype(np.float32)
    hum_meta = pre["curves"]["human553"]["rows"]
    assert len(hum_c) == len(hum_meta) == 553, "사람 크롭이 553 장이 아니다"
    assert [str(s) for s in z["crop_sha"]] == [x["crop_sha"] for x in hum_meta] and [str(s) for s in z["id"]] == [x["id"] for x in hum_meta], "사람 크롭 순서가 봉인과 다르다"
    assert all(sw.tensor_sha(c) == x["crop_sha"] for c, x in zip(hum_c, hum_meta)), "사람 크롭 픽셀 SHA 가 봉인과 다르다"
    set_id = dict(train1585=dict(idx_digest=t71.digest(tr_idx), crop_sha_digest=t71.digest(pool.rows[i]["crop_tensor_sha256"] for i in tr_idx)),
                  val280=dict(idx_digest=t71.digest(va_idx), crop_sha_digest=t71.digest(pool.rows[i]["crop_tensor_sha256"] for i in va_idx)),
                  human553=dict(id_digest=t71.digest(x["id"] for x in hum_meta), crop_sha_digest=t71.digest(x["crop_sha"] for x in hum_meta)))
    set_id_ok = {f"{k}.{kk}": vv == pre["curves"][{"train1585": "train_slice"}.get(k, k)][kk] for k, v in set_id.items() for kk, vv in v.items()}
    write_json(out_dir / "set_identity.json", dict(ok=all(set_id_ok.values()), computed=set_id, equal_to_prereg=set_id_ok))
    print("집합 동일성(prereg71)", all(set_id_ok.values()), set_id_ok, flush=True)
    if not all(set_id_ok.values()):
        raise SystemExit("곡선 집합(train 1,585·val 280·사람 크롭 553)이 prereg71 이 봉인한 것과 다르다 (set_identity.json)")
    sets = dict(train256_22=(np.stack([pool.crops[i] for i in tr22]), tr22),                       # 22차 정의(256)
                train1585=(np.ascontiguousarray(pool.crops[tr_idx]).astype(np.float32), tr_idx),   # prereg71 이 봉인한 train 전체
                val280=(np.stack([pool.crops[i] for i in va_idx]), va_idx),
                human553=(hum_c, list(range(len(hum_meta)))))
    values_of = {s: (pool.values(ix) if s != "human553" else [x["gt"] for x in hum_meta]) for s, (_, ix) in sets.items()}
    if lim:
        sets = {k: (v[0][:lim], v[1][:lim]) for k, v in sets.items()}
        values_of = {k: v[:lim] for k, v in values_of.items()}
    # ── 1) 세 곡선: 체크포인트 × 팔(한 장씩 순전파 — greedy·ctc_conf·CTC loss 를 같은 순전파에서) ──
    curves, crow_rows = {}, []
    for a in ARMS:
        curves[a] = {}
        for c in ckpts:
            rdr = load_ckpt(a, c, dev)
            curves[a][str(c)] = {}
            for sname, (crops, ix) in sets.items():
                m, texts, confs, losses = read_set(rdr, crops, values_of[sname], True, dev)
                m["seconds_since_start"] = tr["arms"][a]["checkpoints"][str(c)]["seconds_since_start"]
                curves[a][str(c)][sname] = m
                crow_rows += [dict(arm=a, step=c, set=sname, i=int(i_), value=v, text=t, conf=round(float(cf), 6), loss=round(float(l_), 6))
                              for i_, v, t, cf, l_ in zip(ix, values_of[sname], texts, confs, losses)]
            print(f"  {a} {c}: " + " ".join(f"{s}={curves[a][str(c)][s]['exact']}/{curves[a][str(c)][s]['n']}" for s in sets), flush=True)
    # 22차 기록과 대조(A 의 1K·2.5K·5K — 같은 체크포인트 텐서·같은 식 dbn.decode batch=1·text_metrics)
    e22 = {str(c): rb["eval"][str(c)] for c in ckpts if str(c) in rb["eval"]}
    c22 = {c: dict(val280_exact_22=e22[c]["gt_val280"]["exact"], val280_exact_71=curves[A][c]["val280"]["exact"],
                   val280_wrong_nonblank_22=e22[c]["gt_val280"]["wrong_nonblank"], val280_wrong_71=curves[A][c]["val280"]["wrong"],
                   train256_exact_22=e22[c]["gt_train_slice"]["exact"], train256_exact_71=curves[A][c]["train256_22"]["exact"]) for c in e22}
    c22_ok = bool(c22) and all(v["val280_exact_22"] == v["val280_exact_71"] and v["val280_wrong_nonblank_22"] == v["val280_wrong_71"]
                               and v["train256_exact_22"] == v["train256_exact_71"] for v in c22.values())
    write_json(out_dir / "curve22_check71.json", dict(ok=c22_ok, smoke=bool(args.smoke), rows=c22))
    print("22차 기록 대조", c22_ok, json.dumps(c22), flush=True)
    if not c22_ok and not args.smoke:
        raise SystemExit("A 의 1K·2.5K·5K 곡선이 22차 기록과 다르다 — 척도 경로부터 확인한다 (curve22_check71.json)")
    # ── 2) 실경로(5K·10K·20K) — 검출기 재추론 0·재렌더 0: 5K 저장 행은 동일성 확인 뒤 재사용, 10K·20K 는 새 리더만 판독 ──
    lim_r = 30 if args.smoke else 0
    items, sha_fail = restore_real(lim_r)
    val_c, neg_c = load_protected(10 if args.smoke else 0)
    status = dict(Counter(x["status"] for x in items))
    r70 = J(D70 / "eval" / "reader70.json")
    c70 = r70["crop_contract"]
    status_vs_70 = dict(same=status.get("same", 0), recovered=status.get("recovered", 0),
                        same_as_70=(None if args.smoke else bool(status.get("same", 0) == c70["same"] and status.get("recovered", 0) == c70["recovered"])))
    print("real crop contract", status, "| sha_fail", len(sha_fail), "| 70차 대조", status_vs_70, flush=True)
    if sha_fail or status_vs_70["same_as_70"] is False:
        write_json(out_dir / "crop_restore71_failed.json", dict(status=status, sha_fail=sha_fail, vs_70=status_vs_70))
        raise SystemExit("실촬 크롭 복원이 70차 계약(same 2,691·recovered 54·실패 0)과 다르다 — 실경로를 시작하지 않는다 (crop_restore71_failed.json)")
    hb553 = {r_["id"]: [float(v) for v in r_["verify"]["band_box"]] for r_ in e39.jsonl(ORACLE / "rows_oracle.jsonl")
             if r_.get("limit") and r_.get("verify", {}).get("band_box")}
    assert len(hb553) == 553, len(hb553)
    points = [5000, 10000] if args.smoke else POINTS
    rp = {}
    for arm in ARMS:
        rp[arm] = {}
        for p in points:
            rdr = load_ckpt(arm, p, dev)
            reuse = None
            if p == 5000:
                # 재사용 전제 ① 체크포인트 텐서 동치(train71 기록) ② 입력 동일(복원 크롭 SHA = 65차 C 행) ③ 같은 체크포인트로 다시 읽은 판독문이 저장 행과 전부 일치
                fresh = real_read(rdr, items, val_c, neg_c, dev)
                stored = stored_5k(arm, lim_r or (10 if args.smoke else 0))
                reuse = dict(real=same_read(fresh[0], stored[0], lambda r: r["id"], full=not args.smoke),
                             val280=same_read(fresh[1], stored[1], lambda r: r["i"], full=not args.smoke),
                             negatives={k: same_read(fresh[2][k], stored[2][k], lambda r: r["seed"], full=not args.smoke) for k in fresh[2]})
                ref = tr["arms"][arm]["checkpoints"]["5000"]["reference"]
                reuse["ckpt_tensor_identity_vs_reference"] = dict(reference=Path(ref["path"]).name, all_equal=ref["all_equal"], max_abs_diff=ref["max_abs_diff"],
                                                                  n_equal=ref["n_equal"], n_total=ref["n_total"])
                reuse["ok"] = bool(reuse["real"]["ok"] and reuse["val280"]["ok"] and all(v["ok"] for v in reuse["negatives"].values()) and ref["all_equal"] is True)
                if not reuse["ok"]:
                    write_json(out_dir / f"reuse5k_failed_{arm}.json", reuse)
                    raise SystemExit(f"{arm} 5K 저장 행이 같은 체크포인트로 다시 읽은 결과와 다르다 — 재사용하지 않는다 (reuse5k_failed_{arm}.json)")
                real, val, neg = stored
            else:
                real, val, neg = real_read(rdr, items, val_c, neg_c, dev)
            a = agg(real, val, neg, hb553)
            tag = f"{arm}_{p}"
            with open(out_dir / f"rows_real71_{tag}.jsonl", "w", encoding="utf-8") as f:
                for r in real:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
            write_json(out_dir / f"val_rows71_{tag}.json", val)
            write_json(out_dir / f"neg_rows71_{tag}.json", neg)
            rp[arm][str(p)] = dict(ckpt=f"ckpt/RDR_{tag}.pt", ckpt_sha256=sha_file(D71 / "ckpt" / f"RDR_{tag}.pt"), summary=a, reuse5k=reuse,
                                   seconds_since_start=tr["arms"][arm]["checkpoints"][str(p)]["seconds_since_start"])
            print(f"  {tag}: real {a['real']['correct']}/{a['real']['wrong']}/{a['real']['unconfirmed']} | datumo {a['datumo']['positive']['correct']}/{a['datumo']['positive']['wrong']} "
                  f"dc238 {a['dc238']['positive']['correct']}/{a['dc238']['positive']['wrong']} trap {a['dc238']['trap']['confirmed']} | val280 {a['val280']['correct']}/{a['val280']['wrong']}/{a['val280']['unconfirmed']} "
                  f"| neg confirmed {a['negatives']['confirmed']}", flush=True)
    # 5K 재집계가 70차 기록과 항목별로 같은가(재사용한 집계 정의가 70차와 같다는 증거)
    def xcheck70(arm):
        col, pairs = COL5[arm], []
        mine5 = rp[arm]["5000"]["summary"]
        for c in ("datumo", "dc238"):
            p70, t70 = r70["by_corpus"][c]["positive"][col], r70["by_corpus"][c]["trap"][col]
            pairs += [(f"{c}.positive.{k}", p70[k], mine5[c]["positive"][k]) for k in ("n", "correct", "wrong", "unconfirmed", "blank", "first_missing", "last_missing")]
            pairs.append((f"{c}.trap.confirmed", t70["stage_confirmed"], mine5[c]["trap"]["confirmed"]))
        v70 = r70["val280"][col]
        pairs += [(f"val280.{k}", v70[k], mine5["val280"][k]) for k in ("n", "correct", "wrong", "unconfirmed", "blank", "first_missing", "last_missing")]
        for kind, mine in mine5["negatives"]["kinds"].items():
            n70 = r70["negatives"][col][kind]
            pairs += [(f"neg.{kind}.{k}", n70[k], mine[k]) for k in ("n", "confirmed", "gate_pass")]
        return dict(ok=all(x == y for _, x, y in pairs), rows=[dict(item=n_, record70=x, recount71=y) for n_, x, y in pairs])
    xc = {arm: xcheck70(arm) for arm in ARMS}
    xc_ok = bool(args.smoke) or all(v["ok"] for v in xc.values())
    write_json(out_dir / "xcheck70.json", dict(ok=xc_ok, smoke=bool(args.smoke), **{arm: xc[arm]["rows"] for arm in ARMS}))
    print("5K 재집계 = 70차 기록", xc_ok, flush=True)
    if not xc_ok:
        raise SystemExit("5K 저장 행을 다시 집계한 값이 70차 기록과 다르다 — 집계 정의를 먼저 확인한다 (xcheck70.json)")
    # ── 3) 5K 대비 짝 전이·판정(저장 행 파일을 다시 읽어 계산 — recount 와 같은 입력) ──
    def rows_of(arm, p):
        tag = f"{arm}_{p}"
        real = [json.loads(l) for l in (out_dir / f"rows_real71_{tag}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        return real, J(out_dir / f"val_rows71_{tag}.json"), J(out_dir / f"neg_rows71_{tag}.json")

    verdict = {}
    for arm in ARMS:
        verdict[arm] = {}
        base = rows_of(arm, 5000)
        pos = lambda rs, c: [r for r in rs if r["corpus"] == c and r["positive"]]
        for p in points:
            if p == 5000:
                continue
            cur = rows_of(arm, p)
            verdict[arm][str(p)] = dict(
                transitions=dict(real=transitions(base[0], cur[0], "real"), val280=transitions(base[1], cur[1], "val"),
                                 negatives={k: transitions(base[2][k], cur[2][k], "neg") for k in cur[2]},
                                 datumo=transitions(pos(base[0], "datumo"), pos(cur[0], "datumo"), "real"),
                                 dc238=transitions(pos(base[0], "dc238"), pos(cur[0], "dc238"), "real")),
                conditions=judge(rp[arm]["5000"]["summary"], rp[arm][str(p)]["summary"]),
                trap_confirmed=dict(base=rp[arm]["5000"]["summary"]["dc238"]["trap"]["confirmed"], cur=rp[arm][str(p)]["summary"]["dc238"]["trap"]["confirmed"]))

    def exact_of(arm, c, s):
        return {r["i"]: str(r["text"]) == str(r["value"]) for r in crow_rows if r["arm"] == arm and r["step"] == c and r["set"] == s}

    paired_curve = {}                                              # 곡선 집합의 5K 대비 짝(raw exact 획득·상실)
    for arm in ARMS:
        paired_curve[arm] = {}
        for s in sets:
            b = exact_of(arm, 5000, s)
            paired_curve[arm][s] = {}
            for c in ckpts:
                x = exact_of(arm, c, s)
                if c != 5000 and b:
                    paired_curve[arm][s][str(c)] = dict(gained_exact=sum(x[k] and not b[k] for k in b), lost_exact=sum(b[k] and not x[k] for k in b),
                                                        delta_exact=sum(x.values()) - sum(b.values()))

    def label_at(d, d_real, rise_min):
        """넷 가르기 — 미사용 합성(val280)·실촬 사람 크롭(human553) raw exact 이 읽기 선 넘게 올랐는가, 실경로 확정 정답은 올랐는가."""
        up_val, up_hum = d["val280"] >= rise_min, d["human553"] >= rise_min
        if up_val and up_hum:
            return "늦은 상승(미사용 합성·실촬 사람 크롭)" if d_real > 0 else "실경로만 막힘"
        if up_val:
            return "미사용 합성만"
        if up_hum:
            return "실촬 사람 크롭만 상승(네 가지 밖)"
        return "평평"

    rise = {}                                                      # 팔×점 넷 가르기 (정본만 — 연기는 5K 곡선 점이 없다)
    if not args.smoke:
        for arm in ARMS:
            rise[arm] = {}
            for p in points:
                if p == 5000:
                    continue
                d = {s: curves[arm][str(p)][s]["exact"] - curves[arm]["5000"][s]["exact"] for s in sets}
                d_real = rp[arm][str(p)]["summary"]["real"]["correct"] - rp[arm]["5000"]["summary"]["real"]["correct"]
                rise[arm][str(p)] = dict(delta_exact=d, delta_real_confirmed_correct=d_real, label=label_at(d, d_real, RISE_MIN),
                                         label_at_rise_min={str(m): label_at(d, d_real, m) for m in (1, 5, 10)},
                                         real_path_improved=verdict[arm][str(p)]["conditions"]["all_pass"])
                print(f"  {arm} {p}: " + " ".join(f"{s} {d[s]:+d}" for s in sets) + f" | 실경로 확정 정답 {d_real:+d} | {rise[arm][str(p)]['label']} | 실경로 4조건 {rise[arm][str(p)]['real_path_improved']}", flush=True)
    with open(out_dir / "curve_rows71.jsonl", "w", encoding="utf-8") as f:
        for r in crow_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    res = dict(
        scope="71차 — 학습량 20K 곡선 평가. A(국소 대비 0%, 22차 r5k 계보)·B(68차 계보, 명목 12.5%, r12 계보) 를 20,000 update 까지 "
              "같은 예산으로 학습한 체크포인트 1K·2.5K·5K·7.5K·10K·15K·20K. 세 곡선(학습 장면·보호 280·사람 크롭 553)은 raw exact·CTC loss, "
              "실경로는 5K·10K·20K 만 고정 C 검출기·저장 크롭·게이트로 채점. 검출기 재추론 0·재렌더 0·실촬 학습 0.",
        device=dev, smoke=bool(args.smoke), rise_rule=dict(rise_min=RISE_MIN, measured_noise=False,
                                                           note="읽기 보조 선이다 — 리더 시드 반복이 없어 잡음 폭을 잰 적이 없다. 판정은 검토자 몫."),
        gate=g, set_identity=dict(computed=set_id, equal_to_prereg=set_id_ok),
        curve22_check=dict(ok=c22_ok, rows=c22),
        crop_restore=dict(status=status, sha_fail=len(sha_fail), vs_70=status_vs_70),
        xcheck70=dict(ok=xc_ok), curves=curves, paired_curve=paired_curve, real_path=rp,
        verdict=verdict, rise=rise,
        detector_re_runs=dict(real=0, protected_val=0, protected_neg=0, re_render=0, real_training=0,
                              note="실촬은 70차 저장 행의 상자로 크롭을 복원해 65차 C 행 reader_input_sha256 와 대조, val280·음성 288 은 69차 보호 캐시·크롭 npz 재사용"),
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), train71_json=sha_file(D71 / "train71.json"), prereg71_json=sha_file(D71 / "prereg71.json"),
                           human553_crops_npz=sha_file(D71 / "human553_crops.npz"), seal_gate_json=sha_file(D71 / "seal_gate.json"),
                           rows_real70=sha_file(D70 / "eval" / "rows_real70.jsonl"), val_rows70=sha_file(D70 / "eval" / "val_rows70.json"),
                           neg_rows70=sha_file(D70 / "eval" / "neg_rows70.json"), reader70_json=sha_file(D70 / "eval" / "reader70.json"),
                           protected_cache69=sha_file(D69 / "eval" / "protected_cache69.json"), protected_crops69_npz=sha_file(D69 / "eval" / "protected_crops69.npz"),
                           reader_budget_json=sha_file(RB / "reader_budget.json"),
                           rows_datumo_C=sha_file(D65 / "eval" / "rows_datumo_C.jsonl"), rows_dc238_C=sha_file(D65 / "eval" / "rows_dc238_C.jsonl"),
                           rows_oracle=sha_file(ORACLE / "rows_oracle.jsonl"),
                           **{f"rows_real71_{a}_{p}": sha_file(out_dir / f"rows_real71_{a}_{p}.jsonl") for a in ARMS for p in points},
                           **{f"val_rows71_{a}_{p}": sha_file(out_dir / f"val_rows71_{a}_{p}.json") for a in ARMS for p in points},
                           **{f"neg_rows71_{a}_{p}": sha_file(out_dir / f"neg_rows71_{a}_{p}.json") for a in ARMS for p in points},
                           curve_rows71=sha_file(out_dir / "curve_rows71.jsonl")),
        environment=dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(),
                         torch=torch.__version__, numpy=np.__version__, cv2=cv2.__version__, script=Path(__file__).name),
        reproduce=[f"C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_budget_curve_71.py" + (" --smoke --out _diag/reader_budget_curve71_20261128/eval_smoke" if args.smoke else ""),
                   "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_71.py"],
        not_claimed=["독립 실촬 일반화 성적이 아니다 — 69~70차와 같은 개발 코호트 2,745 장을 다시 본 값이다.",
                     "단일 시드다 — 점 사이 변동이 시드 잡음인지 가르지 못했다(RISE_MIN 은 잰 잡음 폭이 아니다).",
                     "20K 밖의 학습량·grokking·배포 우위는 확인하지 않는다.",
                     "사람 크롭 553 은 사람 밴드 AABB 로 자른 값이며 실경로(검출기 상자) 성적이 아니다.",
                     "실촬은 훈련·모델 선택·문턱 조정에 쓰지 않았다 — 체크포인트는 학습 전에 정한 점이다."],
        seconds=round(time.perf_counter() - T0, 1), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(out_dir / name, res)
    print("done", out_dir / name, sha_file(out_dir / name)[:16], f"{res['seconds']}s", flush=True)




if __name__ == "__main__":
    main()
