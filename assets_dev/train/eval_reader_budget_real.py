"""리더 예산 2K 대 5K — 실촬 채점: 553 오라클(사람 크롭·예측 크롭) + Datumo 2,507·DC238 238 전량 (2026-11-25, 22차-C).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-24 23:15:39 판정의 실촬 부분:
"고정 2K/5K 두 팔로 같은 synthetic 280/277의 GT crop 및 실제 예측 크롭, 학습 slice, 실촬 553 사람 크롭과 실제 예측
크롭을 비교. 오라클은 raw 문자열·자리 누락/삽입/교체·빈출력·확신 구간과 leading zero/중복 문자·두/세 자리 분리,
실제 예측은 기존 게이트 후 정답/오답/미확정. 이후 동일 두 팔을 개발 실촬 Datumo 2,507 + DC238 238 전량으로 게이트
변경 없이 채점. 파일별 결과, paired 회복/퇴보, 입력/모델 해시, 익명 IQ 사례. 실촬은 평가만, 새로운 실촬이나 GT 크롭을
학습·BN·오차풀에 넣지 않는다."

팔: r2k = 원본 RDR_j50_2000.pt(9차 실행, f9ce1e12…), r5k = train_reader_budget 의 RDR_j50_5000.pt. 선택자는 고정
W_4K(04bb71b0…). 게이트·상수·decode 계약 불변.

- 553 오라클(1부): 21차 rows_oracle.jsonl 의 사람 밴드 상자·모델 top1 상자로 크롭을 다시 만들고 텐서 SHA 가 21차
  기록과 같은지 단언한 뒤 두 리더로 읽는다. 계층은 Codex 지시대로(자리 누락/삽입/교체·빈출력·확신 구간·leading zero/
  중복 문자·두/세 자리). 예측 크롭은 기존 게이트(classify_v2, 21차 기록의 score·fraction)로 정답/오답/미확정.
- 전량 채점(2부): score_w_real.gate 의 기존 파일 단언을 그대로 통과하고, score_w_real.score_all 을 리더 팔
  {r2k, r5k} 로 부른다(같은 목록·같은 원본→EXIF→휘도→letterbox→W_4K 예측 크롭→판독→고정 게이트). r2k 팔은
  16차 기록과 장별로 같아야 한다(동치). 파일별 JSONL·짝 회복/퇴보·익명 IQ 큐.

사용(assets_dev/train, melotts):
  python -B -u eval_reader_budget_real.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123 \\
      --rb _diag/reader_budget_20261125 --oracle _diag/oracle_split_20261124 --prev _diag/w_real_score_20261124 \\
      --out _diag/reader_budget_real_20261125
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np
import torch

import score_w_real as sw
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
import candidate_paths_smoke as cps
from candidate_paths_smoke import CandidateBReader, IN_SIZE, crop_loader_path, frame_tensor, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
ARMS = ("r2k", "r5k")
DECIDED = 4000
X_CUT = 0.40
HORIZONTAL_KEYS = ("OneTouch|UltraMini|", "이름모를 가로형모델||")
CONF_BINS = ((0.0, 0.5), (0.5, 0.85), (0.85, 0.95), (0.95, 1.01))


def sha_file(path):
    return d3.sha_file(path)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def digit_error(text, gt):
    if not text or text == gt:
        return None
    if len(text) < len(gt):
        return "fewer_digits"
    if len(text) > len(gt):
        return "more_digits"
    diff = sum(1 for a, b in zip(text, gt) if a != b)
    return "one_digit_diff" if diff == 1 else "multi_digit_diff"


def taxonomy(texts, confs, values):
    kinds = Counter()
    for t, g in zip(texts, values):
        if not t:
            kinds["empty"] += 1
        elif t == g:
            kinds["exact"] += 1
        else:
            kinds[digit_error(t, g) or "other"] += 1
    bins = {}
    for lo, hi in CONF_BINS:
        s = [t == g for t, c, g in zip(texts, confs, values) if lo <= c < hi and t]
        bins[f"conf[{lo},{hi})"] = dict(n=len(s), exact=sum(s))
    wrong_pairs = [(t, g) for t, g, c in zip(texts, values, confs) if t != g and t]
    return dict(n=len(texts), **dict(kinds), conf_bins=bins,
                wrong_conf=sum(1 for t, g, c in zip(texts, values, confs) if t != g and t and c >= cps.READ_CONF),
                exact_conf=sum(1 for t, g, c in zip(texts, values, confs) if t == g and c >= cps.READ_CONF),
                leading_zero_wrong=sum(1 for t, g in wrong_pairs if t.startswith("0") and not g.startswith("0")),
                doubled_char_wrong=sum(1 for t, _ in wrong_pairs if any(a == b for a, b in zip(t, t[1:]))),
                two_vs_three=dict(gt2_pred2=sum(1 for t, g in zip(texts, values) if len(g) == 2 and len(t) == 2),
                                  gt2_pred3=sum(1 for t, g in zip(texts, values) if len(g) == 2 and len(t) == 3),
                                  gt3_pred2=sum(1 for t, g in zip(texts, values) if len(g) == 3 and len(t) == 2),
                                  gt3_pred3=sum(1 for t, g in zip(texts, values) if len(g) == 3 and len(t) == 3)))


def infer(rdr, crop):
    if crop is None:
        return dict(text="", confidence=0.0)
    with torch.no_grad():
        seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(sw.car.DEVICE))
    return dict(text=cps.greedy(seq[0].cpu().numpy()), confidence=float(cps.ctc_conf(seq[0])))


def panel(im, h=IN_SIZE):
    w = max(1, int(round(im.shape[1] * h / im.shape[0])))
    interp = cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rb", type=Path, required=True, help="train_reader_budget 실행 폴더")
    ap.add_argument("--oracle", type=Path, required=True, help="21차 실행 폴더(rows_oracle.jsonl)")
    ap.add_argument("--prev", type=Path, default=HERE / "_diag" / "w_real_score_20261124", help="16차 채점(동치 대상)")
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 전량 채점에서 코퍼스마다 앞 N장")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 관문: 16차 단언 + 리더 팔 해시 ──
    g, ctx = sw.gate(args)
    rb = json.loads((args.rb / "reader_budget.json").read_text(encoding="utf-8"))
    rdr_paths = dict(r2k=args.run.resolve() / "ckpt" / "RDR_j50_2000.pt", r5k=args.rb / "ckpt" / "RDR_j50_5000.pt")
    gb = dict(parity_2k_identical=bool(rb["parity"].get("identical_to_original_2k") is True),
              r2k_sha_ok=sha_file(rdr_paths["r2k"]) == rb["hash_bindings"]["orig_rdr2k_sha256"],
              r5k_sha_ok=sha_file(rdr_paths["r5k"]) == rb["training"]["checkpoint_sha256"]["5000"],
              oracle_rows_sha_ok=sha_file(args.oracle / "rows_oracle.jsonl") == json.loads((args.oracle / "oracle_split.json").read_text(encoding="utf-8"))["hash_bindings"]["rows_oracle_sha256"],
              not_smoke=not rb.get("smoke", False),
              r2k_sha256=sha_file(rdr_paths["r2k"]), r5k_sha256=sha_file(rdr_paths["r5k"]))
    gb["passed"] = all(gb[k] for k in ("parity_2k_identical", "r2k_sha_ok", "r5k_sha_ok", "oracle_rows_sha_ok", "not_smoke"))
    (out / "gate.json").write_text(json.dumps(vpc.jsonable(dict(round16_assertions=g, arm_readers=gb)), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate round16={g['passed']} readers={gb['passed']}", flush=True)
    if not (g["passed"] and gb["passed"]):
        raise SystemExit("관문 미통과 (gate.json 참조)")
    rdrs = {}
    for arm in ARMS:
        rdrs[arm] = CandidateBReader().to(dev).eval()
        rdrs[arm].load_state_dict(torch.load(rdr_paths[arm], map_location=dev)["state"])
    sel_w4 = d3.load_sel(ctx["sels"][DECIDED])
    res = dict(scope="리더 예산 2K 대 5K 실촬 채점 — 553 오라클 + Datumo 2,507 + DC238 238 (고정 W_4K 선택자·게이트 불변)",
               device=dev, smoke=bool(args.limit), gate=dict(round16_assertions=g, arm_readers=gb),
               model=dict(selector="W_4K(15차 seed_20261123 SEL_w_4000.pt)", selector_sha256=sha_file(ctx["sels"][DECIDED]),
                          r2k_sha256=gb["r2k_sha256"], r5k_sha256=gb["r5k_sha256"], thresholds=g["thresholds"],
                          inference="car.run_b 와 같은 식의 run_b_reader(선택자→예측 상자→crop_loader_path→리더→고정 게이트), 단일 입력"),
               oracle={}, full={}, not_claimed=["배포 후보 채택", "실촬 99% 판정", "10K·해상도·CTC loss·생성기 변경(함께 바꾸지 않는다)"])

    # ── 1) 553 오라클 — 21차 기록의 상자로 크롭을 다시 만들고 SHA 단언 뒤 두 리더로 ──
    orows = [r for r in jsonl(args.oracle / "rows_oracle.jsonl") if r["limit"]]
    assert len(orows) == 553, len(orows)
    photos, lists, label_mismatch, missing = sw.build_lists(ctx["fz"], None)
    assert not missing and not label_mismatch
    by_id = {p["id"]: p for p in photos}
    orows_out = []
    sha_fail = []
    bands = {b["id"]: b for b in jsonl(sw.BAND) if b.get("source") == "human"}
    for r in orows:
        p = by_id[r["id"]]
        arr, _meta = sw.load_display(p["path"])
        gt = str(p["gt"])
        crops, shas = {}, {}
        for v in ("gt", "model"):
            rng = r["res"][v]["crop_range"]
            box = r["verify"]["band_box"] if v == "gt" else r["model_box"]
            crop = crop_loader_path(arr, box)
            sha = sw.tensor_sha(crop) if crop is not None else None
            if sha != r["res"][v]["crop_sha"]:
                sha_fail.append(dict(id=r["id"], variant=v))
            crops[v], shas[v] = crop, sha
        entry = dict(key=r["key"], corpus=r["corpus"], id=r["id"], gt=gt, digit_n=len(gt), device_key=r["device_key"],
                     limit_21=r["limit"], x=r["x"], small_21=r["small_21"], small_26=r["small_26"], pose=r["pose"], angle=r["angle"],
                     ruler=r["ruler"], band_iou=(r["band_diag"] or {}).get("iou"),
                     res21=dict(gt=r["res"]["gt"], model=r["res"]["model"]), arms={})
        for arm in ARMS:
            o = {}
            for v in ("gt", "model"):
                m = infer(rdrs[arm], crops[v])
                m["exact"] = m["text"] == gt
                m["kind"] = ("empty" if not m["text"] else "exact_conf" if m["text"] == gt and m["confidence"] >= cps.READ_CONF
                             else "exact_low" if m["text"] == gt else "wrong_conf" if m["confidence"] >= cps.READ_CONF else "wrong_low")
                o[v] = m
            # 예측 크롭의 게이트 뒤 판정 — 21차 기록의 score·fraction(선택자·게이트 불변)
            cl = cps.classify_v2(r["model_score"], r["model_fraction"], o["model"]["text"], o["model"]["confidence"],
                                 dict(source=p["source"], value=p["gt"]))
            o["gated"] = dict(stage=cl["stage"], outcome=cl["outcome"], value=cl["value"])
            entry["arms"][arm] = o
        if entry["arms"]["r2k"]["gt"]["text"] == gt and entry["arms"]["r2k"]["model"]["text"] == gt:
            entry["limit_22"] = "read"
        elif entry["arms"]["r2k"]["gt"]["text"] == gt:
            entry["limit_22"] = "det_limited"
        else:
            entry["limit_22"] = "reader_limited"
        if entry["arms"]["r5k"]["gt"]["text"] == gt and entry["arms"]["r5k"]["model"]["text"] == gt:
            entry["limit_22_r5k"] = "read"
        elif entry["arms"]["r5k"]["gt"]["text"] == gt:
            entry["limit_22_r5k"] = "det_limited"
        else:
            entry["limit_22_r5k"] = "reader_limited"
        orows_out.append(entry)
        if len(orows_out) % 100 == 0:
            print(f"  oracle {len(orows_out)}/{len(orows)}", flush=True)
    if sha_fail:
        (out / "oracle_sha_failed.json").write_text(json.dumps(sha_fail[:20], ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(f"21차 기록과 크롭 SHA 가 다른 사진 {len(sha_fail)}건 — 멈춘다")
    tax = lambda rows, arm, v: taxonomy([r["arms"][arm][v]["text"] for r in rows], [r["arms"][arm][v]["confidence"] for r in rows], [r["gt"] for r in rows])
    lim = lambda rows, arm: dict(Counter(r["limit_22" if arm == "r2k" else "limit_22_r5k"] for r in rows))
    res["oracle"] = dict(n=len(orows_out), crop_sha_assertions=len(orows_out) * 2,
                         by_arm={arm: dict(gt=tax(orows_out, arm, "gt"), model=tax(orows_out, arm, "model"), limits=lim(orows_out, arm)) for arm in ARMS},
                         by_corpus={c: {arm: dict(gt=tax([r for r in orows_out if r["corpus"] == c], arm, "gt"),
                                                  model=tax([r for r in orows_out if r["corpus"] == c], arm, "model"),
                                                  limits=lim([r for r in orows_out if r["corpus"] == c], arm)) for arm in ARMS} for c in ("datumo", "dc238")},
                         gated_model={arm: dict(Counter(r["arms"][arm]["gated"]["outcome"] for r in orows_out)) for arm in ARMS},
                         transitions={v: dict(Counter(f"{r['arms']['r2k'][v]['kind']}->{r['arms']['r5k'][v]['kind']}" for r in orows_out)) for v in ("gt", "model")},
                         changed_gt=[r["id"] for r in orows_out if r["arms"]["r2k"]["gt"]["text"] != r["arms"]["r5k"]["gt"]["text"]],
                         changed_model=[r["id"] for r in orows_out if r["arms"]["r2k"]["model"]["text"] != r["arms"]["r5k"]["model"]["text"]],
                         rows=orows_out)
    for arm in ARMS:
        v = res["oracle"]["by_arm"][arm]
        print(f"[oracle {arm}] gt exact {v['gt']['exact']}/{v['gt']['n']} wrong_conf {v['gt']['wrong_conf']} empty {v['gt']['empty']} | "
              f"model exact {v['model']['exact']} | limits {v['limits']}", flush=True)
    (out / "reader_budget_real.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 2) 전량 채점 — 고정 W_4K 선택자·두 리더·게이트 불변(car.run_b 와 같은 식) ──
    photos_f = photos if not args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.limit]
                                              + [p for p in photos if p["corpus"] == "dc238"][:args.limit])
    def run_b_reader(sel, rdr, im, x, r, dx, dy):
        obj, size = sel(x.unsqueeze(0).to(dev))
        pb = sw.car.predict_box(obj, size)
        pb["orig_box"] = sw.car.letterbox_to_original(pb["lbx"], r, dx, dy)
        pb["gate_pass"] = pb["score"] >= cps.GATE_SCORE and pb["fraction"] >= cps.GATE_AREA
        crop = crop_loader_path(im, pb["orig_box"])
        pb["crop_ok"] = crop is not None
        pb["crop"] = crop
        pb["text"], pb["confidence"] = "", 0.0
        if crop is not None:
            with torch.no_grad():
                seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(dev))
            pb["text"] = cps.greedy(seq[0].cpu().numpy())
            pb["confidence"] = cps.ctc_conf(seq[0])
        return pb

    rows = {arm: [] for arm in ARMS}
    stage_disagree = 0
    with torch.no_grad():
        for k, p in enumerate(photos_f, 1):
            arr, meta = sw.load_display(p["path"])
            x, r, dx, dy = frame_tensor(arr)
            for arm in ARMS:
                pb = run_b_reader(sel_w4, rdrs[arm], arr, x, r, dx, dy)
                label = dict(source=p["source"], value=p["gt"])
                v = cps.classify_v2(pb["score"], pb["fraction"], pb["text"], pb["confidence"], label)
                c = sw.contract_classify(label, pb["score"], pb["fraction"], pb["text"], pb["confidence"], pb["crop"] is not None)
                if v["stage"] != c["stage"] or v["value"] != c["value"]:
                    stage_disagree += 1
                crop_ok = pb["crop"] is not None
                rows[arm].append(dict(
                    id=p["id"], corpus=p["corpus"], gt_value=p["gt"], label_source=p["source"], positive=v["positive"],
                    device_key=p.get("device_key"),
                    detector_score=round(pb["score"], 5), detector_fraction=round(pb["fraction"], 6),
                    score_pass=bool(pb["score"] >= sw.ers.CONF_GATE), area_pass=bool(pb["fraction"] >= sw.ers.MIN_FRAC),
                    gate_reason=sw.sdc.gate_reason(pb["score"], pb["fraction"]), crop_ok=crop_ok,
                    reader_text=pb["text"], reader_confidence=round(pb["confidence"], 5),
                    reader_input_sha256=sw.tensor_sha(pb["crop"]) if crop_ok else None,
                    predicted_value=v["value"], predicted_digit_n=len(pb["text"]) if pb["text"].isdigit() else None,
                    stage=v["stage"], outcome=v["outcome"], outcome_contract=c["outcome"],
                    verdict=sw.sdc.contract_verdict(v["positive"], v["stage"], v["value"], p["gt"], pb["score"], pb["fraction"],
                                                    crop_ok, pb["text"]),
                    pred_box_display=[round(t, 2) for t in pb["orig_box"]],
                    crop_range_display=list(cps.crop_pixel_range(arr.shape, pb["orig_box"])) if crop_ok else None,
                    band_diag=(sw.band_diag(bands[p["id"]], arr, pb) if p["id"] in bands and crop_ok else None),
                    **meta))
            if k % 250 == 0:
                print(f"  scored {k}/{len(photos_f)}", flush=True)
    dt = {a: [r for r in rows[a] if r["corpus"] == "datumo"] for a in ARMS}
    dcp = {a: [r for r in rows[a] if r["corpus"] == "dc238"] for a in ARMS}
    for corpus, split in (("datumo", dt), ("dc238", dcp)):
        for a in ARMS:
            with open(out / f"rows_{corpus}_{a}.jsonl", "w", encoding="utf-8") as f:
                for r in split[a]:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
    prev_rows = {c: {r["id"]: r for r in jsonl(args.prev / f"rows_{c}_{DECIDED}.jsonl")} for c in ("datumo", "dc238")}
    par = {}
    for corpus, split in (("datumo", dt), ("dc238", dcp)):
        keys = ("outcome", "verdict", "stage", "reader_text", "reader_input_sha256", "detector_score")
        diffs = [r["id"] for r in split["r2k"] if r["id"] not in prev_rows[corpus] or any(r[k] != prev_rows[corpus][r["id"]][k] for k in keys)]
        par[corpus] = dict(n=len(split["r2k"]), equal=len(split["r2k"]) - len(diffs), mismatched=diffs[:10])
    print(f"r2k parity vs round16 {par}", flush=True)
    res["full"] = dict(matched={c: dict(n=len(dt["r2k"]) if c == "datumo" else len(dcp["r2k"]),
                                        same_ids=sorted(r["id"] for r in (dt if c == "datumo" else dcp)["r2k"]) == sorted(r["id"] for r in (dt if c == "datumo" else dcp)["r5k"])) for c in ("datumo", "dc238")},
                       r2k_parity_vs_round16=par, stage_crosscheck_disagreements=stage_disagree,
                       by_arm={}, paired={})
    for a in ARMS:
        res["full"]["by_arm"][a] = dict(datumo=dict(**sw.summarize_pos(dt[a]), devices=sw.device_table(dt[a]), band=sw.band_summary(dt[a])))
        pos, neg = [r for r in dcp[a] if r["positive"]], [r for r in dcp[a] if not r["positive"]]
        res["full"]["by_arm"][a]["dc238"] = dict(positives=sw.summarize_pos(pos),
                                                 unlabeled=dict(n=len(neg), confirmed=sum(r["stage"] == "confirmed" for r in neg)))
    res["full"]["paired"]["datumo:r2k->r5k"] = sw.paired(dt["r2k"], dt["r5k"])
    res["full"]["paired"]["dc238:r2k->r5k"] = sw.paired(dcp["r2k"], dcp["r5k"])
    (out / "reader_budget_real.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    for a in ARMS:
        d, c_ = res["full"]["by_arm"][a]["datumo"], res["full"]["by_arm"][a]["dc238"]
        print(f"[{a}] Datumo correct {d['correct']} wrong {d['wrong']} unconf {d['unconfirmed']} | DC238 positives "
              f"{c_['positives']['correct']}/{c_['positives']['n']} wrong {c_['positives']['wrong']} unlabeled conf {c_['unlabeled']['confirmed']}", flush=True)

    # ── 3) 익명 IQ 큐 — 팔 간 판정·확정 글자가 달라진 사진 ──
    fa, fb = {r["id"]: r for r in dt["r2k"] + dcp["r2k"]}, {r["id"]: r for r in dt["r5k"] + dcp["r5k"]}
    by_id = {p["id"]: p for p in photos_f}
    changed = [i for i in fa if fa[i]["outcome"] != fb[i]["outcome"]
               or (fa[i]["stage"] == "confirmed") != (fb[i]["stage"] == "confirmed")
               or (fa[i]["stage"] == "confirmed" and fb[i]["stage"] == "confirmed" and fa[i]["reader_text"] != fb[i]["reader_text"])]
    cat = lambda i: ("recovered" if fb[i]["outcome"] == "correct" and fa[i]["outcome"] != "correct" else
                     "regressed" if fa[i]["outcome"] == "correct" and fb[i]["outcome"] != "correct" else
                     "new_wrong_confirmed" if fb[i]["outcome"] == "wrong" and fa[i]["outcome"] != "wrong" else
                     "resolved_wrong_confirmed" if fa[i]["outcome"] == "wrong" and fb[i]["outcome"] != "wrong" else "other_change")
    q = out / "queue"
    q.mkdir()
    public, sealed = [], []
    items = []
    with torch.no_grad():
        for i in changed:
            arr, _meta = sw.load_display(by_id[i]["path"])
            rng4 = fa[i]["crop_range_display"]
            tiles = [panel(letterbox(arr, IN_SIZE)[0])]
            if rng4 is None:
                tiles.append(np.full((IN_SIZE, 624, 3), 40, np.uint8))
            else:
                cr = cv2.resize(arr[rng4[1]:rng4[3], rng4[0]:rng4[2]], (144, 96))
                if sw.tensor_sha(cr.astype(np.float32) / 255.0 - 0.5) != fa[i]["reader_input_sha256"]:
                    raise RuntimeError(f"queue crop drift {i}")
                tiles.append(panel(cr))
            wmax = max(t.shape[1] for t in tiles)
            tiles = [np.pad(t, ((0, 0), ((wmax - t.shape[1]) // 2, wmax - t.shape[1] - (wmax - t.shape[1]) // 2), (0, 0)), constant_values=40) for t in tiles]
            sep = np.full((tiles[0].shape[0], 4, 3), 90, np.uint8)
            items.append(dict(img=np.hstack([tiles[0], sep, tiles[1]]), category=cat(i), id=i))
    order = list(range(len(items)))
    random.Random(20261207).shuffle(order)
    for n, j in enumerate(order, 1):
        anon = f"q{n:03d}"
        png = q / f"{anon}.png"
        if not cv2.imwrite(str(png), items[j]["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        i = items[j]["id"]
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        sealed.append(dict(anon=anon, category=items[j]["category"], id=i, corpus=fa[i]["corpus"], gt_value=fa[i]["gt_value"],
                           device_key=fa[i]["device_key"], band_diag=fa[i]["band_diag"],
                           r2k=dict(text=fa[i]["reader_text"], confidence=fa[i]["reader_confidence"], stage=fa[i]["stage"],
                                    outcome=fa[i]["outcome"], verdict=fa[i]["verdict"], detector_score=fa[i]["detector_score"]),
                           r5k=dict(text=fb[i]["reader_text"], confidence=fb[i]["reader_confidence"], stage=fb[i]["stage"],
                                    outcome=fb[i]["outcome"], verdict=fb[i]["verdict"], detector_score=fb[i]["detector_score"])))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    res["full"]["queue"] = dict(public_rows=len(public), by_category=dict(Counter(it["category"] for it in items)),
                                public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"),
                                note="판 간 판정 또는 확정 글자가 달라진 사진 전부. [모델에 들어간 416 letterbox 입력 | W_4K 예측 크롭(=두 리더의 공통 입력, 4배 확대)]. 크롭은 두 팔이 같다 — 선택자가 같으므로.")
    res["full"]["first_line_table"] = [
        dict(arm=a, real_photos_in_training=0, datumo_scored=len(dt[a]), dc238_scored=len(dcp[a]),
             datumo=f"{res['full']['by_arm'][a]['datumo']['correct']}·{res['full']['by_arm'][a]['datumo']['wrong']}·{res['full']['by_arm'][a]['datumo']['unconfirmed']}",
             dc238=f"양성 {res['full']['by_arm'][a]['dc238']['positives']['correct']}/{res['full']['by_arm'][a]['dc238']['positives']['n']}·"
                   f"오답 {res['full']['by_arm'][a]['dc238']['positives']['wrong']}·무라벨 확정 {res['full']['by_arm'][a]['dc238']['unlabeled']['confirmed']}")
        for a in ARMS]
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev,
                              gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), score_w_real_sha256=sha_file(HERE / "score_w_real.py"),
                                train_reader_budget_sha256=sha_file(HERE / "train_reader_budget.py"),
                                reader_budget_json_sha256=sha_file(args.rb / "reader_budget.json"),
                                oracle_rows_sha256=sha_file(args.oracle / "rows_oracle.jsonl"),
                                prev_rows={f"{c}_{DECIDED}": sha_file(args.prev / f"rows_{c}_{DECIDED}.jsonl") for c in ("datumo", "dc238")},
                                rows={f"{c}_{a}": sha_file(out / f"rows_{c}_{a}.jsonl") for c in ("datumo", "dc238") for a in ARMS})
    (out / "reader_budget_real.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), first_line=res["full"]["first_line_table"],
                          queue=res["full"]["queue"]["by_category"], sha256=sha_file(out / "reader_budget_real.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
