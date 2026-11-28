"""36차 4단계 — 동결 평가(평가만): 합성 val + 실촬 553 오라클 + Datumo 2,507·DC238 238 끝단 (2026-11-25).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 12:09 지시(원문): "실촬은 평가에만 사용. 라벨/보호
분할/임계값 고정. (1) 21·22차 사람 밴드 고정 크롭에서 exact/empty 및 오답, 기존 DC238 faint 층 따로, (2) 같은 B 검출기와
같은 입력 SHA/게이트로 Datumo 2,507 및 DC238 238 끝단 비교(207 양성·31 혼합 분리). 같은 n에서 정답 확정/오확정/미확정,
정답 회복·상실과 오확정 유입·해소의 짝변화 및 악화 ID. E8A3 정답 329는 모델 검출 위치가 LCD 밖인 진단 사례이므로 검출과
판독 효과를 따로 남김. 실촬로 변형·체크포인트·게이트 선택 금지."

팔: r5k = 참고(22차, 다른 계획), a = 36차 팔 A(모든 행 OFF), b = 36차 팔 B(저대비 263행만 ON). a·b 는 5,000스텝 최종
체크포인트 하나만 본다(중간 체크포인트는 발표하지 않는다 — Codex 15:58). 검출기·게이트·임계값은 22차 실촬 평가
(eval_reader_budget_real.py)와 같은 것을 쓰고, 실촬 평가 코드는 그 스크립트의 함수를 그대로 부른다.

사용(assets_dev/train, melotts python -B -u): lowc_eval_36.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123
    --rb _diag/reader_budget_20261125 --ta <팔 A 학습 폴더> --tb <팔 B 학습 폴더> --oracle _diag/oracle_split_20261124
    --ext _diag/lowc_pool_36_20261125 --out <새 폴더> [--limit N]
"""
import argparse
from collections import Counter
import json
import time
from pathlib import Path

import numpy as np
import torch

import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_w_3seed as d3
import eval_reader_budget_real as ebr
import score_w_real as sw
import verify_path_contract_32 as vpc
import candidate_paths_smoke as cps
from candidate_paths_smoke import CandidateBReader, crop_loader_path, frame_tensor, set_deterministic
from lowc_bake_36 import read_npz
from lowc_train_36 import PoolOn

HERE = Path(__file__).resolve().parent
ARMS = ("r5k", "a", "b")
DECIDED = 4000
E8A3 = "E8A3_F_4160_3120"
sha_file, jsonl, infer = ebr.sha_file, ebr.jsonl, ebr.infer


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def kind(m, gt):
    return ("empty" if not m["text"] else "exact_conf" if m["text"] == gt and m["confidence"] >= cps.READ_CONF
            else "exact_low" if m["text"] == gt else "wrong_conf" if m["confidence"] >= cps.READ_CONF else "wrong_low")


def load_readers(args, dev):
    """세 리더를 5,000스텝 최종 체크포인트로 — 기록된 SHA 와 같은지, 두 팔이 같은 계획·코드로 학습됐는지."""
    rec = {arm: json.loads((d / "train.json").read_text(encoding="utf-8")) for arm, d in (("a", args.ta), ("b", args.tb))}
    rb = json.loads((args.rb / "reader_budget.json").read_text(encoding="utf-8"))
    paths = dict(r5k=args.rb / "ckpt" / "RDR_j50_5000.pt", a=args.ta / "ckpt" / "RDR_a_5000.pt", b=args.tb / "ckpt" / "RDR_b_5000.pt")
    gate = dict(r5k_sha_ok=sha_file(paths["r5k"]) == rb["training"]["checkpoint_sha256"]["5000"],
                a_sha_ok=sha_file(paths["a"]) == rec["a"]["checkpoint_sha256"]["5000"],
                b_sha_ok=sha_file(paths["b"]) == rec["b"]["checkpoint_sha256"]["5000"],
                same_plan=rec["a"]["plan_sha256"] == rec["b"]["plan_sha256"],
                same_script=rec["a"]["hash_bindings"]["script_sha256"] == rec["b"]["hash_bindings"]["script_sha256"],
                updates=[rec["a"]["updates"], rec["b"]["updates"]])
    gate["passed"] = all(gate[k] for k in ("r5k_sha_ok", "a_sha_ok", "b_sha_ok", "same_plan", "same_script")) and gate["updates"] == [5000, 5000]
    rdrs = {}
    for arm in ARMS:
        rdrs[arm] = CandidateBReader().to(dev).eval()
        rdrs[arm].load_state_dict(torch.load(paths[arm], map_location=dev)["state"])
    return gate, rdrs, {k: sha_file(v) for k, v in paths.items()}


def synth_eval(args, rdrs, sel_w4):
    """합성 val 344 — GT 크롭(OFF/ON 입력)과 실제 경로(W_4K 선택자). B 의 저대비 ON 입력은 pool_on_lowc.npz 다."""
    pool = cs.Pool(args.ext)
    on = read_npz(args.ext / "pool_on_lowc.npz")
    lowc = {r["i"] for r in pool.rows if "crop_tensor_sha256_on" in r}
    crops_on = pool.crops.copy()
    for i in lowc:
        crops_on[i] = on[f"c{i:04d}"]
    va = [r["i"] for r in pool.rows if r["split"] == "val"]
    new = {r["i"] for r in pool.rows if r.get("new36")}
    hidden = {r["i"] for r in pool.rows if r.get("on_hidden")}
    strata = dict(val_all=va, val_normal=[i for i in va if i not in lowc], val_lowc=[i for i in va if i in lowc],
                  val_lowc_new=[i for i in va if i in lowc and i in new], val_lowc_existing=[i for i in va if i in lowc and i not in new],
                  val_lowc_hidden=[i for i in va if i in hidden])
    views = dict(a=pool, b=PoolOn(pool, on))
    res, texts = {}, {}
    for arm, rdr in rdrs.items():
        e = {}
        for name, idxs in strata.items():
            for st in (("off", "on") if name.startswith("val_lowc") and name != "val_lowc_existing" else ("off",)):
                t, c = dbn.decode(rdr, crops_on if st == "on" else pool.crops, idxs, 1, dbn.fe_r)
                e[f"gt_{name}_{st}"] = dict(dbn.text_metrics(t, c, pool.values(idxs), keep_texts=False))
                for i, tt, cc in zip(idxs, t, c):
                    texts.setdefault(str(i), {}).setdefault(arm, {})[st] = dict(text=tt, conf=float(cc))
        for name, idxs in (("val_all", va), ("val_lowc", strata["val_lowc"]), ("val_normal", strata["val_normal"])):
            for vname in (("a", "b") if arm == "b" else ("a",)):
                pv = views[vname]
                rows = cs.real_rows(sel_w4, rdr, pv, idxs)
                e[f"real_{name}_{'on' if vname == 'b' else 'off'}"] = dict(dbn.real_path_summary(rows, pool.values(idxs)), texts={str(i): dict(text=r["text"], conf=r["confidence"], gate=bool(r["gate_pass"])) for i, r in zip(idxs, rows)})
        res[arm] = e
    paired = {}
    for name, idxs in (("val_lowc", strata["val_lowc"]), ("val_lowc_new", strata["val_lowc_new"]), ("val_normal", strata["val_normal"])):
        st = "on" if name != "val_normal" else "off"
        k = {arm: {i: kind(dict(text=texts[str(i)][arm][st]["text"], confidence=texts[str(i)][arm][st]["conf"]), pool.rows[i]["value"]) for i in idxs} for arm in ARMS}
        paired[name] = {f"{x}->{y}": dict(Counter(f"{k[x][i]}->{k[y][i]}" for i in idxs)) for x, y in (("a", "b"), ("r5k", "a"))}
        paired[name]["changed_a_to_b_ids"] = [i for i in idxs if k["a"][i] != k["b"][i]]
    return dict(n_val=len(va), strata={k: len(v) for k, v in strata.items()}, by_arm=res, paired_gt_kinds=paired, rows=texts)


def real_eval(args, out, rdrs, g, ctx):
    """실촬 — 553 오라클(사람 밴드 고정 크롭·예측 크롭) + Datumo·DC238 전량(고정 W_4K 선택자·고정 게이트). 평가만."""
    dev = sw.car.DEVICE
    assert g["passed"], "16차 단언 관문 미통과"
    sel_w4 = d3.load_sel(ctx["sels"][DECIDED])
    photos, lists, mism, missing = sw.build_lists(ctx["fz"], None)
    assert not missing and not mism
    by_id = {p["id"]: p for p in photos}
    faint = set()
    for line in sw.DC_LABELS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            j = json.loads(line)
            if j.get("faint"):
                faint.add(j["id"].split("/", 1)[1].rsplit(".", 1)[0])
    res = dict(scope="36차 동결 평가 — 실촬 553 오라클 + Datumo 2,507 + DC238 238(고정 W_4K 선택자·게이트 불변)",
               model=dict(selector="W_4K(15차 seed_20261123 SEL_w_4000.pt)", selector_sha256=sha_file(ctx["sels"][DECIDED]), thresholds=g["thresholds"]),
               faint_tagged_dc238=len(faint), oracle={}, full={}, not_claimed=["배포 후보 채택", "실촬 99% 판정"])
    # ── 1) 553 오라클
    orows = [r for r in jsonl(args.oracle / "rows_oracle.jsonl") if r["limit"]]
    assert len(orows) == 553, len(orows)
    orows = orows[: args.limit or None]
    oo, sha_fail = [], []
    for r in orows:
        p = by_id[r["id"]]
        arr, _meta = sw.load_display(p["path"])
        gt = str(p["gt"])
        entry = dict(key=r["key"], corpus=r["corpus"], id=r["id"], gt=gt, digit_n=len(gt), faint=r["id"] in faint, arms={arm: {} for arm in ARMS})
        for v in ("gt", "model"):
            box = r["verify"]["band_box"] if v == "gt" else r["model_box"]
            crop = crop_loader_path(arr, box)
            if (sw.tensor_sha(crop) if crop is not None else None) != r["res"][v]["crop_sha"]:
                sha_fail.append(dict(id=r["id"], variant=v))
            for arm in ARMS:
                m = infer(rdrs[arm], crop)
                m["exact"] = m["text"] == gt
                m["kind"] = kind(m, gt)
                entry["arms"][arm][v] = m
        for arm in ARMS:
            mm = entry["arms"][arm]["model"]
            cl = cps.classify_v2(r["model_score"], r["model_fraction"], mm["text"], mm["confidence"], dict(source=p["source"], value=p["gt"]))
            entry["arms"][arm]["gated"] = dict(stage=cl["stage"], outcome=cl["outcome"], value=cl["value"])
        oo.append(entry)
    if sha_fail:
        write_json(out / "oracle_sha_failed.json", sha_fail[:20])
        raise SystemExit(f"21차 기록과 크롭 SHA 가 다른 사진 {len(sha_fail)}건 — 멈춘다")
    tax = lambda rs, arm, v: dict(n=len(rs), exact=sum(r["arms"][arm][v]["text"] == r["gt"] for r in rs),
                                  kinds=dict(Counter(r["arms"][arm][v]["kind"] for r in rs)))
    dc = [r for r in oo if r["corpus"] == "dc238"]
    groups = dict(all=oo, datumo=[r for r in oo if r["corpus"] == "datumo"], dc238=dc, dc238_faint=[r for r in dc if r["faint"]],
                  dc238_not_faint=[r for r in dc if not r["faint"]])
    res["oracle"] = dict(n=len(oo), crop_sha_assertions=len(oo) * 2,
                         by_group={gn: {arm: dict(gt=tax(rs, arm, "gt"), model=tax(rs, arm, "model"),
                                                  gated=dict(Counter(r["arms"][arm]["gated"]["outcome"] for r in rs))) for arm in ARMS} for gn, rs in groups.items()},
                         transitions_a_to_b={v: dict(Counter(f"{r['arms']['a'][v]['kind']}->{r['arms']['b'][v]['kind']}" for r in oo)) for v in ("gt", "model")},
                         changed_gt_a_to_b=[r["id"] for r in oo if r["arms"]["a"]["gt"]["text"] != r["arms"]["b"]["gt"]["text"]],
                         changed_model_a_to_b=[r["id"] for r in oo if r["arms"]["a"]["model"]["text"] != r["arms"]["b"]["model"]["text"]],
                         e8a3=[dict(id=r["id"], gt=r["gt"], arms={arm: r["arms"][arm]["gt"] for arm in ARMS}) for r in oo if E8A3 in r["id"]])

    # ── 2) 전량 — 고정 W_4K 선택자·세 리더·게이트 불변(car.run_b 와 같은 식, 22차 평가와 동일 코드)
    def run_b_reader(sel, rdr, im, x, r, dx, dy):
        obj, size = sel(x.unsqueeze(0).to(dev))
        pb = sw.car.predict_box(obj, size)
        pb["orig_box"] = sw.car.letterbox_to_original(pb["lbx"], r, dx, dy)
        pb["gate_pass"] = pb["score"] >= cps.GATE_SCORE and pb["fraction"] >= cps.GATE_AREA
        crop = crop_loader_path(im, pb["orig_box"])
        pb["crop_ok"] = crop is not None
        pb["text"], pb["confidence"] = "", 0.0
        if crop is not None:
            with torch.no_grad():
                seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(dev))
            pb["text"] = cps.greedy(seq[0].cpu().numpy())
            pb["confidence"] = cps.ctc_conf(seq[0])
        return pb

    photos_f = photos if not args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.limit]
                                              + [p for p in photos if p["corpus"] == "dc238"][:args.limit])
    rows = {arm: [] for arm in ARMS}
    disagree = 0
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
                    disagree += 1
                crop_ok = pb["crop"] is not None
                rows[arm].append(dict(
                    id=p["id"], corpus=p["corpus"], gt_value=p["gt"], label_source=p["source"], positive=v["positive"], device_key=p.get("device_key"),
                    detector_score=round(pb["score"], 5), detector_fraction=round(pb["fraction"], 6),
                    score_pass=bool(pb["score"] >= sw.ers.CONF_GATE), area_pass=bool(pb["fraction"] >= sw.ers.MIN_FRAC),
                    gate_reason=sw.sdc.gate_reason(pb["score"], pb["fraction"]), crop_ok=crop_ok, reader_text=pb["text"],
                    reader_confidence=round(pb["confidence"], 5), reader_input_sha256=sw.tensor_sha(pb["crop"]) if crop_ok else None,
                    predicted_value=v["value"], stage=v["stage"], outcome=v["outcome"], outcome_contract=c["outcome"],
                    verdict=sw.sdc.contract_verdict(v["positive"], v["stage"], v["value"], p["gt"], pb["score"], pb["fraction"], crop_ok, pb["text"]),
                    faint=p["id"] in faint, pred_box_display=[round(t, 2) for t in pb["orig_box"]], **meta))
            if k % 500 == 0:
                print(f"  scored {k}/{len(photos_f)}", flush=True)
    by = {c: {arm: [r for r in rows[arm] if r["corpus"] == c] for arm in ARMS} for c in ("datumo", "dc238")}
    for c in by:
        for arm in ARMS:
            with open(out / f"rows_{c}_{arm}.jsonl", "w", encoding="utf-8") as f:
                for r in by[c][arm]:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
    same_sha = all(len({rows[arm][k]["reader_input_sha256"] for arm in ARMS}) == 1 for k in range(len(photos_f)))
    res["full"] = dict(n=dict(datumo=len(by["datumo"]["a"]), dc238=len(by["dc238"]["a"])), input_sha_same_across_arms=same_sha,
                       stage_crosscheck_disagreements=disagree, by_arm={}, paired={})
    for arm in ARMS:
        d, c_ = by["datumo"][arm], by["dc238"][arm]
        pos, neg = [r for r in c_ if r["positive"]], [r for r in c_ if not r["positive"]]
        pick = lambda r: {k: r[k] for k in ("id", "gt_value", "outcome", "verdict", "stage", "reader_text", "reader_confidence", "detector_score")}
        res["full"]["by_arm"][arm] = dict(
            datumo=dict(sw.summarize_pos(d), devices=sw.device_table(d)),
            dc238=dict(positives=sw.summarize_pos(pos), unlabeled=dict(n=len(neg), confirmed=sum(r["stage"] == "confirmed" for r in neg)),
                       faint_positives=sw.summarize_pos([r for r in pos if r["faint"]]), not_faint_positives=sw.summarize_pos([r for r in pos if not r["faint"]])),
            e8a3=[pick(r) for r in c_ if E8A3 in r["id"]])
    keys = dict(datumo=lambda a: by["datumo"][a], dc238_positives=lambda a: [r for r in by["dc238"][a] if r["positive"]],
                dc238_faint_positives=lambda a: [r for r in by["dc238"][a] if r["positive"] and r["faint"]])
    for name, kf in keys.items():
        for x, y in (("a", "b"), ("r5k", "a"), ("r5k", "b")):
            res["full"]["paired"][f"{name}:{x}->{y}"] = sw.paired(kf(x), kf(y))
    write_json(out / "eval36_real.json", res)
    for arm in ARMS:
        d, c_ = res["full"]["by_arm"][arm]
        o = res["oracle"]["by_group"]
        print(f"[{arm}] oracle gt exact all {o['all'][arm]['gt']['exact']}/{o['all'][arm]['gt']['n']} dc238 {o['dc238'][arm]['gt']['exact']}/{o['dc238'][arm]['gt']['n']}"
              f" faint {o['dc238_faint'][arm]['gt']['exact']}/{o['dc238_faint'][arm]['gt']['n']} | model exact {o['all'][arm]['model']['exact']} | "
              f"Datumo correct {d['datumo']['correct']} wrong {d['datumo']['wrong']} unconf {d['datumo']['unconfirmed']} | DC238 pos "
              f"{c_['dc238']['positives']['correct']}/{c_['dc238']['positives']['n']} wrong {c_['dc238']['positives']['wrong']} "
              f"faint {c_['dc238']['faint_positives']['correct']}/{c_['dc238']['faint_positives']['n']}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("three", "run", "rb", "ta", "tb", "oracle", "ext"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사 — 사진·오라클 행 앞 N장만")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for a in ("three", "run", "rb", "ta", "tb", "oracle", "ext"):
        setattr(args, a, getattr(args, a).resolve())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    gate, rdrs, shas = load_readers(args, dev)
    write_json(out / "gate.json", dict(readers=gate, sha256=shas))
    print(f"reader gate {json.dumps(gate)}", flush=True)
    if not gate["passed"]:
        raise SystemExit("리더 관문 미통과 (gate.json 참조)")
    g, ctx = sw.gate(args)
    synth = synth_eval(args, rdrs, d3.load_sel(ctx["sels"][DECIDED]))
    bind = dict(script_sha256=sha_file(Path(__file__)), eval_reader_budget_real_sha256=sha_file(HERE / "eval_reader_budget_real.py"),
                score_w_real_sha256=sha_file(HERE / "score_w_real.py"), readers=shas)
    write_json(out / "eval36_synth.json", dict(synth, hash_bindings=bind))
    print("synthetic done", round(time.perf_counter() - t0, 1), flush=True)
    real = real_eval(args, out, rdrs, g, ctx)
    real["hash_bindings"] = bind
    real["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "eval36_real.json", real)
    print(json.dumps(dict(seconds=real["seconds"], synth_sha256=sha_file(out / "eval36_synth.json"), real_sha256=sha_file(out / "eval36_real.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

