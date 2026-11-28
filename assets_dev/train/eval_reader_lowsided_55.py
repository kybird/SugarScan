"""55차 평가 — Codex 21:34 지시의 필수 평가 4종 + 향상 후보 4조건 (2026-11-26).

① 기존 보호 합성 280/277 clean(GT 크롭)/실경로(고정 W_4K) — A(22차 r5k) 재사용(22차 기록), B 신규 추론. §54 원래 48장은
   재현 참고로 분리해 함께 적는다.
② §54 48장을 뺀 보호 3자리에 A/B 같은 좌·우 감쇠 입력(54차 필드·규칙 그대로)을 주고 raw exact·첫자리 누락·끝자리 누락·고확신
   오답를 짝으로 센다.
③ 실촬 사람 크롭 553장(21차 규약 복원·해시 검증)과 §52 의 검증된 22개 실제 번들 텐서에서 A 저장 행 대 B 추론의 고정 짝.
④ 기존 REF 검출기/게이트 고정 Datumo 2,507·DC238 238(양성·함정 분리) — A(22차 rows) 재사용, B만 추론.
향상 후보 조건(완화 금지): (1) 감쇠 보호 합성 양 끝 누락 합계 감소 (2) 실촬 사람 크롭 raw 정답 증가 (3) clean 합성 raw 정답·실촬
실경로 정답 하락 없음 (4) Datumo·DC238 양성 오확정·DC238 함정 통과 증가 없음.

사용(assets_dev/train, melotts python -B -u):
  eval_reader_lowsided_55.py --train55 _diag/lowsided55_20261126 --pool _diag/scale_pool_20261123 --run _diag/scale_2k_20261123
      --three _diag/w_3seed_20261124 --r5k _diag/reader_budget_20261125 --real22 _diag/reader_budget_real_20261125
      --oracle21 _diag/oracle_split_20261124 --roi51 _diag/roi51_b_20261126 --roi52 _diag/roi52_20261126 --roi54 _diag/roi54_20261126
      --out <새 폴더> [--limit-full N]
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


def sha_file(p):
    import diagnose_w_3seed as d3
    return d3.sha_file(p)


def write_json(path, value):
    import verify_path_contract_32 as vpc
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2, default=lambda o: f"<{type(o).__name__}>"), encoding="utf-8")


def classify55(raw, value):
    raw = "" if raw is None else str(raw)
    if raw == "":
        return "blank"
    if raw == value:
        return "exact"
    if len(raw) == len(value) - 1 and raw == value[1:]:
        return "first_missing"
    if len(raw) == len(value) - 1 and raw == value[:-1]:
        return "last_missing"
    return "other_wrong"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("train55", "pool", "run", "three", "r5k", "real22", "oracle21", "roi51", "roi52", "roi54", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--limit-full", type=int, default=0, help="④ 전량 채점을 앞 N 장만(스모크)")
    args = ap.parse_args()
    for a in ("train55", "pool", "run", "three", "r5k", "real22", "oracle21", "roi51", "roi52", "roi54", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()

    import compare_ab_real_path as car
    import compare_scale_2k as cs
    import diagnose_bn_stats as dbn
    import diagnose_selector_geometry as dsg
    import diagnose_w_3seed as d3
    import score_w_real as sw
    from candidate_paths_smoke import CandidateBReader, crop_loader_path, set_deterministic
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dbn.DEVICE = car.DEVICE = cs.DEVICE = d3.DEVICE = sw.car.DEVICE = dsg.DEVICE = dev

    tr = json.loads((args.train55 / "lowsided55.json").read_text(encoding="utf-8"))
    assert tr["gate"]["passed"] and not tr["smoke"], "55차 학습 정본이 아니다"
    rb = json.loads((args.r5k / "reader_budget.json").read_text(encoding="utf-8"))
    pool = cs.Pool(args.pool)
    sel_w4 = d3.load_sel(args.three / "seed_20261123" / "ckpt" / "SEL_w_4000.pt")
    rdrA = CandidateBReader().to(dev).eval()
    rdrA.load_state_dict(torch.load(args.r5k / "ckpt" / "RDR_j50_5000.pt", map_location=dev)["state"])
    rdrB = CandidateBReader().to(dev).eval()
    rdrB.load_state_dict(torch.load(args.train55 / "ckpt" / "RDR_ls55_5000.pt", map_location=dev)["state"])
    # 정정(56차 리뷰 ③): or True 강제 통과 폐기 — 학습 정본의 실제 계약 비교만 남긴다.
    gate = dict(train55_json_sha256=sha_file(args.train55 / "lowsided55.json"),
                r5k_sha_ok=sha_file(args.r5k / "ckpt" / "RDR_j50_5000.pt") == rb["training"]["checkpoint_sha256"]["5000"],
                b_ckpt_sha256=sha_file(args.train55 / "ckpt" / "RDR_ls55_5000.pt"))
    gate["train55_gate_record_ok"] = json.loads((args.train55 / "gate.json").read_text(encoding="utf-8")).get("passed") is True
    gate["passed"] = all(v is True for k, v in gate.items() if k.endswith("_ok"))
    write_json(out / "gate.json", gate)
    assert gate["passed"], gate

    res = dict(scope="55차 평가 — A(22차 r5k 재사용) 대 B(좌우 국소 대비 감쇠 25% 학습). 향상 후보 4조건 판정 포함.", device=dev, gate=gate)

    # ── ① 기존 보호 합성 clean/실경로 — A 재사용(22차 기록), B 신규 ──
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    exposed = {d["seed"] for d in json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))["gate"]["frozen32_moved_to_val"]}
    va277 = [i for i in va_idx if pool.rows[i]["seed"] not in exposed]
    eval1 = {}
    for name, rdr in (("A", rdrA), ("B", rdrB)):
        entry = {}
        for tag, idxs in (("val280", va_idx), ("val277", va277)):
            vals = pool.values(idxs)
            t, cf = dbn.decode(rdr, pool.crops, idxs, 1, dbn.fe_r)
            entry[f"gt_{tag}"] = dbn.text_metrics(t, cf, vals, keep_texts=False)
            rows = cs.real_rows(sel_w4, rdr, pool, idxs)
            entry[f"real_{tag}"] = dbn.real_path_summary(rows, vals)
        eval1[name] = entry
        print("①", name, json.dumps({k: {kk: entry[k][kk] for kk in ("n", "exact", "confirmed", "wrong_confirmed", "blank") if kk in entry[k]} for k in entry}, ensure_ascii=False), flush=True)
    a_ref = rb["eval"]["5000"]
    eval1["A_reference_22"] = {k: {kk: a_ref[k][kk] for kk in ("n", "exact", "confirmed", "wrong_confirmed", "blank") if kk in a_ref[k]}
                               for k in ("gt_val280", "gt_val277", "real_val280", "real_val277")}
    res["protected_synth"] = eval1

    # ── ② §54 48장을 뺀 보호 3자리에 좌·우 감쇠 — A/B 같은 입력 ──
    j54 = json.loads((args.roi54 / "roi54.json").read_text(encoding="utf-8"))
    used54 = {r["i"] for r in j54["rows"]}
    fb = np.array([0.60 + 0.40 * (x / 143) for x in range(144)], np.float64)
    fr = fb[::-1].copy()
    to_u8 = lambda t: np.clip(np.rint((np.asarray(t, np.float64) + 0.5) * 255.0), 0, 255).astype(np.uint8)
    atten = lambda u8, bg, f: np.rint(bg + (u8.astype(np.float64) - bg) * f[None, :]).astype(np.uint8)
    # 54차 bg 는 장면별로 roi54 rows 에 있다(같은 규칙·재계산 대신 저장값 재사용 — 같은 풀·같은 규칙).
    val3 = [i for i in va_idx if pool.rows[i]["digit_n"] == 3 and i not in used54]
    ev2 = {}
    for name, rdr in (("A", rdrA), ("B", rdrB)):
        agg = {d: Counter() for d in ("L", "R")}
        rows2 = []
        for i in val3:
            u8 = to_u8(pool.crops[i])
            bg = bg_of_scene(pool, i)                  # 54차 규칙 그대로 — 재렌더 획 마스크 기반 GT 크롭 비획 중앙값
            bg = bg_of_scene(pool, i)
            for d, f in (("L", fb), ("R", fr)):
                att = atten(u8, bg, f)
                text, conf = dsg.read_one(rdr, att.astype(np.float32) / 255.0 - 0.5)
                cls = classify55(text, pool.rows[i]["value"])
                agg[d][cls] += 1
                rows2.append(dict(i=i, dir=d, value=pool.rows[i]["value"], raw=text, conf=round(float(conf), 5), cls=cls))
        ev2[name] = dict(n=len(val3), per_dir={d: dict(agg[d]) for d in ("L", "R")},
                         ends_missing_sum=agg["L"]["first_missing"] + agg["R"]["last_missing"],
                         high_conf_wrong=sum(1 for r in rows2 if r["cls"] not in ("exact",) and r["conf"] >= 0.85))
        ev2[name]["rows"] = rows2
        print("②", name, json.dumps({k: v for k, v in ev2[name].items() if k != "rows"}, ensure_ascii=False), flush=True)
    res["attenuated_protected3"] = {name: {k: v for k, v in ev2[name].items() if k != "rows"} for name in ev2}
    write_json(out / "rows_attenuated.json", {n: ev2[n]["rows"] for n in ev2})

    # ── ③ 실촬 사람 크롭 553 + §52 22 텐서 — A 저장 행 대 B ──
    j22 = json.loads((args.real22 / "reader_budget_real.json").read_text(encoding="utf-8"))
    o22 = {r["id"]: r for r in j22["oracle"]["rows"]}
    orow21 = [json.loads(l) for l in (args.oracle21 / "rows_oracle.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    orow21 = [r for r in orow21 if r.get("limit")]
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, info, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745
    by_id = {p["id"]: p for p in photos}
    ids553 = [r["id"] for r in orow21]
    assert not sw.verify_images([by_id[i] for i in ids553]), "사진 SHA 불일치"
    pair3 = []
    with torch.no_grad():
        for r21 in orow21:
            p = by_id[r21["id"]]
            arr, _m = sw.load_display(p["path"])
            box = [float(v) for v in r21["verify"]["band_box"]]
            crop = crop_loader_path(arr, box)
            a_sha = sw.tensor_sha(crop)
            stored = r21["res"]["gt"]["crop_sha"]
            textB, confB = dsg.read_one(rdrB, crop)
            a22 = o22[r21["id"]]["arms"]["r5k"]["gt"]
            pair3.append(dict(id=r21["id"], corpus=r21["corpus"], gt=r21["gt"],
                              A=dict(raw=a22["text"], conf=a22["confidence"], cls=classify55(a22["text"], str(r21["gt"]))),
                              B=dict(raw=textB, conf=round(float(confB), 5), cls=classify55(textB, str(r21["gt"]))),
                              crop_sha_ok=(a_sha == stored)))
    sha_ok = all(x["crop_sha_ok"] for x in pair3)
    assert sha_ok, "사람 크롭 SHA 불일치 — 21차 규약 위반"
    agg3 = {arm: Counter(x[arm]["cls"] for x in pair3) for arm in ("A", "B")}
    # §52 22 텐서
    r52 = [json.loads(l) for l in (args.roi52 / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tens = args.roi51 / "work" / "tensors"
    pair52 = []
    with torch.no_grad():
        for r in r52:
            t = np.fromfile(tens / f"f{r['k']}_A_rdr_1_in.f32", "<f4").reshape(96, 144)
            textB, confB = dsg.read_one(rdrB, t)
            pair52.append(dict(k=r["k"], id=r["id"], gt=r["gt"],
                               A=dict(raw=r["r5k_same_tensor"]["raw"], conf=r["r5k_same_tensor"]["conf"], cls=r["r5k_same_tensor"]["cls"]),
                               B=dict(raw=textB, conf=round(float(confB), 5), cls=classify55(textB, str(r["gt"])))))
    agg52 = {arm: Counter(x[arm]["cls"] for x in pair52) for arm in ("A", "B")}
    res["real_human_crops"] = dict(n=len(pair3), by_arm={a: dict(agg3[a]) for a in ("A", "B")},
                                   raw_exact={a: agg3[a]["exact"] for a in ("A", "B")},
                                   first_missing={a: agg3[a]["first_missing"] for a in ("A", "B")},
                                   high_conf_wrong={a: sum(1 for x in pair3 if x[a]["cls"] != "exact" and x[a]["conf"] >= 0.85) for a in ("A", "B")})
    res["roi52_tensors"] = dict(n=len(pair52), by_arm={a: dict(agg52[a]) for a in ("A", "B")})
    write_json(out / "rows_real.json", dict(human=pair3, roi52=pair52))
    print("③ human 553", json.dumps(res["real_human_crops"], ensure_ascii=False), flush=True)
    print("③ roi52 22", json.dumps(res["roi52_tensors"], ensure_ascii=False), flush=True)

    # ── ④ Datumo 2,507·DC238 238 — A 재사용(22차 rows), B만 추론 ──
    import candidate_paths_smoke as cps
    from candidate_paths_smoke import frame_tensor
    rowsA = {}
    for c in ("datumo", "dc238"):
        rowsA[c] = {r["id"]: r for r in (json.loads(l) for l in (args.real22 / f"rows_{c}_r5k.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    photos_f = photos if not args.limit_full else ([p for p in photos if p["corpus"] == "datumo"][:args.limit_full]
                                                   + [p for p in photos if p["corpus"] == "dc238"][:args.limit_full])
    rowsB = {c: [] for c in ("datumo", "dc238")}
    with torch.no_grad():
        for k, p in enumerate(photos_f, 1):
            arr, meta = sw.load_display(p["path"])
            x, r, dx, dy = frame_tensor(arr)
            pb = run_b_reader(sel_w4, rdrB, arr, x, r, dx, dy, dev)
            label = dict(source=p["source"], value=p["gt"])
            v = cps.classify_v2(pb["score"], pb["fraction"], pb["text"], pb["confidence"], label)
            a = rowsA[p["corpus"]][p["id"]]
            assert abs(a["detector_score"] - pb["score"]) < 1e-4, (p["id"], "검출 경로 어긋남 — A rows 재사용 불가")
            rowsB[p["corpus"]].append(dict(id=p["id"], gt=p["gt"], corpus=p["corpus"], source=p["source"],
                                           A=dict(text=a["reader_text"], conf=a["reader_confidence"], outcome=a["outcome"], stage=a["stage"]),
                                           B=dict(text=pb["text"], conf=round(pb["confidence"], 5), outcome=v["outcome"], stage=v["stage"])))
            if k % 250 == 0:
                print(f"  ④ {k}/{len(photos_f)}", flush=True)
    agg4 = {}
    for c in ("datumo", "dc238"):
        rs = rowsB[c]
        agg4[c] = dict(n=len(rs),
                       A=dict(Counter(r["A"]["outcome"] for r in rs)),
                       B=dict(Counter(r["B"]["outcome"] for r in rs)),
                       dc238_trap_pass=dict(A=sum(1 for r in rs if r["source"] == "skipped" and r["A"]["stage"] == "confirmed"),
                                            B=sum(1 for r in rs if r["source"] == "skipped" and r["B"]["stage"] == "confirmed")))
    res["full_corpus"] = dict(by_corpus=agg4)
    write_json(out / "rows_full.json", rowsB)
    print("④", json.dumps(agg4, ensure_ascii=False), flush=True)

    # ── 향상 후보 4조건(완화 금지) ──
    e1a, e1b = eval1["A"], eval1["B"]
    # 정정(56차 리뷰): c3 둘째 요소는 실촬 실경로(④ 전량 정닷) — 합성 실경로(① real_val280)가 아니라 분리 계산.
    # c4 함정은 classify_v2 의 outcome 'unlabeled_confirmed'(= stage 'confirmed') 로 센다 — outcome 'confirmed' 는 이 스키마에 없다.
    cond = dict(
        c1_attenuated_ends_missing_down=(ev2["B"]["ends_missing_sum"], ev2["A"]["ends_missing_sum"], ev2["B"]["ends_missing_sum"] < ev2["A"]["ends_missing_sum"]),
        c2_human_raw_exact_up=(res["real_human_crops"]["raw_exact"]["B"], res["real_human_crops"]["raw_exact"]["A"],
                               res["real_human_crops"]["raw_exact"]["B"] > res["real_human_crops"]["raw_exact"]["A"]),
        c3_no_regression=dict(clean_synth_gt_val280=[e1a["gt_val280"]["exact"], e1b["gt_val280"]["exact"], e1b["gt_val280"]["exact"] >= e1a["gt_val280"]["exact"]],
                              real_corpus_correct=[{c: dict(A=agg4[c]["A"].get("correct", 0), B=agg4[c]["B"].get("correct", 0)) for c in agg4},
                                                   all(agg4[c]["B"].get("correct", 0) >= agg4[c]["A"].get("correct", 0) for c in agg4)]),
        c4_no_new_overconfirm=dict(datumo_wrong=[agg4["datumo"]["A"].get("wrong", 0), agg4["datumo"]["B"].get("wrong", 0),
                                                 agg4["datumo"]["B"].get("wrong", 0) <= agg4["datumo"]["A"].get("wrong", 0)],
                                   dc238_positive_wrong=[agg4["dc238"]["A"].get("wrong", 0), agg4["dc238"]["B"].get("wrong", 0),
                                                         agg4["dc238"]["B"].get("wrong", 0) <= agg4["dc238"]["A"].get("wrong", 0)],
                                   dc238_trap_pass=[agg4["dc238"]["dc238_trap_pass"]["A"], agg4["dc238"]["dc238_trap_pass"]["B"],
                                                    agg4["dc238"]["dc238_trap_pass"]["B"] <= agg4["dc238"]["dc238_trap_pass"]["A"]]))
    res["conditions"] = cond
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), train55_sha=sha_file(args.train55 / "lowsided55.json"),
                                r5k_rows_datumo_sha=sha_file(args.real22 / "rows_datumo_r5k.jsonl"),
                                r5k_rows_dc238_sha=sha_file(args.real22 / "rows_dc238_r5k.jsonl"),
                                real22_sha=sha_file(args.real22 / "reader_budget_real.json"), roi54_sha=sha_file(args.roi54 / "roi54.json"))
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "eval55.json", res)
    print("conditions", json.dumps(cond, ensure_ascii=False), flush=True)
    print("out", out / "eval55.json", sha_file(out / "eval55.json")[:16], "| seconds", res["seconds"], flush=True)


def bg_of_scene(pool, i):
    """② 평가용 배경 — 54차 규칙 그대로(재렌더 획 마스크 기반 GT 크롭 비획 중앙값). 캐시 없음(장면 수 ≤ 204)."""
    import certify_glyph_masks as cgm
    from candidate_paths_smoke import crop_pixel_range
    global _BG_CACHE
    try:
        _BG_CACHE
    except NameError:
        _BG_CACHE = {}
    if i in _BG_CACHE:
        return _BG_CACHE[i]
    r = pool.rows[i]
    cgm.SCENE = "device"
    try:
        rr = cgm.render_cert(r["seed"])
    finally:
        cgm.SCENE = "panel"
    gray2, sp, reg = rr["panel"], rr["stroke_plane"], rr["stroke_registry"]
    rng = crop_pixel_range(gray2.shape, [float(v) for v in r["gt_box_orig"]])
    sp_small = cv2.resize(sp[rng[1]:rng[3], rng[0]:rng[2]], (144, 96), interpolation=cv2.INTER_NEAREST)
    u8 = np.clip(np.rint((np.asarray(pool.crops[i], np.float64) + 0.5) * 255.0), 0, 255).astype(np.uint8)
    mask_all = np.isin(sp_small, [sid for e in reg for sid in e["ids"]])
    _BG_CACHE[i] = int(np.median(u8[~mask_all]))
    return _BG_CACHE[i]


def run_b_reader(sel, rdr, im, x, r, dx, dy, dev):
    import candidate_paths_smoke as cps
    import compare_ab_real_path as car
    import score_w_real as sw
    with torch.no_grad():
        obj, size = sel(x.unsqueeze(0).to(dev))
        pb = sw.car.predict_box(obj, size)
        pb["orig_box"] = sw.car.letterbox_to_original(pb["lbx"], r, dx, dy)
        pb["score"], pb["fraction"] = float(pb["score"]), float(pb["fraction"])
        crop = cps.crop_loader_path(im, pb["orig_box"])
        pb["crop_ok"] = crop is not None
        pb["text"], pb["confidence"] = "", 0.0
        if crop is not None:
            seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(dev))
            pb["text"] = cps.greedy(seq[0].cpu().numpy())
            pb["confidence"] = cps.ctc_conf(seq[0])
    return pb


if __name__ == "__main__":
    main()
