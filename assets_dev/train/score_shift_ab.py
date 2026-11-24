"""숫자 줄 가로 위치 학습 A/B — 실촬 채점 Datumo 2,507 + DC238 238, 층별·짝 비교·익명 비교 (2026-11-24, 20차-C).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-24 21:53:23 판정:
"A와 B 양쪽은 같은 기존 val 280/277과 음성 288, Datumo 원본 2,507 및 DC238 원본 238로 예측 크롭 평가.
Datumo 수평 기기층과 그 외 기기층, 실촬 x≤0.40 vs >0.40 및 양성 207/소형 폭 층, wrong confirmed·정확 confirmed·
거절과 IoU 0 및 짝 gain/loss 제출. DC238 21/26 정의 및 207 분모 유지. score_w_real.py는 기존 파일 해시 단언을
보존하고 새 평가 계획으로 체크포인트 해시 명시. 매칭 n 및 노출 수, 안전 회귀·양쪽 실촬 결과와 근거·익명 비교를
붙여 handoff."

하는 일(score_w_real.py 는 파일을 고치지 않고 불러 쓴다):
0) 관문 — score_w_real.gate 의 기존 파일·목록·체크포인트·상수 단언을 그대로 통과해야 한다. 더해 검사: B 4K
   체크포인트가 train_shift_ab 기록과 같은지, 그 실행의 A 동치 증명이 참인지, B 풀·배정 파일이 동결 해시와
   같은지, A 4K 가 16차 채점과 같은 파일인지.
1) 채점 — score_w_real.score_all 을 팔 딕셔너리 {A, B} 로 부른다(같은 목록·같은 원본→EXIF→휘도→letterbox→
   예측 크롭→판독→고정 게이트). A 의 4K 행을 16차 기록과 장별 대조한다(같은 판정·같은 크롭 텐서 SHA).
2) 층 — Datumo: 수평 기기층(OneTouch UltraMini·이름모를 가로형모델) 대 그 외, 사람 밴드가 있는 사진의 숫자 줄
   중심 x(≤0.40/>0.40, 18차 기하). DC238: 값 양성 207, 소형 폭 층(긴 변 21장·AABB 26장, 19차 대조). 팔마다
   정답·오답 확정·미확정·거절, 게이트 통과 중 IoU 0, 사람 밴드 IoU 0. 짝 비교는 회수·퇴행·새 오답 확정·해소.
3) 익명 비교 — 팔 간 판정이 달라진 사진 전부의 [416 입력 | A 크롭 | B 크롭] 판. 봉인 매니페스트에 사진 ID.

사용(assets_dev/train, melotts):
  python -B -u score_shift_ab.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123 \\
      --ab _diag/w_shift_ab_20261124 --bpool _diag/shift_pool_20261124 --out _diag/w_shift_score_20261124
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import random
import re
import time

import cv2
import numpy as np
import torch

import score_w_real as sw
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, IN_SIZE, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
ARMS = ("A", "B")
DECIDED = 4000
X_CUT = 0.40
HORIZONTAL_KEYS = ("OneTouch|UltraMini|", "이름모를 가로형모델||")
DC_SUFFIX = re.compile(r"_F_\d+_\d+( \(\d+\))?$")


def sha_file(path):
    return d3.sha_file(path)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def stem_of(corpus, pid):
    return DC_SUFFIX.sub("", pid) if corpus == "dc238" else pid


def load_geometry(geom_path, reconcile_path, thr):
    """사람 밴드가 있는 사진의 숫자 줄 중심 x(416 letterbox)와 DC238 소형 폭 층. 같은 줄기가 두 번이면 모호라고 둔다."""
    cx, dup, small = {}, set(), dict(long_edge=set(), aabb=set())
    for r in jsonl(geom_path):
        k = stem_of(r["corpus"], r["id"])
        if k in cx:
            dup.add(k)
        cx[k] = float(r["cx"])
    for k in dup:
        cx.pop(k, None)
    for m in json.loads(Path(reconcile_path).read_text(encoding="utf-8"))["members"]:
        k = stem_of("dc238", m["id"])
        if m["rect_w"] < thr:
            small["long_edge"].add(k)
        if m["aabb_w"] < thr:
            small["aabb"].add(k)
    return cx, dict(ambiguous_stems=len(dup)), small


def outcomes(rs):
    band = [r for r in rs if r.get("band_diag")]
    return dict(n=len(rs), correct=sum(r["outcome"] == "correct" for r in rs), wrong=sum(r["outcome"] == "wrong" for r in rs),
                unconfirmed=sum(r["outcome"] == "unconfirmed" for r in rs), rejected=sum(r["outcome"] == "rejected" for r in rs),
                stage=dict(Counter(r["stage"] for r in rs)),
                confirmed=sum(r["stage"] == "confirmed" for r in rs),
                raw_exact_any_gate=sum(1 for r in rs if r["reader_text"].isdigit() and int(r["reader_text"]) == r["gt_value"]),
                raw_wrong_nonblank_any_gate=sum(1 for r in rs if r["reader_text"].isdigit() and int(r["reader_text"]) != r["gt_value"]),
                band_labeled=len(band), band_iou0=sum(1 for r in band if r["band_diag"]["iou"] == 0),
                gate_pass_band_iou0=sum(1 for r in band if r["band_diag"]["iou"] == 0 and r["stage"] != "detector_gate"))


def stratum(ra, rb, name, pred):
    a, b = [r for r in ra if pred(r)], [r for r in rb if pred(r)]
    return dict(name=name, A=outcomes(a), B=outcomes(b), paired=sw.paired(a, b))


def build_queue(out, photos, rows, sels, rdr):
    """팔 간 판정·확정 글자가 달라진 사진 전부 — [모델에 들어간 416 입력 | A 예측 크롭 | B 예측 크롭]."""
    by = {p["id"]: p for p in photos}
    fa, fb = {r["id"]: r for r in rows["A"]}, {r["id"]: r for r in rows["B"]}
    changed = [i for i in fa if fa[i]["outcome"] != fb[i]["outcome"]
               or (fa[i]["stage"] == "confirmed") != (fb[i]["stage"] == "confirmed")
               or (fa[i]["stage"] == "confirmed" and fb[i]["stage"] == "confirmed" and fa[i]["reader_text"] != fb[i]["reader_text"])]
    cat = lambda i: ("unlabeled_confirmed_change" if not fa[i]["positive"] else
                     "recovered" if fb[i]["outcome"] == "correct" and fa[i]["outcome"] != "correct" else
                     "regressed" if fa[i]["outcome"] == "correct" and fb[i]["outcome"] != "correct" else
                     "new_wrong_confirmed" if fb[i]["outcome"] == "wrong" and fa[i]["outcome"] != "wrong" else
                     "resolved_wrong_confirmed" if fa[i]["outcome"] == "wrong" and fb[i]["outcome"] != "wrong" else "other_change")
    q = out / "queue"
    q.mkdir()
    public, sealed = [], []
    with torch.no_grad():
        items = []
        for i in changed:
            arr, _meta = sw.load_display(by[i]["path"])
            x, rr, ddx, ddy = sw.frame_tensor(arr)
            crops, shas = [], {}
            for arm in ARMS:
                pb = sw.car.run_b(sels[arm], rdr, arr, x, rr, ddx, ddy)
                shas[arm] = sw.tensor_sha(pb["crop"]) if pb["crop"] is not None else None
                if shas[arm] != (fa if arm == "A" else fb)[i]["reader_input_sha256"]:
                    raise RuntimeError(f"queue re-run drift {arm} {i}")
                crops.append(sw.panel(sw.to_u8(pb["crop"])) if pb["crop"] is not None else np.zeros((IN_SIZE, 624, 3), np.uint8))
            if shas["B"] != fb[i]["reader_input_sha256"]:
                raise RuntimeError(f"queue re-run drift B {i}")
            tile = [sw.panel(letterbox(arr, IN_SIZE)[0]), crops[0], crops[1]]
            assert len({t.shape[0] for t in tile}) == 1, [t.shape for t in tile]
            sep = np.full((tile[0].shape[0], 4, 3), 90, np.uint8)
            img = np.hstack([tile[0], sep, tile[1], sep, tile[2]])
            items.append(dict(img=img, category=cat(i), id=i))
        order = list(range(len(items)))
        random.Random(20261205).shuffle(order)
        for n, j in enumerate(order, 1):
            anon = f"s{n:03d}"
            i = items[j]["id"]
            png = q / f"{anon}.png"
            if not cv2.imwrite(str(png), items[j]["img"]):
                raise RuntimeError(f"imwrite failed: {png}")
            public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
            sealed.append(dict(anon=anon, category=items[j]["category"], id=i, corpus=fa[i]["corpus"], gt_value=fa[i]["gt_value"],
                               A=dict(reader_text=fa[i]["reader_text"], confidence=fa[i]["reader_confidence"], stage=fa[i]["stage"],
                                      outcome=fa[i]["outcome"], verdict=fa[i]["verdict"], detector_score=fa[i]["detector_score"],
                                      detector_fraction=fa[i]["detector_fraction"], band_diag=fa[i]["band_diag"]),
                               B=dict(reader_text=fb[i]["reader_text"], confidence=fb[i]["reader_confidence"], stage=fb[i]["stage"],
                                      outcome=fb[i]["outcome"], verdict=fb[i]["verdict"], detector_score=fb[i]["detector_score"],
                                      detector_fraction=fb[i]["detector_fraction"], band_diag=fb[i]["band_diag"])))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(public_rows=len(public), by_category=dict(Counter(it["category"] for it in items)),
                public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"),
                note="판 간 판정(outcome) 또는 확정 여부가 달라진 사진 전부, 확정 글자가 달라진 사진. [모델에 들어간 416 letterbox 입력 | A 예측 크롭 | B 예측 크롭(144×96 확대)]. 왼쪽부터 A(기존), B(가로 이동 학습).")


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--ab", type=Path, required=True, help="train_shift_ab 실행 폴더")
    ap.add_argument("--bpool", type=Path, required=True)
    ap.add_argument("--geom", type=Path, default=HERE / "_diag" / "digit_centre_geometry_20261124" / "rows.jsonl")
    ap.add_argument("--reconcile", type=Path, default=HERE / "_diag" / "reconcile_small_band_20261124" / "reconcile.json")
    ap.add_argument("--prev", type=Path, default=HERE / "_diag" / "w_real_score_20261124", help="16차 채점(A 4K 장별 기록)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 코퍼스마다 앞 N장만")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 관문: 기존 단언 그대로 + B 쪽 ──
    g, ctx = sw.gate(args)
    ab_dir, bpool = args.ab.resolve(), args.bpool.resolve()
    ab = json.loads((ab_dir / "shift_ab.json").read_text(encoding="utf-8"))
    b_ck = ab_dir / f"seed_{sw.SEED}_shift" / "ckpt" / f"SEL_w_{DECIDED}.pt"
    bf = ab["design"]["b_pool_files"]
    gb = dict(
        parity_identical_to_A=bool(ab["parity"] and all(ab["parity"]["identical_to_A"].values())),
        b_ckpt_sha_ok=sha_file(b_ck) == ab["arms"]["B"]["checkpoint_sha256"][str(DECIDED)],
        b_assignment_sha_ok=sha_file(bpool / "assignment.json") == ab["design"]["assignment"]["sha256"],
        b_pool_files_ok=all(sha_file(bpool / n) == bf[k] for n, k in (("pool.json", "pool_json_sha256"), ("pool_inputs.npz", "pool_inputs_sha256"),
                                                                      ("pool_grays.npz", "pool_grays_sha256"))),
        a_ckpt_same_as_round16=ab["design"]["a_ckpt_sha256"][str(DECIDED)] == sha_file(ctx["sels"][DECIDED]),
        training_loop_file_unchanged=ab["hash_bindings"]["diagnose_w_3seed.py"] == sha_file(HERE / "diagnose_w_3seed.py"),
        b_ckpt_sha256=sha_file(b_ck), a_ckpt_sha256=sha_file(ctx["sels"][DECIDED]), reader_sha256=sha_file(ctx["reader_ck"]),
        not_smoke=not ab.get("smoke", False))
    gb["passed"] = bool(all(gb[k] for k in ("parity_identical_to_A", "b_ckpt_sha_ok", "b_assignment_sha_ok", "b_pool_files_ok",
                                            "a_ckpt_same_as_round16", "training_loop_file_unchanged", "not_smoke")))
    (out / "gate.json").write_text(json.dumps(vpc.jsonable(dict(round16_assertions=g, arm_b=gb)), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate round16={g['passed']} arm_b={gb['passed']}", flush=True)
    if not (g["passed"] and gb["passed"]):
        raise SystemExit("관문 미통과 — 기존 파일 단언 또는 B 체크포인트·동결 기록이 기록과 다르다 (gate.json 참조)")
    photos, lists, label_mismatch, missing = sw.build_lists(ctx["fz"], args.limit)
    (out / "lists.json").write_text(json.dumps(dict(lists, label_mismatch=label_mismatch, missing=missing), ensure_ascii=False, indent=2), encoding="utf-8")
    if lists["datumo_denominator"] != 2507 and not args.limit:
        raise SystemExit(f"Datumo 분모가 2,507 이 아니다: {lists['datumo_denominator']}")
    if missing or label_mismatch:
        raise SystemExit(f"원본 누락 {len(missing)}장·라벨 불일치 {len(label_mismatch)}장 — 분모를 줄이지 않고 멈춘다(lists.json).")
    sha_bad = [] if args.limit else sw.verify_images(photos)
    if sha_bad:
        raise SystemExit(f"원본 SHA 가 동결 목록과 다른 사진 {len(sha_bad)}장 — 멈춘다.")
    bands = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            if b.get("source") == "human":
                bands[b["id"]] = b
    cx, cx_info, small = load_geometry(args.geom, args.reconcile, json.loads((args.geom.parent / "digit_centre_geometry.json").read_text(encoding="utf-8"))["synth_min_w"])
    n_dt = sum(p["corpus"] == "datumo" for p in photos)
    n_dc = sum(p["corpus"] == "dc238" for p in photos)
    print(f"lists ok: datumo {n_dt} dc238 {n_dc} band boxes in denominator {len(set(bands) & {p['id'] for p in photos})} "
          f"cx known {sum(1 for p in photos if stem_of(p['corpus'], p['id']) in cx)} small {len(small['long_edge'])}/{len(small['aabb'])}", flush=True)

    # ── 1) 채점 — score_w_real.score_all 을 팔 딕셔너리로(같은 코드·같은 목록) ──
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(ctx["reader_ck"], map_location=dev)["state"])
    sels = dict(A=d3.load_sel(ctx["sels"][DECIDED]), B=d3.load_sel(b_ck))
    sw.BUDGETS = ARMS                                  # score_all 이 도는 키 — 파일은 고치지 않는다
    rows, stage_disagree = sw.score_all(sels, rdr, photos, bands)
    dt = {a: [r for r in rows[a] if r["corpus"] == "datumo"] for a in ARMS}
    dcp = {a: [r for r in rows[a] if r["corpus"] == "dc238"] for a in ARMS}
    for corpus, split in (("datumo", dt), ("dc238", dcp)):
        for a in ARMS:
            with open(out / f"rows_{corpus}_{a}.jsonl", "w", encoding="utf-8") as f:
                for r in split[a]:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
    matched = {c: dict(n_a=len(s["A"]), n_b=len(s["B"]), same_ids=sorted(r["id"] for r in s["A"]) == sorted(r["id"] for r in s["B"]))
               for c, s in (("datumo", dt), ("dc238", dcp))}
    assert all(m["same_ids"] for m in matched.values()), "두 팔의 채점 목록이 다르다"
    # A 재채점 = 16차 기록?
    a_parity = {}
    for corpus, split in (("datumo", dt), ("dc238", dcp)):
        prev = {r["id"]: r for r in jsonl(args.prev / f"rows_{corpus}_{DECIDED}.jsonl")}
        keys = ("outcome", "verdict", "stage", "reader_text", "reader_input_sha256", "detector_score")
        diffs = [r["id"] for r in split["A"] if r["id"] not in prev or any(r[k] != prev[r["id"]][k] for k in keys)]
        a_parity[corpus] = dict(n=len(split["A"]), equal=len(split["A"]) - len(diffs), mismatched=diffs[:10])
    print(f"A re-score vs round16 {a_parity}", flush=True)

    # ── 2) 요약·층·짝 ──
    def xband(r):
        v = cx.get(stem_of(r["corpus"], r["id"]))
        return None if v is None else ("x<=0.40" if v <= X_CUT else "x>0.40")
    res = dict(scope="숫자 줄 가로 위치 학습 A/B 실촬 채점 — Datumo 동결 2,507 + DC238 238 (개발용 실촬 평가, 판정 예산 4K 한 시드)",
               device=dev, smoke=bool(args.limit), gate=dict(round16_assertions=g, arm_b=gb), lists=lists, matched=matched,
               model=dict(A="기존 W 4K 시드 20261123(_diag/w_3seed_20261124) 재사용", B="같은 루프·같은 시드, eligible train 행 +0.08 만 이동",
                          a_ckpt_sha256=gb["a_ckpt_sha256"], b_ckpt_sha256=gb["b_ckpt_sha256"], reader_sha256=gb["reader_sha256"],
                          inference=g["structure"]["inference"], verdict=g["structure"]["verdict"], thresholds=g["thresholds"]),
               a_rescore_vs_round16=a_parity, stage_crosscheck_disagreements=stage_disagree, geometry=cx_info,
               exposure=dict(statements=[
                   "같은 사진 목록을 두 팔이 한 번씩 본다 — 매칭 n 은 코퍼스별 채점 수와 같다(lists.matched).",
                   "노출: 16차에서 A 2K·3K·4K 로 한 번, 17차에서 A 4K 로 사람 밴드 553장의 상자 진단을 한 번, 이번에 A 4K(재채점)·"
                   "B 4K 로 한 번 — 사진당 모델 통과는 Datumo 2,507·DC238 238 기준 5회(사람 밴드 553장은 6회).",
                   "17~19차는 사람 밴드 상자·외관 측정만 하고 모델 점수를 매기지 않았다(17차의 상자 진단 제외). 체크포인트 선택·"
                   "임계 조정에 실촬을 쓰지 않았다."],
                   passes_per_photo=dict(all_photos=5, human_band_553=6)),
               datumo={}, dc238={}, paired={}, strata={})
    for a in ARMS:
        res["datumo"][a] = dict(**sw.summarize_pos(dt[a]), devices=sw.device_table(dt[a]), band=sw.band_summary(dt[a]))
        pos, neg = [r for r in dcp[a] if r["positive"]], [r for r in dcp[a] if not r["positive"]]
        res["dc238"][a] = dict(positives=sw.summarize_pos(pos), target=dict(required_correct=math.ceil(.99 * len(pos)), n=len(pos)),
                               unlabeled=dict(n=len(neg), confirmed=sum(r["stage"] == "confirmed" for r in neg),
                                              unconfirmed=sum(r["stage"] != "confirmed" for r in neg),
                                              stages=dict(Counter(r["stage"] for r in neg)),
                                              confirmed_ids=[r["id"] for r in neg if r["stage"] == "confirmed"]),
                               band=sw.band_summary(pos))
    res["paired"]["datumo:A->B"] = sw.paired(dt["A"], dt["B"])
    res["paired"]["dc238:A->B"] = sw.paired(dcp["A"], dcp["B"])
    dcx = lambda r: cx.get(stem_of(r["corpus"], r["id"]))
    res["strata"]["datumo"] = [
        stratum(dt["A"], dt["B"], "device:horizontal(OneTouch UltraMini·이름모를 가로형모델)", lambda r: r["device_key"] in HORIZONTAL_KEYS),
        stratum(dt["A"], dt["B"], "device:other", lambda r: r["device_key"] not in HORIZONTAL_KEYS),
        stratum(dt["A"], dt["B"], "x<=0.40 (사람 밴드 346 중)", lambda r: xband(r) == "x<=0.40"),
        stratum(dt["A"], dt["B"], "x>0.40 (사람 밴드 346 중)", lambda r: xband(r) == "x>0.40"),
        stratum(dt["A"], dt["B"], "no human band box (x unknown)", lambda r: xband(r) is None)]
    res["strata"]["dc238"] = [
        stratum(dcp["A"], dcp["B"], "positives 207 (값 양성)", lambda r: r["positive"]),
        stratum(dcp["A"], dcp["B"], "unlabeled 31", lambda r: not r["positive"]),
        stratum(dcp["A"], dcp["B"], "small width, long edge (21)", lambda r: r["positive"] and stem_of(r["corpus"], r["id"]) in small["long_edge"]),
        stratum(dcp["A"], dcp["B"], "small width, AABB (26)", lambda r: r["positive"] and stem_of(r["corpus"], r["id"]) in small["aabb"]),
        stratum(dcp["A"], dcp["B"], "x<=0.40 (양성 207 중)", lambda r: r["positive"] and xband(r) == "x<=0.40"),
        stratum(dcp["A"], dcp["B"], "x>0.40 (양성 207 중)", lambda r: r["positive"] and xband(r) == "x>0.40")]
    res["small_width_members_in_denominator"] = dict(
        long_edge=len(small["long_edge"]), aabb=len(small["aabb"]),
        long_edge_in_positives=sum(1 for r in dcp["A"] if r["positive"] and stem_of(r["corpus"], r["id"]) in small["long_edge"]),
        aabb_in_positives=sum(1 for r in dcp["A"] if r["positive"] and stem_of(r["corpus"], r["id"]) in small["aabb"]))
    (out / "score_shift_ab.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    for a in ARMS:
        d, c_ = res["datumo"][a], res["dc238"][a]
        print(f"[{a}] Datumo n={d['n']} correct {d['correct']} wrong {d['wrong']} unconfirmed {d['unconfirmed']} | DC238 positives "
              f"{c_['positives']['correct']}/{c_['target']['n']} wrong {c_['positives']['wrong']} unconfirmed {c_['positives']['unconfirmed']} "
              f"· unlabeled confirmed {c_['unlabeled']['confirmed']}/{c_['unlabeled']['n']}", flush=True)
    for corpus, st in res["strata"].items():
        for s in st:
            print(f"  [{corpus}] {s['name']}: n {s['A']['n']} A {s['A']['correct']}/{s['A']['wrong']}/{s['A']['unconfirmed']} → "
                  f"B {s['B']['correct']}/{s['B']['wrong']}/{s['B']['unconfirmed']} recovered {s['paired']['n_recovered']} "
                  f"regressed {s['paired']['n_regressed']} band IoU0 {s['A']['band_iou0']}→{s['B']['band_iou0']} "
                  f"gate-pass IoU0 {s['A']['gate_pass_band_iou0']}→{s['B']['gate_pass_band_iou0']}", flush=True)

    # ── 3) 익명 비교 ──
    res["queue"] = build_queue(out, photos, rows, sels, rdr)
    res["first_line_table"] = [
        dict(arm=a, real_photos_in_training=0, datumo_scored=len(dt[a]), dc238_scored=len(dcp[a]),
             datumo=f"{res['datumo'][a]['correct']}·{res['datumo'][a]['wrong']}·{res['datumo'][a]['unconfirmed']}",
             datumo_required_for_99pct=math.ceil(.99 * len(dt[a])),
             dc238=(f"양성 정답 {res['dc238'][a]['positives']['correct']}/{res['dc238'][a]['target']['n']}·"
                    f"오답 확정 {res['dc238'][a]['positives']['wrong']}·무라벨 확정 {res['dc238'][a]['unlabeled']['confirmed']}"
                    f"/{res['dc238'][a]['unlabeled']['n']}")) for a in ARMS]
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev,
                              gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None))
    res["hash_bindings"] = dict(
        script_sha256=sha_file(Path(__file__)), score_w_real_sha256=sha_file(HERE / "score_w_real.py"),
        train_shift_ab_sha256=sha_file(HERE / "train_shift_ab.py"), diagnose_w_3seed_sha256=sha_file(HERE / "diagnose_w_3seed.py"),
        shift_ab_json_sha256=sha_file(ab_dir / "shift_ab.json"), assignment_sha256=sha_file(bpool / "assignment.json"),
        rows={f"{c}_{a}": sha_file(out / f"rows_{c}_{a}.jsonl") for c in ("datumo", "dc238") for a in ARMS},
        geometry_rows_sha256=sha_file(args.geom), reconcile_sha256=sha_file(args.reconcile))
    res["not_claimed"] = ["배포 후보 채택", "독립 최종 99% 달성", "3시드·5K·10K", "실기기 성적"]
    (out / "score_shift_ab.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), first_line=res["first_line_table"],
                          queue=res["queue"]["by_category"], sha256=sha_file(out / "score_shift_ab.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
