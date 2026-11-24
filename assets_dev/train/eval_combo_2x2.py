"""2×2 결합 판정 — selector(A=W·B=aux0.01) × 독자(r2k·r5k), 재학습 없음 (2026-11-25, 25차).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 03:14 판정:
"B(aux 0.01)는 개발용 위치 개선 후보로만 유지. … 다음은 재학습 없는 2×2 결합 판정: selector W(A)와 aux0.01(B),
독자 r2k/r5k(22차 봉인 증거). 이미 A×2K=16차, A×5K=22차, B×2K=24차의 비교 표 정확히 대조하고 동일 경로로 네 팔을
사전 설정. 네 팔에서 raw stage tensor digest와 판정; 같은 선택자의 r2/r5 crop 텐서 SHA가 100% 동일, 같은 선택자의
검출 게이트도 동일. 새 B×5K는 합성 val280·277, 음성 288, Datumo 2,507 및 DC238 238 전량. 앱 문턱 불변. 표는 각
코퍼스별 정답확정·오답확정·미확정/거절, IoU=0·≥.5와 게이트 통과 중 분해, 실제 5K 기존 선택자 대비 새로 맞힘/틀림과
이전 B2K 대비 회복/퇴보 모두. 실사진 학습 0, 오라클 553 재계산은 불필요(리더가 같으므로 필요시 값 재사용/경로 명시).
다음 QA 큐는 판단이 필요한 대표 사례 최대 40개, 전량 PNG 복제는 필요 없음. 이미 갖춘 행 JSONL·재현 명령·입력/모델
해시를 유지하며 보고. 검증 조건을 넘지 못하면 조합 결과도 개발 기록으로만 보존."

네 팔(전부 기존 고정 자산 — 학습 0):
  A×r2k = 15차 W_4K + RDR_j50_2000  (16차 채점과 장별 일치 단언)
  A×r5k = 15차 W_4K + 22차 5K 리더 (22차 채점과 장별 일치 단언)
  B×r2k = 24차 aux0.01 + RDR_j50_2000 (24차 채점과 장별 일치 단언)
  B×r5k = 24차 aux0.01 + 22차 5K 리더 (새로 채점)
합성: val 280/277(raw·GT 크롭)·음성 288. 실촬: Datumo 2,507·DC238 238 전량(같은 목록·원본 SHA 검증).
경로: 표시 프레임→letterbox→선택자→crop_loader_path→리더→고정 게이트(score_w_real.gate 단언 그대로).
같은 선택자의 r2/r5 크롭 텐서 SHA 100% 동일·검출 게이트 동일 — 네 팔 채점에서 직접 단언한다.

사용(assets_dev/train, melotts):
  python -B -u eval_combo_2x2.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123 \\
      --rank _diag/rank_ab_20261125 --rb _diag/reader_budget_20261125 --out _diag/combo_2x2_20261125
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
import diagnose_bn_stats as dbn
import diagnose_selector_loss_ab as dab
import diagnose_selector_wide_ab as dw
import compare_scale_2k as cs
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, IN_SIZE, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
DECIDED = 4000
SEL_KEYS = ("A", "B")
RDR_KEYS = ("r2k", "r5k")
ARMS = [f"{s}_{r}" for s in SEL_KEYS for r in RDR_KEYS]
X_CUT = 0.40
HORIZONTAL_KEYS = ("OneTouch|UltraMini|", "이름모를 가로형모델||")


def sha_file(path):
    return d3.sha_file(path)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def panel(im, h=IN_SIZE):
    w = max(1, int(round(im.shape[1] * h / im.shape[0])))
    interp = cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def paired_flags(ra, rb):
    fa, fb = {r["id"]: r for r in ra}, {r["id"]: r for r in rb}
    keys = ("stage", "outcome", "verdict", "reader_text", "reader_input_sha256")
    changed = [i for i in fa if any(fa[i][k] != fb[i][k] for k in keys)]
    rec = [i for i in changed if fb[i]["outcome"] == "correct" and fa[i]["outcome"] != "correct"]
    reg = [i for i in changed if fa[i]["outcome"] == "correct" and fb[i]["outcome"] != "correct"]
    neww = [i for i in changed if fb[i]["outcome"] == "wrong" and fa[i]["outcome"] != "wrong"]
    reso = [i for i in changed if fa[i]["outcome"] == "wrong" and fb[i]["outcome"] != "wrong"]
    return dict(changed=changed, recovered_ids=rec, regressed_ids=reg, new_wrong_ids=neww, resolved_ids=reso,
                n_recovered=len(rec), n_regressed=len(reg), n_new_wrong=len(neww), n_resolved=len(reso))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rank", type=Path, required=True, help="24차 순위 A/B 폴더(SEL_rank_{A,B}_4000.pt)")
    ap.add_argument("--rb", type=Path, required=True, help="22차 리더 예산 폴더(RDR_j50_5000.pt)")
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--prev", type=Path, default=HERE / "_diag" / "w_real_score_20261124", help="16차 채점(A×r2k 동치)")
    ap.add_argument("--prev22", type=Path, default=HERE / "_diag" / "reader_budget_real_20261125", help="22차 채점(A×r5k·B 해당 없음)")
    ap.add_argument("--prev24", type=Path, default=HERE / "_diag" / "rank_ab_score_20261125", help="24차 채점(B×r2k)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 코퍼스마다 앞 N장")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 관문: 16차 파일 단언 + 네 자산 해시 ──
    g, ctx = sw.gate(args)
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    rb = json.loads((args.rb / "reader_budget.json").read_text(encoding="utf-8"))
    sel_paths = {"A": args.three / "seed_20261123" / "ckpt" / "SEL_w_4000.pt", "B": args.rank / "ckpt" / "SEL_rank_B_4000.pt"}
    rdr_paths = {"r2k": args.run / "ckpt" / "RDR_j50_2000.pt", "r5k": args.rb / "ckpt" / "RDR_j50_5000.pt"}
    gb = dict(sel_a_sha_ok=sha_file(sel_paths["A"]) == g["selector_sha256"]["4000"],
              sel_b_sha_ok=sha_file(sel_paths["B"]) == rank["arms"]["B"]["checkpoint_sha256"]["4000"],
              rdr_2k_sha_ok=sha_file(rdr_paths["r2k"]) == rank["hash_bindings"]["reader_sha256"],
              rdr_5k_sha_ok=sha_file(rdr_paths["r5k"]) == rb["training"]["checkpoint_sha256"]["5000"],
              rank_parity_ok=bool(rank["parity"].get("identical_to_15th_w") in ({"2000": True, "3000": True, "4000": True},)),
              rb_parity_ok=bool(rb["parity"].get("identical_to_original_2k") is True),
              shas=dict(sel_a=sha_file(sel_paths["A"])[:12], sel_b=sha_file(sel_paths["B"])[:12],
                        rdr_2k=sha_file(rdr_paths["r2k"])[:12], rdr_5k=sha_file(rdr_paths["r5k"])[:12]))
    gb["passed"] = all(gb[k] for k in ("sel_a_sha_ok", "sel_b_sha_ok", "rdr_2k_sha_ok", "rdr_5k_sha_ok", "rank_parity_ok", "rb_parity_ok"))
    (out / "gate.json").write_text(json.dumps(vpc.jsonable(dict(round16_assertions=g, assets=gb)), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate round16={g['passed']} assets={gb['passed']} {gb['shas']}", flush=True)
    if not (g["passed"] and gb["passed"]):
        raise SystemExit("관문 미통과 (gate.json 참조)")
    sels = {k: d3.load_sel(p) for k, p in sel_paths.items()}
    rdrs = {}
    for k, p in rdr_paths.items():
        rdrs[k] = CandidateBReader().to(dev).eval()
        rdrs[k].load_state_dict(torch.load(p, map_location=dev)["state"])
    photos, lists, label_mismatch, missing = sw.build_lists(ctx["fz"], None)
    if missing or label_mismatch or lists["datumo_denominator"] != 2507:
        raise SystemExit("목록 문제 — 멈춘다.")
    sha_bad = [] if args.limit else sw.verify_images(photos)
    if sha_bad:
        raise SystemExit("원본 SHA 불일치 — 멈춘다.")
    bands = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            if b.get("source") == "human":
                bands[b["id"]] = b
    res = dict(scope="2×2 결합 판정 — selector(W·aux0.01) × 독자(2K·5K), 재학습 없음 (25차)", device=dev, smoke=bool(args.limit),
               gate=dict(round16_assertions=g, assets=gb),
               model=dict(thresholds=g["thresholds"], sels={k: sha_file(p) for k, p in sel_paths.items()},
                          readers={k: sha_file(p) for k, p in rdr_paths.items()},
                          note="A=W_4K(15차)·B=aux0.01(24차)·r2k=RDR_j50_2000·r5k=22차 5K 리더(fb3bfd6e… 기록 해시로 관문 확인)"),
               synthetic={}, negatives={}, real={}, parity={}, paired={}, queue={}, not_claimed=["앱 문턱·채택", "WG 점수 문턱", "loss 추가 학습", "실촬 학습", "검증 조건 미달 시 조합 결과도 개발 기록으로만"])

    # ── 1) 합성 val 280/277·음성 288 (네 팔, 고정 경로) ──
    pool = cs.Pool(args.pool.resolve())
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}
    va277 = [i for i in va_idx if pool.rows[i]["seed"] not in exposed]
    groups, _meta = dab.build_negatives()
    for arm in ARMS:
        skey, rkey = arm.split("_")
        entry = {}
        for name, idxs in (("val280", va_idx), ("val277", va277)):
            rows_ = dw.eval_rows(sels[skey], rdrs[rkey], pool, idxs)
            entry[name] = dw.summarize(rows_)
            entry[name]["iou0"] = sum(r["iou"] == 0 for r in rows_)
            entry[name]["iou_ge_05"] = sum(r["iou"] >= .5 for r in rows_)
            entry[name]["gate_pass_iou0"] = sum(r["gate_pass"] and r["iou"] == 0 for r in rows_)
            entry[name]["gate_pass_iou_ge_05"] = sum(r["gate_pass"] and r["iou"] >= .5 for r in rows_)
            if name == "val280":
                entry["rows_val280"] = {r["i"]: dict(iou=r["iou"], stroke_full=r["stroke_full"], score=r["score"], gate_pass=r["gate_pass"],
                                                     raw_exact=r["raw_exact"], outcome=r["outcome"]) for r in rows_}
        entry["negatives"] = dab.eval_negatives(sels[skey], rdrs[rkey], groups)
        res["synthetic"][arm] = entry
        v = entry["val280"]
        print(f"[{arm}] val280 exact {v['raw_exact']} full {v['stroke_full']} IoU0 {v['iou0']} IoU≥.5 {v['iou_ge_05']} gate {v['gate_pass']} "
              f"gateIoU0 {v['gate_pass_iou0']} | neg pass {sum(k['gate_pass'] for k in entry['negatives'].values())} "
              f"conf {sum(len(k['confirmed']) for k in entry['negatives'].values())}", flush=True)
        (out / "combo_2x2.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 2) 실촬 전량(네 팔) — 같은 선택자의 크롭 SHA·게이트 동일 단언 ──
    photos_f = photos if not args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.limit]
                                              + [p for p in photos if p["corpus"] == "dc238"][:args.limit])
    by_id = {p["id"]: p for p in photos_f}
    rows = {arm: [] for arm in ARMS}
    crop_shas = {arm: {} for arm in ARMS}
    stage_disagree = 0
    with torch.no_grad():
        for k, p in enumerate(photos_f, 1):
            arr, meta = sw.load_display(p["path"])
            x, r, dx, dy = sw.frame_tensor(arr)
            per_sel = {}
            for skey in SEL_KEYS:
                pb = sw.car.run_b(sels[skey], rdrs["r2k"], arr, x, r, dx, dy)   # 리더 무관 부분(선택자·크롭·게이트)
                per_sel[skey] = pb
            for arm in ARMS:
                skey, rkey = arm.split("_")
                pb = per_sel[skey]
                o = dict(pb)
                crop = pb["crop"]
                o["text"], o["confidence"] = "", 0.0
                if crop is not None:
                    seq = rdrs[rkey](torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(dev))
                    o["text"] = __import__("candidate_paths_smoke").greedy(seq[0].cpu().numpy())
                    o["confidence"] = float(__import__("candidate_paths_smoke").ctc_conf(seq[0]))
                label = dict(source=p["source"], value=p["gt"])
                v = __import__("candidate_paths_smoke").classify_v2(o["score"], o["fraction"], o["text"], o["confidence"], label)
                c = sw.contract_classify(label, o["score"], o["fraction"], o["text"], o["confidence"], crop is not None)
                if v["stage"] != c["stage"] or v["value"] != c["value"]:
                    stage_disagree += 1
                crop_ok = crop is not None
                csha = sw.tensor_sha(crop) if crop_ok else None
                crop_shas[arm][p["id"]] = csha
                rows[arm].append(dict(
                    id=p["id"], corpus=p["corpus"], gt_value=p["gt"], label_source=p["source"], positive=v["positive"],
                    device_key=p.get("device_key"), detector_score=round(o["score"], 5), detector_fraction=round(o["fraction"], 6),
                    score_pass=bool(o["score"] >= sw.ers.CONF_GATE), area_pass=bool(o["fraction"] >= sw.ers.MIN_FRAC),
                    gate_reason=sw.sdc.gate_reason(o["score"], o["fraction"]), crop_ok=crop_ok,
                    reader_text=o["text"], reader_confidence=round(o["confidence"], 5), reader_input_sha256=csha,
                    predicted_value=v["value"], predicted_digit_n=len(o["text"]) if o["text"].isdigit() else None,
                    stage=v["stage"], outcome=v["outcome"], outcome_contract=c["outcome"],
                    verdict=sw.sdc.contract_verdict(v["positive"], v["stage"], v["value"], p["gt"], o["score"], o["fraction"], crop_ok, o["text"]),
                    pred_box_display=[round(t, 2) for t in o["orig_box"]],
                    crop_range_display=list(__import__("candidate_paths_smoke").crop_pixel_range(arr.shape, o["orig_box"])) if crop_ok else None,
                    band_diag=(sw.band_diag(bands[p["id"]], arr, o) if p["id"] in bands and crop_ok else None),
                    **meta))
            if k % 250 == 0:
                print(f"  scored {k}/{len(photos_f)}", flush=True)
    # 같은 선택자의 r2/r5 크롭 SHA 동일·게이트 동일 단언
    sha_same = {skey: all(crop_shas[f"{skey}_r2k"][i] == crop_shas[f"{skey}_r5k"][i] for i in crop_shas[f"{skey}_r2k"]) for skey in SEL_KEYS}
    gate_same = {skey: all((r1["stage"] == "detector_gate") == (r2["stage"] == "detector_gate")
                           for r1, r2 in zip(rows[f"{skey}_r2k"], rows[f"{skey}_r5k"])) for skey in SEL_KEYS}
    res["parity"] = dict(crop_sha_identical_across_readers=sha_same, detector_gate_identical_across_readers=gate_same,
                         stage_crosscheck_disagreements=stage_disagree)
    assert all(sha_same.values()) and all(gate_same.values()), "같은 선택자의 크롭/게이트가 리더에 따라 다르다"
    dt = {a: [r for r in rows[a] if r["corpus"] == "datumo"] for a in ARMS}
    dcp = {a: [r for r in rows[a] if r["corpus"] == "dc238"] for a in ARMS}
    for corpus, split in (("datumo", dt), ("dc238", dcp)):
        for a in ARMS:
            with open(out / f"rows_{corpus}_{a}.jsonl", "w", encoding="utf-8") as f:
                for r in split[a]:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
    # 기존 채점과 장별 동치(A×r2k=16차, A×r5k=22차, B×r2k=24차)
    def parity_against(split, prev_dir, tag):
        prev_rows = {}
        for c in ("datumo", "dc238"):
            for r in jsonl(Path(prev_dir) / f"rows_{c}_{tag}.jsonl"):
                prev_rows[r["id"]] = r
        keys = ("outcome", "verdict", "stage", "reader_text", "reader_input_sha256", "detector_score")
        diffs = [r["id"] for r in split if r["id"] not in prev_rows or any(r[k] != prev_rows[r["id"]][k] for k in keys)]
        return dict(n=len(split), equal=len(split) - len(diffs), mismatched=diffs[:8])
    res["parity"]["A_r2k_vs_round16"] = parity_against(dt["A_r2k"] + dcp["A_r2k"], args.prev, "4000")
    res["parity"]["A_r5k_vs_round22"] = parity_against(dt["A_r5k"] + dcp["A_r5k"], args.prev22, "r5k")
    res["parity"]["B_r2k_vs_round24"] = parity_against(dt["B_r2k"] + dcp["B_r2k"], args.prev24, "B")
    print("parity", json.dumps(res["parity"], ensure_ascii=False), flush=True)

    for a in ARMS:
        band = [r for r in dt[a] if r.get("band_diag")]
        res["real"][a] = dict(datumo=dict(**sw.summarize_pos(dt[a]), devices=sw.device_table(dt[a]), band=sw.band_summary(dt[a])),
                              band346=dict(n=len(band), iou0=sum(1 for r in band if r["band_diag"]["iou"] == 0),
                                           iou_ge_05=sum(1 for r in band if r["band_diag"]["iou"] >= .5),
                                           gate_pass_iou0=sum(1 for r in band if r["band_diag"]["iou"] == 0 and r["stage"] != "detector_gate"),
                                           gate_pass_iou_ge_05=sum(1 for r in band if r["band_diag"]["iou"] >= .5 and r["stage"] != "detector_gate")),
                              dc238=dict(positives=sw.summarize_pos([r for r in dcp[a] if r["positive"]]),
                                         unlabeled=dict(n=sum(1 for r in dcp[a] if not r["positive"]),
                                                        confirmed=sum(r["stage"] == "confirmed" for r in dcp[a] if not r["positive"]))))
        v = res["real"][a]
        print(f"[{a}] Datumo {v['datumo']['correct']}·{v['datumo']['wrong']}·{v['datumo']['unconfirmed']} | band346 iou0 "
              f"{v['band346']['iou0']} iou≥.5 {v['band346']['iou_ge_05']} gateIoU0 {v['band346']['gate_pass_iou0']} | DC238 "
              f"{v['dc238']['positives']['correct']}/{v['dc238']['positives']['n']}", flush=True)
        (out / "combo_2x2.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")

    # 짝 — 새 B×5K 대비 기준 두 축
    res["paired"]["datumo:B_r5k_vs_A_r5k"] = paired_flags(dt["A_r5k"], dt["B_r5k"])      # 같은 리더, 선택자 교체
    res["paired"]["datumo:B_r5k_vs_B_r2k"] = paired_flags(dt["B_r2k"], dt["B_r5k"])      # 같은 선택자, 리더 교체
    res["paired"]["datumo:B_r5k_vs_A_r2k"] = paired_flags(dt["A_r2k"], dt["B_r5k"])      # 둘 다 교체
    res["paired"]["dc238:B_r5k_vs_A_r5k"] = paired_flags(dcp["A_r5k"], dcp["B_r5k"])
    res["paired"]["dc238:B_r5k_vs_B_r2k"] = paired_flags(dcp["B_r2k"], dcp["B_r5k"])
    res["paired"]["dc238:B_r5k_vs_A_r2k"] = paired_flags(dcp["A_r2k"], dcp["B_r5k"])

    # ── 3) QA 큐 — 판단 대표 사례 최대 40 ──
    fa = {r["id"]: r for r in dt["A_r5k"] + dcp["A_r5k"]}
    fb2 = {r["id"]: r for r in dt["B_r2k"] + dcp["B_r2k"]}
    fb5 = {r["id"]: r for r in dt["B_r5k"] + dcp["B_r5k"]}
    fa2 = {r["id"]: r for r in dt["A_r2k"] + dcp["A_r2k"]}
    cats = {"recovered_by_both": [i for i in fb5 if fb5[i]["outcome"] == "correct" and fa2[i]["outcome"] != "correct"],
            "new_wrong_by_both": [i for i in fb5 if fb5[i]["outcome"] == "wrong" and fa2[i]["outcome"] != "wrong"],
            "sel_only_effect": [i for i in fb5 if fb5[i]["outcome"] != fb2[i]["outcome"]],
            "reader_only_effect": [i for i in fb5 if fb5[i]["outcome"] != fa[i]["outcome"]]}
    picks = []
    for tag, ids in cats.items():
        picks += [(tag, i) for i in ids[: 10 if tag != "sel_only_effect" else 10]]
    seen, items = set(), []
    rng = random.Random(20261209)
    for tag, i in picks:
        if i in seen:
            continue
        seen.add(i)
        arr, _meta = sw.load_display(by_id[i]["path"])
        frame = panel(letterbox(arr, IN_SIZE)[0])
        H, W = arr.shape[:2]
        sc = frame.shape[1] / W
        for r, col in ((fa[i], (0, 0, 255)), (fb5[i], (0, 200, 0))):
            bx = [int(round(v * sc)) for v in r["pred_box_display"]]
            cv2.rectangle(frame, (max(0, bx[0]), max(0, bx[1])), (min(frame.shape[1] - 1, bx[2]), min(frame.shape[0] - 1, bx[3])), col, 2)
        items.append(dict(tag=tag, img=frame, id=i))
    rng.shuffle(items)
    items = items[:40]
    q = out / "queue"
    q.mkdir()
    public, sealed = [], []
    for n, it in enumerate(items, 1):
        anon = f"c{n:03d}"
        png = q / f"{anon}.png"
        if not cv2.imwrite(str(png), it["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        i = it["id"]
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        sealed.append(dict(anon=anon, tag=it["tag"], id=i, corpus=fa[i]["corpus"], gt_value=fa[i]["gt_value"], device_key=fa[i]["device_key"],
                           band_diag=fa[i]["band_diag"],
                           A_r2k=dict(outcome=fa2[i]["outcome"], text=fa2[i]["reader_text"], stage=fa2[i]["stage"]),
                           A_r5k=dict(outcome=fa[i]["outcome"], text=fa[i]["reader_text"], stage=fa[i]["stage"]),
                           B_r2k=dict(outcome=fb2[i]["outcome"], text=fb2[i]["reader_text"], stage=fb2[i]["stage"]),
                           B_r5k=dict(outcome=fb5[i]["outcome"], text=fb5[i]["reader_text"], stage=fb5[i]["stage"])))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    res["queue"] = dict(public_rows=len(public), by_tag=dict(Counter(it["tag"] for it in items)),
                        public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"),
                        note="판단 대표 사례(최대 40). [416 입력 | 빨강=A(W) top1 상자 | 초록=B(aux0.01) top1 상자]. 네 판정은 봉인 매니페스트에 있다.")
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), score_w_real_sha256=sha_file(HERE / "score_w_real.py"),
                                train_rank_ab_sha256=sha_file(HERE / "train_rank_ab.py"),
                                eval_rank_ab_sha256=sha_file(HERE / "eval_rank_ab.py"),
                                train_reader_budget_sha256=sha_file(HERE / "train_reader_budget.py"),
                                rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"),
                                reader_budget_json_sha256=sha_file(args.rb / "reader_budget.json"),
                                rows={f"{c}_{a}": sha_file(out / f"rows_{c}_{a}.jsonl") for c in ("datumo", "dc238") for a in ARMS})
    (out / "combo_2x2.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1),
                          first_line={a: dict(datumo=f"{res['real'][a]['datumo']['correct']}·{res['real'][a]['datumo']['wrong']}·{res['real'][a]['datumo']['unconfirmed']}",
                                              dc238=f"{res['real'][a]['dc238']['positives']['correct']}/{res['real'][a]['dc238']['positives']['n']}",
                                              band=f"iou0 {res['real'][a]['band346']['iou0']} iou≥.5 {res['real'][a]['band346']['iou_ge_05']}") for a in ARMS},
                          queue=res["queue"]["by_tag"], sha256=sha_file(out / "combo_2x2.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
