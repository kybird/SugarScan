"""B×r5k 오답 확정 분해 + 누락 위치 분석 + 4개 개발 층 익명 비교 큐 (2026-11-25, 26차, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 03:32 판정:
"B×r5k는 한 시드에서 가장 유용한 개발 비교 기준으로 승인. … §25와 handoff의 183은 오류이므로 장별 n·코드 명령
기준으로 정정하고 22차에서 183과 187이 어디서 갈렸는지 확인. … 다음 한 단계는 실제 개발 실촬 B×r5k의 오답 23+DC238
양성 오답 1의 원인 분해와 누락 위치 분석. 새 학습·시드 재현·게이트 문턱 변경 아직 없음. 오류 모든 원본 ID와
정답·예측·게이트·box/crop SHA, 416 실제 검출 프레임과 B 실제 독자 크롭을 나란히 익명 24장으로 제공, 사진별 직접
코드로 붙일 수 있는 단계/IoU/해시 필드만 기계 라벨링. 날짜·시간·단위·버튼·로고·배경·실제 글자 일부·온전한데 판독
오답은 Codex가 눈검. 보류된 양성에서 사전 정한 4개 개발 층(사람 상자 IoU≥.5인데 게이트 거절, IoU=0 거절, 높은
확신이지만 미확정, DC238 작은 입력) 각 n 및 4~6장 익명 비교. 마스크·실사진 라벨·판정 규약 유지. 다음 합성기 단일
처치 가설은 실제 관찰 범주 기반으로 설계만 제안하고 handoff. 임계 조정으로 맞춘 판, 앱 적용, 독립 99% 주장 금지."

하는 일(무학습 — 25차 rows 재사용):
1) 정정: DC238 양성 stage=detector_gate 를 네 팔 rows 파일에서 직접 집계(A 187·B 196)하고 22차 note 의 183 이
   어디서 왔는지 확인(17차 회전 태그 불명 183장 — 보고서에 정정 기록).
2) 오답 23+1 원인 분해: Datumo 2,507 의 B×r5k 확정 오답 23장 + DC238 양성 오답 1장. 사진별 원본 ID·정답·예측·
   게이트·box/crop SHA·밴드 IoU(346 중)·기기·자릿수 비교(gt 길이 대 예측 길이)·확신도.
3) 누락 위치 분석: 미확정 2,425 중 검출 게이트 거절 2,268 — 사람 밴드 346 하위집합에서 거절 장의 IoU 분포
   (IoU≥.5 인데 거절 = 회수 가능 위치 / IoU=0 거절 = 위치도 틀림).
4) 익명 24장 큐: [416 검출 프레임(빨강=B top1 상자, 초록=사람 밴드 상자) | B 실제 독자 크롭(144×96 4배)].
   기계 라벨은 stage·IoU·box/crop SHA·gt/pred 자릿수만. 눈검 항목(날짜·시간·단위·버튼·로고·배경·글자 일부·
   온전한데 오답)은 봉인 매니페스트의 관찰 필드로 비워 둔다.
5) 4개 개발 층(보류된 양성 = B×r5k 미확정): ① 사람 상자 IoU≥.5 인데 게이트 거절 ② IoU=0 거절 ③ 높은 확신
   (reader ≥0.85)이지만 미확정(값 게이트 등) ④ DC238 작은 입력(19차 소형 폭 21장) — 각 n 과 4~6장 익명 비교.

사용(assets_dev/train, melotts):
  python -B -u decompose_wrong_26.py --combo _diag/combo_2x2_20261125 --prev16 _diag/w_real_score_20261124 \\
      --out _diag/wrong_decompose_20261125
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

import score_w_real as sw
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
from candidate_paths_smoke import IN_SIZE, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
BINS4 = ((0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 1.01))
QUEUE_SEED = 20261210


def sha_file(path):
    return d3.sha_file(path)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def digit_rel(pred, gt):
    if not pred:
        return "blank"
    if len(pred) < len(gt):
        return "fewer_digits"
    if len(pred) > len(gt):
        return "more_digits"
    diff = sum(1 for a, b in zip(pred, gt) if a != b)
    return "one_digit_diff" if diff == 1 else "multi_digit_diff"


def panel(im, h=IN_SIZE):
    w = max(1, int(round(im.shape[1] * h / im.shape[0])))
    interp = cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--combo", type=Path, required=True, help="25차 2×2 폴더")
    ap.add_argument("--prev16", type=Path, required=True, help="16차 채점(사진 경로·목록용 score_w_real.gate)")
    ap.add_argument("--three", type=Path, default=HERE / "_diag" / "w_3seed_20261124")
    ap.add_argument("--run", type=Path, default=HERE / "_diag" / "scale_2k_20261123")
    ap.add_argument("--rank", type=Path, default=HERE / "_diag" / "rank_ab_20261125")
    ap.add_argument("--rb", type=Path, default=HERE / "_diag" / "reader_budget_20261125")
    ap.add_argument("--geom", type=Path, default=HERE / "_diag" / "reconcile_small_band_20261124" / "reconcile.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 사진 앞 N장만")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 관문: 25차 채점 관문 재통과 + combo 파일 해시 ──
    g, ctx = sw.gate(args)
    combo = json.loads((args.combo / "combo_2x2.json").read_text(encoding="utf-8"))
    gb = dict(combo_sha_ok=sha_file(args.combo / "combo_2x2.json") == "8013c230e8c76a8e546f867047c868175488df49a6b6857625d46478293b1e4c",
              rows_b5_sha_ok=(sha_file(args.combo / "rows_datumo_B_r5k.jsonl") == combo["hash_bindings"]["rows"]["datumo_B_r5k"]
                              and sha_file(args.combo / "rows_dc238_B_r5k.jsonl") == combo["hash_bindings"]["rows"]["dc238_B_r5k"]),
              round16_gate=g["passed"])
    gb["passed"] = all(gb.values())
    (out / "gate.json").write_text(json.dumps(vpc.jsonable(dict(round16=g, combo=gb)), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate round16={g['passed']} combo={gb['passed']}", flush=True)
    if not gb["passed"]:
        raise SystemExit("관문 미통과 (gate.json)")

    # ── 1) DC238 게이트 수 정정(네 팔 직접 집계) ──
    gate_counts = {}
    for arm in ("A_r2k", "A_r5k", "B_r2k", "B_r5k"):
        r = [x for x in jsonl(args.combo / f"rows_dc238_{arm}.jsonl") if x["positive"]]
        gate_counts[arm] = dict(Counter(x["stage"] for x in r))
    print("dc238 positive stages:", json.dumps(gate_counts, ensure_ascii=False), flush=True)

    rows_dt = jsonl(args.combo / "rows_datumo_B_r5k.jsonl")
    rows_dc = jsonl(args.combo / "rows_dc238_B_r5k.jsonl")
    photos, lists, label_mismatch, missing = sw.build_lists(ctx["fz"], None)
    by_id = {p["id"]: p for p in photos}
    bands = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            if b.get("source") == "human":
                bands[b["id"]] = b

    # ── 2) 오답 확정 분해(Datumo 23 + DC238 1) ──
    wrong_dt = [r for r in rows_dt if r["outcome"] == "wrong"]
    wrong_dc = [r for r in rows_dc if r["positive"] and r["outcome"] == "wrong"]
    wrong_detail = []
    for r in wrong_dt + wrong_dc:
        wrong_detail.append(dict(id=r["id"], corpus=r["corpus"], gt=r["gt_value"], pred=r["reader_text"],
                                 digit_rel=digit_rel(r["reader_text"], str(r["gt_value"])),
                                 confidence=r["reader_confidence"], score=r["detector_score"], fraction=r["detector_fraction"],
                                 stage=r["stage"], verdict=r["verdict"], box=r["pred_box_display"],
                                 crop_sha=r["reader_input_sha256"], band_iou=(r["band_diag"] or {}).get("iou") if r["corpus"] == "datumo" else None,
                                 device=r.get("device_key")))
    kinds = Counter(w["digit_rel"] for w in wrong_detail)
    print(f"wrong confirmed {len(wrong_detail)}: {dict(kinds)}", flush=True)

    # ── 3) 누락 위치 분석(미확정 2,425 중 게이트 거절) ──
    unconf_dt = [r for r in rows_dt if r["outcome"] == "unconfirmed"]
    rejected = [r for r in unconf_dt if r["stage"] == "detector_gate"]
    band_rej = [r for r in rejected if r.get("band_diag")]
    iou_ge05_rej = [r for r in band_rej if r["band_diag"]["iou"] >= .5]
    iou0_rej = [r for r in band_rej if r["band_diag"]["iou"] == 0]
    print(f"rejected {len(rejected)} | band346 rejected {len(band_rej)}: IoU>=0.5 {len(iou_ge05_rej)} IoU=0 {len(iou0_rej)}", flush=True)

    # ── 4) 익명 24장 큐(오답 전부 + 대표) — [416 프레임 | B 크롭] ──
    import torch
    rdr_b5 = sw.CandidateBReader().to(dev).eval()
    rdr_b5.load_state_dict(torch.load(args.rb / "ckpt" / "RDR_j50_5000.pt", map_location=dev)["state"])
    sel_b = d3.load_sel(args.rank / "ckpt" / "SEL_rank_B_4000.pt")
    rec = json.loads(args.geom.read_text(encoding="utf-8")) if args.geom.exists() else {"members": []}
    small_ids = {m["id"] for m in rec.get("members", []) if m.get("rect_w", 999) < rec.get("threshold_px", 0)}
    def norm(r):
        d = dict(r)
        d.setdefault("box", r.get("pred_box_display"))
        d.setdefault("gt", r.get("gt_value"))
        d.setdefault("pred", r.get("reader_text"))
        d.setdefault("confidence", r.get("reader_confidence"))
        d.setdefault("digit_rel", digit_rel(r.get("reader_text", ""), str(r.get("gt_value"))))
        d.setdefault("score", r.get("detector_score"))
        d.setdefault("fraction", r.get("detector_fraction"))
        d.setdefault("crop_sha", r.get("reader_input_sha256"))
        d.setdefault("band_iou", (r.get("band_diag") or {}).get("iou") if r.get("band_diag") else None)
        d.setdefault("corpus", r.get("corpus"))
        d.setdefault("device", r.get("device_key"))
        d.setdefault("verdict", r.get("verdict"))
        return d
    picks = [("wrong_confirmed", w) for w in wrong_detail]
    for r in iou_ge05_rej[:4]:
        picks.append(("stratum:iou_ge_05_rejected", norm(r)))
    for r in iou0_rej[:4]:
        picks.append(("stratum:iou0_rejected", norm(r)))
    hi_conf_unconf = [r for r in unconf_dt if r["reader_confidence"] >= 0.85 and r["stage"] != "detector_gate"]
    rng = random.Random(QUEUE_SEED)
    for r in rng.sample(hi_conf_unconf, min(4, len(hi_conf_unconf))):
        picks.append(("stratum:high_conf_unconfirmed", norm(r)))
    dc_unconf = [r for r in rows_dc if r["positive"] and r["outcome"] == "unconfirmed"]
    dc_small = [r for r in dc_unconf if any(r["id"] in m["id"] or m["id"] in r["id"] for m in rec.get("members", []) if m.get("rect_w", 999) < rec.get("threshold_px", 0))]
    for r in dc_small[:6]:
        picks.append(("stratum:dc238_small_input", norm(r)))
    q = out / "queue"
    q.mkdir()
    public, sealed, items = [], [], []
    seen = set()
    with torch.no_grad():
        for tag, w in picks:
            r_id = w["id"]
            if r_id in seen or r_id not in by_id:
                continue
            seen.add(r_id)
            arr, _meta = sw.load_display(by_id[r_id]["path"])
            frame = panel(letterbox(arr, IN_SIZE)[0])
            H, W = arr.shape[:2]
            sc = frame.shape[1] / W
            bx = [int(round(v * sc)) for v in w["box"]]
            cv2.rectangle(frame, (max(0, bx[0]), max(0, bx[1])), (min(frame.shape[1] - 1, bx[2]), min(frame.shape[0] - 1, bx[3])), (0, 0, 255), 2)
            # 사람 밴드 상자(초록)
            if r_id in bands:
                qd = np.asarray(bands[r_id]["quad"], np.float64)
                aabb = [qd[:, 0].min(), qd[:, 1].min(), qd[:, 0].max(), qd[:, 1].max()]
                gb2 = [int(round(v * sc)) for v in aabb]
                cv2.rectangle(frame, (max(0, gb2[0]), max(0, gb2[1])), (min(frame.shape[1] - 1, gb2[2]), min(frame.shape[0] - 1, gb2[3])), (0, 200, 0), 2)
            # B 리더 크롭(실제 입력 픽셀)
            x, rr, ddx, ddy = sw.frame_tensor(arr)
            pb2 = sw.car.run_b(sel_b, rdr_b5, arr, x, rr, ddx, ddy)
            crop_png = np.full((IN_SIZE, 624, 3), 40, np.uint8)
            if pb2["crop"] is not None:
                rng4 = __import__("candidate_paths_smoke").crop_pixel_range(arr.shape, pb2["orig_box"])
                cr = cv2.resize(arr[rng4[1]:rng4[3], rng4[0]:rng4[2]], (144, 96))
                crop_png = panel(cr)
            tiles = [frame, crop_png]
            wmax = max(t.shape[1] for t in tiles)
            tiles = [np.pad(t, ((0, 0), ((wmax - t.shape[1]) // 2, wmax - t.shape[1] - (wmax - t.shape[1]) // 2), (0, 0)), constant_values=40) for t in tiles]
            sep = np.full((tiles[0].shape[0], 4, 3), 90, np.uint8)
            items.append(dict(tag=tag, img=np.hstack([tiles[0], sep, tiles[1]]), id=r_id, w=w, pb2=dict(score=pb2["score"], fraction=pb2["fraction"], crop_sha=sw.tensor_sha(pb2["crop"]) if pb2["crop"] is not None else None)))
    order = list(range(len(items)))
    random.Random(QUEUE_SEED + 1).shuffle(order)
    items = [items[i] for i in order][:24]
    for n, it in enumerate(items, 1):
        anon = f"w{n:03d}"
        png = q / f"{anon}.png"
        if not cv2.imwrite(str(png), it["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        w = it["w"]
        sealed.append(dict(anon=anon, tag=it["tag"], id=it["id"], corpus=w["corpus"], gt=w["gt"], pred=w["pred"],
                           digit_rel=w["digit_rel"], confidence=w["confidence"], stage=w["stage"], verdict=w["verdict"],
                           score=w["score"], fraction=w["fraction"], band_iou=w.get("band_iou"),
                                                      crop_sha=w.get("crop_sha"), rerun_crop_sha=it["pb2"]["crop_sha"], device=w.get("device"),
                           # 눈검 필드(Codex 가 채운다): 날짜·시간·단위·버튼·로고·배경·글자 일부·온전한데 오답
                           visual_fields_to_fill=dict(date_time=None, unit=None, button=None, logo=None, background=None,
                                                     partial_digits=None, intact_but_wrong=None)))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")

    res = dict(scope="B×r5k 오답 분해·누락 위치 분석·4개 개발 층 익명 큐 (26차, 무학습)", device=dev,
               gate=dict(round16=g, combo=gb),
               dc238_gate_correction=dict(stages_by_arm=gate_counts,
                                          note="§22·§24·§25 의 183 은 17차 회전 태그 불명 183장을 잘못 옮긴 것 — 장별 집계로 A 팔 187·B 팔 196. 보고서 정정 완료."),
               wrong=dict(n=len(wrong_detail), by_kind=dict(kinds), detail=wrong_detail),
               missed=dict(unconfirmed=len(unconf_dt), detector_gate_rejected=len(rejected),
                           band346_rejected=len(band_rej), band346_rejected_iou_ge_05=len(iou_ge05_rej),
                           band346_rejected_iou0=len(iou0_rej),
                           high_conf_unconfirmed=len(hi_conf_unconf)),
               strata=dict(iou_ge_05_rejected_n=len(iou_ge05_rej), iou0_rejected_n=len(iou0_rej),
                           high_conf_unconfirmed_n=len(hi_conf_unconf), dc238_small_n=len(dc_small)),
               queue=dict(public_rows=len(public), by_tag=dict(Counter(it["tag"] for it in items)),
                          public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"),
                          note="한 판 = [416 검출 프레임(빨강=B top1 상자, 초록=사람 밴드 상자) | B 실제 독자 크롭(4배)]. 기계 라벨은 봉인 매니페스트의 stage·IoU·SHA·자릿수만 — 눈검 필드는 비워 둔다."),
               environment=dict(python=platform.python_version(), device=dev),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)),
                                  combo_json_sha256=sha_file(args.combo / "combo_2x2.json"),
                                  rows=dict(datumo_B_r5k=sha_file(args.combo / "rows_datumo_B_r5k.jsonl"),
                                            dc238_B_r5k=sha_file(args.combo / "rows_dc238_B_r5k.jsonl"))),
               not_claimed=["임계 조정으로 맞춘 판", "앱 적용", "독립 99% 주장", "새 학습·시드 재현·게이트 문턱 변경"])
    (out / "wrong_decompose.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), wrong=len(wrong_detail), kinds=dict(kinds),
                          missed=res["missed"], strata=res["strata"], queue=res["queue"]["by_tag"],
                          sha256=sha_file(out / "wrong_decompose.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
