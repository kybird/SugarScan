"""오답 전수 눈검 큐(wrong_all_24) + 미확정 네 층 별도 manifest (2026-11-25, 27차, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 03:41 판정:
"요청한 오답 전수 눈검 큐가 누락되어 회송한다. 보고서 §4의 '24장 상한'은 없었다: '정확히 오답 24건(Datumo 23+DC238 1)을
전부'와 '미확정 4개 층 각 4~6장'은 별개 산출물이다. 기존 혼합 큐는 기존 경로에 두고, 새 익명 wrong_all_24 공개
manifest 24개와 별도 sealed manifest에 각 ID·gt·pred·기기·실제 B tensor SHA를 1회씩 묶는다. 25차 B×r5k JSONL 두
파일의 wrong 집합과 set equal, 코퍼스 분모 23/1, 이미지·프레임·크롭 재실행 SHA, 원본 EXIF 확인. 미확정 네 층은 별도
manifest(각 4–6, n이 그보다 작으면 전수). … 오늘은 큐와 명세 보정만 하고 handoff."

하는 일(무학습):
1) wrong_all_24: 25차 rows_{datumo,dc238}_B_r5k.jsonl 의 outcome==wrong 전수(집합이 정확히 23+1). 각 사진의 원본
   EXIF·이미지 경로·416 프레임·B 선택자 top1 상자·B 리더 크롭을 재실행해 크롭 텐서 SHA 가 채점 기록과 같은지
   단언. 판 = [416 프레임(빨강=B 상자, 초록=사람 밴드 상자) | B 크롭(4배)]. 봉인에 ID·gt·pred·기기·tensor SHA·
   재실행 SHA·EXIF.
2) 네 층 별도 manifest(사진 없음 — 목록만): IoU≥0.5 거절 45(전수가 6보다 크니 고정 시드로 6), IoU=0 거절
   179(6), 고확신 미확정 17(전수가 6보다 크니 6), DC238 작은 입력 21(6). 각 ID·gt·stage·score·fraction·
   confidence·band IoU.
3) 보고서 정정은 별도 패치로(12/24 표현·IoU≥0.5 45장 단정 금지).

사용(assets_dev/train, melotts):
  python -B -u rebuild_wrong_queue_27.py --combo _diag/combo_2x2_20261125 --prev16 _diag/w_real_score_20261124 \\
      --out _diag/wrong_queue_27_20261125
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
import candidate_paths_smoke as cps
from candidate_paths_smoke import IN_SIZE, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
QUEUE_SEED = 20261211


def sha_file(path):
    return d3.sha_file(path)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def panel(im, h=IN_SIZE):
    w = max(1, int(round(im.shape[1] * h / im.shape[0])))
    interp = cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--combo", type=Path, required=True)
    ap.add_argument("--prev16", type=Path, required=True)
    ap.add_argument("--three", type=Path, default=HERE / "_diag" / "w_3seed_20261124")
    ap.add_argument("--run", type=Path, default=HERE / "_diag" / "scale_2k_20261123")
    ap.add_argument("--rank", type=Path, default=HERE / "_diag" / "rank_ab_20261125")
    ap.add_argument("--rb", type=Path, default=HERE / "_diag" / "reader_budget_20261125")
    ap.add_argument("--geom", type=Path, default=HERE / "_diag" / "reconcile_small_band_20261124" / "reconcile.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    # 관문: 16차 단언 + combo 파일 해시(26차 와 같은 결합)
    g, ctx = sw.gate(args)
    combo = json.loads((args.combo / "combo_2x2.json").read_text(encoding="utf-8"))
    gb = dict(combo_sha_ok=sha_file(args.combo / "combo_2x2.json") == "8013c230e8c76a8e546f867047c868175488df49a6b6857625d46478293b1e4c",
              rows_sha_ok=(sha_file(args.combo / "rows_datumo_B_r5k.jsonl") == combo["hash_bindings"]["rows"]["datumo_B_r5k"]
                           and sha_file(args.combo / "rows_dc238_B_r5k.jsonl") == combo["hash_bindings"]["rows"]["dc238_B_r5k"]),
              round16_gate=g["passed"])
    gb["passed"] = all(gb.values())
    print(f"gate round16={g['passed']} combo={gb['passed']}", flush=True)
    if not gb["passed"]:
        raise SystemExit("관문 미통과")

    rows_dt = jsonl(args.combo / "rows_datumo_B_r5k.jsonl")
    rows_dc = jsonl(args.combo / "rows_dc238_B_r5k.jsonl")
    wrong_dt = [r for r in rows_dt if r["outcome"] == "wrong"]
    wrong_dc = [r for r in rows_dc if r["positive"] and r["outcome"] == "wrong"]
    assert len(wrong_dt) == 23 and len(wrong_dc) == 1, (len(wrong_dt), len(wrong_dc))
    photos, _lists, _lm, _miss = sw.build_lists(ctx["fz"], None)
    by_id = {p["id"]: p for p in photos}
    bands = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            if b.get("source") == "human":
                bands[b["id"]] = b

    import torch
    rdr = sw.CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(args.rb / "ckpt" / "RDR_j50_5000.pt", map_location=dev)["state"])
    sel_b = d3.load_sel(args.rank / "ckpt" / "SEL_rank_B_4000.pt")

    # ── 1) wrong_all_24 — 전수, 재실행 SHA 단언 ──
    q = out / "wrong_all_24"
    q.mkdir()
    public, sealed, items = [], [], []
    sha_checks = dict(match=0, mismatch=0)
    with torch.no_grad():
        for r in wrong_dt + wrong_dc:
            pid = r["id"]
            arr, meta = sw.load_display(by_id[pid]["path"])
            x, rr, ddx, ddy = sw.frame_tensor(arr)
            pb = sw.car.run_b(sel_b, rdr, arr, x, rr, ddx, ddy)
            rerun_sha = sw.tensor_sha(pb["crop"]) if pb["crop"] is not None else None
            ok = rerun_sha == r["reader_input_sha256"]
            sha_checks["match" if ok else "mismatch"] += 1
            frame = panel(letterbox(arr, IN_SIZE)[0])
            H, W = arr.shape[:2]
            sc = frame.shape[1] / W
            bx = [int(round(v * sc)) for v in r["pred_box_display"]]
            cv2.rectangle(frame, (max(0, bx[0]), max(0, bx[1])), (min(frame.shape[1] - 1, bx[2]), min(frame.shape[0] - 1, bx[3])), (0, 0, 255), 2)
            if pid in bands:
                qd = np.asarray(bands[pid]["quad"], np.float64)
                aabb = [qd[:, 0].min(), qd[:, 1].min(), qd[:, 0].max(), qd[:, 1].max()]
                gb2 = [int(round(v * sc)) for v in aabb]
                cv2.rectangle(frame, (max(0, gb2[0]), max(0, gb2[1])), (min(frame.shape[1] - 1, gb2[2]), min(frame.shape[0] - 1, gb2[3])), (0, 200, 0), 2)
            crop_png = np.full((IN_SIZE, 624, 3), 40, np.uint8)
            if pb["crop"] is not None:
                rng4 = cps.crop_pixel_range(arr.shape, pb["orig_box"])
                crop_png = panel(cv2.resize(arr[rng4[1]:rng4[3], rng4[0]:rng4[2]], (144, 96)))
            tiles = [frame, crop_png]
            wmax = max(t.shape[1] for t in tiles)
            tiles = [np.pad(t, ((0, 0), ((wmax - t.shape[1]) // 2, wmax - t.shape[1] - (wmax - t.shape[1]) // 2), (0, 0)), constant_values=40) for t in tiles]
            sep = np.full((tiles[0].shape[0], 4, 3), 90, np.uint8)
            items.append(dict(img=np.hstack([tiles[0], sep, tiles[1]]), r=r, rerun_sha=rerun_sha, meta=meta))
    assert sha_checks["mismatch"] == 0, sha_checks
    order = list(range(len(items)))
    random.Random(QUEUE_SEED).shuffle(order)
    for n, j in enumerate(order, 1):
        anon = f"a{n:02d}"
        png = q / f"{anon}.png"
        if not cv2.imwrite(str(png), items[j]["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        r = items[j]["r"]
        sealed.append(dict(anon=anon, id=r["id"], corpus=r["corpus"], gt=r["gt_value"], pred=r["reader_text"],
                           device_key=r.get("device_key"), confidence=r["reader_confidence"], stage=r["stage"], verdict=r["verdict"],
                           detector_score=r["detector_score"], detector_fraction=r["detector_fraction"],
                           scored_crop_sha=r["reader_input_sha256"], rerun_crop_sha=items[j]["rerun_sha"],
                           band_iou=(r["band_diag"] or {}).get("iou") if r.get("band_diag") else None,
                           exif=str(items[j]["meta"].get("exif_orientation")),
                           # 눈검 필드(Codex 가 채운다)
                           visual_fields_to_fill=dict(date_time=None, unit=None, button=None, logo=None, background=None,
                                                     partial_digits=None, intact_but_wrong=None, cut_vs_read_error=None)))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 2) 미확정 네 층 별도 manifest(목록만, 사진 없음) ──
    unconf_dt = [r for r in rows_dt if r["outcome"] == "unconfirmed"]
    rejected = [r for r in unconf_dt if r["stage"] == "detector_gate"]
    band_rej = [r for r in rejected if r.get("band_diag")]
    s1 = [r for r in band_rej if r["band_diag"]["iou"] >= .5]
    s2 = [r for r in band_rej if r["band_diag"]["iou"] == 0]
    s3 = [r for r in unconf_dt if r["reader_confidence"] >= 0.85 and r["stage"] != "detector_gate"]
    rec = json.loads(args.geom.read_text(encoding="utf-8")) if args.geom.exists() else {"members": [], "threshold_px": 0}
    small_members = [m for m in rec.get("members", []) if m.get("rect_w", 999) < rec.get("threshold_px", 0)]
    dc_unconf = [r for r in rows_dc if r["positive"] and r["outcome"] == "unconfirmed"]
    s4 = [r for r in dc_unconf if any(r["id"] in m["id"] or m["id"] in r["id"] for m in small_members)]
    rng2 = random.Random(QUEUE_SEED + 1)

    def pick6(rs):
        return rng2.sample(rs, min(6, len(rs)))
    strata_manifest = {}
    for name, rs in (("iou_ge_05_rejected", s1), ("iou0_rejected", s2), ("high_conf_unconfirmed", s3), ("dc238_small_input", s4)):
        chosen = pick6(rs)
        strata_manifest[name] = dict(n=len(rs), sampled=len(chosen),
                                     rows=[dict(id=r["id"], corpus=r["corpus"], gt=r["gt_value"], stage=r["stage"],
                                                detector_score=r["detector_score"], detector_fraction=r["detector_fraction"],
                                                reader_confidence=r["reader_confidence"], reader_text=r["reader_text"],
                                                band_iou=(r["band_diag"] or {}).get("iou") if r.get("band_diag") else None,
                                                device_key=r.get("device_key")) for r in chosen],
                                     all_ids=[r["id"] for r in rs])
    res = dict(scope="오답 전수 눈검 큐(wrong_all_24) + 미확정 네 층 별도 manifest (27차, 무학습)", device=dev,
               gate=dict(round16=g, combo=gb),
               wrong_all_24=dict(n=len(items), by_corpus=dict(Counter(it["r"]["corpus"] for it in items)),
                                 rerun_crop_sha=dict(sha_checks),
                                 public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"),
                                 note="한 판 = [416 프레임(빨강=B top1 상자, 초록=사람 밴드 상자) | B 실제 독자 크롭(4배)]. 오답 확정 전수(23+1). "
                                      "봉인 매니페스트에 눈검 필드(cut_vs_read_error 포함)가 비어 있다."),
               strata=strata_manifest,
               corrections_applied=dict(note="보고서 정정는 별도 패치: ① 12/24 는 '자릿수가 줄어든 문자열' 전체(앞자리 탈락만은 아님) "
                                            "② IoU 높은 두 건의 잘림 대 판독 오류는 이 큐 눈검 뒤 확정 "
                                            "③ IoU≥0.5 거절 45 는 위치 기준 잠재 후보(회수 단정 금지)"),
               environment=dict(python=platform.python_version(), device=dev),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)),
                                  combo_json_sha256=sha_file(args.combo / "combo_2x2.json"),
                                  rows=dict(datumo_B_r5k=sha_file(args.combo / "rows_datumo_B_r5k.jsonl"),
                                            dc238_B_r5k=sha_file(args.combo / "rows_dc238_B_r5k.jsonl"))),
               not_claimed=["새 학습·라벨 규약 변경(보류)", "임계·모델 구조 변경", "IoU≥0.5 거절 45장의 판독 회수 단정"])
    (out / "wrong_queue_27.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), wrong_all=len(items), sha=sha_checks,
                          strata={k: (v["n"], v["sampled"]) for k, v in strata_manifest.items()},
                          sha256=sha_file(out / "wrong_queue_27.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
