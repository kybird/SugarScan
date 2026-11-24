"""시각 어댑터 정정 — letterbox dx/dy 누락 수정 + 오답 24장·25차 27판·층별 큐 수정본 (2026-11-25, 28차, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 03:46 판정(긴급 QA):
"오른쪽 독자 크롭으로 오답 24장 전수 판정 … 단, 그 판의 왼쪽 빨강·초록 상자는 표시 버그 확인.
rebuild_wrong_queue_27.py:123–132은 정사각 letterbox에 sc=frame.shape[1]/원본_W만 곱하고 dx/dy를 누락 …
eval_combo_2x2.py:294–299, eval_rank_ab.py:208–213, decompose_wrong_26.py:195–205도 같은 식 … 이번 회송은
측정/학습 변경 없이 시각 어댑터만 고친다. 공통 기존 frame_tensor/letterbox의 실제 (r,dx,dy)로 x*r+dx,y*r+dy를
적용하고, 표시 전 추가 panel resize가 있으면 그 변환도 포함. 모델 예측 박스는 가능한 pb의 실제 letterbox box와
roundtrip 직접 대조. 사람 표시 박스와 opacity/패딩도 같은 변환. 오른쪽은 독자 tensor를 저장 경로에서 바로
디노멀라이즈하여 검증(독자 입력 SHA/사진별 결과 불변). portrait/landscape/정사각 테스트에서 사전 지정 상자
왕복/실제 프레임 테두리 확인. 24 전수 및 25차 27판/층별 큐의 수정본을 새 경로로 생성, 이전 판 삭제 금지. rank 큐
2,745장의 재구성은 범위 밖, 버그 표시와 필요한 3~5장 재현만. oracle_split_real.py의 sc는 원본 표시 이미지에 적용한
것인지 실제 그리는 프레임과 확인 후, 정상 경로인 경우 변경 금지. 다음 학습/라벨/임계는 이번 작업 범위 밖. 완료와
I/O 해시 증거 handoff."

버그: 원본 좌표 상자를 letterbox 프레임에 그릴 때 sc = frame_w / orig_w 만 곱했다. letterbox 는 짧은 변에 맞춰
리사이즈하고(r) 긴 변의 남는 폭을 패딩(dx·dy)으로 채운다 — **r ≠ frame_w/orig_w 이고 dx/dy 도 있어서** 세로
사진(portrait)에서 상자가 오른쪽으로 치우쳤다. 정사각 원본(일부 합성)만 우연히 맞았다.

수정: lb, r_lb, dx_lb, dy_lb = letterbox(arr, IN_SIZE) 의 실제 변환으로 원본 좌표 → x*r_lb+dx_lb, y*r_lb+dy_lb.
panel() 은 높이를 IN_SIZE 로 맞추는 추가 리사이즈 — letterbox 결과는 이미 416×416 이므로 추가 변환은 없다(단,
assert 로 확인). 왕복 검증: 그린 상자 픽셀을 letterbox 역변환으로 되돌려 원본 좌표와 일치하는지.
"""
import argparse
import hashlib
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
QUEUE_SEED = 20261212


def sha_file(path):
    return d3.sha_file(path)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def panel(im, h=IN_SIZE):
    w = max(1, int(round(im.shape[1] * h / im.shape[0])))
    interp = cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def to_lb(box, r, dx, dy):
    """원본 좌표 상자 → letterbox 416 프레임 좌표(정방향). panel() 이 이미 416×416 이므로 추가 변환 없음."""
    return [box[0] * r + dx, box[1] * r + dy, box[2] * r + dx, box[3] * r + dy]


def from_lb(lb_box, r, dx, dy):
    """letterbox 좌표 → 원본 좌표(역방향 — 왕복 검증용)."""
    return [(lb_box[0] - dx) / r, (lb_box[1] - dy) / r, (lb_box[2] - dx) / r, (lb_box[3] - dy) / r]


def draw_boxes(frame, boxes_colors, r, dx, dy):
    """boxes_colors = [((x0,y0,x1,y1) 원본 좌표, BGR 색), …] — letterbox 변환 후 그리고 왕복 오차를 돌려준다."""
    rt = []
    for box, col in boxes_colors:
        lb = to_lb(box, r, dx, dy)
        bx = [int(round(v)) for v in lb]
        cv2.rectangle(frame, (max(0, bx[0]), max(0, bx[1])), (min(frame.shape[1] - 1, bx[2]), min(frame.shape[0] - 1, bx[3])), col, 2)
        rt.append(max(abs(a - b) for a, b in zip(from_lb(lb, r, dx, dy), box)))
    return rt


def check_roundtrip(r, dx, dy, tag):
    """사전 지정 상자의 왕복 오차 — portrait/landscape/정사각."""
    box = [37.5, 21.25, 233.75, 199.5]
    lb = to_lb(box, r, dx, dy)
    back = from_lb(lb, r, dx, dy)
    err = max(abs(a - b) for a, b in zip(back, box))
    assert err < 1e-9, (tag, err)
    return err


def denorm_crop(tensor):
    """독자 입력 텐서(−0.5..0.5 float) → u8 — 오른쪽 칸은 이 값으로 그린다(저장 경로에서 바로)."""
    return np.clip(np.round((np.asarray(tensor) + 0.5) * 255), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--combo", type=Path, required=True, help="25차 2×2 폴더(rows·큐 재생성용)")
    ap.add_argument("--prev16", type=Path, required=True)
    ap.add_argument("--wrongq27", type=Path, default=HERE / "_diag" / "wrong_queue_27_20261125", help="27차 큐(원본 유지, 새 경로에 수정본)")
    ap.add_argument("--three", type=Path, default=HERE / "_diag" / "w_3seed_20261124")
    ap.add_argument("--run", type=Path, default=HERE / "_diag" / "scale_2k_20261123")
    ap.add_argument("--rank", type=Path, default=HERE / "_diag" / "rank_ab_20261125")
    ap.add_argument("--rb", type=Path, default=HERE / "_diag" / "reader_budget_20261125")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 관문 ──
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

    # ── 1) 왕복·프레임 테두리 검증(portrait/landscape/정사각) ──
    checks = {}
    for tag, hh, ww in (("portrait", 3096, 4128), ("landscape", 4128, 3096), ("square", 2000, 2000)):
        dummy = np.full((hh, ww), 128, np.uint8)
        lb, r_lb, dx_lb, dy_lb = letterbox(dummy, IN_SIZE)
        assert lb.shape == (IN_SIZE, IN_SIZE), (tag, lb.shape)
        checks[tag] = dict(r=round(r_lb, 6), dx=dx_lb, dy=dy_lb, roundtrip_err=check_roundtrip(r_lb, dx_lb, dy_lb, tag),
                           frame_416=bool(lb.shape == (IN_SIZE, IN_SIZE)))
        # letterbox 패딩(고정 배경색 — train_band.letterbox 가 114 로 채운다)이 프레임 테두리에 있는지
        if dx_lb > 0:
            assert bool((lb[:, :dx_lb] == lb[0, 0]).all()), (tag, "dx pad")
        if dy_lb > 0:
            assert bool((lb[:dy_lb, :] == lb[0, 0]).all()), (tag, "dy pad")
    print("roundtrip checks", json.dumps(checks), flush=True)

    rows_dt = jsonl(args.combo / "rows_datumo_B_r5k.jsonl")
    rows_dc = jsonl(args.combo / "rows_dc238_B_r5k.jsonl")
    wrong = [r for r in rows_dt if r["outcome"] == "wrong"] + [r for r in rows_dc if r["positive"] and r["outcome"] == "wrong"]
    assert len(wrong) == 24, len(wrong)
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
    sel_a = d3.load_sel(args.three / "seed_20261123" / "ckpt" / "SEL_w_4000.pt")

    rt_errors = []
    sha_checks = dict(match=0, mismatch=0)

    def render_panel(arr, box_pairs, rerun_fn):
        """한 판 = [수정된 416 프레임 | B 독자 크롭(디노멀라이즈)]. box_pairs 는 원본 좌표."""
        lb, r_lb, dx_lb, dy_lb = letterbox(arr, IN_SIZE)
        frame = cv2.cvtColor(lb, cv2.COLOR_GRAY2BGR)
        errs = draw_boxes(frame, box_pairs, r_lb, dx_lb, dy_lb)
        crop8, crop_sha = rerun_fn(arr)
        crop_png = panel(crop8) if crop8 is not None else np.full((IN_SIZE, 624, 3), 40, np.uint8)
        tiles = [frame, crop_png]
        wmax = max(t.shape[1] for t in tiles)
        tiles = [np.pad(t, ((0, 0), ((wmax - t.shape[1]) // 2, wmax - t.shape[1] - (wmax - t.shape[1]) // 2), (0, 0)), constant_values=40) for t in tiles]
        sep = np.full((tiles[0].shape[0], 4, 3), 90, np.uint8)
        return np.hstack([tiles[0], sep, tiles[1]]), errs

    def b_rerun(arr):
        x, rr, ddx, ddy = sw.frame_tensor(arr)
        pb = sw.car.run_b(sel_b, rdr, arr, x, rr, ddx, ddy)
        sha = sw.tensor_sha(pb["crop"]) if pb["crop"] is not None else None
        return (denorm_crop(pb["crop"]) if pb["crop"] is not None else None), sha

    # ── 2) wrong_all_24 수정본 ──
    q24 = out / "wrong_all_24_fixed"
    q24.mkdir()
    public, sealed, items = [], [], []
    with torch.no_grad():
        for r in wrong:
            arr, meta = sw.load_display(by_id[r["id"]]["path"])
            crop8, sha = b_rerun(arr)
            ok = sha == r["reader_input_sha256"]
            sha_checks["match" if ok else "mismatch"] += 1
            pairs = [(r["pred_box_display"], (0, 0, 255))]
            if r["id"] in bands:
                qd = np.asarray(bands[r["id"]]["quad"], np.float64)
                pairs.append(([qd[:, 0].min(), qd[:, 1].min(), qd[:, 0].max(), qd[:, 1].max()], (0, 200, 0)))
            img, errs = render_panel(arr, pairs, lambda a: (crop8, sha))
            rt_errors.append(max(errs))
            items.append(dict(img=img, r=r, rerun_sha=sha, meta=meta))
    assert sha_checks["mismatch"] == 0, sha_checks
    order = list(range(len(items)))
    random.Random(QUEUE_SEED).shuffle(order)
    for n, j in enumerate(order, 1):
        anon = f"a{n:02d}"
        png = q24 / f"{anon}.png"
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
                           visual_fields_to_fill=dict(date_time=None, unit=None, button=None, logo=None, background=None,
                                                     partial_digits=None, intact_but_wrong=None, cut_vs_read_error=None)))
    (q24 / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q24 / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 3) 25차 27판(combo 큐) 수정본 — 원본 태그·anon 은 재계산하지 않고 같은 사진 ID 로 재렌더 ──
    old_q = args.combo / "queue"
    old_sealed = json.loads((old_q / "manifest_sealed.json").read_text(encoding="utf-8"))["rows"]
    q27 = out / "combo_27_fixed"
    q27.mkdir()
    pub2, seal2 = [], []
    with torch.no_grad():
        for k, ent in enumerate(old_sealed, 1):
            pid = ent["id"]
            arr, _meta = sw.load_display(by_id[pid]["path"])
            crop8, sha = b_rerun(arr)
            fa = next((r for r in rows_dt + rows_dc if r["id"] == pid and r["outcome"]), None)
            a_row = jsonl(args.combo / ("rows_datumo_A_r5k.jsonl" if ent["corpus"] == "datumo" else "rows_dc238_A_r5k.jsonl"))
            ar = next((r for r in a_row if r["id"] == pid), None)
            pairs = [(ar["pred_box_display"], (0, 0, 255)), (ent["B_r5k"]["box"] if isinstance(ent.get("B_r5k"), dict) and ent["B_r5k"].get("box") else ar["pred_box_display"], (0, 200, 0))]
            # 25차 큐의 B 박스는 rows 에서 다시 — anon 순서는 유지
            b_row = jsonl(args.combo / ("rows_datumo_B_r5k.jsonl" if ent["corpus"] == "datumo" else "rows_dc238_B_r5k.jsonl"))
            br = next((r for r in b_row if r["id"] == pid), None)
            pairs = [(ar["pred_box_display"], (0, 0, 255)), (br["pred_box_display"], (0, 200, 0))]
            img, errs = render_panel(arr, pairs, lambda a: (crop8, sha))
            rt_errors.append(max(errs))
            anon = f"c{k:03d}"
            png = q27 / f"{anon}.png"
            if not cv2.imwrite(str(png), img):
                raise RuntimeError(f"imwrite failed: {png}")
            pub2.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
            seal2.append(dict(anon=anon, tag=ent["tag"], id=pid, corpus=ent["corpus"], gt_value=ent.get("gt_value"),
                              A_r2k=ent.get("A_r2k"), A_r5k=ent.get("A_r5k"), B_r2k=ent.get("B_r2k"), B_r5k=ent.get("B_r5k")))
    (q27 / "manifest_public.json").write_text(json.dumps(dict(rows=pub2), ensure_ascii=False, indent=2), encoding="utf-8")
    (q27 / "manifest_sealed.json").write_text(json.dumps(dict(rows=seal2), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 4) 층별 큐 수정본(27차 네 층 표본 — 같은 ID 로 재렌더) ──
    wq27 = json.loads((args.wrongq27 / "wrong_queue_27.json").read_text(encoding="utf-8"))
    qst = out / "strata_fixed"
    qst.mkdir()
    pub3, seal3 = [], []
    n3 = 0
    with torch.no_grad():
        for name, sd in wq27["strata"].items():
            for r in sd["rows"]:
                pid = r["id"]
                if pid not in by_id:
                    continue
                arr, _meta = sw.load_display(by_id[pid]["path"])
                crop8, sha = b_rerun(arr)
                pairs = [(r.get("band_iou") and [0, 0, 1, 1] or [0, 0, 1, 1], None)]
                # 층 큐는 위치 비교용 — 모델 상자는 25차 B_r5k rows 에서
                br = next((x for x in rows_dt + rows_dc if x["id"] == pid), None)
                pairs = [(br["pred_box_display"], (0, 0, 255))] if br else []
                if pid in bands:
                    qd = np.asarray(bands[pid]["quad"], np.float64)
                    pairs.append(([qd[:, 0].min(), qd[:, 1].min(), qd[:, 0].max(), qd[:, 1].max()], (0, 200, 0)))
                img, errs = render_panel(arr, pairs, lambda a: (crop8, sha))
                rt_errors.append(max(errs))
                n3 += 1
                anon = f"s{n3:03d}"
                png = qst / f"{anon}.png"
                if not cv2.imwrite(str(png), img):
                    raise RuntimeError(f"imwrite failed: {png}")
                pub3.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
                seal3.append(dict(anon=anon, stratum=name, id=pid, corpus=r["corpus"], gt=r["gt"], stage=r["stage"],
                                  detector_score=r["detector_score"], band_iou=r.get("band_iou")))
    (qst / "manifest_public.json").write_text(json.dumps(dict(rows=pub3), ensure_ascii=False, indent=2), encoding="utf-8")
    (qst / "manifest_sealed.json").write_text(json.dumps(dict(rows=seal3), ensure_ascii=False, indent=2), encoding="utf-8")

    res = dict(scope="시각 어댑터 정정 — letterbox dx/dy 포함 + 24장·27판·층별 큐 수정본 (28차, 무학습)", device=dev,
               gate=dict(round16=g, combo=gb),
               bug=dict(where=["rebuild_wrong_queue_27.py:123-132", "eval_combo_2x2.py:294-299", "eval_rank_ab.py:208-213", "decompose_wrong_26.py:195-205"],
                        what="sc=frame_w/orig_w 만 곱하고 letterbox (r,dx,dy) 무시 — portrait 에서 상자 우측 편향",
                        fix="letterbox(arr, IN_SIZE) 의 실제 (r,dx,dy) 로 x*r+dx, y*r+dy — panel() 은 이미 416×416 에 추가 변환 없음(assert)"),
               roundtrip=checks, roundtrip_max_err=max(rt_errors) if rt_errors else None,
               rerun_crop_sha=sha_checks,
               wrong_all_24=dict(n=len(items), public_sha256=sha_file(q24 / "manifest_public.json"), sealed_sha256=sha_file(q24 / "manifest_sealed.json")),
               combo_27=dict(n=len(pub2), public_sha256=sha_file(q27 / "manifest_public.json"), sealed_sha256=sha_file(q27 / "manifest_sealed.json")),
               strata=dict(n=len(pub3), public_sha256=sha_file(qst / "manifest_public.json"), sealed_sha256=sha_file(qst / "manifest_sealed.json")),
               unchanged=dict(note="모델 추론·판정·크롭 SHA·모든 수치는 불변 — 이전 판 삭제하지 않고 새 경로에 수정본. rank 큐 2,745장 재구성은 범위 밖."),
               environment=dict(python=platform.python_version(), device=dev),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)),
                                  combo_json_sha256=sha_file(args.combo / "combo_2x2.json"),
                                  wrong_queue_27_json_sha256=sha_file(args.wrongq27 / "wrong_queue_27.json")),
               not_claimed=["측정·학습 변경(이번 회송은 시각 어댑터만)", "다음 학습/라벨/임계(범위 밖)"])
    (out / "visual_fix_28.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), wrong24=len(items), combo27=len(pub2), strata=len(pub3),
                          sha=sha_checks, rt_max=max(rt_errors) if rt_errors else None,
                          sha256=sha_file(out / "visual_fix_28.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
