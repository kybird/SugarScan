"""50차 — 가이드 크롭을 리더에 직접 입력(C) 이 의미가 있는지, 앱 변경 없이 무학습으로 진단 (2026-11-26).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 16:57 RESUMED(원문):
"50차는 사용자가 가이드에 맞추는 경우의 다음 단일 축: 목표 영역 가이드→리더 직접 입력이 의미가 있는지, 앱 변경 없이 무학습으로 진단한다.
기존 로컬 자료 중 실제 앱 가이드에 맞춰 촬영한 프레임과 검증 가능한 가이드 좌표·값 정답이 함께 있는지 먼저 확인. 있으면 출처와 분모를 명시해
그 프레임을 사용한다. 없으면 49차 24장 고정 ID를 사용하고 '기존 정지 사진에 중앙 가이드를 가상 적용한 제한된 비교'로 해석한다. 49차
A(전체 검출→리더)와 B(가이드→검출→리더)는 저장 결과를 재사용하며 재추론하지 않는다. C는 49차와 같은 표시 프레임·정수 ROI 좌표와 r5k·144×96
입력 변환을 그대로 사용해 가이드 크롭을 리더에 직접 한 번 입력한다. GT 상자는 평가에만 사용. 투입한 crop SHA·실제 uint8 영역·raw 문자열 및
기존 판독 확신/값 조건 통과 여부만 기록한다. 검출 게이트가 없는 C를 운영 확정률/배포 성적으로 보고하지 않는다. 기존 고정값 기준 외 임계 변경
금지. 데이터가 같다면 49차 24장을 확대하거나 다시 샘플링하지 않는다. ROI 안에 숫자 전체가 들어온 경우와 걸린 경우, 실제 눈으로 읽을 수 있는
수치 위치, 날짜/시간과 숫자 획 잘림을 분리하고 대표 원본·실입력 최대 6판을 제출한다. 24장에서 신호가 없더라도 실제 가이드 촬영의 효과로
일반화하지 않는다. 이미 같은 r5k·같은 가이드·같은 목록으로 C가 평가되었으면 반복 없이 근거만 제출한다. 앱/학습/커밋/푸시 없이 수행."

먼저 확인(2026-11-26 17:05, 로컬): 실제 앱 가이드에 맞춰 촬영한 프레임 + 검증 가능한 가이드 좌표·값 정답 — **없음**. 앱은 스캔 프레임을
저장하지 않는다(`photo_path` 열은 선언만, 쓰는 코드 없음 — lib 전체 grep). `capture_dc238_photo_input.dart` 는 정지 사진 입력의 패리티
감사 도구(가짜 검출기 주입, 텐서 .bin 저장). `assets_dev/train_device*` 는 기기별 분할 학습 캐시. 11-14 실기기 기록에도 프레임 없음.
→ 49차 24장 고정 ID 를 '기존 정지 사진에 중앙 가이드를 가상 적용한 제한된 비교'로 쓴다. 같은 r5k·가이드·목록으로 C 를 평가한 자는
없었다(가이드 크롭을 쓴 자는 roi_pair_49.py 하나뿐).

하는 일: 49차 수정 산출(_diag/roi49_fix_20261126/rows_fixed.jsonl)의 24행에서 A·B 결과를 그대로 가져오고, C 만 새로 추론한다 —
표시 프레임을 다시 읽어 guide_roi(W/H) 가 저장 ROI 정수와 같은지 확인하고, ROI 정수 경계 상자를 crop_loader_path(r5k·144×96 변환)에
넣어 r5k 로 한 번 읽는다(dsg.read_one — 실제 경로와 같은 추론 형태). 판의 A·B 크롭은 저장 crop SHA 와 대조(모델 추론 아님).
사용(assets_dev/train, melotts python -B -u): roi_reader_50.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123
    --rb _diag/reader_budget_20261125 --combo _diag/combo_2x2_20261125 --oracle _diag/oracle_split_20261124 --src _diag/roi49_fix_20261126 --out <새 폴더>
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
from PIL import Image, ImageDraw, ImageFont

import diagnose_selector_geometry as dsg
import diagnose_w_3seed as d3
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CROP_H, CROP_W, IN_SIZE, READ_CONF, VHI, VLO, CandidateBReader, crop_loader_path, crop_pixel_range, set_deterministic
from roi_pair_49 import guide_roi, iou, sha_file, tsha, write_json

HERE = Path(__file__).resolve().parent
CYAN, RED, ORANGE, YELLOW, WHITE, GREY = (0, 230, 255), (255, 40, 40), (255, 150, 0), (255, 230, 0), (255, 255, 255), (170, 170, 170)
MAX_PANELS = 6


def flags(text, conf, gt):
    """기존 고정값(값 10~600 정수·판독 확신 0.85)의 통과 여부만 — 검출 게이트는 없다. 운영 확정률이 아니다."""
    d = dict(raw=text, conf=round(float(conf), 5), nonempty=bool(text), digits=bool(text) and text.isdigit(), in_range=False, equals_gt=False, conf_ge_threshold=bool(conf >= READ_CONF))
    if d["digits"]:
        v = int(text)
        d.update(in_range=bool(VLO <= v <= VHI), value=v, equals_gt=bool(v == int(gt)))
    d["value_and_conf_pass"] = bool(d["digits"] and d["in_range"] and d["conf_ge_threshold"])
    d["value_and_conf_pass_and_equals_gt"] = bool(d["value_and_conf_pass"] and d["equals_gt"])
    return d


def outside_edges(hb, roi):
    """사람 밴드가 ROI 밖으로 나간 쪽과 그 픽셀(좌·우·위·아래)."""
    return dict(left=max(0.0, roi["x0"] - hb[0]), right=max(0.0, hb[2] - roi["x1"]), top=max(0.0, roi["y0"] - hb[1]), bottom=max(0.0, hb[3] - roi["y1"]))


def rebuild_crop(arr, box, sha_target):
    """49차 저장 상자(2자리 반올림)로 크롭 텐서를 다시 만들어 저장 crop SHA 와 맞춘다 — 모델 추론이 아니라 판 재료용 재조립이다.
    반올림 때문에 정수 경계가 어긋나 SHA 가 다르면 네 경계를 ±1px 움직인 81가지 중 저장 SHA 와 같은 영역을 찾는다.
    반환 (크롭 텐서 또는 None, 정수 영역 또는 None, 'same'|'recovered'|'mismatch'|'none')."""
    if not box or not sha_target:
        return None, None, "none"
    c = crop_loader_path(arr, box)
    if c is not None and tsha(c) == sha_target:
        return c, list(crop_pixel_range(arr.shape, box)), "same"
    base = crop_pixel_range(arr.shape, box)
    if base is None:
        return c, None, "mismatch"
    H, W = arr.shape[:2]
    for d0 in (-1, 0, 1):
        for d1 in (-1, 0, 1):
            for d2 in (-1, 0, 1):
                for d3 in (-1, 0, 1):
                    P = (base[0] + d0, base[1] + d1, base[2] + d2, base[3] + d3)
                    if not (0 <= P[0] < P[2] <= W and 0 <= P[1] < P[3] <= H):
                        continue
                    t = cv2.resize(arr[P[1]:P[3], P[0]:P[2]], (CROP_W, CROP_H)).astype(np.float32) / 255.0 - 0.5   # crop_loader_path 과 같은 변환
                    if tsha(t) == sha_target:
                        return t, list(P), "recovered"
    return c, list(base), "mismatch"


def build_panels(recs, out, src_name):
    """대표 판(≤6) — '숫자 전체가 ROI 안·C 가 정답을 읽음' 2 · '숫자 전체가 ROI 안·C 오독/무출력' 2 · '숫자가 ROI 에 걸림' 2 (각 군 안은 49차 순서).
    부족한 군이 있으면 다른 군(오독·걸림·읽음 순)에서 채운다. recs[*]['_crops'] 에 판 재료(원본·C·A·B 크롭)가 들어 있어야 한다."""
    # ── 대표 판(≤6): '숫자 전체가 ROI 안·C 가 정답을 읽음' 2 · '숫자 전체가 ROI 안·C 오독/무출력' 2 · '숫자가 ROI 에 걸림' 2 (각 군 안은 49차 순서) ──
    full = [x for x in recs if x["digits_fully_in_roi"]]
    cut = [x for x in recs if not x["digits_fully_in_roi"]]
    s_read = [x for x in full if x["C_guide_crop"]["value_and_conf_pass_and_equals_gt"]]
    s_miss = [x for x in full if not x["C_guide_crop"]["value_and_conf_pass_and_equals_gt"]]
    pick = []
    for grp in (s_read, s_miss, cut):
        pick += [x for x in grp if x not in pick][:2]
    for grp in (s_miss, cut, s_read):
        for x in grp:
            if len(pick) >= MAX_PANELS:
                break
            if x not in pick:
                pick.append(x)
    pick = pick[:MAX_PANELS]
    pd = out / "panels"
    (pd / "inputs").mkdir(parents=True)
    f_big, f_mid, f_small = font(20), font(15), font(13)
    man = []
    for n, x in enumerate(pick, 1):
        arr = x["_crops"]["arr"]
        H, W = arr.shape[:2]
        roi, hb = x["roi"], x["human_band"]
        A = Image.fromarray(arr).convert("RGB")
        s = min(520 / W, 640 / H)
        A = A.resize((max(1, round(W * s)), max(1, round(H * s))), Image.LANCZOS)
        d = ImageDraw.Draw(A)

        def box(b, col, w):
            d.rectangle([b[0] * s, b[1] * s, b[2] * s, b[3] * s], outline=col, width=w)
        box([roi["x0"], roi["y0"], roi["x1"], roi["y1"]], YELLOW, 3)      # ROI(가이드)
        box(hb, CYAN, 3)                                                    # 사람 밴드
        for key, col in (("A_full_frame", RED), ("B_roi_then_detect", ORANGE)):
            if x[key].get("box"):
                box(x[key]["box"], col, 2)
        cC, cA, cB = x["C_guide_crop"], x["A_full_frame"], x["B_roi_then_detect"]
        rng = cC["uint8_region"]
        Image.fromarray(x["_crops"]["region"]).save(pd / "inputs" / f"p{n}_C_uint8_region_{rng[0]}_{rng[1]}_{rng[2]}_{rng[3]}.png")
        tile(x["_crops"]["C"], 3).save(pd / "inputs" / f"p{n}_C_input_144x96.png")
        row1 = [tile(x["_crops"]["C"], 3)]
        row2 = [tile(c_, 2) if c_ is not None else Image.new("RGB", (288, 192), (60, 60, 60)) for c_ in (x["_crops"]["A"], x["_crops"]["B"])]
        in_w = 432 + 16
        canvas = Image.new("RGB", (A.width + in_w + 760 + 40, 90 + 288 + 34 + 192 + 34 + 192 + 20), (24, 24, 24))
        dc = ImageDraw.Draw(canvas)
        dc.text((12, 10), f"50 p{n}  {x['corpus']}  id …{x['id'][-40:]}", fill=WHITE, font=f_big)
        dc.text((12, 36), f"source: {src_name} row {x['k']} | digits fully in ROI: {x['digits_fully_in_roi']} (band fraction {x['band_area_fraction_in_roi']:.2f})", fill=GREY, font=f_small)
        canvas.paste(A, (10, 90))
        dc.text((10, 72), "original: yellow=ROI(guide) cyan=human band red=A top1 orange=B top1", fill=GREY, font=f_small)
        canvas.paste(row1[0], (A.width + 20, 90))
        dc.text((A.width + 20, 72), "C input (ROI crop, 144x96, x3) - fed once", fill=YELLOW, font=f_small)
        ya, yb = 90 + 288 + 34, 90 + 288 + 34 + 192 + 34                         # 라벨 18px + 간격
        canvas.paste(row2[0], (A.width + 20, ya))
        canvas.paste(row2[1], (A.width + 20, yb))
        dc.text((A.width + 20, ya - 18), "A input (full-frame top1 crop, x2)", fill=RED, font=f_small)
        dc.text((A.width + 20, yb - 18), "B input (ROI then top1 crop, x2)", fill=ORANGE, font=f_small)
        txt = [f"gt: {x['gt']}   label source: {x['label_source']}",
               f"ROI (display px): x {roi['x0']}..{roi['x1']}  y {roi['y0']}..{roi['y1']}  ({roi['w']}x{roi['h']} of {W}x{H})",
               f"C uint8 region actually read: {rng}  shape {cC['region_shape']}",
               f"C crop tensor sha256: {cC['crop_tensor_sha256'][:16]}",
               "",
               "C: guide crop -> reader (no detector gate)",
               f"  raw '{cC['raw']}'  conf {cC['conf']}  digits {cC['digits']}  in range {cC['in_range']}  conf>=0.85 {cC['conf_ge_threshold']}  equals gt {cC['equals_gt']}",
               "",
               "A (49 stored): full frame -> detector -> reader",
               f"  raw '{cA['raw']}'  conf {cA['conf']}  equals gt {cA['equals_gt']}  gate {cA['gate']}  top1 IoU {cA['iou_human']}  outcome {cA['outcome_with_gate']}",
               "",
               "B (49 stored): guide crop -> detector -> reader",
               f"  raw '{cB['raw']}'  conf {cB['conf']}  equals gt {cB['equals_gt']}  gate {cB['gate_roi_window']}  top1 IoU {cB['iou_human']}  outcome {cB['outcome_with_gate']}",
               "",
               f"band outside ROI px: {x['band_outside_roi_px']}",
               f"band center in ROI (fraction): {x['band_center_in_roi']}   band/ROI size: {x['band_over_roi_size']}"]
        for j, t in enumerate(txt):
            dc.text((A.width + in_w + 30, 92 + j * 24), t, fill=YELLOW if 5 <= j <= 6 else WHITE, font=f_mid)
        png = pd / f"p{n}_{x['corpus']}_{'full' if x['digits_fully_in_roi'] else 'cut'}.png"
        canvas.save(png)
        man.append(dict(panel=png.name, k=x["k"], id=x["id"], corpus=x["corpus"], gt=x["gt"], digits_fully_in_roi=x["digits_fully_in_roi"],
                        band_area_fraction_in_roi=x["band_area_fraction_in_roi"], C=cC, A=cA, B=cB, png_sha256=sha_file(png),
                        inputs={p.name: sha_file(p) for p in sorted((pd / "inputs").glob(f"p{n}_*"))}))
    return man


def panels_only(folder, src):
    """저장 행(50차 rows_c.jsonl + 49차 rows_fixed.jsonl 의 crop SHA)에서 판만 다시 그린다 — 리더 추론 0."""
    import shutil
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _c, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745
    by_id = {p["id"]: p for p in photos}
    recs = [json.loads(l) for l in (folder / "rows_c.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    r49 = {x["id"]: x for x in (json.loads(l) for l in (src / "rows_fixed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    assert not sw.verify_images([by_id[x["id"]] for x in recs]), "사진 SHA 가 기록과 다른 것이 있다"
    for x in recs:
        arr, _m = sw.load_display(by_id[x["id"]]["path"])
        roi = x["roi"]
        box_roi = [float(roi["x0"]), float(roi["y0"]), float(roi["x1"]), float(roi["y1"])]
        rng = crop_pixel_range(arr.shape, box_roi)
        cc = crop_loader_path(arr, box_roi)
        assert tsha(cc) == x["C_guide_crop"]["crop_tensor_sha256"] and list(rng) == x["C_guide_crop"]["uint8_region"], x["id"]
        ca, _r1, s1 = rebuild_crop(arr, x["A_full_frame"]["box"], r49[x["id"]]["A_full_frame"]["crop_sha256"]) if x["A_full_frame"].get("box") else (None, None, "none")
        cb, _r2, s2 = rebuild_crop(arr, x["B_roi_then_detect"]["box"], r49[x["id"]]["B_roi_crop"]["crop_sha256"]) if x["B_roi_then_detect"].get("box") else (None, None, "none")
        assert s1 != "mismatch" and s2 != "mismatch", (x["id"], s1, s2)
        x["_crops"] = dict(C=crop_u8(cc), A=None if ca is None else crop_u8(ca), B=None if cb is None else crop_u8(cb), region=arr[rng[1]:rng[3], rng[0]:rng[2]], arr=arr)
    if (folder / "panels").exists():
        shutil.rmtree(folder / "panels")                                              # 내 산출 — 같은 선택 규칙으로 다시 그린다
    man = build_panels(recs, folder, src.name)
    J = json.loads((folder / "roi50.json").read_text(encoding="utf-8"))
    old_ids = [m["id"] for m in J["panels"]["manifest"]]
    assert old_ids == [m["id"] for m in man], (old_ids, [m["id"] for m in man])   # 선택은 그대로인지
    J["panels"] = dict(J["panels"], manifest=man, rebuilt_from_rows=True, selection_unchanged=True, panels_builder_script_sha256=sha_file(Path(__file__)))
    write_json(folder / "roi50.json", J)
    print("panels rebuilt from rows | n", len(man), "| ids", [m["id"][-12:] for m in man], "| roi50.json", sha_file(folder / "roi50.json")[:16], flush=True)



def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def crop_u8(c):
    return np.clip((np.asarray(c) + 0.5) * 255.0, 0, 255).astype(np.uint8)


def tile(u8, z):
    return Image.fromarray(u8).convert("RGB").resize((u8.shape[1] * z, u8.shape[0] * z), Image.NEAREST)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("three", "run", "rb", "combo", "oracle", "src"):
        ap.add_argument(f"--{a}", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--panels-from", type=Path, help="판만 다시 그리기 — 50차 산출 폴더(리더 추론 0, --out 불필요)")
    args = ap.parse_args()
    for a in ("three", "run", "rb", "combo", "oracle", "src", "out", "panels_from"):
        if getattr(args, a) is not None:
            setattr(args, a, getattr(args, a).resolve())
    if args.panels_from is not None:
        assert args.src is not None, "--src (49차 수정 산출 폴더) 가 필요하다"
        panels_only(args.panels_from, args.src)
        return
    for a in ("three", "run", "rb", "combo", "oracle", "src", "out"):
        assert getattr(args, a) is not None, f"--{a} 이 필요하다"
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dsg.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    g, ctx = sw.gate(args)
    assert g["passed"], "16차 단언 관문 미통과"
    combo = json.loads((args.combo / "combo_2x2.json").read_text(encoding="utf-8"))
    rdr_path = args.rb / "ckpt" / "RDR_j50_5000.pt"
    gate = dict(r5k_sha_ok=sha_file(rdr_path) == combo["model"]["readers"]["r5k"], reader_sha256=sha_file(rdr_path))
    gate["passed"] = all(v for k, v in gate.items() if k.endswith("_ok"))
    write_json(out / "gate.json", dict(round16=g, assets=gate))
    assert gate["passed"], "관문 미통과 (gate.json 참조)"
    rows = [json.loads(l) for l in (args.src / "rows_fixed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 24, len(rows)
    photos, counts, mism, missing = sw.build_lists(ctx["fz"], None)
    assert not mism and not missing and len(photos) == 2745
    by_id = {p["id"]: p for p in photos}
    assert not sw.verify_images([by_id[r["id"]] for r in rows]), "사진 SHA 가 기록과 다른 것이 있다"
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(rdr_path, map_location=dev)["state"])
    recs, par = [], Counter()
    with torch.no_grad():
        for k, r in enumerate(rows, 1):
            arr, _m = sw.load_display(by_id[r["id"]]["path"])
            H, W = arr.shape[:2]
            roi, hb = r["roi"], r["human_band"]
            again = guide_roi(W, H)
            same_roi = all(again[k2] == roi[k2] for k2 in ("x0", "y0", "x1", "y1", "w", "h"))
            par["roi_same_as_49"] += int(same_roi)
            assert same_roi, ("ROI 정수 범위가 49차 와 다르다", r["id"])
            box_roi = [float(roi["x0"]), float(roi["y0"]), float(roi["x1"]), float(roi["y1"])]
            rng = crop_pixel_range(arr.shape, box_roi)                       # 실제 uint8 영역 (PX0,PY0,PX1,PY1)
            region = arr[rng[1]:rng[3], rng[0]:rng[2]]
            crop_c = crop_loader_path(arr, box_roi)                          # r5k·144×96 입력 변환 그대로
            text, conf = dsg.read_one(rdr, crop_c)                           # 한 번
            rec = dict(k=k, id=r["id"], corpus=r["corpus"], gt=r["gt"], label_source=r["label_source"], disp=[int(W), int(H)], roi=roi, human_band=hb,
                       stratum_49=r["stratum"], band_area_fraction_in_roi=r["band_area_fraction_in_roi"],
                       digits_fully_in_roi=bool(r["band_area_fraction_in_roi"] is not None and r["band_area_fraction_in_roi"] >= 1.0 - 1e-9),
                       band_outside_roi_px=outside_edges(hb, roi),
                       band_center_in_roi=[round(((hb[0] + hb[2]) / 2 - roi["x0"]) / roi["w"], 4), round(((hb[1] + hb[3]) / 2 - roi["y0"]) / roi["h"], 4)],
                       band_over_roi_size=[round((hb[2] - hb[0]) / roi["w"], 4), round((hb[3] - hb[1]) / roi["h"], 4)],
                       C_guide_crop=dict(uint8_region=list(rng), region_shape=[int(region.shape[0]), int(region.shape[1])],
                                         region_uint8_sha256=hashlib.sha256(np.ascontiguousarray(region).tobytes()).hexdigest(),
                                         crop_tensor_sha256=tsha(crop_c), crop_shape=[int(crop_c.shape[0]), int(crop_c.shape[1])], **flags(text, conf, r["gt"])),
                       A_full_frame=dict(box=r["A_full_frame"]["box"], gate=r["A_full_frame"]["gate"], iou_human=r["A_full_frame"]["iou_human"], outcome_with_gate=r["A_full_frame"]["outcome"],
                                         **flags(r["A_full_frame"]["text"], r["A_full_frame"]["conf"], r["gt"])),
                       B_roi_then_detect=dict(box=r["B_roi_crop"]["box"], gate_roi_window=r["B_roi_crop"]["gate_roi_window"], iou_human=r["B_roi_crop"]["iou_human"],
                                              outcome_with_gate=r["B_roi_crop"]["outcome"], **flags(r["B_roi_crop"]["text"], r["B_roi_crop"]["conf"], r["gt"])))
            # 판 재료용 — A·B 크롭 텐서를 다시 만들어 저장 SHA 와 대조(모델 추론 아님).
            ca, ca_region, a_rec = rebuild_crop(arr, r["A_full_frame"]["box"], r["A_full_frame"]["crop_sha256"])
            cb, cb_region, b_rec = rebuild_crop(arr, r["B_roi_crop"]["box"], r["B_roi_crop"]["crop_sha256"])
            rec["A_full_frame"]["input_uint8_region"] = ca_region
            rec["B_roi_then_detect"]["input_uint8_region"] = cb_region
            rec["_crops"] = dict(C=crop_u8(crop_c), A=None if ca is None else crop_u8(ca), B=None if cb is None else crop_u8(cb), region=region, arr=arr)
            par["A_crop_sha_same"] += int(a_rec in ("same", "recovered"))
            par["B_crop_sha_same"] += int(b_rec in ("same", "recovered"))
            par["A_crop_recovered_by_sha_search"] += int(a_rec == "recovered")
            par["B_crop_recovered_by_sha_search"] += int(b_rec == "recovered")
            par["A_crop_sha_mismatch_after_search"] += int(a_rec == "mismatch")
            par["B_crop_sha_mismatch_after_search"] += int(b_rec == "mismatch")
            recs.append(rec)
    man = build_panels(recs, out, args.src.name)
    full = [x for x in recs if x["digits_fully_in_roi"]]
    cut = [x for x in recs if not x["digits_fully_in_roi"]]
    for x in recs:
        x.pop("_crops")
    # ── 집계(진단 — 운영 확정률 아님) ──
    def agg(xs):
        o = dict(n=len(xs))
        for arm in ("C_guide_crop", "A_full_frame", "B_roi_then_detect"):
            f = [x[arm] for x in xs]
            o[arm] = dict(nonempty=sum(v["nonempty"] for v in f), digits=sum(v["digits"] for v in f), in_range=sum(v["in_range"] for v in f),
                          conf_ge=sum(v["conf_ge_threshold"] for v in f), equals_gt=sum(v["equals_gt"] for v in f),
                          value_and_conf_pass=sum(v["value_and_conf_pass"] for v in f), pass_and_equals_gt=sum(v["value_and_conf_pass_and_equals_gt"] for v in f),
                          raw_strings=[v["raw"] for v in f])
        return o
    res = dict(scope="50차 — 가이드 크롭→리더 직접 입력(C) 무학습 진단. A·B 는 49차 저장 결과 재사용(재추론 0).", device=dev, gate=gate, n=len(recs),
               material_check="실제 앱 가이드에 맞춰 촬영한 프레임+검증 가능한 가이드 좌표·값 정답: 로컬에 없음 → 49차 24장 고정 ID 를 '기존 정지 사진에 중앙 가이드를 가상 적용한 제한된 비교'로 씀",
               prior_c_check="같은 r5k·가이드·목록으로 C 를 평가한 자 없음(가이드 크롭을 쓴 자는 roi_pair_49.py 하나)", parity=dict(par), n_reader_calls=len(recs),
               overall=agg(recs), digits_fully_in_roi=agg(full), digits_clipped_by_roi=agg(cut),
               by_corpus={c: agg([x for x in recs if x["corpus"] == c]) for c in ("datumo", "dc238")},
               clipped_detail=[dict(id=x["id"], gt=x["gt"], fraction=x["band_area_fraction_in_roi"], outside_px=x["band_outside_roi_px"], C_raw=x["C_guide_crop"]["raw"], C_conf=x["C_guide_crop"]["conf"]) for x in cut],
               C_region=dict(width=[x["C_guide_crop"]["region_shape"][1] for x in recs], height=[x["C_guide_crop"]["region_shape"][0] for x in recs]),
               panels=dict(n=len(man), manifest=man),
               limits=["24장(코퍼스별 최대 12)·중앙 가이드를 정지 사진에 가상 적용한 제한된 비교다 — 실제 가이드 촬영의 효과로 일반화하지 않는다.",
                       "C 에는 검출 게이트가 없다 — 아래 수치는 진단이며 운영 확정률·배포 성적이 아니다.",
                       "값(10~600 정수)·확신(0.85) 기준은 기존 고정값 그대로다(변경 없음).",
                       "'숫자가 ROI 에 걸림' 은 사람 밴드 상자가 ROI 를 벗어난 것으로 판정한 좌표 사실이다 — 날짜/시간 줄인지, 획이 실제로 잘렸는지는 판에서 확인한다(이 자가 이름 붙이지 않는다)."],
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), roi_pair_49_sha256=sha_file(HERE / "roi_pair_49.py"), r5k_sha256=sha_file(rdr_path),
                                  src_rows_fixed_sha256=sha_file(args.src / "rows_fixed.jsonl"), src_roi49_fix_sha256=sha_file(args.src / "roi49_fix.json")),
               environment=dict(python=platform.python_version(), torch=torch.__version__, device=dev), seconds=round(time.perf_counter() - t0, 1))
    with open(out / "rows_c.jsonl", "w", encoding="utf-8") as fh:
        for x in recs:
            fh.write(json.dumps(vpc.jsonable(x), ensure_ascii=False) + chr(10))
    res["hash_bindings"]["rows_c_sha256"] = sha_file(out / "rows_c.jsonl")
    write_json(out / "roi50.json", res)
    print("gate", gate, "| parity", dict(par), "| n", len(recs), "| reader calls", len(recs), flush=True)
    for k, v in (("overall", res["overall"]), ("digits_fully_in_roi", res["digits_fully_in_roi"]), ("digits_clipped_by_roi", res["digits_clipped_by_roi"])):
        print(k, {a: {kk: vv for kk, vv in v[a].items() if kk != "raw_strings"} for a in ("C_guide_crop", "A_full_frame", "B_roi_then_detect")}, flush=True)
        print("   C raw:", v["C_guide_crop"]["raw_strings"], flush=True)
    print("clipped detail:", [(d["id"][-10:], d["fraction"], d["C_raw"], d["C_conf"]) for d in res["clipped_detail"]], flush=True)
    print("panels", len(man), [m["id"][-10:] for m in man], "| seconds", res["seconds"], "| out", out / "roi50.json", sha_file(out / "roi50.json")[:16], flush=True)


if __name__ == "__main__":
    main()
