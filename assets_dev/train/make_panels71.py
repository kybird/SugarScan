"""71차 검수판(카드 AC#4 — 정량 선정 최대 6장, GLM 은 열지 않는다: 파일·크기·테두리 픽셀·크롭 SHA 자동 검사만).
보여 주는 것: 사람이 그린 밴드 상자로 자르면 리더가 읽는데 검출기 상자로 자르면 못 읽은 사진 — 무엇을 못 인식했는가의 근거.
선정 규칙(실행 전 고정): A 20K 에서 사람 밴드 크롭 판독이 정답이고 검출기 상자 크롭 판독이 오답인 위치 라벨 553 장면 중,
  (가) 검출기 상자와 사람 상자의 교집합이 사람 상자의 25% 미만인 쪽 3장 + (나) 50% 이상인 쪽 3장, 각각 sha256(id) 오름차순.
  (나) 가 3장 미만이면 (가) 에서 이어서 채운다. 두 상자의 비슷함은 IoU 가르기가 아니라 교집합의 크기로 적는다(사용자 지시 2026-11-28).
산출(_diag/reader_budget_curve71_20261128/eval/panels/):
  {k}_{id}_frame.png — 표시 프레임(EXIF 적용, 크롭을 자른 바로 그 배열) 원본 해상도. 초록=사람 밴드 상자, 청록=검출기 상자(65차 C top1).
  {k}_{id}_crops.png  — 위: 사람 크롭×4(봉인 human553_crops.npz), 아래: 검출기 크롭×4(리더 입력과 SHA 가 같은 크롭). 머리글에 A 20K·B 20K 판독문·교집합.
  manifest.json        — 장면·상자·교집합·판독문·파일 해시·한 줄 설명(caption).
사용: C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u make_panels71.py"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
D71 = HERE / "_diag" / "reader_budget_curve71_20261128"
E = D71 / "eval"
OUT = E / "panels"
A, B = "b0", "b12"
PER_GROUP, P = 3, 20000
GREEN, CYAN, SCALE = (60, 255, 90), (0, 230, 255), 4
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
T0 = time.perf_counter()
import eval_confuse_39 as e39
import score_w_real as sw
import eval_budget_curve_71 as ebc

assert not OUT.exists(), "panels/ 가 이미 있다 — 덮어쓰지 않는다"
pre, ev = J(D71 / "prereg71.json"), J(E / "curve71.json")
gap = J(E / "diag71_gap.json")
hum = pre["curves"]["human553"]["rows"]
hid = [x["id"] for x in hum]
crow = jsonl(E / "curve_rows71.jsonl")
hrow = {r["i"]: r for r in crow if r["arm"] == A and r["step"] == P and r["set"] == "human553"}
crow_b = {r["i"]: r for r in crow if r["arm"] == B and r["step"] == P and r["set"] == "human553"}
hb = {x["id"]: [float(v) for v in x["verify"]["band_box"]] for x in e39.jsonl(HERE / "_diag/oracle_split_20261124/rows_oracle.jsonl")
      if x.get("limit") and x.get("verify", {}).get("band_box")}
realA = {r["id"]: r for r in jsonl(E / f"rows_real71_{A}_{P}.jsonl")}
realB = {r["id"]: r for r in jsonl(E / f"rows_real71_{B}_{P}.jsonl")}
ov = {x["id"]: x for x in gap["rows"]}                                    # 교집합(진단 1 이 계산한 그대로)
pos = {x: k for k, x in enumerate(hid)}
cand = [i for k, i in enumerate(hid) if hrow[k]["text"] == hrow[k]["value"] and str(realA[i]["text"]) != str(realA[i]["gt"])]
by_sha = lambda ids: sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
low = by_sha([i for i in cand if ov[i]["cover_human"] < .25])
high = by_sha([i for i in cand if ov[i]["cover_human"] >= .5])
sel = [("검출기 상자가 밴드를 놓침", i) for i in low[:PER_GROUP]] + [("상자는 겹치는데 리더가 오독", i) for i in high[:PER_GROUP]]
if len(high) < PER_GROUP:
    sel += [("검출기 상자가 밴드를 놓침", i) for i in low[PER_GROUP: PER_GROUP + (PER_GROUP - len(high))]]
sel = sel[: 2 * PER_GROUP]
print(f"선정 규칙 해당 장면 {len(cand)} (교집합 <25%: {len(low)}, ≥50%: {len(high)}) → {len(sel)}장", flush=True)
fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
photos, _info, mism, missing = sw.build_lists(fz, None)
assert not mism and not missing
by_id = {p["id"]: p for p in photos}
crow65 = {r["id"]: r for c in ("datumo", "dc238") for r in jsonl(HERE / "_diag/on_dedup65_20261127/eval" / f"rows_{c}_C.jsonl")}
zc = np.ascontiguousarray(np.load(D71 / "human553_crops.npz")["crops"]).astype(np.float32)


def to_u8(c):
    return np.clip((np.asarray(c, np.float32) + 0.5) * 255.0, 0, 255).astype(np.uint8)


def border_ok(img, box, color, w, other=None):
    """그린 사각형의 네 변 중앙 지점 주변(3×3)에 상자 색이 있는지(그림-좌표 모순 자동 검사). other(나중에 그린 상자) 영역 안쪽 지점은 가린 것으로 본다."""
    px, a = img.load(), [int(round(v)) for v in box]
    x0, y0, x1, y1 = min(a[0], a[2]), min(a[1], a[3]), max(a[0], a[2]), max(a[1], a[3])
    pts = [((x0 + x1) // 2, y0), ((x0 + x1) // 2, y1), (x0, (y0 + y1) // 2), (x1, (y0 + y1) // 2)]
    o = [float(v) for v in other] if other else None
    for x, y in pts:
        if o and min(o[0], o[2]) - w <= x <= max(o[0], o[2]) + w and min(o[1], o[3]) - w <= y <= max(o[1], o[3]) + w:
            continue
        x, y = min(max(x, 1), img.width - 2), min(max(y, 1), img.height - 2)
        if not any(px[x + dx, y + dy] == color for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            return False
    return True


OUT.mkdir(parents=True)
man = []
for k, (what, i) in enumerate(sel, 1):
    rA, rB = realA[i], realB[i]
    arr, meta = sw.load_display(by_id[i]["path"])
    det, status = ebc.restore_crop(arr, [float(v) for v in rA["pred_box_display"]], crow65[i]["reader_input_sha256"])
    assert det is not None, i
    hum_c = zc[pos[i]]
    assert sw.tensor_sha(hum_c) == hum[pos[i]]["crop_sha"], i
    H, W = arr.shape[:2]
    img = Image.fromarray(np.repeat(arr[:, :, None], 3, axis=2), "RGB")
    d = ImageDraw.Draw(img)
    w = max(4, W // 400)
    d.rectangle(hb[i], outline=GREEN, width=w)
    d.rectangle([float(v) for v in rA["pred_box_display"]], outline=CYAN, width=w)
    tag = f"{k}_{i.replace('/', '__')}"
    f1, f2 = OUT / f"{tag}_frame.png", OUT / f"{tag}_crops.png"
    img.save(f1)
    chk = Image.open(f1).convert("RGB")
    ok_border = border_ok(chk, hb[i], GREEN, w, other=rA["pred_box_display"]) and border_ok(chk, [float(v) for v in rA["pred_box_display"]], CYAN, w)
    hu, du = to_u8(hum_c), to_u8(det)
    big_h = Image.fromarray(hu).resize((144 * SCALE, 96 * SCALE), Image.NEAREST)
    big_d = Image.fromarray(du).resize((144 * SCALE, 96 * SCALE), Image.NEAREST)
    cr = Image.new("L", (144 * SCALE, 96 * SCALE * 2 + 48), 255)
    cr.paste(big_h, (0, 24))
    cr.paste(big_d, (0, 96 * SCALE + 48))
    dc = ImageDraw.Draw(cr)
    ha, hb2 = hrow[pos[i]], crow_b[pos[i]]
    tA, tB = rA["text"] or "''", rB["text"] or "''"
    dc.text((4, 6), f"HUMAN CROP  gt={rA['gt']}  A20K '{ha['text']}' {ha['conf']:.3f}  B20K '{hb2['text']}' {hb2['conf']:.3f}", fill=0)
    dc.text((4, 96 * SCALE + 30), f"DETECTOR CROP  A20K {tA} {rA['conf']:.3f}  B20K {tB} {rB['conf']:.3f}  score {rA['detector_score']:.3f}  overlap {int(round(ov[i]['inter_px']))}px2 = {ov[i]['cover_human']:.0%} of human box", fill=0)
    cr.save(f2)
    hA, hB = (hrow[pos[i]]["text"] or "빈 판독"), (crow_b[pos[i]]["text"] or "빈 판독")
    dA, dB = (rA["text"] or "빈 판독"), (rB["text"] or "빈 판독")
    ipx = format(int(round(ov[i]["inter_px"])), ",")
    caption = (f"{what}: 정답 {rA['gt']} — 사람 밴드 상자 크롭은 A·B 가 '{hA}'·'{hB}' 로 읽었고, 검출기 상자 크롭은 '{dA}'·'{dB}' 로 읽었다(검출기 점수 {rA['detector_score']:.3f}). "
               f"검출기 상자와 사람 상자의 교집합 {ipx}px² = 사람 상자의 {ov[i]['cover_human']:.0%}.")
    man.append(dict(k=k, id=i, what=what, group=("교집합 25% 미만" if ov[i]["cover_human"] < .25 else "교집합 50% 이상"), corpus=rA["corpus"], gt=rA["gt"],
                    band_box=hb[i], pred_box_display=rA["pred_box_display"], overlap=ov[i],
                    human_crop_sha=hum[pos[i]]["crop_sha"], detector_crop_sha=crow65[i]["reader_input_sha256"], crop_status=status,
                    human=dict(A_20k=dict(text=hrow[pos[i]]["text"], conf=hrow[pos[i]]["conf"]), B_20k=dict(text=crow_b[pos[i]]["text"], conf=crow_b[pos[i]]["conf"])),
                    detector=dict(A_20k=dict(text=rA["text"], conf=rA["conf"]), B_20k=dict(text=rB["text"], conf=rB["conf"]), score=rA["detector_score"], fraction=rA["detector_fraction"]),
                    caption=caption,
                    frame=dict(file=f1.name, width=W, height=H, raw=[meta["raw_w"], meta["raw_h"]], exif_orientation=meta["exif_orientation"], sha256=sha(f1), border_pixels_ok=bool(ok_border)),
                    crops=dict(file=f2.name, width=cr.width, height=cr.height, sha256=sha(f2))))
    print(f"  {k} {i}: [{what}] gt {rA['gt']} 사람 '{hA}' 검출기 '{dA}' 교집합 {int(round(ov[i]['inter_px']))}px²({ov[i]['cover_human']:.0%}) 프레임 {W}×{H} 테두리 {ok_border}", flush=True)
res = dict(rule=f"A 20K 사람 크롭 정답·검출기 크롭 오답 장면 {len(cand)}장 중 교집합 <25% 쪽 {PER_GROUP}장 + ≥50% 쪽 {PER_GROUP}장(각 sha256(id) 순) · 두 상자의 비슷함은 교집합의 크기로", n=len(man),
           colors=dict(human_band=GREEN, detector=CYAN), base_dir="assets_dev/train/_diag/reader_budget_curve71_20261128/eval/panels", rows=man,
           all_border_ok=all(m["frame"]["border_pixels_ok"] for m in man), hash_bindings=dict(script_sha256=sha(Path(__file__)), curve71_json=sha(E / "curve71.json"), diag71_gap_json=sha(E / "diag71_gap.json")),
           seconds=round(time.perf_counter() - T0, 1))
(OUT / "manifest.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("판", len(man), "장 · 테두리 전부", res["all_border_ok"], "· manifest", sha(OUT / "manifest.json")[:16], f"{res['seconds']}s")
