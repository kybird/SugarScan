"""74차 검수판(카드 AC#4 — 정량 선정 최대 6장, GLM 은 열지 않는다: 파일·크기·픽셀 왕복·테두리·입력 동치 자동 검사만).
선정: prereg74 사전 고정 6장(204·119·158·114·211·194) — 6장이 최대와 같아 추가 층 없음.
판 구성: 머리글(id·정답·B256/B384up/R20K 사람 넓은 크롭 판독문·확신도) → 원본 표시 프레임(초록=사람 밴드 상자, 노랑=넓은 범위) →
  256 재현 입력(3배) → 384 직접 + 384 확대(각 384 폭으로 나란히) → 좁은 밴드 크롭 144×96(71차 봉인 npz)+71차 리더 판독문 →
  사전 고정 전부 C 검출 상자의 넓은 crop 3배+실경로 판독·계층(B256·B384up·R20K).
산출: _diag/wide_lcd_resolution74_20261128/eval/panels/ — {k}_{id}.png·manifest.json
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u make_panels74.py
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import score_w_real as sw
import wide_lcd_pool_72 as wp
import wide_lcd_pool_74 as w74

GREEN, YELLOW = (90, 255, 60), (0, 255, 255)
W = 768
T0 = time.perf_counter()
D73 = HERE / "_diag" / "wide_lcd_weighted73_20261128"
D74 = HERE / "_diag" / "wide_lcd_resolution74_20261128"
E74 = D74 / "eval"
E72 = HERE / "_diag" / "wide_lcd_glyph72_20261128" / "eval"
D71 = HERE / "_diag" / "reader_budget_curve71_20261128"
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
skey = lambda i: hashlib.sha256(i.encode()).hexdigest()


def to_u8(c):
    return np.clip(np.round((np.asarray(c, np.float32) + 0.5) * 255.0), 0, 255).astype(np.uint8)


def gray3(u8):
    return cv2.resize(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (u8.shape[1] * 3, u8.shape[0] * 3), interpolation=cv2.INTER_NEAREST)


def sha_bytes_like(a):
    return hashlib.sha256(np.ascontiguousarray(a, np.float32).tobytes()).hexdigest()


def up74(c256):
    return cv2.resize(np.ascontiguousarray(c256, np.float32), (384, 240)).astype(np.float32)


def header(lines, h=26):
    img = np.full((h * len(lines) + 8, W, 3), 30, np.uint8)
    for k, s in enumerate(lines):
        cv2.putText(img, s, (8, 20 + k * h), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def border_ok(img, box, color):
    px = img.astype(int)
    xs, ys = sorted((int(round(box[0])), int(round(box[2])))), sorted((int(round(box[1])), int(round(box[3]))))
    xs = [min(max(v, 1), img.shape[1] - 2) for v in xs]
    ys = [min(max(v, 1), img.shape[0] - 2) for v in ys]
    for x, y in (((xs[0] + xs[1]) // 2, ys[0]), ((xs[0] + xs[1]) // 2, ys[1]), (xs[0], (ys[0] + ys[1]) // 2), (xs[1], (ys[0] + ys[1]) // 2)):
        if not (px[y - 1:y + 2, x - 1:x + 2] == np.array(color)).all(axis=2).any():
            return False
    return True


def gray_pad(u8, k):
    bgr = cv2.resize(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (u8.shape[1] * k, u8.shape[0] * k), interpolation=cv2.INTER_NEAREST)
    out = np.full((bgr.shape[0], W, 3), 114, np.uint8)
    ox = (W - bgr.shape[1]) // 2
    out[:, ox:ox + bgr.shape[1]] = bgr
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=E74)
    args = ap.parse_args()
    out = args.out.resolve()
    pan = out / "panels"
    if pan.exists():
        raise SystemExit("panels/ 가 이미 있다 — 덮어쓰지 않는다.")
    res = J(E74 / "reader74.json")
    assert res["gate"]["passed"] is True and res["smoke"] is False, "정본 평가가 아니거나 관문 미통과"
    pre = J(D74 / "prereg74.json")["prefixed"]
    sel = [("prefixed_74", i) for i in pre]
    assert len(sel) <= 6

    at = {}
    for r2 in jsonl(E74 / "human_rows74.jsonl"):
        at[(r2["arm"], r2["id"])] = r2
    for r2 in jsonl(E72 / "human_rows72.jsonl"):
        if r2["arm"] == "B" and r2["step"] == 20000:
            at[("B256", r2["id"])] = r2
    hz = np.load(E72 / "human553_wide.npz")
    hpos = {str(i): k for k, i in enumerate(hz["id"])}
    rz = np.load(E72 / "real_wide_crops.npz")
    rpos = {str(i): k for k, i in enumerate(rz["id"])}
    real74 = {ak: {r2["id"]: r2 for r2 in jsonl(E74 / f"rows_real74_{ak}.jsonl")} for ak in ("B384up", "R_20000")}
    real72 = {r2["id"]: r2 for r2 in jsonl(E72 / "rows_real72_B_20000.jsonl")}
    hz74 = np.load(E74 / "human553_wide74.npz")
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _i, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing
    by_id = {p["id"]: p for p in photos}
    orc = {x["id"]: x for x in jsonl(HERE / "_diag" / "oracle_split_20261124" / "rows_oracle.jsonl") if x.get("limit") and x.get("verify", {}).get("band_box")}
    hz71 = np.load(D71 / "human553_crops.npz")
    c71rows = jsonl(D71 / "eval" / "curve_rows71.jsonl")
    c71h = {(a, 20000): sorted((x for x in c71rows if x["arm"] == a and x["step"] == 20000 and x["set"] == "human553"), key=lambda x: x["i"]) for a in ("b0", "b12")}
    assert all([x["i"] for x in v] == list(range(553)) for v in c71h.values())
    pan.mkdir(parents=True)
    man = []
    for k, (st, i) in enumerate(sel, 1):
        arr, _m = sw.load_display(by_id[i]["path"])
        bb = [float(v) for v in orc[i]["verify"]["band_box"]]
        rng = [int(v) for v in hz["rng"][hpos[i]]]
        crop256 = hz["crops"][hpos[i]]
        crop384 = hz74["crops"][hpos[i]]
        up384 = up74(crop256)
        up_ok = bool(np.array_equal(up384, cv2.resize(crop256, (384, 240)).astype(np.float32)))
        rec_ok = bool(np.array_equal(wp.wide_crop(arr, rng), crop256))
        direct_ok = bool(np.array_equal(w74.crop74(arr, rng), crop384))
        ra, rup, rr74 = at[("B256", i)], at[("B384up", i)], at[("R_20000", i)]
        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        th = cv2.resize(rgb, (int(round(arr.shape[1] * 420 / arr.shape[0])), 420), interpolation=cv2.INTER_AREA)
        if th.shape[1] > W:
            th = cv2.resize(th, (W, int(round(420 * W / th.shape[1]))), interpolation=cv2.INTER_AREA)
        sx, sy = th.shape[1] / arr.shape[1], th.shape[0] / arr.shape[0]
        ox = (W - th.shape[1]) // 2
        pad = np.full((th.shape[0], W, 3), 114, np.uint8)
        pad[:, ox:ox + th.shape[1]] = th
        tb = [bb[0] * sx + ox, bb[1] * sy, bb[2] * sx + ox, bb[3] * sy]
        cv2.rectangle(pad, (int(tb[0]), int(tb[1])), (int(tb[2]), int(tb[3])), GREEN, 2)
        b1 = border_ok(pad, tb, GREEN)
        tw = [rng[0] * sx + ox, rng[1] * sy, rng[2] * sx + ox, rng[3] * sy]
        cv2.rectangle(pad, (int(tw[0]), int(tw[1])), (int(tw[2]), int(tw[3])), YELLOW, 1)
        b2 = border_ok(pad, tw, YELLOW)
        u8 = to_u8(crop256)
        big = gray3(u8)
        in_ok = bool(np.array_equal(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)[::3, ::3], u8))

        # 384 직접 + 384 확대 나란히(각 384 폭)
        half = np.hstack([cv2.resize(cv2.cvtColor(to_u8(crop384), cv2.COLOR_GRAY2BGR), (384, 240), interpolation=cv2.INTER_NEAREST),
                          cv2.resize(cv2.cvtColor(to_u8(up384), cv2.COLOR_GRAY2BGR), (384, 240), interpolation=cv2.INTER_NEAREST)])
        pn_ = {str(s2): k2 for k2, s2 in enumerate(hz71["id"])}[i]
        cn = hz71["crops"][pn_]
        n_ok = bool(sw.tensor_sha(cn) == str(hz71["crop_sha"][pn_]))
        nb = gray_pad(to_u8(cn), 5)
        nb_a, nb_b = c71h[("b0", 20000)][pn_], c71h[("b12", 20000)][pn_]
        parts = [header([f"{k}/6 [{st}] {i}  GT {ra['gt']}  (B256 = 72차 B20K 균등 | B384up = 같은 모델 256→384 확대 | R = 74차 384 직접)",
                        f"HUMAN-WIDE  B256 '{ra['text']}' {ra['conf']:.3f}   B384up '{rup['text']}' {rup['conf']:.3f}   R20K '{rr74['text']}' {rr74['conf']:.3f}"]),
                 pad, big, half,
                 header([f"71 NARROW BAND CROP 144x96 (sealed)  b0 '{nb_a['text']}' {nb_a['conf']:.2f}   b12 '{nb_b['text']}' {nb_b['conf']:.2f}"]), nb]
        cc = None
        if i in rpos and i in real74["R_20000"] and i in real72:
            cb = real72[i]
            cu = real74["B384up"][i]
            cr = real74["R_20000"][i]
            parts.append(header([f"C-CROP (71 stored detector box)  B256 '{cb['text']}' {cb['conf']:.3f} [{cb['stage']}/{cb['outcome']}]   B384up '{cu['text']}' {cu['conf']:.3f} [{cu['stage']}/{cu['outcome']}]   R20K '{cr['text']}' {cr['conf']:.3f} [{cr['stage']}/{cr['outcome']}]"]))
            parts.append(gray3(to_u8(rz["crops"][rpos[i]])))
            cc = dict(B256=dict(text=cb["text"], conf=cb["conf"], stage=cb["stage"], outcome=cb["outcome"]),
                      B384up=dict(text=cu["text"], conf=cu["conf"], stage=cu["stage"], outcome=cu["outcome"]),
                      R_20000=dict(text=cr["text"], conf=cr["conf"], stage=cr["stage"], outcome=cr["outcome"]),
                      detector_box=cb["pred_box_display"], detector_score=cb["detector_score"], detector_fraction=cb["detector_fraction"])
        h = sum(p.shape[0] for p in parts) + 6 * (len(parts) - 1)
        img = np.full((h, W, 3), 60, np.uint8)
        y = 0
        for pp in parts:
            img[y:y + pp.shape[0]] = pp
            y += pp.shape[0] + 6
        png = pan / f"{k}_{i.replace('/', '__')}.png"
        assert cv2.imwrite(str(png), img), png
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        direct_sha = sha_bytes_like(crop384)
        rec = dict(k=k, id=i, stratum=st, gt=ra["gt"], corpus=ra["corpus"], band_box=bb, wide_range=rng,
                   crop_sha256_256=hashlib.sha256(np.ascontiguousarray(crop256, np.float32).tobytes()).hexdigest(),
                   crop_sha256_384_direct=direct_sha, crop_sha256_384_upsampled=hashlib.sha256(np.ascontiguousarray(up384, np.float32).tobytes()).hexdigest(),
                   human_wide=dict(B256_20k=dict(text=ra["text"], conf=ra["conf"]), B384up_20k=dict(text=rup["text"], conf=rup["conf"]), R_20k=dict(text=rr74["text"], conf=rr74["conf"])),
                   c_crop=cc, narrow71=dict(b0_20k=dict(text=nb_a["text"], conf=nb_a["conf"]), b12_20k=dict(text=nb_b["text"], conf=nb_b["conf"]), crop_sha=str(hz71["crop_sha"][pn_])),
                   file=png.name, width=int(img.shape[1]), height=int(img.shape[0]), sha256=sha(png),
                   checks=dict(png_roundtrip_identical=bool(np.array_equal(back, img)), input_paste_pixel_identical=in_ok,
                               crop256_recomputed_identical=rec_ok, crop384_direct_identical=direct_ok, up384_deterministic=up_ok,
                               band_border_ok=bool(b1), wide_range_border_ok=bool(b2), narrow_crop_sha_ok=n_ok))
        man.append(rec)
        print(f"  {k} [{st}] {i} gt {ra['gt']} B256 '{ra['text']}' {ra['conf']:.2f} / B384up '{rup['text']}' {rup['conf']:.2f} / R20K '{rr74['text']}' {rr74['conf']:.2f} | {img.shape[1]}x{img.shape[0]} | 검사 {rec['checks']}", flush=True)

    mres = dict(rule="prereg74 사전 고정 6장(204·119·158·114·211·194) — 최대 6장과 같아 추가 층 없음. 20K 기준, 사람 밴드 위치 553 의 넓은 진단 crop.",
                n=len(man), rows=man, colors=dict(band=GREEN, wide_range=YELLOW),
                layout="머리글(B256/B384up/R20K 사람 넓은 크롭 판독문·확신도) → 원본 표시 프레임(초록=사람 밴드 상자, 노랑=넓은 범위) → 256 재현 입력 3배 → 384 직접+384 확대 나란히 → 좁은 밴드 크롭(71차 봉인 npz)+71차 리더 판독문 → C 검출 상자의 넓은 crop+실경로 판독·계층",
                all_checks_ok=bool(man) and all(all(r["checks"].values()) for r in man), seconds=round(time.perf_counter() - T0, 1),
                hash_bindings=dict(script_sha256=sha(Path(__file__)), reader74_json=sha(E74 / "reader74.json"), human553_wide_npz_72=sha(E72 / "human553_wide.npz"),
                                   human553_wide74_npz=sha(E74 / "human553_wide74.npz"), real_wide_crops_npz_72=sha(E72 / "real_wide_crops.npz"),
                                   human553_crops_npz_71=sha(D71 / "human553_crops.npz"), curve_rows71_jsonl=sha(D71 / "eval" / "curve_rows71.jsonl"),
                                   RDR_B_20000_72=sha(HERE / "_diag" / "wide_lcd_glyph72_20261128" / "ckpt" / "RDR_B_20000.pt"),
                                   RDR_R_20000=sha(D74 / "ckpt74" / "RDR_R_20000.pt")))
    (pan / "manifest.json").write_text(json.dumps(mres, ensure_ascii=False, indent=2), encoding="utf-8")
    print("판", len(man), "장 · 자동 검사 전부", mres["all_checks_ok"], "| manifest", sha(pan / "manifest.json")[:16], f"{mres['seconds']}s")
    raise SystemExit(0 if mres["all_checks_ok"] else 3)


if __name__ == "__main__":
    main()
