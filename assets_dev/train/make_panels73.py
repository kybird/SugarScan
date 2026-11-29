"""73차 검수판(카드 AC#4 — 정량 선정 최대 6장, GLM 은 열지 않는다: 파일·크기·픽셀 왕복·테두리·가중치 열합 자동 검사만).
선정 규칙(실행 전 고정): 20K, 사람 밴드 위치 553 의 넓은 진단 crop 판독 기준 —
  ① prereg73 사전 고정 4장(2503=204, 1050=119, 1066=158, 1064=114) — 항상 포함
  ② 'W20K 만 정답'(B72 오답) 최대 1장 ③ 'B72 만 정답'(W20K 오답) 최대 1장 — 층 안은 sha256(id) 순. 부족하면 '둘 다 오답' 으로 채운다.
판 구성: 머리글(B72/W20K 사람 넓은 크롭 판독문·확신도) → 원본 표시 프레임(초록=사람 밴드 상자, 노랑=넓은 범위) → 두 팔 공통 모델 입력 256×160 의 3배 →
  세로 가중치 분포(W20K w 20×32 JET | B72 균등 1/20 참조 회색줄, 열 합 1 자동 검사) → 좁은 밴드 크롭 144×96(71차 봉인 npz)+71차 리더 판독문 →
  사전 고정 4장만 C 검출 상자의 넓은 크롭 3배+실경로 판독·계층.
산출: _diag/wide_lcd_weighted73_20261128/eval/panels/ — {k}_{id}.png·manifest.json
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u make_panels73.py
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

GREEN, YELLOW = (90, 255, 60), (0, 255, 255)
W = 768
T0 = time.perf_counter()
D73 = HERE / "_diag" / "wide_lcd_weighted73_20261128"
E73 = D73 / "eval"
E72 = HERE / "_diag" / "wide_lcd_glyph72_20261128" / "eval"
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
skey = lambda i: hashlib.sha256(i.encode()).hexdigest()


def to_u8(c):
    return np.clip(np.round((np.asarray(c, np.float32) + 0.5) * 255.0), 0, 255).astype(np.uint8)


def gray3(u8):
    return cv2.resize(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (u8.shape[1] * 3, u8.shape[0] * 3), interpolation=cv2.INTER_NEAREST)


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


D71 = HERE / "_diag" / "reader_budget_curve71_20261128"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=E73)
    args = ap.parse_args()
    out = args.out.resolve()
    pan = out / "panels"
    if pan.exists():
        raise SystemExit("panels/ 가 이미 있다 — 덮어쓰지 않는다.")
    res = J(E73 / "reader73.json")
    assert res["gate"]["passed"] is True and res["smoke"] is False, "정본 평가가 아니거나 관문 미통과"
    at = {}
    for r_ in jsonl(E73 / "human_rows73.jsonl"):
        at[("W", r_["step"], r_["id"])] = r_
    for r_ in jsonl(E72 / "human_rows72.jsonl"):
        if r_["arm"] == "B" and r_["step"] == 20000:
            at[("B72", 20000, r_["id"])] = r_
    hz = np.load(E72 / "human553_wide.npz")
    hpos = {str(i): k for k, i in enumerate(hz["id"])}
    rz = np.load(E72 / "real_wide_crops.npz")
    rpos = {str(i): k for k, i in enumerate(rz["id"])}
    real = {"B72": {r["id"]: r for r in jsonl(E72 / "rows_real72_B_20000.jsonl")},
            "W": {r["id"]: r for r in jsonl(E73 / "rows_real73_W_20000.jsonl")}}
    z73 = np.load(E73 / "weights73.npz")
    hz71 = np.load(D71 / "human553_crops.npz")
    c71rows = jsonl(D71 / "eval" / "curve_rows71.jsonl")
    c71h = {(a, 20000): sorted((x for x in c71rows if x["arm"] == a and x["step"] == 20000 and x["set"] == "human553"), key=lambda x: x["i"]) for a in ("b0", "b12")}
    assert all([x["i"] for x in v] == list(range(553)) for v in c71h.values()), "71차 사람 크롭 행의 i 는 목록 위치여야 한다"
    assert all(str(c71h[("b0", 20000)][k]["value"]) == str(hz["gt"][hpos[str(s)]]) for k, s in enumerate(hz71["id"])), "71차 좁은 크롭과 72차 넓은 크롭의 사진·정답 짝이 어긋난다"
    pre = J(D73 / "prereg73.json")["prefixed_cases"]
    ids = [str(i) for i in hz["id"]]
    ex = {a: {i: at[(a, 20000, i)]["text"] == at[(a, 20000, i)]["gt"] for i in ids} for a in ("B72", "W")}
    hkey = lambda i: skey(i)
    gain = sorted((i for i in ids if ex["W"][i] and not ex["B72"][i] and i not in pre), key=hkey)
    loss = sorted((i for i in ids if ex["B72"][i] and not ex["W"][i] and i not in pre), key=hkey)
    bothw = sorted((i for i in ids if not ex["B72"][i] and not ex["W"][i] and i not in pre), key=hkey)
    sel = [("prefixed_73", i) for i in pre if i in hpos]
    sel += [("W_only_correct", i) for i in gain[:1]]
    sel += [("B_only_correct", i) for i in loss[:1]]
    for i in bothw:
        if len(sel) >= 6:
            break
        sel.append(("both_wrong", i))
    sel = sel[:6]
    strata_n = dict(prefixed_73=sum(1 for s, _ in sel if s == "prefixed_73"), W_only_correct=len(gain), B_only_correct=len(loss), both_wrong=len(bothw))


    # 소재
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _i, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing
    by_id = {p["id"]: p for p in photos}
    orc = {x["id"]: x for x in jsonl(HERE / "_diag" / "oracle_split_20261124" / "rows_oracle.jsonl") if x.get("limit") and x.get("verify", {}).get("band_box")}
    pan.mkdir(parents=True)
    man = []
    for k, (st, i) in enumerate(sel, 1):
        arr, _m = sw.load_display(by_id[i]["path"])
        bb = [float(v) for v in orc[i]["verify"]["band_box"]]
        rng = [int(v) for v in hz["rng"][hpos[i]]]
        crop = hz["crops"][hpos[i]]
        wz = z73["human_w_20000"][hpos[i]]                       # W20K 세로 가중치(20×32) — weights73.npz 저장 값
        ra, rb = at[("B72", 20000, i)], at[("W", 20000, i)]
        # ① 원본(표시 프레임, 세로 420px 축소) + 사람 밴드 상자(초록)·넓은 범위(노랑)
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
        # ② 두 팔 공통 모델 입력(3배 최근접) — 원본 프레임에서 다시 잘라 저장된 입력과 픽셀 같음 검사
        u8 = to_u8(crop)
        big = gray3(u8)
        in_ok = bool(np.array_equal(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)[::3, ::3], u8))
        rec_ok = bool(np.array_equal(wp.wide_crop(arr, rng), crop))
        # ③ 세로 가중치 분포 — 왼쪽 W20K w(20×32) JET, 오른쪽 B72 균등 1/20 참조 회색줄
        wh = cv2.applyColorMap((np.clip(wz, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        wh = cv2.resize(wh, (384, 240), interpolation=cv2.INTER_NEAREST)
        uni = np.full((240, 384, 3), np.uint8(0.05 * 255), np.uint8)
        wsum_err = float(np.abs(wz.sum(axis=0) - 1).max())
        aux = np.hstack([wh, uni])
        cv2.putText(aux, "w W20K (weighted)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(aux, "B72 uniform 0.05", (392, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


        # ④ 좁은 밴드 크롭(71차 봉인 npz 144×96) + 71차 리더 20K 판독문 — 참고선
        pn_ = {str(s): k for k, s in enumerate(hz71["id"])}[i]
        cn = hz71["crops"][pn_]
        n_ok = bool(sw.tensor_sha(cn) == str(hz71["crop_sha"][pn_]))
        nb = gray_pad(to_u8(cn), 5)
        nb_a, nb_b = c71h[("b0", 20000)][pn_], c71h[("b12", 20000)][pn_]
        parts = [header([f"{k}/{len(sel)} [{st}] {i}  GT {ra['gt']}  (B72 = 72차 B20K 균등 | W = 73차 가중 집계, human-band wide crop)",
                        f"HUMAN-WIDE  B72 '{ra['text']}' {ra['conf']:.3f}   W20K '{rb['text']}' {rb['conf']:.3f}"]), pad, big, aux,
                 header([f"71 NARROW BAND CROP 144x96 (sealed)  b0 '{nb_a['text']}' {nb_a['conf']:.2f}   b12 '{nb_b['text']}' {nb_b['conf']:.2f}"]), nb]
        cc = None
        if st == "prefixed_73" and i in rpos:
            ca, cb = real["B72"][i], real["W"][i]
            parts.append(header([f"C-CROP (71 stored detector box)  B72 '{ca['text']}' {ca['conf']:.3f} [{ca['stage']}/{ca['outcome']}]   W20K '{cb['text']}' {cb['conf']:.3f} [{cb['stage']}/{cb['outcome']}]"]))
            parts.append(gray3(to_u8(rz["crops"][rpos[i]])))
            cc = dict(B72=dict(text=ca["text"], conf=ca["conf"], stage=ca["stage"], outcome=ca["outcome"]), W=dict(text=cb["text"], conf=cb["conf"], stage=cb["stage"], outcome=cb["outcome"]),
                      detector_box=ca["pred_box_display"], detector_score=ca["detector_score"], detector_fraction=ca["detector_fraction"])
        h = sum(p.shape[0] for p in parts) + 6 * (len(parts) - 1)
        img = np.full((h, W, 3), 60, np.uint8)
        y = 0
        for p in parts:
            img[y:y + p.shape[0]] = p
            y += p.shape[0] + 6
        png = pan / f"{k}_{i.replace('/', '__')}.png"
        assert cv2.imwrite(str(png), img), png
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        rec = dict(k=k, id=i, stratum=st, gt=ra["gt"], corpus=ra["corpus"], band_box=bb, wide_range=rng,
                   crop_sha256=hashlib.sha256(np.ascontiguousarray(crop, np.float32).tobytes()).hexdigest(),
                   human_wide=dict(B72_20k=dict(text=ra["text"], conf=ra["conf"]), W_20k=dict(text=rb["text"], conf=rb["conf"])),
                   w_dist=dict(B72_uniform=0.05, W20K_row_profile=[round(float(v), 4) for v in wz.mean(axis=1)],
                               W20K_col_max=round(float(wz.max(axis=1).mean()), 4), W20K_entropy_ratio=round(float((-(wz * np.log(np.clip(wz, 1e-12, None))).sum(axis=1)).mean() / np.log(20)), 4), w_colsum_max_err=wsum_err),
                   w_colsum_ok=bool(wsum_err < 1e-6),
                   c_crop=cc, narrow71=dict(b0_20k=dict(text=nb_a["text"], conf=nb_a["conf"]), b12_20k=dict(text=nb_b["text"], conf=nb_b["conf"]), crop_sha=str(hz71["crop_sha"][pn_])),
                   file=png.name, width=int(img.shape[1]), height=int(img.shape[0]), sha256=sha(png),
                   checks=dict(png_roundtrip_identical=bool(np.array_equal(back, img)), input_paste_pixel_identical=in_ok, crop_recomputed_from_frame_identical=rec_ok,
                               band_border_ok=bool(b1), wide_range_border_ok=bool(b2), narrow_crop_sha_ok=n_ok, w_colsum_ok=bool(wsum_err < 1e-6)))
        man.append(rec)
        print(f"  {k} [{st}] {i} gt {ra['gt']} B72 '{ra['text']}' {ra['conf']:.2f} / W20K '{rb['text']}' {rb['conf']:.2f} | {img.shape[1]}x{img.shape[0]} | 검사 {rec['checks']}", flush=True)


    mres = dict(rule=("① prereg73 사전 고정 4장(204/119/158/114) + ② 'W20K 만 정답' 1장 + ③ 'B72 만 정답' 1장(각 sha256(id) 순), 부족하면 '둘 다 오답' — 최대 6장. "
                     "20K 기준, 사람 밴드 위치 553 의 넓은 진단 crop."),
                n=len(man), strata_sizes=strata_n, rows=man, colors=dict(band=GREEN, wide_range=YELLOW),
                layout="머리글(B72/W20K 사람 넓은 크롭 판독문·확신도) → 원본 표시 프레임(초록=사람 밴드 상자, 노랑=넓은 범위) → 두 팔 공통 모델 입력 256×160 의 3배 → "
                       "세로 가중치 분포(왼쪽 W20K w 20×32 JET, 오른쪽 B72 균등 1/20 참조 회색줄) → 좁은 밴드 크롭 144×96 의 5배(71차 봉인 npz)+71차 리더 판독문 → 사전 고정만 C 검출 상자 크롭 3배+실경로 판독·계층",
                all_checks_ok=bool(man) and all(all(r["checks"].values()) for r in man), seconds=round(time.perf_counter() - T0, 1),
                hash_bindings=dict(script_sha256=sha(Path(__file__)), reader73_json=sha(E73 / "reader73.json"), weights73_npz=sha(E73 / "weights73.npz"),
                                   human553_wide_npz=sha(E72 / "human553_wide.npz"), real_wide_crops_npz=sha(E72 / "real_wide_crops.npz"),
                                   human553_crops_npz_71=sha(D71 / "human553_crops.npz"), curve_rows71_jsonl=sha(D71 / "eval" / "curve_rows71.jsonl"),
                                   RDR_B_20000_72=sha(wp.OUT_DIR / "ckpt" / "RDR_B_20000.pt"), RDR_W_20000=sha(D73 / "ckpt" / "RDR_W_20000.pt")))
    (pan / "manifest.json").write_text(json.dumps(mres, ensure_ascii=False, indent=2), encoding="utf-8")
    print("판", len(man), "장 · 자동 검사 전부", mres["all_checks_ok"], "| manifest", sha(pan / "manifest.json")[:16], f"{mres['seconds']}s")
    raise SystemExit(0 if mres["all_checks_ok"] else 3)


if __name__ == "__main__":
    main()
