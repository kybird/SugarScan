"""72차 검수판(카드 AC#4 — 정량 선정 최대 6장, GLM 은 열지 않는다: 파일·크기·픽셀 왕복·테두리 자동 검사만).
선정 규칙(실행 전 고정): 20K 에서 사람 밴드 위치 553 의 넓은 진단 crop 판독 기준 —
  ① 71차 사전 고정 사례 3장(glucose_batch2/2503=204, glucose_batch1/1050=119, glucose_batch1/1066=158) — 항상 포함
  ② 'B 만 정답'(A 오답) 최대 2장 ③ 'A 만 정답'(B 오답) 최대 1장 — 층 안은 sha256(id) 순. ②③ 이 부족하면 '둘 다 오답' 으로 채운다(최대 6장).
판 구성(세로 768px 폭): [머리글: id·GT·A/B 판독문·확신도] · [원본 표시 프레임(세로 420px 축소) + 사람 밴드 상자(초록)·넓은 범위(노랑)] ·
  [각 팔이 받은 실제 넓은 입력 256×160 의 3배(768×480) — A·B 같은 입력] · [같은 사진의 좁은 밴드 크롭 144×96(71차 봉인 npz) 5배 + 71차 리더 20K 판독문] ·
  [보조 획 헤드 확률 20×32 의 12배 JET — A(가중치 0)|B(0.10)] · 사전 고정 사례는 [71차 저장 C 검출 상자의 넓은 크롭 3배 + 실경로 판정] 을 더한다.
산출: _diag/wide_lcd_glyph72_20261128/eval/panels/ — {k}_{id}.png·manifest.json
사용(assets_dev/train, melotts): python -B -u make_panels72.py [--out <eval 폴더>]"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import score_w_real as sw
import wide_lcd_pool_72 as wp

GREEN, YELLOW = (90, 255, 60), (0, 255, 255)                         # BGR — 사람 밴드 상자·넓은 범위
W = 768
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
skey = lambda i: hashlib.sha256(i.encode()).hexdigest()


def to_u8(c):
    return np.clip(np.round((np.asarray(c, np.float32) + 0.5) * 255.0), 0, 255).astype(np.uint8)


def gray3(u8):
    return cv2.resize(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (u8.shape[1] * 3, u8.shape[0] * 3), interpolation=cv2.INTER_NEAREST)


def gray_pad(u8, k):
    """회색 크롭을 k배 최근접 확대해 BGR 로 바꾸고 가로를 W 에 맞춰 114 회색으로 채운다(좁은 밴드 크롭 96×144 의 5배 = 480×720 — 넓은 입력 줄 480 과 높이를 맞춘다)."""
    bgr = cv2.resize(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (u8.shape[1] * k, u8.shape[0] * k), interpolation=cv2.INTER_NEAREST)
    out = np.full((bgr.shape[0], W, 3), 114, np.uint8)
    ox = (W - bgr.shape[1]) // 2
    out[:, ox:ox + bgr.shape[1]] = bgr
    return out


D71 = HERE / "_diag" / "reader_budget_curve71_20261128"


def header(lines, h=26):
    img = np.full((h * len(lines) + 8, W, 3), 30, np.uint8)
    for k, s in enumerate(lines):
        cv2.putText(img, s, (8, 20 + k * h), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def border_ok(img, box, color):
    """그린 사각형 네 변 중앙 지점 주변(3×3)에 상자 색이 있는지(그림-좌표 모순 자동 검사)."""
    px = img.astype(int)
    xs, ys = sorted((int(round(box[0])), int(round(box[2])))), sorted((int(round(box[1])), int(round(box[3]))))
    xs = [min(max(v, 1), img.shape[1] - 2) for v in xs]
    ys = [min(max(v, 1), img.shape[0] - 2) for v in ys]
    for x, y in (((xs[0] + xs[1]) // 2, ys[0]), ((xs[0] + xs[1]) // 2, ys[1]), (xs[0], (ys[0] + ys[1]) // 2), (xs[1], (ys[0] + ys[1]) // 2)):
        if not (px[y - 1:y + 2, x - 1:x + 2] == np.array(color)).all(axis=2).any():
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=wp.OUT_DIR / "eval")
    args = ap.parse_args()
    out = args.out.resolve()
    pan = out / "panels"
    if pan.exists():
        raise SystemExit("panels/ 가 이미 있다 — 덮어쓰지 않는다.")
    res = J(out / "reader72.json")
    assert res["gate"]["passed"] is True and res["smoke"] is False, "정본 평가가 아니거나 관문 미통과"
    at = {(r["arm"], r["step"], r["id"]): r for r in jsonl(out / "human_rows72.jsonl")}
    hz = np.load(out / "human553_wide.npz")
    hpos = {str(i): k for k, i in enumerate(hz["id"])}
    rz = np.load(out / "real_wide_crops.npz")
    rpos = {str(i): k for k, i in enumerate(rz["id"])}
    real = {a: {r["id"]: r for r in jsonl(out / f"rows_real72_{a}_20000.jsonl")} for a in ("A", "B")}
    hz71 = np.load(D71 / "human553_crops.npz")                          # 71차 봉인 좁은 밴드 크롭(553, 96, 144)·id·crop_sha
    nid = {str(s): k for k, s in enumerate(hz71["id"])}
    c71rows = jsonl(D71 / "eval" / "curve_rows71.jsonl")
    c71h = {(a, 20000): sorted((x for x in c71rows if x["arm"] == a and x["step"] == 20000 and x["set"] == "human553"), key=lambda x: x["i"]) for a in ("b0", "b12")}
    assert all([x["i"] for x in v] == list(range(553)) for v in c71h.values()), "71차 사람 크롭 행의 i 는 목록 위치여야 한다"
    assert all(str(c71h[("b0", 20000)][k]["value"]) == str(hz["gt"][hpos[str(s)]]) for k, s in enumerate(hz71["id"])), "71차 좁은 크롭과 72차 넓은 크롭의 사진·정답 짝이 어긋난다"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from train_wide_glyph_72 import WideReader
    rdrs = {}
    for a in ("A", "B"):
        m = WideReader().to(dev).eval()
        m.load_state_dict(torch.load(wp.OUT_DIR / "ckpt" / f"RDR_{a}_20000.pt", map_location=dev)["state"])
        rdrs[a] = m
    # 선정(20K, 사람 밴드 위치 553 의 넓은 진단 crop)
    ids = [str(i) for i in hz["id"]]
    ex = {a: {i: at[(a, 20000, i)]["text"] == at[(a, 20000, i)]["gt"] for i in ids} for a in ("A", "B")}
    pre = {"glucose_batch2/2503": "204", "glucose_batch1/1050": "119", "glucose_batch1/1066": "158"}
    hkey = lambda i: skey(i)
    gain = sorted((i for i in ids if ex["B"][i] and not ex["A"][i] and i not in pre), key=hkey)
    loss = sorted((i for i in ids if ex["A"][i] and not ex["B"][i] and i not in pre), key=hkey)
    bothw = sorted((i for i in ids if not ex["A"][i] and not ex["B"][i] and i not in pre), key=hkey)
    sel = [("prefixed_71", i) for i in pre if i in hpos]
    sel += [("B_only_correct", i) for i in gain[:2]]
    sel += [("A_only_correct", i) for i in loss[:1]]
    for i in bothw:
        if len(sel) >= 6:
            break
        sel.append(("both_wrong", i))
    sel = sel[:6]
    strata_n = dict(prefixed_71=len(sel) and sum(1 for s, _ in sel if s == "prefixed_71"), B_only_correct=len(gain), A_only_correct=len(loss), both_wrong=len(bothw),
                    prefixed_B_correct_A_not=sum(1 for i in pre if i in hpos and ex["B"][i] and not ex["A"][i]))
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
        with torch.no_grad():                                          # 보조 헤드 확률(20×32)
            x = torch.from_numpy(np.ascontiguousarray(crop, np.float32)).to(dev).reshape(1, 1, wp.H_IN, wp.W_IN)
            probs = {a: torch.sigmoid(rdrs[a].aux(rdrs[a].features(x))).squeeze().cpu().numpy() for a in ("A", "B")}
        ra, rb = at[("A", 20000, i)], at[("B", 20000, i)]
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
        # ② 각 팔이 받은 실제 넓은 입력(3배 최근접) — A·B 같은 입력. 원본 프레임에서 다시 잘라 저장된 입력과 픽셀이 같은지 본다
        u8 = to_u8(crop)
        big = gray3(u8)
        in_ok = bool(np.array_equal(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)[::3, ::3], u8))
        rec_ok = bool(np.array_equal(wp.wide_crop(arr, rng), crop))
        # ③ 같은 사진의 좁은 밴드 크롭(71차 봉인 npz 144×96, 사람 밴드 상자)과 71차 리더 20K 판독문 — 넓은 입력과 나란히
        pn_ = nid[i]
        cn = hz71["crops"][pn_]
        n_ok = bool(sw.tensor_sha(cn) == str(hz71["crop_sha"][pn_]))
        nb = gray_pad(to_u8(cn), 5)
        nb_a, nb_b = c71h[("b0", 20000)][pn_], c71h[("b12", 20000)][pn_]
        # ④ 보조 획 헤드 확률(20×32 → 12배 JET) — A(가중치 0)|B(0.10)
        aux = np.hstack([cv2.applyColorMap(cv2.resize((np.clip(probs[a], 0, 1) * 255).astype(np.uint8), (384, 240), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_JET) for a in ("A", "B")])
        cv2.putText(aux, "aux A (w=0)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(aux, "aux B (w=0.10)", (392, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        parts = [header([f"{k}/{len(sel)} [{st}] {i}  GT {ra['gt']}  (20K: A aux w=0 / B aux w=0.10, human-band wide crop)",
                        f"HUMAN-WIDE  A '{ra['text']}' {ra['conf']:.3f}   B '{rb['text']}' {rb['conf']:.3f}"]), pad, big,
                 header([f"71 NARROW BAND CROP 144x96 (sealed)  b0 '{nb_a['text']}' {nb_a['conf']:.2f}   b12 '{nb_b['text']}' {nb_b['conf']:.2f}"]), nb, aux]
        cc = None
        if st == "prefixed_71" and i in rpos:
            ca, cb = real["A"][i], real["B"][i]
            parts.append(header([f"C-CROP (71 stored detector box)  A '{ca['text']}' {ca['conf']:.3f} [{ca['stage']}/{ca['outcome']}]   B '{cb['text']}' {cb['conf']:.3f} [{cb['stage']}/{cb['outcome']}]"]))
            parts.append(gray3(to_u8(rz["crops"][rpos[i]])))
            cc = dict(A=dict(text=ca["text"], conf=ca["conf"], stage=ca["stage"], outcome=ca["outcome"]), B=dict(text=cb["text"], conf=cb["conf"], stage=cb["stage"], outcome=cb["outcome"]),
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
                   human_wide=dict(A_20k=dict(text=ra["text"], conf=ra["conf"]), B_20k=dict(text=rb["text"], conf=rb["conf"])),
                   aux_prob=dict(A_mean=float(probs["A"].mean()), B_mean=float(probs["B"].mean()), A_cells_gt_0_5=int((probs["A"] > .5).sum()), B_cells_gt_0_5=int((probs["B"] > .5).sum())),
                   c_crop=cc, narrow71=dict(b0_20k=dict(text=nb_a["text"], conf=nb_a["conf"]), b12_20k=dict(text=nb_b["text"], conf=nb_b["conf"]), crop_sha=str(hz71["crop_sha"][pn_])),
                   file=png.name, width=int(img.shape[1]), height=int(img.shape[0]), sha256=sha(png),
                   checks=dict(png_roundtrip_identical=bool(np.array_equal(back, img)), input_paste_pixel_identical=in_ok, crop_recomputed_from_frame_identical=rec_ok,
                               band_border_ok=bool(b1), wide_range_border_ok=bool(b2), narrow_crop_sha_ok=n_ok))
        man.append(rec)
        print(f"  {k} [{st}] {i} gt {ra['gt']} A '{ra['text']}' {ra['conf']:.2f} / B '{rb['text']}' {rb['conf']:.2f} | {img.shape[1]}x{img.shape[0]} | 검사 {rec['checks']}", flush=True)
    mres = dict(rule=("① 71차 사전 고정 사례 3장(204/119/158) + ② 'B 만 정답' 최대 2장 + ③ 'A 만 정답' 최대 1장(각 sha256(id) 순), 부족하면 '둘 다 오답' — 최대 6장. "
                     "20K 기준, 사람 밴드 위치 553 의 넓은 진단 crop."),
                n=len(man), strata_sizes=strata_n, rows=man, colors=dict(band=GREEN, wide_range=YELLOW),
                layout="머리글(id·GT·A/B 판독문) → 원본 표시 프레임(초록=사람 밴드 상자, 노랑=넓은 범위) → 넓은 입력 256×160 의 3배(A·B 같은 입력) → 같은 사진의 좁은 밴드 크롭 144×96 의 5배(71차 봉인 npz)+71차 리더 20K 판독문 → 보조 획 헤드 확률(왼쪽 A·오른쪽 B) → 사전 고정 사례만 C 검출 상자의 넓은 크롭 3배",
                all_checks_ok=bool(man) and all(all(r["checks"].values()) for r in man), seconds=round(time.perf_counter() - T0, 1),
                hash_bindings=dict(script_sha256=sha(Path(__file__)), reader72_json=sha(out / "reader72.json"), human553_wide_npz=sha(out / "human553_wide.npz"),
                                   real_wide_crops_npz=sha(out / "real_wide_crops.npz"), human553_crops_npz_71=sha(D71 / "human553_crops.npz"), curve_rows71_jsonl=sha(D71 / "eval" / "curve_rows71.jsonl"),
                                   RDR_A_20000=sha(wp.OUT_DIR / "ckpt" / "RDR_A_20000.pt"), RDR_B_20000=sha(wp.OUT_DIR / "ckpt" / "RDR_B_20000.pt")))
    (pan / "manifest.json").write_text(json.dumps(mres, ensure_ascii=False, indent=2), encoding="utf-8")
    print("판", len(man), "장 · 자동 검사 전부", mres["all_checks_ok"], "| manifest", sha(pan / "manifest.json")[:16], f"{mres['seconds']}s")
    raise SystemExit(0 if mres["all_checks_ok"] else 3)


if __name__ == "__main__":
    main()
