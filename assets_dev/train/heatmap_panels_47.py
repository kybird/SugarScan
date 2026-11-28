"""47차 — 상태별 대표 판(8판 이하, 2026-11-26). heatmap_map_47.py 의 정본 산출(npz·rows_raw·groups)만 읽어 그린다 — 추론 0.

Codex 2026-11-26 12:39 note: "결과 handoff 후 대표 판에서 원본·주석 없는 실제 416 입력·후보 크롭을 함께 본다. … IoU와 열지도 순위만으로
원인을 확정하지 않는다." — 판은 재료만 놓는다. 판에서 무엇이 날짜·시간인지, 숫자 끝이 잘렸는지는 이 자가 이름 붙이지 않는다.

사용(assets_dev/train, melotts python -B -u): heatmap_panels_47.py --src _diag/heatmap_47_b_20261126 --topk37 _diag/topk_37_20261125 --out <새 폴더>
층(각 층 안에서 sha256(id) 순서, 층마다 1장; 코퍼스를 달리 고를 수 있는 a 층만 2장):
  339·a(Datumo)·a(DC238) / 339·b(IoU≥0.50 상자 21개 이상)·b(5개 이하) / 132(비교군) / 82·c(게이트 통과)·82·b(게이트 점수 미달)(비교군)
판 구성(사진 한 장에 한 판, 글자는 ASCII만 — 한글 폰트가 없다):
  [A] 원본(주석 없음, 비율 유지 축소)  [B] 원본(주석: 시안=사람 밴드, 빨강=top1 실제 상자, 초록=IoU≥0.50 상자 중 점수가 가장 높은 셀, 흰색=상위 5 목록)
  [C] 실제 416 입력(주석 없음 — frame_tensor 결과를 8비트로)  [D] 열지도(52×52, 5배)  [E] 기록값
  아래 줄: 후보 크롭(crop_loader_path 144×96 을 2배) — 상위 5 목록 5개 + IoU≥0.50 최고 상자(목록에 없을 때) + 사람 밴드(참고, 모델 입력 아님)
그린 상자·순위는 rows_raw 와 단언문으로, 상위 5 크롭은 37차 저장 행의 crop_sha256 과 묶는다.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import score_w_real as sw
from candidate_paths_smoke import GATE_AREA, GATE_SCORE, crop_loader_path, frame_tensor
from heatmap_map_47 import GROUP_NONE, GROUP_ON, GROUP_OUT, cell_maps, lines, sha_file

CYAN, RED, GREEN, WHITE, GREY = (0, 230, 255), (255, 40, 40), (40, 230, 40), (255, 255, 255), (170, 170, 170)
IOU50 = 0.50
GROUP_ASCII = {GROUP_NONE: "none in top-5 list (339)", GROUP_OUT: "glucose candidate at list 2-5 (132)", GROUP_ON: "top1 on band (82)"}
B_ASCII = {"score 미달만": "score below 0.25 only", "area 미달만": "area below 0.02 only", "score·area 둘 다 미달": "score and area both below",
           "score·area 통과 셀이 서로 다름": "score/area pass on different cells"}
C_ASCII = {"목록 안(1~5번째)": "gate pass, in list (pos 1-5)", "목록 제한(6번째 이후)": "gate pass, beyond list limit (pos >= 6)", "억제": "gate pass, suppressed by NMS"}
CW, CH, Z = 144, 96, 2      # crop_loader_path 출력 크기·판 배율
TOP = 86                    # 제목·부제목 줄 아래 타일 시작 높이


def top5(heat, G):
    """11차 후보 규칙 그대로 — 열지도 순서·동점 행 우선·체비쇼프 거리 1 이하 건너뜀·최대 5개."""
    out = []
    for c in np.argsort(-heat.ravel(), kind="stable"):
        yi, xi = divmod(int(c), G)
        if all(max(abs(xi - px), abs(yi - py)) > 1 for px, py in out):
            out.append((xi, yi))
            if len(out) >= 5:
                break
    return out


def tsha(c):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(c, dtype=np.float32)).tobytes()).hexdigest()


def crop_img(arr, orig):
    """실제 경로의 크롭(crop_loader_path, x/255-0.5)을 8비트 2배 이미지로. 비면 (None, None)."""
    c = crop_loader_path(arr, orig)
    if c is None:
        return None, None
    return Image.fromarray(np.clip((c + 0.5) * 255.0, 0, 255).astype(np.uint8)).convert("RGB").resize((CW * Z, CH * Z), Image.NEAREST), tsha(c)


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--topk37", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    z = np.load(args.src / "heat_raw.npz", allow_pickle=False)
    rows = {r["id"]: r for r in lines(args.src / "rows_raw.jsonl")}
    groups = json.loads((args.src / "groups.json").read_text(encoding="utf-8"))
    r37 = {r["id"]: r for c in ("datumo", "dc238") for r in lines(args.topk37 / f"rows_{c}.jsonl")}
    ids = [str(v) for v in z["ids"]]
    hkey = lambda i: hashlib.sha256(i.encode()).hexdigest()
    pick = lambda pred, corpus=None: sorted((i for i in ids if pred(rows[i]) and (corpus is None or rows[i]["corpus"] == corpus)), key=hkey)
    strata = [
        ("339-a-datumo", "339 (a) no IoU>=0.50 box | Datumo", lambda r: groups[r["id"]]["group"] == GROUP_NONE and r["state"] == "a", "datumo"),
        ("339-a-dc238", "339 (a) no IoU>=0.50 box | DC238", lambda r: groups[r["id"]]["group"] == GROUP_NONE and r["state"] == "a", "dc238"),
        ("339-b-many", "339 (b) gate fail, IoU>=0.50 boxes >= 21", lambda r: groups[r["id"]]["group"] == GROUP_NONE and r["state"] == "b" and r["iou50"]["n"] >= 21, None),
        ("339-b-few", "339 (b) gate fail, IoU>=0.50 boxes <= 5", lambda r: groups[r["id"]]["group"] == GROUP_NONE and r["state"] == "b" and r["iou50"]["n"] <= 5, None),
        ("132-compare", "132 compare: glucose candidate at list 2-5", lambda r: groups[r["id"]]["group"] == GROUP_OUT, None),
        ("82-c-compare", "82 compare: top1 on band, gate pass", lambda r: groups[r["id"]]["group"] == GROUP_ON and r["state"] == "c", None),
        ("82-b-compare", "82 compare: top1 on band, score < 0.25", lambda r: groups[r["id"]]["group"] == GROUP_ON and r["state"] == "b", None),
    ]
    assert len(strata) <= 8
    man = []
    f_big, f_mid, f_small = font(20), font(15), font(13)
    for n, (tag, title, pred, corpus) in enumerate(strata, 1):
        cand = pick(pred, corpus)
        if not cand:
            man.append(dict(tag=tag, title=title, id=None, note="층에 사진이 없다"))
            continue
        i = cand[0]
        k = ids.index(i)
        r, g = rows[i], groups[i]
        heat, size = z["heat"][k], z["size"][k]
        lb = dict(r=float(z["r"][k]), dx=float(z["dx"][k]), dy=float(z["dy"][k]))
        hb = [float(v) for v in z["hb"][k]]
        G = heat.shape[0]
        mp = cell_maps(heat, size, lb, hb)
        # 단언문 — 그림에 쓰는 값은 저장 행과 같아야 한다
        gx, gy = r["global_best"]["cell"]
        assert float(heat[gy, gx]) == r["global_best"]["score"], i
        has_best = r["iou50"]["best_cell"] is not None
        if has_best:
            bx, by = r["iou50"]["best_cell"]
            assert float(heat[by, bx]) == r["iou50"]["best_score"] and float(mp["iou4"][by, bx]) >= IOU50, i
        t5 = top5(heat, G)
        assert [list(c) for c in t5] == [list(c["cell"]) for c in r37[i]["cands"]], ("상위 5 목록이 37차와 다르다", i)
        path = str(sw.DATUMO / "extracted" / "TILDE" / f"{i}.jpg") if r["corpus"] == "datumo" else str(sw.DC_IMG / f"{i}.jpg")
        arr, _meta = sw.load_display(path)
        H, W = arr.shape[:2]
        assert [H, W] == r["disp"], (H, W, r["disp"])
        x416, r_, dx_, dy_ = frame_tensor(arr)                                   # 실제 416 입력(모델이 보는 것)
        assert (float(r_), float(dx_), float(dy_)) == (lb["r"], lb["dx"], lb["dy"]), (i, r_, dx_, dy_, lb)
        cellbox = lambda xi, yi: [float(mp["X0"][yi, xi]), float(mp["Y0"][yi, xi]), float(mp["X1"][yi, xi]), float(mp["Y1"][yi, xi])]
        # ── [A] 원본(주석 없음)·[B] 주석 원본 ──
        A = Image.fromarray(arr).convert("RGB")
        s = min(380 / W, 560 / H)
        A = A.resize((max(1, round(W * s)), max(1, round(H * s))), Image.LANCZOS)
        B = A.copy()
        d = ImageDraw.Draw(B)
        box = lambda X0, Y0, X1, Y1, col, w: d.rectangle([X0 * s, Y0 * s, X1 * s, Y1 * s], outline=col, width=w)
        box(*hb, CYAN, 3)
        for xi, yi in t5:
            box(*cellbox(xi, yi), WHITE, 1)
        box(*cellbox(gx, gy), RED, 3)
        if has_best:
            box(*cellbox(bx, by), GREEN, 3)
        # ── [C] 실제 416 입력(주석 없음) ──
        Cim = Image.fromarray(np.clip(np.round(x416[0].numpy() * 255.0), 0, 255).astype(np.uint8)).convert("RGB")
        assert Cim.size == (416, 416), Cim.size
        # ── [D] 열지도(5배) — cv2 는 BGR 이라 PIL 에 붙이기 전에 RGB 로 돌린다 ──
        hm = cv2.applyColorMap((np.clip(heat.astype(np.float64), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        hm = cv2.cvtColor(cv2.resize(hm, (G * 5, G * 5), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB)
        D = Image.fromarray(hm)
        di = ImageDraw.Draw(D)
        k5 = lb["r"] / 8 * 5
        di.rectangle([hb[0] * k5 - lb["dx"] / 8 * 5, hb[1] * k5 - lb["dy"] / 8 * 5, hb[2] * k5 - lb["dx"] / 8 * 5, hb[3] * k5 - lb["dy"] / 8 * 5], outline=CYAN, width=2)
        di.rectangle([gx * 5, gy * 5, gx * 5 + 4, gy * 5 + 4], outline=RED, width=2)
        if has_best:
            di.rectangle([bx * 5, by * 5, bx * 5 + 4, by * 5 + 4], outline=GREEN, width=2)
        # ── 후보 크롭 ──
        crops, recs = [], []
        for j, (xi, yi) in enumerate(t5):
            im, cs = crop_img(arr, cellbox(xi, yi))
            assert cs == r37[i]["cands"][j]["crop_sha256"], ("상위 5 크롭 SHA 가 37차와 다르다", i, j)
            gate = bool(r37[i]["cands"][j]["gate_pass"])
            crops.append((im, RED if j == 0 else WHITE, f"list {j + 1}  s={heat[yi, xi]:.4f} IoU={mp['iou4'][yi, xi]:.2f} gate={'T' if gate else 'F'}"))
            recs.append(dict(kind="list", pos=j + 1, cell=[xi, yi], orig_box=[round(v, 2) for v in cellbox(xi, yi)], score=float(heat[yi, xi]), iou=float(mp["iou4"][yi, xi]),
                             gate=gate, crop_sha256=cs, crop_ok=cs is not None))
        if has_best and [bx, by] not in [list(c) for c in t5]:
            im, cs = crop_img(arr, cellbox(bx, by))
            crops.append((im, GREEN, "best IoU>=0.5 box, not in list" + chr(10) + f"s={heat[by, bx]:.6f} rank={r['iou50']['best_rank']} area={r['iou50']['fraction']:.4f}"))
            recs.append(dict(kind="best_iou50_not_in_list", cell=[bx, by], orig_box=[round(v, 2) for v in cellbox(bx, by)], score=float(heat[by, bx]), iou=float(mp["iou4"][by, bx]),
                             rank=int(r["iou50"]["best_rank"]), gate=bool(r["iou50"]["gate"]), crop_sha256=cs, crop_ok=cs is not None))
        im, cs = crop_img(arr, hb)
        crops.append((im, CYAN, "human band crop (reference)"))
        recs.append(dict(kind="human_band_reference", orig_box=[round(v, 2) for v in hb], crop_sha256=cs, crop_ok=cs is not None))
        # ── 판 조립 ──
        tx = A.width + B.width + 416 + 260 + 600 + 70
        tw = max(tx, 20 + len(crops) * (CW * Z + 8))
        canvas = Image.new("RGB", (tw, TOP + 560 + 24 + CH * Z + 61), (24, 24, 24))
        dc_ = ImageDraw.Draw(canvas)
        dc_.text((12, 10), f"47 p{n}  {title}", fill=WHITE, font=f_big)
        dc_.text((12, 36), f"first in stratum by sha256(id); stratum n={len(cand)} | source: {args.src.name}", fill=GREY, font=f_small)
        xa, y0 = 10, TOP
        canvas.paste(A, (xa, y0))
        xb = xa + A.width + 8
        canvas.paste(B, (xb, y0))
        xc = xb + B.width + 8
        canvas.paste(Cim, (xc, y0))
        xd = xc + 416 + 16
        canvas.paste(D, (xd, y0))
        for px, lab in ((xa, "A original (no annotation)"), (xb, "B annotated: cyan band / red top1 / green best IoU>=0.5 / white list"), (xc, "C actual 416 input (no annotation)"), (xd, "D heatmap 52x52 x5")):
            dc_.text((px, y0 - 18), lab, fill=GREY, font=f_small)
        b, io = r["band_cells"], r["iou50"]
        txt = [f"id: {i[-58:]}", f"corpus: {r['corpus']}   gt: {g['gt']}   top1 outcome: {g['outcome']}", f"REF group: {GROUP_ASCII[g['group']]}",
               f"state: {r['state']}" + (f"  ({B_ASCII[r['b_reason']]})" if r["b_reason"] else "") + (f"  kind: {C_ASCII[r['c']['kind']]}" if r["c"] else ""),
               "", f"gate: score >= {GATE_SCORE} and area >= {GATE_AREA}",
               f"global best  score {r['global_best']['score']:.4f}  cell {(gx, gy)}  IoU {r['global_best']['iou']}  area {r['global_best']['fraction']:.4f}  gate {r['global_best']['gate']}",
               f"top-5 list  scores " + " ".join(f"{heat[yi, xi]:.4f}" for xi, yi in t5) + "  IoU " + " ".join(f"{mp['iou4'][yi, xi]:.2f}" for xi, yi in t5),
               "", f"cells inside band: {b['n']}   best score {'none' if b['best_score'] is None else format(b['best_score'], '.6f')}  rank {b['best_rank']}  IoU {b['best_iou']}",
               "", f"cells with IoU>=0.50 box (anywhere): {io['n']}   passing gate: {io['n_gate']}"]
        txt += ([f"best of them  score {io['best_score']:.6f}  rank {io['best_rank']}  cell {tuple(io['best_cell'])}  area {io['fraction']:.4f}",
                 f"              score>=0.25 {io['score_pass']}  area>=0.02 {io['area_pass']}  (aux) box contains band {io['box_contains_band']}"] if has_best else ["best of them: none"])
        txt += ["", f"input416 tensor sha256: {tsha(x416.numpy())[:16]}", f"letterbox r={lb['r']} dx={lb['dx']} dy={lb['dy']}  disp {r['disp']}"]
        for j, t in enumerate(txt):
            dc_.text((xd + 260 + 16, y0 + j * 24), t, fill=(GREY if j >= len(txt) - 2 else WHITE), font=f_mid)
        yc = y0 + 560 + 24
        dc_.text((xa, yc - 20), "candidate crops (crop_loader_path 144x96, x2): list 1-5 | best IoU>=0.5 box if not in list | human band reference", fill=GREY, font=f_small)
        for j, (im, col, lab) in enumerate(crops):
            px = xa + j * (CW * Z + 8)
            dc_.rectangle([px - 2, yc - 2, px + CW * Z + 1, yc + CH * Z + 1], outline=col, width=2)
            if im is not None:
                canvas.paste(im, (px, yc))
            for q, line in enumerate(lab.split(chr(10))):
                dc_.text((px, yc + CH * Z + 6 + q * 17), line, fill=WHITE, font=f_small)
        png = out / f"p{n}_{tag}.png"
        canvas.save(png)
        man.append(dict(panel=png.name, tag=tag, title=title, id=i, corpus=r["corpus"], group=g["group"], state=r["state"], b_reason=r["b_reason"],
                        c_kind=r["c"]["kind"] if r["c"] else None, global_best=r["global_best"], band_cells=b, iou50=io,
                        top5_cells=[list(c) for c in t5], top5_scores=[float(heat[yi, xi]) for xi, yi in t5], crops=recs,
                        input416_sha256=tsha(x416.numpy()), letterbox=lb, png_sha256=sha_file(png), n_in_stratum=len(cand)))
        print(f"p{n} {tag} {i} {r['state']} | stratum {len(cand)} | crops {len(crops)}", flush=True)
    (out / "manifest.json").write_text(json.dumps(dict(source=str(args.src), rule="층마다 sha256(id) 순서 첫 1장(a 층은 코퍼스별 1장)", panels=man), ensure_ascii=False, indent=2), encoding="utf-8")
    print("panels", len([m for m in man if m.get("id")]), "| manifest", sha_file(out / "manifest.json")[:16])


if __name__ == "__main__":
    main()
