"""79차 검수판 (카드 AC#4 — 71차 204/119/158 및 짝 결과 대표 사례, 최대 6장, 실제 모델 입력과 판독문, GLM 은 열지 않는다).
선정: 71차 사전 고정 3장(204·119·158) + 대표 3장 — 사람 넓은 입력 짝 가운데 정답 획득(B20K 오답→G20K 정답, G 확신 내림차순 1장)·
정답 상실(B20K 정답→G20K 오답, B 확신 내림차순 1장)·실경로 Datumo 양성에서 B20K 확정 정답이 아니던 것이 G20K 확정 정답이 된 장면(id 오름차순 1장; 없으면 정답 상실 1장 더).
판 구성: 머리글(id·정답·사람 넓은 크롭 B20K/G20K 판독문·확신도·실경로 C 크롭 판독·계층) → 실제 모델 입력(사람 넓은 256×160) 3배 |
G20K 보조 획 헤드 확률(진단) 3배 → (실경로 대표 장면) C 검출 상자의 넓은 입력 3배 | G20K 확률 3배.
산출: _diag/wide_vertical_regions79_20261129/eval/panels/ — {k}_{category}_{id}.png·manifest.json (연기 panels_smoke/, 1장)
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u make_panels79.py [--smoke]
"""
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
import eval_wide_glyph_72 as e72
from candidate_paths_smoke import set_deterministic
from wide_regions79 import RegionReader

D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
E72 = D72 / "eval"
D79 = HERE / "_diag" / "wide_vertical_regions79_20261129"
E79 = D79 / "eval"
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
sha = e72.sha_file
PREFIXED = [("prefixed_71", "glucose_batch2/2503"), ("prefixed_71", "glucose_batch1/1050"), ("prefixed_71", "glucose_batch1/1066")]


def to_u8(c):
    return np.clip(np.round((np.asarray(c, np.float32) + 0.5) * 255.0), 0, 255).astype(np.uint8)


def up(u8, k):
    return cv2.resize(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (u8.shape[1] * k, u8.shape[0] * k), interpolation=cv2.INTER_NEAREST)


def prob_tile(p, k, hw):
    """보조 획 헤드 확률(20×32) → 입력 타일과 같은 크기(256×160 의 k배)의 색 타일(JET, 최근접). 진단용 파생 그림 — 입력 픽셀 동치 검사 대상이 아니다."""
    u8 = np.clip(np.round(p * 255.0), 0, 255).astype(np.uint8)
    jet = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    return cv2.resize(jet, (hw[1] * k, hw[0] * k), interpolation=cv2.INTER_NEAREST)


def header(lines, w, h=26):
    img = np.full((h * len(lines) + 8, w, 3), 30, np.uint8)
    for n, s in enumerate(lines):
        cv2.putText(img, s, (8, 20 + n * h), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    src = E79 if not args.smoke else D79 / "eval_smoke"
    pan = src / ("panels_smoke" if args.smoke else "panels")
    if pan.exists() and any(pan.iterdir()):
        raise SystemExit(f"{pan.name}/ 에 파일이 이미 있다 — 덮어쓰지 않는다.")
    res = J(src / ("reader79_smoke.json" if args.smoke else "reader79.json"))
    assert res["gate"]["passed"] is True
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = RegionReader().to(dev).eval()
    m.load_state_dict(torch.load(D79 / "ckpt" / "RDR_G_20000.pt", map_location=dev)["state"])
    hum_b = {x["id"]: x for x in jsonl(E72 / "human_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000}
    hum_g = {x["id"]: x for x in jsonl(src / "human_rows79.jsonl") if x["arm"] == "G_20000"}
    real_b = {x["id"]: x for x in jsonl(E72 / "rows_real72_B_20000.jsonl")}
    real_g = {x["id"]: x for x in jsonl(src / "rows_real79_G_20000.jsonl")}
    hz = np.load(E72 / "human553_wide.npz")
    hpos = {str(s): k for k, s in enumerate(hz["id"])}
    rz = np.load(E72 / "real_wide_crops.npz")
    rpos = {str(s): k for k, s in enumerate(rz["id"])}
    gains = sorted((i for i in hum_g if hum_b[i]["text"] != hum_b[i]["gt"] and hum_g[i]["text"] == hum_g[i]["gt"]), key=lambda i: (-hum_g[i]["conf"], i))
    losses = sorted((i for i in hum_g if hum_b[i]["text"] == hum_b[i]["gt"] and hum_g[i]["text"] != hum_g[i]["gt"]), key=lambda i: (-hum_b[i]["conf"], i))
    real_gain = sorted(i for i in real_g if i in real_b and real_g[i]["corpus"] == "datumo" and real_g[i]["positive"]
                       and real_b[i]["outcome"] != "correct" and real_g[i]["outcome"] == "correct")
    sel = [("prefixed_71_204", PREFIXED[0][1]), ("prefixed_71_119", PREFIXED[1][1]), ("prefixed_71_158", PREFIXED[2][1])]
    sel += [("human_gain_B_wrong_G_correct", gains[0])] if gains else []
    sel += [("human_loss_B_correct_G_wrong", losses[0])] if losses else []
    sel += [("realpath_datumo_gain", real_gain[0])] if real_gain else ([("human_loss_B_correct_G_wrong", losses[1])] if len(losses) > 1 else [])
    sel = [s for s in sel if s[1] in hpos and s[1] in hum_g][:6]
    if args.smoke:
        sel = (sel[:1] or [("smoke_any", next(iter(hum_g)))])
    pan.mkdir(parents=True, exist_ok=True)
    man = []
    W = 768 * 2 + 8
    for n, (cat, i) in enumerate(sel, 1):
        crop = np.ascontiguousarray(hz["crops"][hpos[i]], np.float32)
        with torch.no_grad():
            x = torch.from_numpy(crop).to(dev).reshape(1, 1, 160, 256)
            prob = torch.sigmoid(m.aux(m.features(x))).squeeze().cpu().numpy()
        big, pt = up(to_u8(crop), 3), prob_tile(prob, 3, (160, 256))
        checks = dict(png_roundtrip_identical=None, input_tile_pixel_identical=bool(np.array_equal(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)[::3, ::3], to_u8(crop))), tile_shapes_equal=None)
        parts, extra = [], None
        if cat == "realpath_datomu_gain":
            rc = np.ascontiguousarray(rz["crops"][rpos[i]], np.float32)
            with torch.no_grad():
                prob2 = torch.sigmoid(m.aux(m.features(torch.from_numpy(rc).to(dev).reshape(1, 1, 160, 256)))).squeeze().cpu().numpy()
            rbig, rpt = up(to_u8(rc), 3), prob_tile(prob2, 3, (160, 256))
            checks["realpath_input_tile_pixel_identical"] = bool(np.array_equal(cv2.cvtColor(rbig, cv2.COLOR_BGR2GRAY)[::3, ::3], to_u8(rc)))
            extra = (rbig, rpt, rc)
        rb, rg, gb, gg = hum_b[i], hum_g[i], real_b.get(i), real_g.get(i)
        rl = f"human wide crop: B20K '{rb['text']}' {rb['conf']:.3f} -> G20K '{rg['text']}' {rg['conf']:.3f}"
        cl = f"real path (stored C detector box): B20K '{gb['text']}' {gb['conf']:.3f} [{gb['stage']}/{gb['outcome']}] -> G20K '{gg['text']}' {gg['conf']:.3f} [{gg['stage']}/{gg['outcome']}]" if gb and gg else "real path: no stored row"
        parts = [header([f"{n}/{len(sel)} [{cat}] {i}  GT {rg['gt']}  corpus {rg['corpus']}  B20K = 72차 full-height mean | G20K = 79차 4 vertical regions",
                         rl, cl + "  |  right tile = G20K aux stroke-head probability (diagnostic)"], W), np.hstack([big, np.full((big.shape[0], 8, 3), 60, np.uint8), pt])]
        if extra is not None:
            parts += [header(["C detector-box wide input (real path) | G20K aux probability"], W), np.hstack([extra[0], np.full((extra[0].shape[0], 8, 3), 60, np.uint8), extra[1]])]
        checks["tile_shapes_equal"] = big.shape == pt.shape
        h = sum(p.shape[0] for p in parts) + 6 * (len(parts) - 1)
        img = np.full((h, W, 3), 60, np.uint8)
        y = 0
        for p in parts:
            img[y:y + p.shape[0]] = p
            y += p.shape[0] + 6
        png = pan / f"{n}_{cat}_{i.replace('/', '__')}.png"
        assert cv2.imwrite(str(png), img), png
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        checks["png_roundtrip_identical"] = bool(np.array_equal(back, img))
        man.append(dict(k=n, i=i, category=cat, gt=rg["gt"], corpus=rg["corpus"], human_wide=dict(B20K=dict(text=rb["text"], conf=rb["conf"]), G20K=dict(text=rg["text"], conf=rg["conf"])),
                       c_crop=(dict(B20K=dict(text=gb["text"], conf=gb["conf"], stage=gb["stage"], outcome=gb["outcome"], detector_score=gb["detector_score"], detector_fraction=gb["detector_fraction"]),
                                   G20K=dict(text=gg["text"], conf=gg["conf"], stage=gg["stage"], outcome=gg["outcome"])) if gb and gg else None),
                       crop_sha256_256=hashlib.sha256(np.ascontiguousarray(crop, np.float32).tobytes()).hexdigest(), aux_prob_shape=list(prob.shape), aux_prob_max=round(float(prob.max()), 4),
                       file=png.name, width=int(img.shape[1]), height=int(img.shape[0]), sha256=sha(png), checks=checks))
        print(f"  {n}/{len(sel)} [{cat}] {i} GT {rg['gt']}: B20K '{rb['text']}' {rb['conf']:.2f} -> G20K '{rg['text']}' {rg['conf']:.2f} | real {gg['outcome'] if gg else '-'} | 검사 {checks}", flush=True)
    mres = dict(rule="71차 사전 고정 3장(204·119·158) + 사람 넓은 입력 정답 획득 1·상실 1·실경로 Datumo 확정 정답 획득 1(id 오름차순), 최대 6장",
                n=len(man), rows=man, selection=dict(gains_n=len(gains), losses_n=len(losses), realpath_gain_n=len(real_gain)),
                layout="머리글 → 사람 넓은 입력 256×160 3배 | G20K 보조 획 헤드 확률 3배 → (실경로 장면) C 검출 상자 넓은 입력 3배 | 확률 3배",
                all_checks_ok=bool(man) and all(r["checks"]["png_roundtrip_identical"] and r["checks"]["input_tile_pixel_identical"] and r["checks"]["tile_shapes_equal"] for r in man),
                hash_bindings=dict(script_sha256=sha(Path(__file__)), reader79_json=sha(src / ("reader79_smoke.json" if args.smoke else "reader79.json")), human553_wide_npz=sha(E72 / "human553_wide.npz"),
                                   real_wide_crops_npz=sha(E72 / "real_wide_crops.npz"), RDR_G_20000=sha(D79 / "ckpt" / "RDR_G_20000.pt"), wide_regions79=sha(HERE / "wide_regions79.py")),
                seconds=round(time.perf_counter() - T0, 1))
    (pan / "manifest.json").write_text(json.dumps(mres, ensure_ascii=False, indent=2), encoding="utf-8")
    print("판", len(man), "장 · 자동 검사 전부", mres["all_checks_ok"], "| manifest", sha(pan / "manifest.json")[:16], f"{mres['seconds']}s")
    raise SystemExit(0 if mres["all_checks_ok"] else 3)


if __name__ == "__main__":
    main()
