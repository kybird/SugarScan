"""80차 검수판 (카드 AC#4 — 전이 대표 근거, 최대 6장, 실제 모델 입력과 판독문, GLM 은 열지 않는다).
선정 규칙(정본 평가 전에 고정 — transitions80.json 저장 행 기준, 중복 장면은 먼저 나온 칸만):
  1 Datumo 실경로 새 오답(B10K 오답 아님 → G10K 확정 오답, G 확신 내림차순) · 2 Datumo 오답 해소(B10K 오답 → G10K 오답 아님, B 확신 내림차순) ·
  3 Datumo 새 정답(B10K 정답 아님 → G10K 확정 정답, G 확신 내림차순) · 4 DC238 새 오답(있으면) 없으면 Datumo 정답 상실(B 확신 내림차순) ·
  5 사람 위치 획득(B10K 오독 → G10K 정답, G 확신 내림차순) · 6 사람 위치 상실(B10K 정답 → G10K 오독, B 확신 내림차순). 비어 있는 칸은 뺀다.
판 구성: 머리글(id·정답·72차 B20K 저장 행·B10K/G10K 판독문·확신도·단계·G 오류 형태) → 실경로 C 검출 상자 넓은 입력 256×160 3배 →
(사람 위치 라벨이 있는 장면) 사람 위치 넓은 입력 256×160 3배. 입력 타일은 72차 저장 크롭과 픽셀 동치여야 한다.
산출: <eval 폴더>/panels/ — {k}_{category}_{id}.png·manifest.json. 연기는 eval_smoke/panels/.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u make_panels80.py [_diag/wide_regions_replication80_20261129/eval | …/eval_smoke]
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
sys.stdout.reconfigure(encoding="utf-8")
d = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else R / "_diag" / "wide_regions_replication80_20261129" / "eval"
E72 = R / "_diag" / "wide_lcd_glyph72_20261128" / "eval"
PAN = d / "panels"
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
RULE = ("1 Datumo 새 오답(G 확신 내림) · 2 Datumo 오답 해소(B 확신 내림) · 3 Datumo 새 정답(G 확신 내림) · 4 DC238 새 오답(없으면 Datumo 정답 상실, B 확신 내림) · "
        "5 사람 위치 획득(G 확신 내림) · 6 사람 위치 상실(B 확신 내림) — 빈 칸 제외, 중복 장면은 먼저 나온 칸만, 최대 6장")


def to_u8(c):
    return np.clip(np.round((np.asarray(c, np.float32) + 0.5) * 255.0), 0, 255).astype(np.uint8)


def up(u8, k):
    return cv2.resize(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (u8.shape[1] * k, u8.shape[0] * k), interpolation=cv2.INTER_NEAREST)


def header(lines, w, h=26):
    img = np.full((h * len(lines) + 8, w, 3), 30, np.uint8)
    for n, s in enumerate(lines):
        cv2.putText(img, s, (8, 20 + n * h), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def top(rows_, conf_key):
    """확신 내림차순·id 오름차순으로 첫 1장."""
    return sorted(rows_, key=lambda r: (-r[conf_key], r["id"]))[:1]


def select(T, hum_b, hum_g):
    """선정 규칙 그대로 — (분류, id) 목록. 비어 있는 칸은 건너뛰고 중복 장면은 먼저 나온 칸만 남긴다."""
    hg = sorted((i for i in hum_g if i in hum_b and hum_b[i]["text"] != hum_b[i]["gt"] and hum_g[i]["text"] == hum_g[i]["gt"]), key=lambda i: (-hum_g[i]["conf"], i))
    hl = sorted((i for i in hum_g if i in hum_b and hum_b[i]["text"] == hum_b[i]["gt"] and hum_g[i]["text"] != hum_g[i]["gt"]), key=lambda i: (-hum_b[i]["conf"], i))
    cd = T["dc238"]["new_confirmed_wrong"]
    cand = [("datumo_new_wrong", [r["id"] for r in top(T["datumo"]["new_confirmed_wrong"]["rows"], "G_conf")]),
            ("datumo_resolved_wrong", [r["id"] for r in top(T["datumo"]["resolved_wrong"]["rows"], "B_conf")]),
            ("datumo_new_correct", [r["id"] for r in top(T["datumo"]["new_confirmed_correct"]["rows"], "G_conf")]),
            (("dc238_new_wrong" if cd["n"] else "datumo_lost_correct"), [r["id"] for r in top(cd["rows"] if cd["n"] else T["datumo"]["lost_correct"]["rows"], "B_conf")]),
            ("human_gain", hg[:1]), ("human_loss", hl[:1])]
    out, seen = [], set()
    for cat, L in cand:
        for i in L:
            if i not in seen:
                out.append((cat, i))
                seen.add(i)
    return out[:6], dict(human_gains_n=len(hg), human_losses_n=len(hl))


def main():
    if PAN.exists() and any(PAN.iterdir()):
        raise SystemExit("panels/ 에 파일이 이미 있다 — 덮어쓰지 않는다.")
    from transitions80 import fine
    smoke = (d / "reader80_smoke.json").is_file() and not (d / "reader80.json").is_file()
    name = "reader80_smoke.json" if smoke else "reader80.json"
    res = J(d / name)
    assert res["gate"]["passed"] is True
    T = J(d / "transitions80.json")
    rb = {x["id"]: x for x in jsonl(d / "rows_real80_B.jsonl")}
    rg = {x["id"]: x for x in jsonl(d / "rows_real80_G.jsonl")}
    r72 = {x["id"]: x for x in jsonl(E72 / "rows_real72_B_20000.jsonl")}
    hb = {x["id"]: x for x in jsonl(d / "human_rows80.jsonl") if x["arm"] == "B"}
    hg = {x["id"]: x for x in jsonl(d / "human_rows80.jsonl") if x["arm"] == "G"}
    rz = np.load(E72 / "real_wide_crops.npz")
    rpos = {str(s): k for k, s in enumerate(rz["id"])}
    hz = np.load(E72 / "human553_wide.npz")
    hpos = {str(s): k for k, s in enumerate(hz["id"])}
    sel, counts = select(T, hb, hg)
    sel = [s for s in sel if s[1] in rpos]
    if smoke and not sel:
        sel = [("smoke_any", sorted(rg)[0])]
    PAN.mkdir(parents=True, exist_ok=True)
    W = 1400
    man = []
    for n, (cat, i) in enumerate(sel, 1):
        b, g, s72 = rb[i], rg[i], r72.get(i)
        rc = np.ascontiguousarray(rz["crops"][rpos[i]], np.float32)
        big = up(to_u8(rc), 3)
        checks = dict(png_roundtrip_identical=None, real_input_tile_pixel_identical=bool(np.array_equal(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)[::3, ::3], to_u8(rc))),
                      human_input_tile_pixel_identical=None)
        lines = [f"{n}/{len(sel)} [{cat}] {i}  GT {g['gt']}  corpus {g['corpus']}  | B10K = new-seed full-height mean | G10K = new-seed 4 vertical regions",
                 f"real path (stored C detector box): B10K '{b['text']}' {b['conf']:.3f} [{b['stage']}/{b['outcome']}] -> G10K '{g['text']}' {g['conf']:.3f} [{g['stage']}/{g['outcome']}]  G10K form: {fine(g['text'], g['gt'])}"]
        if s72:
            lines.append(f"72nd-round B20K stored row (old seed): '{s72['text']}' {s72['conf']:.3f} [{s72['stage']}/{s72['outcome']}]")
        hbig = None
        if i in hpos:
            hc = np.ascontiguousarray(hz["crops"][hpos[i]], np.float32)
            hbig = up(to_u8(hc), 3)
            checks["human_input_tile_pixel_identical"] = bool(np.array_equal(cv2.cvtColor(hbig, cv2.COLOR_BGR2GRAY)[::3, ::3], to_u8(hc)))
            lines.append(f"human position wide input: B10K '{hb[i]['text']}' {hb[i]['conf']:.3f} -> G10K '{hg[i]['text']}' {hg[i]['conf']:.3f}")
        parts = [(header(lines, W), None), (header(["real path input 256x160 x3 (left)"], W, h=20), None), (None, big)]
        if hbig is not None:
            parts += [(header(["human position input 256x160 x3 (left)"], W, h=20), None), (None, hbig)]
        tiles = []
        for hdr, tile in parts:
            if tile is None:
                tiles.append(hdr)
            else:
                canvas = np.full((tile.shape[0], W, 3), 60, np.uint8)
                canvas[:, :tile.shape[1]] = tile
                tiles.append(canvas)
        h = sum(t.shape[0] for t in tiles) + 6 * (len(tiles) - 1)
        img = np.full((h, W, 3), 60, np.uint8)
        y = 0
        for t in tiles:
            img[y:y + t.shape[0]] = t
            y += t.shape[0] + 6
        png = PAN / f"{n}_{cat}_{i.replace('/', '__')}.png"
        assert cv2.imwrite(str(png), img), png
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        checks["png_roundtrip_identical"] = bool(np.array_equal(back, img))
        man.append(dict(k=n, i=i, category=cat, gt=g["gt"], corpus=g["corpus"],
                        real_path=dict(B10K=dict(text=b["text"], conf=b["conf"], stage=b["stage"], outcome=b["outcome"]), G10K=dict(text=g["text"], conf=g["conf"], stage=g["stage"], outcome=g["outcome"]),
                                       G10K_form=fine(g["text"], g["gt"]), stored72_B20K=(dict(text=s72["text"], conf=s72["conf"], stage=s72["stage"], outcome=s72["outcome"]) if s72 else None)),
                        human_position=(dict(gt=hg[i]["gt"], B10K=dict(text=hb[i]["text"], conf=hb[i]["conf"]), G10K=dict(text=hg[i]["text"], conf=hg[i]["conf"])) if (i in hpos and i in hg and i in hb) else None),
                        real_crop_sha256_256=hashlib.sha256(rc.tobytes()).hexdigest(), file=png.name, width=int(img.shape[1]), height=int(img.shape[0]), sha256=sha(png), checks=checks))
        print(f"  {n}/{len(sel)} [{cat}] {i} GT {g['gt']}: real B10K '{b['text']}' {b['conf']:.2f} [{b['outcome']}] -> G10K '{g['text']}' {g['conf']:.2f} [{g['outcome']}]"
              f" | human B/G '{hb[i]['text']}'/'{hg[i]['text']}'" if i in hg else f"  {n}/{len(sel)} [{cat}] {i} GT {g['gt']}: real only", flush=True)
    need = ("png_roundtrip_identical", "real_input_tile_pixel_identical")
    mres = dict(rule=RULE, n=len(man), rows=man, selection=counts,
                layout="머리글 → 실경로 C 검출 상자 넓은 입력 256×160 3배 → (사람 위치 라벨이 있는 장면) 사람 위치 넓은 입력 256×160 3배",
                all_checks_ok=bool(man) and all(all(r["checks"][k] is True for k in need) and (r["checks"]["human_input_tile_pixel_identical"] is not False) for r in man),
                hash_bindings=dict(script_sha256=sha(Path(__file__)), reader80=sha(d / name), transitions80=sha(d / "transitions80.json"),
                                   real_wide_crops_npz=sha(E72 / "real_wide_crops.npz"), human553_wide_npz=sha(E72 / "human553_wide.npz"), transitions80_py=sha(R / "transitions80.py")),
                seconds=round(time.perf_counter() - T0, 1))
    (PAN / "manifest.json").write_text(json.dumps(mres, ensure_ascii=False, indent=2), encoding="utf-8")
    print("판", len(man), "장 · 자동 검사 전부", mres["all_checks_ok"], "| manifest", sha(PAN / "manifest.json")[:16], f"{mres['seconds']}s")
    raise SystemExit(0 if mres["all_checks_ok"] else 3)


if __name__ == "__main__":
    main()
