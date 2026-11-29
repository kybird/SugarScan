"""75차 실촬 194·211 — 기존 저장 행과 원본 사진을 별도 폴더에 남긴다 (카드 AC#2, 2026-11-29). 픽셀 변경 0·재추론 0·학습 0.
하는 일: ①저장 행 모음(사람 넓은 크롭·C 검출 상자 크롭의 72차 B20K·74차 B384up/R 판독문·확신도·계층) ②원본 사진 바이트 그대로 복사(SHA 대조)
③리더가 실제로 본 저장 입력 텐서(256·384)의 8비트 뷰 PNG ④수치 프로파일(열별 배경 휘도의 95백분위수 — 눈검 대용 수치일 뿐 원인 판정 아님).
합성 짝 집계와 섞지 않는다. 실촬 194 의 오독 원인을 입증한다고 보고하지 않는다.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u real_cases75.py
출력 _diag/shadow_effect75_20261129/real194_211/ — real_cases75.json·사진 복사·*_input256.png·*_input384.png
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import score_w_real as sw

ROOT75 = HERE / "_diag" / "shadow_effect75_20261129"
E72 = HERE / "_diag" / "wide_lcd_glyph72_20261128" / "eval"
D74 = HERE / "_diag" / "wide_lcd_resolution74_20261128"
E74 = D74 / "eval"
ORACLE = HERE / "_diag" / "oracle_split_20261124" / "rows_oracle.jsonl"
OUT = ROOT75 / "real194_211"
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()


def to_u8(c):
    return np.clip(np.round((np.asarray(c, np.float32) + 0.5) * 255.0), 0, 255).astype(np.uint8)


def profile(u8, y0, y1, bx0, bx1):
    """밴드 내부(열 bx0:bx1 — 밴드 상자의 가로 범위에서 양 끝 8% 를 뗀 부분, 행 y0:y1)의 열별 휘도 프로파일.
    밝은 배경(어두운 숫자) 액정에서는 95백분위수가 배경 수준이라 그림자·음영은 국소 골로 나타나고, 어두운 배경(흰 숫자) 에서는 5백분위수가 배경 수준이라
    밝아진 곳이 국소 봉우리로 나타난다. 둘 다 남긴다. 골/봉우리 = 기준(중앙값) 대비 2% 이상인 연속 열 구간.
    그림자·조명 불균일·음영을 가르지 못한다 — 원인 판정이 아니다."""
    band = u8[y0:y1, bx0:bx1].astype(np.float64)
    p95, p5 = np.percentile(band, 95, axis=0), np.percentile(band, 5, axis=0)
    bright_frac = float((band > (np.percentile(band, 5) + np.percentile(band, 95)) / 2).mean())
    width = max(1, bx1 - bx0)

    def segs(prof, base, away):
        flag = away(prof, base)
        out, x = [], 0
        while x < len(flag):
            if flag[x]:
                x2 = x
                while x2 + 1 < len(flag) and flag[x2 + 1]:
                    x2 += 1
                seg = prof[x:x2 + 1]
                ext = float((seg.min() if base > 0 and seg.min() < base else seg.max()) - base) / base
                out.append(dict(x_start_frac_of_band=round(x / width, 3), x_end_frac_of_band=round((x2 + 1) / width, 3), width_px=int(x2 + 1 - x),
                                depth_frac=round(abs(ext), 4), level=round(float(seg.min() if ext < 0 else seg.max()), 1)))
                x = x2 + 1
            else:
                x += 1
        return out
    b95, b5 = float(np.median(p95)), float(np.median(p5))
    return dict(band_rows=[int(y0), int(y1)], band_cols_interior=[int(bx0), int(bx1)], crop_wh=[int(u8.shape[1]), int(u8.shape[0])],
                bright_background_fraction=round(bright_frac, 4), bright_background=bool(bright_frac > 0.5),
                background_p95_median=round(b95, 1), dark_p95_dips=segs(p95, b95, lambda v, base: v < base * 0.98),
                background_p5_median=round(b5, 1), bright_p5_rises=segs(p5, b5, lambda v, base: v > base * 1.02),
                note="열별 95/5백분위수 프로파일의 국소 골·봉우리(2% 문턱) — 그림자·조명·음영이 섞인다. 원인 판정이 아니다")


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} 이 이미 있다 — 덮어쓰지 않는다.")
    r74 = J(E74 / "reader74.json")
    ids = {i: v["gt"] for i, v in r74["prefixed_cases"].items() if v["gt"] in ("194", "211")}
    assert sorted(ids.values()) == ["194", "211"], ids
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _i, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing
    by_id = {p["id"]: p for p in photos}
    orc = {x["id"]: x for x in jsonl(ORACLE) if x.get("id") in ids}
    h72 = {x["id"]: x for x in jsonl(E72 / "human_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000}
    h74 = {}
    for x in jsonl(E74 / "human_rows74.jsonl"):
        if x["id"] in ids:
            h74.setdefault(x["id"], {})[x["arm"]] = x
    real = {ak: {x["id"]: x for x in jsonl(E74 / f"rows_real74_{ak}.jsonl") if x["id"] in ids} for ak in ("B384up", "R_5000", "R_10000", "R_20000")}
    real72 = {x["id"]: x for x in jsonl(E72 / "rows_real72_B_20000.jsonl") if x["id"] in ids}
    hz, hz74 = np.load(E72 / "human553_wide.npz"), np.load(E74 / "human553_wide74.npz")
    c72, c384 = hz["crops"], hz74["crops"]                                     # NpzFile 멤버는 1회만 읽는다
    p256 = {str(s): j for j, s in enumerate(hz["id"])}
    p384 = {str(s): j for j, s in enumerate(hz74["id"])}
    OUT.mkdir(parents=True)
    rows = []
    for i, gt in sorted(ids.items(), key=lambda kv: kv[1]):
        src = Path(by_id[i]["path"])
        safe = i.replace("/", "__")
        dst = OUT / f"{safe}{src.suffix.lower()}"
        shutil.copyfile(src, dst)
        raw = cv2.imread(str(dst), cv2.IMREAD_UNCHANGED)
        bb = orc[i]["verify"]["band_box"]
        rec = dict(id=i, gt=gt, corpus=orc[i]["corpus"], digit_n=orc[i]["digit_n"], band_box_display=bb, disp_wh=[orc[i]["disp_w"], orc[i]["disp_h"]],
                   photo=dict(source=str(src), copy=dst.name, sha256=sha(dst), copy_identical=bool(sha(dst) == sha(src)), file_shape=list(raw.shape) if raw is not None else None, bytes=dst.stat().st_size),
                   stored_rows=dict(
                       human_wide_256_B20K={k: h72[i][k] for k in ("text", "conf")},
                       human_wide_384={arm: {k: h74[i][arm][k] for k in ("text", "conf")} for arm in ("B384up", "R_5000", "R_10000", "R_20000")},
                       c_crop_256_B20K={k: real72[i][k] for k in ("text", "conf", "stage", "outcome", "detector_score", "detector_fraction")},
                       c_crop_384={arm: {k: real[arm][i][k] for k in ("text", "conf", "stage", "outcome")} for arm in ("B384up", "R_5000", "R_10000", "R_20000")}),
                   reader_inputs={}, numeric_profile={})
        for name, crop, rng, tag in (("256", c72[p256[i]], [int(v) for v in hz["rng"][p256[i]]], "input256"), ("384", c384[p384[i]], [int(v) for v in hz74["rng"][p384[i]]], "input384")):
            tsha = sha_bytes(np.ascontiguousarray(crop, np.float32).tobytes())
            want = str(hz["crop_sha"][p256[i]]) if name == "256" else str(hz74["crop_sha256_384"][p384[i]])
            png = OUT / f"{safe}_{tag}.png"
            u8 = to_u8(crop)
            assert cv2.imwrite(str(png), u8), png
            back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
            PX0, PY0, PX1, PY1 = rng
            sy = crop.shape[0] / (PY1 - PY0)
            y0, y1 = int(round((max(PY0, bb[1]) - PY0) * sy)), int(round((min(PY1, bb[3]) - PY0) * sy))     # 밴드 상자(표시 좌표)를 크롭 범위로 잘라 입력 행으로
            assert y1 - y0 >= 4, (i, name, y0, y1, rng, bb)
            sx = crop.shape[1] / (PX1 - PX0)
            fx0, fx1 = (max(PX0, bb[0]) - PX0) * sx, (min(PX1, bb[2]) - PX0) * sx
            bx0, bx1 = int(round(fx0 + 0.08 * (fx1 - fx0))), int(round(fx1 - 0.08 * (fx1 - fx0)))     # 밴드 가로 범위의 안쪽 84%
            assert bx1 - bx0 >= 8, (i, name, bx0, bx1)
            rec["reader_inputs"][name] = dict(tensor_sha256=tsha, stored_sha_matches=bool(tsha == want), rng=rng, shape=list(crop.shape), png=png.name, png_sha256=sha(png),
                                               png_roundtrip_identical=bool(np.array_equal(back, u8)), view="저장 입력 텐서의 8비트 반올림 뷰(변경 없음)")
            rec["numeric_profile"][name] = profile(u8, y0, y1, bx0, bx1)
        rows.append(rec)
        print(f"  {i} gt {gt}: 사진 복사 동치 {rec['photo']['copy_identical']} | 입력 256 {rec['reader_inputs']['256']['stored_sha_matches']} 384 {rec['reader_inputs']['384']['stored_sha_matches']} | "
              f"사람 넓은 크롭 B20K '{h72[i]['text']}' R20K '{h74[i]['R_20000']['text']}' | 프로파일256 골 {rec['numeric_profile']['256']['dark_p95_dips']} 봉우리 {rec['numeric_profile']['256']['bright_p5_rises']}", flush=True)
    res = dict(scope="75차 실촬 194·211 저장 행·사진 정리 — 픽셀 변경 0·재추론 0. 합성 짝 집계와 섞지 않는다", rows=rows,
               not_claimed=["실촬 194 의 오독(384 모델 '154') 원인을 그림자로 확정하지 않는다 — 75차는 합성 그림자의 민감도 측정이다",
                            "수치 프로파일은 열별 95백분위수의 국소 골일 뿐 그림자·조명·음영을 가르지 못한다", "사진·라벨·저장 행은 바꾸지 않았다(복사·뷰만)"],
               hash_bindings=dict(script_sha256=sha(Path(__file__)), reader74_json=sha(E74 / "reader74.json"), human_rows72=sha(E72 / "human_rows72.jsonl"), human_rows74=sha(E74 / "human_rows74.jsonl"),
                                  human553_wide_npz=sha(E72 / "human553_wide.npz"), human553_wide74_npz=sha(E74 / "human553_wide74.npz"), rows_oracle=sha(ORACLE),
                                  rows_real72_B_20000=sha(E72 / "rows_real72_B_20000.jsonl"), **{f"rows_real74_{ak}": sha(E74 / f"rows_real74_{ak}.jsonl") for ak in real}),
               seconds=round(time.perf_counter() - T0, 1))
    (OUT / "real_cases75.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    ok = all(r["photo"]["copy_identical"] and all(v["stored_sha_matches"] and v["png_roundtrip_identical"] for v in r["reader_inputs"].values()) for r in rows)
    print("실촬 2장 정리 · 검사", ok, "| real_cases75.json", sha(OUT / "real_cases75.json")[:16], f"{res['seconds']}s")
    raise SystemExit(0 if ok else 3)


if __name__ == "__main__":
    main()
