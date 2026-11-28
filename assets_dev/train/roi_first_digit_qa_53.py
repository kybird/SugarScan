"""53차 — 같은 22장 안에서 첫 자리가 실제 입력에 남아 있는지 판단하는 무학습 QA (2026-11-26).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 20:58 RESUMED(원문):
"53차 단일 축은 같은 22장 안에서 첫 자리가 실제 입력에 남아 있는지 판단하는 무학습 QA. 새 추론 없이 §52 정본과 §51의 저장된 Dart f32 실제
텐서를 써서, k11·12·14·19 및 같은 텐서에서 3자리 정답을 모두 맞춘 비교 2장으로 최대 6판을 생성한다. 비교 2장은 해당 군에서 k 오름차순 처음 두 장,
부족하면 있는 만큼. 각 판은 원본 무주석, A 실제 입력 144×96 픽셀 그대로(확대 표시는 nearest), 가능하면 §36 사람 지정 크롭을 기존 규약으로 복원해
해시 검증 후 포함한다. 사람 크롭 해시 계약 입증이 안 되면 판에서 빼고 이유를 명시한다. 주석/판독/정답/k는 별도 매니페스트에만 저장한다. 그림에는
무작위 토큰만, 샘플 배치 시드는 고정하고 매핑은 파일로 보관. 원본과 입력 해시를 기록한다. 13 거절/2 오답은 저장 raw 기준으로만 빈 출력·첫자리
누락·기타 오류·정답 저확신을 집계하고 육안 원인 분류는 리뷰어에게 넘긴다. 패딩·명암 변환·회전 보정·학습·재추론·앱·커밋·푸시 금지. §52 호출수
문구 정정과 정본 폴더를 최종 handoff 한 번에 제출한다."

하는 일(추론 0·모델 로드 0):
  1. 대상 — k11·k12·k14·k19(리뷰 지정: 같은 텐서·r5k 고유 전처리·사람 지정 크롭 세 경우 모두 정답의 첫 자리를 놓친 장) + 같은 텐서에서
     3자리 정답을 raw 로 모두 맞춘 장 가운데 k 오름차순 처음 두 장. 합쳐서 최대 6판.
  2. 팔 재료 — A 실제 입력은 §51 정본 work/tensors 의 Dart f32(파일 sha256 을 §51 rows 와 대조)를 역정규화((t+0.5)·255)해 144×96 uint8
     PNG 로 그대로 저장, 판에는 nearest ×4 로만 확대. 사람 지정 크롭은 21차 oracle_split_20261124/rows_oracle.jsonl 의 사람 밴드 상자를
     crop_loader_path 규약(±2px 여백·cv2.resize 144×96·/255−0.5)으로 복원해 저장 crop_sha(res.gt.crop_sha) 와 맞춘다(22차 자가 r5k 에
     넣기 전에 같은 검사를 하던 텐서다). 맞지 않는 장은 판에서 빼고 이유를 적는다.
  3. 판 — 그림에는 고정 시드의 무작위 토큰(16진수 8자)만. 주석·판독·정답·k·군·배치 순서는 manifest_sealed.json 에만, 토큰과 파일 해시만
     manifest_public.json 에 둔다. 패딩·명암 변환·회전 보정은 하지 않는다(원본 표시용 축소만).
  4. 집계 — §52 정본의 r5k 같은 텐서 팔이 정답이 아닌 15장(거절 13·오답 2)을 저장 raw 문자열만으로 빈 출력·첫 자리 누락·정답 저확신·
     기타 오류로 나눈다. 육안 원인 분류는 하지 않는다(리뷰어 몫).
사용(assets_dev/train, melotts python -B -u):
  roi_first_digit_qa_53.py --src51 _diag/roi51_b_20261126 --src52 _diag/roi52_20261126 --oracle21 _diag/oracle_split_20261124
      --oracle36 _diag/codex_audit_36_20261125 --real22 _diag/reader_budget_real_20261125 --out <새 폴더> [--seed 20261126]
"""
import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CROP_W, CROP_H = 144, 96
MISSING_K = (11, 12, 14, 19)          # 리뷰 지정 장
TOKEN_LEN = 8
CATS = ("blank", "first_digit_missing", "correct_low_confidence", "other_error")
CAT_KO = {"blank": "빈 출력", "first_digit_missing": "첫 자리 누락", "correct_low_confidence": "정답 저확신", "other_error": "기타 오류"}


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def tsha(c):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(c, dtype=np.float32)).tobytes()).hexdigest()


def category(raw, gt):
    """저장 raw 문자열과 정답만으로 — 기계 규칙. 사람이 보고 분류하지 않는다."""
    raw, g = ("" if raw is None else str(raw)), str(gt)
    if raw == "":
        return "blank", "empty"
    if raw == g:
        return "correct_low_confidence", "equal"
    if len(raw) < len(g) and g.endswith(raw):
        return "first_digit_missing", "proper_suffix"
    if len(raw) < len(g) and g.startswith(raw):
        return "other_error", "proper_prefix"
    return "other_error", "mismatch"


def to_u8(t):
    """모델 입력 텐서(/255−0.5)를 되돌린 uint8 — 모델이 본 144×96 픽셀 값 그대로."""
    return np.clip(np.rint((np.asarray(t, np.float64) + 0.5) * 255.0), 0, 255).astype(np.uint8)


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("src51", "src52", "oracle21", "oracle36", "real22", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261126, help="토큰·배치 순서 시드(고정)")
    args = ap.parse_args()
    for a in ("src51", "src52", "oracle21", "oracle36", "real22", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    (out / "panels" / "inputs").mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()

    import score_w_real as sw
    from candidate_paths_smoke import crop_loader_path, crop_pixel_range

    # ── 0. 저장 행 고정 ──
    j51 = json.loads((args.src51 / "roi51.json").read_text(encoding="utf-8"))
    assert j51["contract"]["ok"] and j51["n"] == 24
    r51 = {r["k"]: r for r in (json.loads(l) for l in (args.src51 / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    j52 = json.loads((args.src52 / "roi52.json").read_text(encoding="utf-8"))
    assert j52["gate"]["passed"] and j52["selfcheck"]["ok"] and j52["n"] == 22
    r52 = [json.loads(l) for l in (args.src52 / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(r52) == 22 and sha_file(args.src52 / "rows.jsonl") == j52["hash_bindings"]["rows_sha256"]
    tens = args.src51 / "work" / "tensors"
    o21 = {r["id"]: r for r in (json.loads(l) for l in (args.oracle21 / "rows_oracle.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()) if r.get("limit")}
    o36 = {o["id"]: o for o in json.loads((args.oracle36 / "oracle_rows.json").read_text(encoding="utf-8"))}
    j22 = json.loads((args.real22 / "reader_budget_real.json").read_text(encoding="utf-8"))
    o22 = {r["id"]: r for r in j22["oracle"]["rows"]}
    a36 = json.loads((args.oracle36 / "audit.json").read_text(encoding="utf-8"))
    inputs_ok = dict(
        rows51_sha_ok=sha_file(args.src51 / "rows.jsonl") == j51["hash_bindings"]["rows_sha256"],
        oracle21_sha_in_36_ok=sha_file(args.oracle21 / "rows_oracle.jsonl") == a36["inputs"]["oracle_rows_sha256"],
        r5k_sha_same_36_52_ok=a36["inputs"]["reader_shas"]["r5k"] == j52["models"]["r5k"]["sha256"],
        r5k_sha_same_22_52_ok=j22["model"]["r5k_sha256"] == j52["models"]["r5k"]["sha256"])
    inputs_ok["passed"] = all(inputs_ok.values())
    assert inputs_ok["passed"], inputs_ok

    # ── 1. 대상 ──
    by_k52 = {x["k"]: x for x in r52}
    missing_ok = {k: all(category(by_k52[k][arm]["raw"], by_k52[k]["gt"])[0] == "first_digit_missing"
                         for arm in ("r5k_same_tensor", "r5k_own_preproc", "r5k_human_crop_36")) for k in MISSING_K}
    exact3 = sorted((x for x in r52 if len(str(x["gt"])) == 3 and x["r5k_same_tensor"]["raw"] == str(x["gt"])), key=lambda x: x["k"])
    targets = [("first_digit_missing_three_variants", k) for k in MISSING_K if k in by_k52] + [("three_digit_exact_same_tensor", x["k"]) for x in exact3[:2]]
    assert len(targets) <= 6 and all(k in by_k52 for _, k in targets)

    # ── 2. 집계 — 저장 raw 기준(육안 분류 아님) ──
    nonexact = []
    for x in r52:
        a = x["r5k_same_tensor"]
        if a["cls"] == "exact":
            continue
        c, rel = category(a["raw"], x["gt"])
        nonexact.append(dict(k=x["k"], id=x["id"], corpus=x["corpus"], gt=x["gt"], raw=a["raw"], conf=a["conf"], cls=a["cls"], category=c, relation=rel))
    cat_counts = Counter(r["category"] for r in nonexact)
    assert len(nonexact) == 15 and cat_counts["blank"] + cat_counts["first_digit_missing"] + cat_counts["correct_low_confidence"] + cat_counts["other_error"] == 15

    # ── 3. 사진·재료(표시 프레임 다시 읽기 — 추론 아님) ──
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, info, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745
    by_id = {p["id"]: p for p in photos}
    ids = [by_k52[k]["id"] for _, k in targets]
    assert not sw.verify_images([by_id[i] for i in ids]), "사진 SHA 가 기록과 다른 것이 있다"
    recs = {}
    for group, k in targets:
        x, r = by_k52[k], r51[k]
        arr, _meta = sw.load_display(by_id[x["id"]]["path"])
        H, W = arr.shape[:2]
        assert [W, H] == r["disp"] and sha_bytes(np.ascontiguousarray(arr).tobytes()) == r["frame_gray_sha256"], ("표시 프레임 해시가 다르다", k)
        x0, y0, x1, y1 = r["A"]["rect"]
        crop = arr[y0:y1, x0:x1]
        assert sha_bytes(np.ascontiguousarray(crop).tobytes()) == r["A"]["crop_sha256"], ("A 원본 크롭 해시가 다르다", k)
        tf = tens / f"f{k}_A_rdr_1_in.f32"
        assert sha_file(tf) == r["A"]["reader_input_sha256"], ("Dart A 텐서 파일 해시가 다르다", k)
        t = np.fromfile(tf, "<f4").reshape(CROP_H, CROP_W)
        u8_a = to_u8(t)
        # 사람 지정 크롭 — 21차 규약: 사람 밴드 상자 → crop_loader_path, 저장 crop_sha 와 맞춘다.
        o = o21[x["id"]]
        box = [float(v) for v in o["verify"]["band_box"]]
        hc = crop_loader_path(arr, box)
        rng_h = crop_pixel_range(arr.shape, box)
        hsha = tsha(hc)
        human = dict(band_box=box, crop_range=list(rng_h), stored_crop_range=o["res"]["gt"]["crop_range"], tensor_sha256=hsha,
                     stored_crop_sha=o["res"]["gt"]["crop_sha"], verified=hsha == o["res"]["gt"]["crop_sha"] and list(rng_h) == list(o["res"]["gt"]["crop_range"]),
                     reading36=dict(text=o36[x["id"]]["arms"]["r5k"]["gt"]["text"], confidence=o36[x["id"]]["arms"]["r5k"]["gt"]["confidence"]),
                     reading22=dict(text=o22[x["id"]]["arms"]["r5k"]["gt"]["text"], confidence=o22[x["id"]]["arms"]["r5k"]["gt"]["confidence"]))
        human["reading36_equals_22"] = human["reading36"] == human["reading22"]
        recs[k] = dict(arr=arr, crop=crop, rect=r["A"]["rect"], u8_a=u8_a, human=human, u8_h=(to_u8(hc) if human["verified"] else None))

    # ── 4. 토큰·배치 순서(고정 시드)·판 ──
    rng = random.Random(args.seed)
    tokens = set()
    while len(tokens) < len(targets):
        tokens.add("".join(rng.choice("0123456789abcdef") for _ in range(TOKEN_LEN)))
    tokens = list(tokens)
    rng.shuffle(tokens)
    order = targets[:]
    rng.shuffle(order)
    layout = ["top-left: original display frame (unannotated, downscaled for display)", "top-middle: original A crop region (unannotated, downscaled for display)",
              "bottom-left: A actual input 144x96 (nearest x4)", "bottom-right: human-crop input 144x96 (nearest x4) - present only when its hash is verified"]
    f_tok = font(22)
    sealed, public = [], []
    for n, ((group, k), token) in enumerate(zip(order, tokens), 1):
        rec = recs[k]
        x, r = by_k52[k], r51[k]
        arr, crop = rec["arr"], rec["crop"]
        gray = Image.fromarray(np.ascontiguousarray(arr)).convert("RGB")
        s1 = min(520 / gray.width, 640 / gray.height)
        o1 = gray.resize((max(1, round(gray.width * s1)), max(1, round(gray.height * s1))), Image.LANCZOS)
        cr = Image.fromarray(np.ascontiguousarray(crop)).convert("RGB")
        s2 = min(576 / cr.width, 384 / cr.height)
        o2 = cr.resize((max(1, round(cr.width * s2)), max(1, round(cr.height * s2))), Image.LANCZOS)
        a_img = Image.fromarray(rec["u8_a"])
        a_img.save(out / "panels" / "inputs" / f"{token}_A_input_144x96.png")
        Image.fromarray(np.ascontiguousarray(crop)).save(out / "panels" / "inputs" / f"{token}_A_crop_native.png")
        a_tile = a_img.convert("RGB").resize((CROP_W * 4, CROP_H * 4), Image.NEAREST)
        inputs = {f"{token}_A_input_144x96.png": sha_file(out / "panels" / "inputs" / f"{token}_A_input_144x96.png"),
                  f"{token}_A_crop_native.png": sha_file(out / "panels" / "inputs" / f"{token}_A_crop_native.png")}
        h = rec["human"]
        if h["verified"]:
            h_img = Image.fromarray(rec["u8_h"])
            h_img.save(out / "panels" / "inputs" / f"{token}_human_input_144x96.png")
            inputs[f"{token}_human_input_144x96.png"] = sha_file(out / "panels" / "inputs" / f"{token}_human_input_144x96.png")
            h_tile = h_img.convert("RGB").resize((CROP_W * 4, CROP_H * 4), Image.NEAREST)
        else:
            h_tile = Image.new("RGB", (CROP_W * 4, CROP_H * 4), (24, 24, 24))
        top_w = o1.width + 16 + o2.width
        canvas = Image.new("RGB", (max(top_w, CROP_W * 8 + 16) + 40, 56 + max(o1.height, o2.height) + 24 + CROP_H * 4 + 20), (24, 24, 24))
        d = ImageDraw.Draw(canvas)
        d.text((16, 14), token, fill=(255, 255, 255), font=f_tok)      # 그림의 글자는 토큰뿐
        canvas.paste(o1, (20, 56))
        canvas.paste(o2, (20 + o1.width + 16, 56))
        yb = 56 + max(o1.height, o2.height) + 24
        canvas.paste(a_tile, (20, yb))
        canvas.paste(h_tile, (20 + CROP_W * 4 + 16, yb))
        png = out / "panels" / f"{token}.png"
        canvas.save(png)
        sealed.append(dict(
            token=token, panel=png.name, k=k, id=x["id"], corpus=x["corpus"], gt=x["gt"], group=group,
            readings=dict(bundle=dict(raw=x["bundle_reader"]["raw"], conf=x["bundle_reader"]["conf"], cls=x["bundle_reader"]["cls"]),
                          r5k_same_tensor=dict(raw=x["r5k_same_tensor"]["raw"], conf=x["r5k_same_tensor"]["conf"], cls=x["r5k_same_tensor"]["cls"]),
                          r5k_own_preproc=dict(raw=x["r5k_own_preproc"]["raw"], conf=x["r5k_own_preproc"]["conf"], cls=x["r5k_own_preproc"]["cls"]),
                          r5k_human_crop_36=dict(raw=x["r5k_human_crop_36"]["raw"], conf=x["r5k_human_crop_36"]["conf"], cls=x["r5k_human_crop_36"]["cls"])),
            human_crop=h, human_tile_included=bool(h["verified"]),
            hashes=dict(photo_sha256=r["photo_sha256"], display_gray_sha256=r["frame_gray_sha256"], A_rect=r["A"]["rect"], A_crop_sha256=r["A"]["crop_sha256"],
                        A_tensor_file=f"f{k}_A_rdr_1_in.f32", A_tensor_file_sha256=r["A"]["reader_input_sha256"], png_sha256=sha_file(png), inputs=inputs)))
        public.append(dict(token=token, panel=png.name, png_sha256=sha_file(png), inputs=inputs))
    assert len({s["token"] for s in sealed}) == len(targets) == len(sealed)

    res = dict(
        scope="53차 — 같은 22장 안에서 첫 자리가 실제 입력에 남아 있는지 판단하는 무학습 QA. 새 추론 0·모델 로드 0·패딩·명암 변환·회전 보정 없음.",
        selection=dict(first_digit_missing_k=list(MISSING_K), first_digit_missing_three_variants_ok=missing_ok,
                       three_digit_exact_same_tensor_k=[x["k"] for x in exact3], control_k=[x["k"] for x in exact3[:2]], targets=[dict(group=g, k=k) for g, k in targets]),
        seed=args.seed, layout=layout,
        panels=dict(n=len(sealed), sealed="manifest_sealed.json(토큰→k·정답·판독·해시 매핑)", public="manifest_public.json(토큰·파일 해시만)"),
        human_crop=dict(convention="21차 oracle_split_real.py 규약 — rows_oracle.jsonl 의 사람 밴드 상자(verify.band_box) → crop_loader_path(±2px 여백·cv2.resize 144×96·/255−0.5)",
                        verified=sum(bool(s["human_crop"]["verified"]) for s in sealed), n=len(sealed),
                        reading36_equals_22=sum(bool(s["human_crop"]["reading36_equals_22"]) for s in sealed),
                        note="§36 저장 행(oracle_rows.json)에는 입력 해시가 없다 — 복원 텐서는 21차 저장 crop_sha 와 맞고, 22차 자가 r5k 에 넣기 전에 같은 검사를 한 텐서다. 22차 저장 r5k 사람 크롭 판독과 §36 판독의 값 일치를 함께 기록한다."),
        nonexact=dict(n=len(nonexact), rejected=sum(r["cls"] == "rejected" for r in nonexact), wrong=sum(r["cls"] == "wrong" for r in nonexact),
                      by_category={c: int(cat_counts.get(c, 0)) for c in CATS}, rows=nonexact,
                      note="저장 raw 문자열과 정답만으로 나눈 기계 분류다 — 육안 원인 분류는 리뷰어 몫."),
        inputs=inputs_ok,
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), rows51_sha256=sha_file(args.src51 / "rows.jsonl"), rows52_sha256=sha_file(args.src52 / "rows.jsonl"),
                           oracle21_rows_sha256=sha_file(args.oracle21 / "rows_oracle.jsonl"), oracle36_rows_sha256=sha_file(args.oracle36 / "oracle_rows.json"),
                           oracle36_audit_sha256=sha_file(args.oracle36 / "audit.json"), real22_sha256=sha_file(args.real22 / "reader_budget_real.json"),
                           freeze_sha256=sha_file(sw.FREEZE)),
        seconds=None)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    (out / "manifest_sealed.json").write_text(json.dumps(dict(seed=args.seed, order=[s["token"] for s in sealed], layout=layout, rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "manifest_public.json").write_text(json.dumps(dict(seed=args.seed, layout=layout, panels=public), ensure_ascii=False, indent=2), encoding="utf-8")
    # ── 5. 자기 검사 ──
    for s in sealed:
        assert (out / "panels" / s["panel"]).is_file() and len(s["token"]) == TOKEN_LEN and int(s["token"], 16) >= 0
    assert all(p["inputs"] == next(s["hashes"]["inputs"] for s in sealed if s["token"] == p["token"]) for p in public), "공개·봉인 매니페스트의 입력 목록이 다르다"
    assert all(set(p) <= {"token", "panel", "png_sha256", "inputs"} for p in public), "공개 매니페스트에 매핑 정보가 들어갔다"
    assert all((out / "panels" / "inputs" / name).is_file() for p in public for name in p["inputs"])
    assert all(sha_file(out / "panels" / p["panel"]) == p["png_sha256"] for p in public)
    res["selfcheck"] = dict(ok=True, n_panels=len(sealed), tokens_unique=True, inputs_present=True)
    res["hash_bindings"]["manifest_sealed_sha256"] = sha_file(out / "manifest_sealed.json")
    res["hash_bindings"]["manifest_public_sha256"] = sha_file(out / "manifest_public.json")
    (out / "roi53.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("inputs", inputs_ok, "| panels", len(sealed), "| seconds", res["seconds"], flush=True)
    print("selection", res["selection"], flush=True)
    print("human crop verified", res["human_crop"]["verified"], "/", res["human_crop"]["n"], "| reading36==22", res["human_crop"]["reading36_equals_22"], flush=True)
    print("nonexact", res["nonexact"]["n"], res["nonexact"]["by_category"], [(r["k"], r["gt"], r["raw"], r["category"], r["relation"]) for r in nonexact], flush=True)
    print("out", out / "roi53.json", sha_file(out / "roi53.json")[:16], flush=True)


if __name__ == "__main__":
    main()
