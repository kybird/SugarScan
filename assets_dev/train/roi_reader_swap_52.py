"""52차 — 합성 학습 리더의 병목 분리: 51차 현재 번들 검출기가 고른 실제 A 크롭을 고정하고 리더만 50차 합성 전용 r5k 로 바꾼 오프라인 진단 (2026-11-26).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 20:43 RESUMED(원문):
"52차 단일 축은 합성 학습 리더의 병목 분리: 51차 현재 번들 검출기가 고른 실제 A 크롭을 고정하고, 리더만 50차의 합성 전용 r5k로 교체한 오프라인 진단.
목적은 좋은 검출 상자를 줘도 합성 리더의 실촬 판독이 남는지 확인하는 것. 51차 정본 24장 그대로, A 검출 게이트가 통과한 22장만 짝 비교. 거절 2장의
검출 우회 금지. 실제 Dart A 입력 텐서(또는 저장 크롭·SHA로 복원)와 50차 r5k 입력의 크기·정규화·축·채널을 소스와 입력 해시로 먼저 확인한다. 계약이
일치할 때만 같은 텐서로 판독한다. 일치하지 않으면 동일 A 원본 크롭으로 필요한 r5k 전처리만 적용하고 이를 리더+고유 전처리 비교라고 명시한다.
원본 크롭 해시 검증 불가 시 차단 보고. 이미 같은 r5k와 같은 크롭의 저장 행이 있다면 재사용한다. 기존 검출기·배포 리더 재추론 금지.
양 리더 raw exact, 기존 공통 값·확신 진단 기준의 정답/오답/거절, 직전 §36의 동일 ID 사람 크롭 r5k 저장 행이 있으면 진단용으로 나란히 적는다.
리더 신뢰도 모델간 직접 보정 주장은 하지 않는다. 합성 전용 r5k와 실사진 파인튜닝을 거친 번들의 차이를 실촬 학습만의 효과로 해석하지 않는다.
이 진단을 혼합 모델 채택·99% 검증·운영 프레임 합의로 해석하지 않는다. 중간 판정 없음, 학습·새 표본·문턱 튜닝·앱 변경·커밋·푸시 없음.
카드 착수 note 후 정본 경로와 짝 행을 최종 handoff 1회. 51차 회색 PNG 범위 정정은 보고서 같은 절에 반영한다."

하는 일:
  1. 입력 고정 — 51차 정본 rows.jsonl·work/tensors. 표시 프레임을 다시 읽어 A.rect 로 원본 크롭을 복원하고 rows 의 A.crop_sha256 와 맞춘다
     (하나라도 다르면 차단 보고). Dart A 입력 텐서 파일의 sha256 이 rows 의 A.reader_input_sha256 과 같은지.
  2. r5k 입력 계약 확인 — 소스(candidate_paths_smoke.crop_loader_path·CandidateBReader.forward: (B,1,96,144)·/255−0.5) 와 저장 입력 해시:
     50차 rows_c.jsonl 의 C_guide_crop.crop_tensor_sha256 를 저장 ROI 정수로 다시 만들어 맞추고 텐서 성질을 기록한다. Dart A 텐서의
     크기·dtype·정규화·축·채널과 견준다 — 같으면 같은 텐서로 r5k 판독(본 팔), 다르면 같은 원본 크롭에 r5k 전처리만 적용한 팔을 본 팔로 삼아 명시한다.
  3. 보조 기록(본 팔 아님) — 같은 원본 크롭에 r5k 고유 전처리(crop_loader_path: 상자 밖 2~3px 여백·cv2 resize)만 적용한 '리더+고유 전처리'.
  4. 번들 리더 결과는 51차 저장 행 그대로(재추론 0). §36 codex_audit_36_20261125/oracle_rows.json 의 사람 크롭 r5k 행(arms.r5k.gt)을 같은 ID 로 나란히.
  5. 분류 — raw exact(문자열이 정답과 같은가), 기존 공통 값·확신 진단 기준(자릿수·10~600·확신 0.85)의 정답/오답/거절.
     신뢰도는 자릿수마다 기록만 하고 모델 간 보정 비교는 하지 않는다.
사용(assets_dev/train, melotts python -B -u):
  roi_reader_swap_52.py --src _diag/roi51_b_20261126 --r50 _diag/roi50_20261126 --oracle36 _diag/codex_audit_36_20261125
      --combo _diag/combo_2x2_20261125 --rb _diag/reader_budget_20261125 --out <새 폴더> [--limit N]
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

HERE = Path(__file__).resolve().parent
CLS = ("exact", "wrong", "rejected")
ARMS = ("bundle_reader", "r5k_same_tensor", "r5k_own_preproc", "r5k_human_crop_36")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def tsha(c):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(c, dtype=np.float32)).tobytes()).hexdigest()


def flags(text, conf, gt):
    """50차 roi_reader_50.flags 와 같은 기존 고정값 — 값 10~600 정수·판독 확신 0.85."""
    text = "" if text is None else str(text)
    conf = 0.0 if conf is None else float(conf)
    d = dict(raw=text, conf=round(conf, 5), nonempty=bool(text), digits=bool(text) and text.isdigit(), in_range=False,
             raw_exact=bool(text == str(gt)), value=None)
    if d["digits"]:
        d.update(in_range=bool(10 <= int(text) <= 600), value=int(text))
    d["value_and_conf_pass"] = bool(d["digits"] and d["in_range"] and conf >= 0.85)
    d["cls"] = "exact" if d["value_and_conf_pass"] and d["raw_exact"] else ("wrong" if d["value_and_conf_pass"] else "rejected")
    return d


def tensor_props(t, u8=None):
    """입력 텐서 성질 — 모양·dtype·범위·정규화 역산((t+0.5)·255 가 정수 격자에 놓이는가)."""
    t = np.asarray(t)
    back = (t.astype(np.float64) + 0.5) * 255.0
    d = dict(shape=list(t.shape), dtype=str(t.dtype), size=int(t.size), min=float(t.min()), max=float(t.max()),
             denorm_max_dist_to_integer=float(np.abs(back - np.rint(back)).max()))
    if u8 is not None:
        d["denorm_equals_cv2_resize_u8"] = bool(np.array_equal(np.clip(np.rint(back), 0, 255).astype(np.uint8), u8))
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("src", "r50", "oracle36", "combo", "rb", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 N 장만(스모크·0 은 게이트 통과 22장 전부)")
    args = ap.parse_args()
    for a in ("src", "r50", "oracle36", "combo", "rb", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()

    import score_w_real as sw
    import diagnose_selector_geometry as dsg
    from candidate_paths_smoke import CROP_H, CROP_W, CandidateBReader, crop_loader_path, crop_pixel_range, set_deterministic
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dsg.DEVICE = dev

    # ── 0. 입력 고정 ──
    src_json = json.loads((args.src / "roi51.json").read_text(encoding="utf-8"))
    assert src_json["contract"]["ok"] and src_json["n"] == 24, "51차 정본이 아니다"
    r51 = [json.loads(l) for l in (args.src / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(r51) == 24
    tens = args.src / "work" / "tensors"
    passed = [r for r in r51 if r["A"]["gate_pass"]]
    failed = [r["k"] for r in r51 if not r["A"]["gate_pass"]]
    assert len(passed) == 22 and failed == [10, 23], (len(passed), failed)
    if args.limit:
        passed = passed[:args.limit]
    r5k = args.rb / "ckpt" / "RDR_j50_5000.pt"
    combo = json.loads((args.combo / "combo_2x2.json").read_text(encoding="utf-8"))
    j50 = json.loads((args.r50 / "roi50.json").read_text(encoding="utf-8"))
    r50rows = {x["id"]: x for x in (json.loads(l) for l in (args.r50 / "rows_c.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    gate = dict(r5k_sha_ok=sha_file(r5k) == combo["model"]["readers"]["r5k"] == j50["gate"]["reader_sha256"],
                rows51_sha_ok=sha_file(args.src / "rows.jsonl") == src_json["hash_bindings"]["rows_sha256"],
                tensors_dir_exists=tens.is_dir(), reader_sha256=sha_file(r5k), smoke_limit=args.limit)
    gate["passed"] = bool(gate["r5k_sha_ok"] and gate["rows51_sha_ok"] and gate["tensors_dir_exists"])
    (out / "gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    assert gate["passed"], gate
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, info, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745, (len(photos), bool(mism), bool(missing))
    by_id = {p["id"]: p for p in photos}
    assert not sw.verify_images([by_id[r["id"]] for r in passed]), "사진 SHA 가 기록과 다른 것이 있다"
    o36 = {o["id"]: o for o in json.loads((args.oracle36 / "oracle_rows.json").read_text(encoding="utf-8"))}

    # ── 1. 원본 크롭 복원·해시 검증(판독 전에 전부) — 하나라도 다르면 차단 보고 ──
    recs, bad = {}, []
    for r in passed:
        arr, _meta = sw.load_display(by_id[r["id"]]["path"])
        H, W = arr.shape[:2]
        assert [W, H] == r["disp"], (r["id"], [W, H], r["disp"])
        x0, y0, x1, y1 = r["A"]["rect"]
        assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H, (r["id"], r["A"]["rect"], [W, H])
        crop = arr[y0:y1, x0:x1]
        ok = sha_bytes(np.ascontiguousarray(crop).tobytes()) == r["A"]["crop_sha256"]
        if not ok:
            bad.append(dict(k=r["k"], id=r["id"], rect=r["A"]["rect"], expected=r["A"]["crop_sha256"]))
        recs[r["k"]] = dict(arr=arr, box=[float(x0), float(y0), float(x1), float(y1)], crop_ok=ok)
    if bad:
        (out / "blocked.json").write_text(json.dumps(dict(blocked=True, reason="A 원본 크롭 sha256 이 51차 저장 행과 다르다", rows=bad), indent=2), encoding="utf-8")
        print("BLOCKED: 원본 크롭 해시 불일치", bad, flush=True)
        raise SystemExit(2)

    # ── 2. r5k 입력 계약 확인 — 소스와 저장 입력 해시 ──
    contract = dict(source=dict(
        crop_loader_path="cv2.resize(crop, (CROP_W, CROP_H)).astype(np.float32) / 255.0 - 0.5",
        crop_pixel_range="PX0=max(0,int(x0-2)) PY0=max(0,int(y0-2)) PX1=min(W,int(x1+2)+1) PY1=min(H,int(y1+2)+1)",
        forward="(B,1,96,144) -> (B,C,W)  CandidateBReader.forward", read_one="torch.from_numpy(crop).unsqueeze(0).unsqueeze(1)",
        crop_w=CROP_W, crop_h=CROP_H,
        files={f: sha_file(HERE / f) for f in ("candidate_paths_smoke.py", "diagnose_selector_geometry.py", "roi_reader_swap_52.py")}))
    hash_n = hash_ok = 0
    r5k_props, dart_props, axes_check = [], [], {}
    for r in passed:
        rec = recs[r["k"]]
        x = r50rows[r["id"]]
        roi = x["roi"]
        box49 = [float(roi["x0"]), float(roi["y0"]), float(roi["x1"]), float(roi["y1"])]
        c = crop_loader_path(rec["arr"], box49)
        hash_n += 1
        hash_ok += int(tsha(c) == x["C_guide_crop"]["crop_tensor_sha256"])
        rng = crop_pixel_range(rec["arr"].shape, box49)
        r5k_props.append(tensor_props(c, cv2.resize(rec["arr"][rng[1]:rng[3], rng[0]:rng[2]], (CROP_W, CROP_H))))
        t = np.fromfile(tens / f"f{r['k']}_A_rdr_1_in.f32", "<f4")
        assert sha_file(tens / f"f{r['k']}_A_rdr_1_in.f32") == r["A"]["reader_input_sha256"], ("Dart A 텐서 파일 해시가 다르다", r["k"])
        t = t.reshape(CROP_H, CROP_W)
        dart_props.append(tensor_props(t))
        # 축(높이 96 × 너비 144) 확인 — 같은 정수 경계의 cv2.resize(uint8) 와 역정규화한 Dart 텐서를 견준다(축이 바뀌면 차가 크다).
        u8_cv = cv2.resize(rec["arr"][int(rec["box"][1]):int(rec["box"][3]), int(rec["box"][0]):int(rec["box"][2])], (CROP_W, CROP_H))
        u8_dart = np.clip(np.rint((t.astype(np.float64) + 0.5) * 255.0), 0, 255).astype(np.uint8)
        axes_check[r["k"]] = int(np.abs(u8_dart.astype(np.int16) - u8_cv.astype(np.int16)).max())
    r5k_shape, r5k_dtype = sorted({tuple(p["shape"]) for p in r5k_props}), sorted({p["dtype"] for p in r5k_props})
    dart_shape, dart_dtype = sorted({tuple(p["shape"]) for p in dart_props}), sorted({p["dtype"] for p in dart_props})
    r5k_norm = bool(r5k_props) and all(p["denorm_equals_cv2_resize_u8"] for p in r5k_props)
    dart_norm = bool(dart_props) and all(p["denorm_max_dist_to_integer"] < 1e-3 for p in dart_props)
    range_ok = all(-0.5 - 1e-6 <= p["min"] and p["max"] <= 0.5 + 1e-6 for p in r5k_props + dart_props)
    same = bool(hash_ok == hash_n and hash_n > 0 and r5k_shape == dart_shape == [(CROP_H, CROP_W)] and r5k_dtype == dart_dtype == ["float32"]
                and r5k_norm and dart_norm and range_ok and max(axes_check.values()) <= 1)
    contract.update(
        stored_input_hash=dict(checked=hash_n, matched=hash_ok, source="50차 rows_c.jsonl C_guide_crop.crop_tensor_sha256 (49차 저장 ROI 정수로 재생성)"),
        r5k_tensor=dict(shape=r5k_shape, dtype=r5k_dtype, norm_rule="/255-0.5 — 역정규화가 cv2.resize uint8 과 글자까지 같은가", norm_ok=r5k_norm),
        dart_a_tensor=dict(shape=dart_shape, dtype=dart_dtype, norm_rule="/255-0.5 (deploy_preprocess.dart:58~64) — 역정규화가 정수 격자", norm_ok=dart_norm),
        axes="둘 다 (높이 96, 너비 144) 행 우선 — Dart 텐서를 역정규화해 같은 경계의 cv2.resize 와 견준 최대 차(허용 1)", axes_uint8_max_abs_diff=axes_check,
        channels="둘 다 1 채널 — read_one 이 unsqueeze(0).unsqueeze(1) 로 (1,1,96,144)", range_ok=range_ok,
        same_size_normalization_axes_channels=same,
        difference_outside_contract="텐서를 만드는 방식이다 — Dart A: 검출 상자 정수 경계 그대로 + Dart resizeBilinear / r5k 고유 전처리: 상자 밖 2~3px 여백 + cv2.resize")
    (out / "contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    assert same, "r5k 입력 계약(크기·정규화·축·채널)이 Dart A 텐서와 다르다 — 같은 텐서로 판독할 수 없다"

    # ── 3. 판독 — 리더만 r5k 로 바꾼다(검출기·배포 리더 재추론 0) ──
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(r5k, map_location=dev)["state"])
    rows = []
    for r in passed:
        rec = recs[r["k"]]
        gt = r["gt"]
        t = np.fromfile(tens / f"f{r['k']}_A_rdr_1_in.f32", "<f4").reshape(CROP_H, CROP_W)
        text_same, conf_same = dsg.read_one(rdr, t)                                  # 본 팔: 같은 텐서
        c_own = crop_loader_path(rec["arr"], rec["box"])
        rng = crop_pixel_range(rec["arr"].shape, rec["box"])
        text_own, conf_own = dsg.read_one(rdr, c_own)                                # 보조: r5k 고유 전처리
        h = o36[r["id"]]["arms"]["r5k"]["gt"]                                         # §36 사람 크롭 r5k 저장 행(진단용)
        x0, y0, x1, y1 = r["A"]["rect"]
        rows.append(dict(
            k=r["k"], id=r["id"], corpus=r["corpus"], gt=gt, disp=r["disp"], rect=r["A"]["rect"], crop_shape=[y1 - y0, x1 - x0],
            crop_sha256=r["A"]["crop_sha256"], crop_region_verified=True, dart_tensor_file=f"f{r['k']}_A_rdr_1_in.f32",
            dart_tensor_sha256=r["A"]["reader_input_sha256"], detector_score=r["A"]["score"], area_fraction=r["A"]["area_fraction"],
            bundle_reader=dict(**flags(r["A"]["raw"], r["A"]["conf"], gt), source="51차 저장 행(재추론 0)"),
            r5k_same_tensor=dict(**flags(text_same, conf_same, gt), role="본 팔 — Dart A 입력 텐서를 그대로 r5k 에"),
            r5k_own_preproc=dict(**flags(text_own, conf_own, gt), crop_range=list(rng), role="보조 기록(본 팔 아님) — 같은 원본 크롭 + r5k 고유 전처리"),
            r5k_human_crop_36=dict(**flags(h["text"], h["confidence"], gt), role="진단용 — §36 저장 행(사람 크롭)")))
    for x in rows:
        x["diff"] = dict(raw_bundle_vs_r5k_same=x["bundle_reader"]["raw"] != x["r5k_same_tensor"]["raw"],
                         cls_bundle_vs_r5k_same=[x["bundle_reader"]["cls"], x["r5k_same_tensor"]["cls"]],
                         raw_r5k_same_vs_own=x["r5k_same_tensor"]["raw"] != x["r5k_own_preproc"]["raw"])
    with open(out / "rows.jsonl", "w", encoding="utf-8") as fh:
        for x in rows:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")

    # ── 4. 집계 ──
    def agg(rs):
        o = dict(n=len(rs))
        for arm in ARMS:
            c = Counter(x[arm]["cls"] for x in rs)
            o[arm] = dict(raw_exact=sum(x[arm]["raw_exact"] for x in rs), nonempty=sum(x[arm]["nonempty"] for x in rs),
                          **{q: int(c.get(q, 0)) for q in CLS}, raw_strings=[x[arm]["raw"] for x in rs])
        tr = Counter(f"{x['bundle_reader']['cls']}->{x['r5k_same_tensor']['cls']}" for x in rs)
        o["transition_bundle_to_r5k_same_tensor"] = dict(sorted(tr.items()))
        o["raw_same_bundle_vs_r5k_same_tensor"] = int(sum(x["bundle_reader"]["raw"] == x["r5k_same_tensor"]["raw"] for x in rs))
        o["raw_same_r5k_same_tensor_vs_own_preproc"] = int(sum(not x["diff"]["raw_r5k_same_vs_own"] for x in rs))
        return o
    corpuses = sorted({x["corpus"] for x in rows})
    res = dict(
        scope="52차 — 51차 번들 검출기가 고른 A 크롭(게이트 통과 22장)을 고정하고 리더만 합성 전용 r5k 로 바꾼 오프라인 진단. 학습·문턱 변경·앱 변경·검출기/배포 리더 재추론 없음.",
        design=dict(main_arm="r5k_same_tensor — Dart A 입력 텐서(51차 work/tensors)을 r5k 에 그대로",
                    supplementary="r5k_own_preproc — 같은 원본 크롭에 r5k 고유 전처리만(본 팔 아님) / r5k_human_crop_36 — §36 사람 크롭 r5k 저장 행(진단용)",
                    criteria="raw exact(문자열==정답) · 기존 공통 값·확신 진단 기준(자릿수·10~600·확신 0.85)의 정답/오답/거절",
                    excluded=dict(k=failed, reason="A 검출 게이트 탈락 — 검출 우회 금지")),
        models=dict(r5k=dict(path=str(r5k.relative_to(HERE.parent.parent)).replace("\\", "/"), sha256=sha_file(r5k)),
                    bundle_reader="51차 저장 행(assets/models/reader_crnn.onnx, 재추론 0)"),
        gate=gate, contract=contract, n=len(rows),
        overall=agg(rows), by_corpus={c: agg([x for x in rows if x["corpus"] == c]) for c in corpuses},
        rows_detail=[dict(k=x["k"], corpus=x["corpus"], gt=x["gt"], bundle=[x["bundle_reader"]["raw"], x["bundle_reader"]["conf"], x["bundle_reader"]["cls"]],
                          r5k_same=[x["r5k_same_tensor"]["raw"], x["r5k_same_tensor"]["conf"], x["r5k_same_tensor"]["cls"]],
                          r5k_own=[x["r5k_own_preproc"]["raw"], x["r5k_own_preproc"]["conf"], x["r5k_own_preproc"]["cls"]],
                          human36=[x["r5k_human_crop_36"]["raw"], x["r5k_human_crop_36"]["conf"], x["r5k_human_crop_36"]["cls"]]) for x in rows],
        limits=["24장은 소급 가이드·번들 학습과 같은 Datumo 코퍼스를 포함한다 — 실기기·독립 99% 성적으로 쓰지 않는다.",
                "신뢰도는 자릿수마다 기록만 한다 — 모델 간 직접 보정 비교는 하지 않는다.",
                "합성 전용 r5k 와 실사진 파인튜닝을 거친 번들 리더의 차이를 실촬 학습만의 효과로 해석하지 않는다.",
                "혼합 모델 채택·99% 검증·운영 프레임 합의로 해석하지 않는다."],
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), src_rows_sha256=sha_file(args.src / "rows.jsonl"),
                           src_roi51_sha256=sha_file(args.src / "roi51.json"), r50_rows_c_sha256=sha_file(args.r50 / "rows_c.jsonl"),
                           oracle36_sha256=sha_file(args.oracle36 / "oracle_rows.json"), rows_sha256=sha_file(out / "rows.jsonl"), freeze_sha256=sha_file(sw.FREEZE)),
        environment=dict(python=platform.python_version(), torch=torch.__version__, device=dev, cv2=cv2.__version__, numpy=np.__version__),
        seconds=None)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    # ── 5. 자기 검사 — 올리기 전에 표를 다시 읽는다 ──
    n = res["n"]
    for arm in ARMS:
        assert sum(res["overall"][arm][q] for q in CLS) == n, arm
    assert sum(res["overall"]["transition_bundle_to_r5k_same_tensor"].values()) == n
    assert sum(t["n"] for t in res["by_corpus"].values()) == n and all(x["k"] not in failed for x in rows)
    res["selfcheck"] = dict(ok=True, n=n)
    (out / "roi52.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    o = res["overall"]
    print("gate", gate, "| n", n, "| seconds", res["seconds"], flush=True)
    print("contract same:", same, "| stored hash", hash_ok, "/", hash_n, "| axes max", max(axes_check.values()), flush=True)
    for arm in ARMS:
        print(arm, {q: o[arm][q] for q in ("raw_exact", "nonempty", "exact", "wrong", "rejected")}, flush=True)
    print("transition", o["transition_bundle_to_r5k_same_tensor"], "| raw same bundle vs r5k", o["raw_same_bundle_vs_r5k_same_tensor"],
          "| r5k same vs own raw same", o["raw_same_r5k_same_tensor_vs_own_preproc"], flush=True)
    for d in res["rows_detail"]:
        print("k", d["k"], "gt", d["gt"], "| bundle", d["bundle"], "| r5k same", d["r5k_same"], "| own", d["r5k_own"], "| human36", d["human36"], flush=True)
    print("out", out / "roi52.json", sha_file(out / "roi52.json")[:16], flush=True)


if __name__ == "__main__":
    main()
