"""W 2K/3K/4K 실촬 채점 — Datumo 동결 2,507장 + DC238 238장 (2026-11-24).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" AC#6·16차. Codex 2026-11-24 10:46 판정과
카드 note 10:19(사용자)·10:20·10:23(Codex):

"2천여 장 라벨링한 Datumo 를 이번 합성 전용 모델의 실촬 개발 평가에 반드시 사용한다. … W 기존
시드의 2K/3K/4K 고정 선택자 + 동일 RDR_j50_2000 판독기를 Datumo 동결 값 라벨 2,507장 전량 및
DC238 238장 전체에 동일 규약으로 채점한다. … W 셀렉터 구조·별도 고정 리더 체크포인트 해시를
명시해 단언하고 공용 W 추론/score 함수 재사용. 실제 원본→EXIF→휘도→letterbox→예측 크롭→판독→
고정 게이트. 사람 밴드 상자는 오답 진단에만. Datumo/실촬 픽셀을 학습·파인튜닝·오차 풀·BN·임계
조정에 입력 금지. … 2,507보다 다르거나 파일 누락이면 누락 목록 보고, 임의 분모 축소 금지."

채점 규약의 정본은 docs/reports/dc238-scoring-contract-20261122.md. 판정은 계약 함수
(diagnose_transferred_stacks.classify) 와 같은 로직의 candidate_paths_smoke.classify_v2 를 함께
돌려 전 행에서 단계가 같은지 대조하고, 판정 이름은 score_dc238_contract.contract_verdict 를 쓴다.
상수는 eval_reject_stages(0.25·0.02·0.85·10~600) 와 candidate_paths_smoke 상수가 같음을 관문에서
단언한다.

- 값 라벨·평가 목록: assets_dev/upstream/datumo/labels.jsonl,
  _diag/real_photo_groups_freeze_20261122_v2/groups_freeze.json(corpus=datumo ∧ gt_status=human
  = 2,507). 목록의 사진 SHA·gt_value 와 현장 파일·라벨을 전 장 대조한다.
- 사람 밴드 상자(band_boxes.jsonl, Datumo)는 위치 진단에만 쓴다 — 크롭 정답으로 추론에 주지
  않고 값 채점 분모를 줄이는 데 쓰지 않는다.
- 실촬 학습 투입 0: 학습 입력 manifest(합성 풀 파일 해시·시드)와 학습 진입점의 정적 호출 도달
  검사로 적는다.
- **채점 시작 뒤 보정·패딩·임계·체크포인트 선택을 하지 않는다.** 성적은 개발용 실촬 평가다.

사용(assets_dev/train, melotts):
  python -B -u score_w_real.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123 \\
      --out _diag/w_real_score_20261124
"""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_context_ab as dctx
import diagnose_selector_loss_ab as dab
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import score_dc238_contract as sdc
import score_dual_corpus as harness
import verify_path_contract_32 as vpc
import candidate_paths_smoke as cps
from candidate_paths_smoke import (
    CandidateBReader, CandidateBSelector, classify_v2, crop_pixel_range, frame_tensor, set_deterministic, IN_SIZE,
)
from diagnose_transferred_stacks import classify as contract_classify
from eval_real_judge import IMG as DC_IMG, LABELS as DC_LABELS, load_oriented
import eval_reject_stages as ers
from train_band import letterbox

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATUMO = HERE.parent / "upstream" / "datumo"
FREEZE = HERE / "_diag" / "real_photo_groups_freeze_20261122_v2" / "groups_freeze.json"
BAND = HERE / "band_boxes.jsonl"
STRATA = HERE / "_diag" / "real_orientation_strata_20261122.json"
SKIPPED = ROOT / "docs" / "reports" / "dc238-skipped-visual-review-20261121.json"
BASELINE = HERE / "_diag" / "dc238_contract_freeze_20261122_v2" / "contract_score.json"
SEED = 20261123
BUDGETS = (2000, 3000, 4000)
EXP = dict(  # Codex 2026-11-24 10:23 note / 15차 기록
    labels="e35c726e71908abe675165aa49382c62ff78d0df51f90e5356cf6eb7ef090455",
    freeze="fa5e12b9f7fef25bf523a058540c518e3d4231e2823bd2dd86beba766a7317f2",
    band_boxes="aef3740bcae2aee2336845f0de1ae580728c951f78dcd247a064af307a6a7ff2",
    # 리더 전체 해시는 손으로 옮기지 않는다 — 9차 실행 기록(scale_2k.json)값과 현장 파일이 같은지를
    # 관문에서 비교하고, 여기는 지금까지 인용해 온 접두사만 고정한다(2026-11-24 손입력 한 글자 오류 적발).
    reader_prefix="f9ce1e12",
    w_3seed="b11dc8281874b3eeb0f4ff4cd8e724e1f312f950695a10b11c064973b77cb5ad",
)
REAL_TOKENS = ("datumo", "datacluster", "glucometer_images", "dc238", "labels.jsonl", "upstream", "DC_IMG", "groups_freeze")


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def tensor_sha(t):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes()).hexdigest()


def load_display(path):
    """원본 JPEG → EXIF 적용 표시 프레임을 회색조로 — score_dual_corpus.load_display 와 같은 식."""
    with Image.open(path) as im:
        raw_w, raw_h = im.size
        orientation = im.getexif().get(274)
        arr = np.asarray(ImageOps.exif_transpose(im).convert("L"))
    return arr, dict(raw_w=raw_w, raw_h=raw_h, exif_orientation=orientation,
                     disp_w=int(arr.shape[1]), disp_h=int(arr.shape[0]))


# ── 관문: 파일·목록·체크포인트·상수 ─────────────────────────────────────────
def gate(args):
    three, run = args.three.resolve(), args.run.resolve()
    g = dict(labels_sha_ok=sha_file(DATUMO / "labels.jsonl") == EXP["labels"],
             freeze_sha_ok=sha_file(FREEZE) == EXP["freeze"],
             band_sha_ok=sha_file(BAND) == EXP["band_boxes"],
             w3seed_json_sha_ok=sha_file(three / "w_3seed.json") == EXP["w_3seed"])
    tj = json.loads((three / "w_3seed.json").read_text(encoding="utf-8"))
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    prev_last = prev["design"]["checkpoints"][-1]
    reader_ck = run / "ckpt" / f"RDR_j50_{prev_last}.pt"
    reader_rec = prev["reader"]["j50"]["checkpoint_sha256"][str(prev_last)]
    g["reader_sha_ok"] = (sha_file(reader_ck) == reader_rec and reader_rec.startswith(EXP["reader_prefix"]))
    g["reader_sha256_recorded"] = reader_rec
    sels = {b: three / f"seed_{SEED}" / "ckpt" / f"SEL_w_{b}.pt" for b in BUDGETS}
    g["selector_sha_ok"] = {str(b): sha_file(sels[b]) == tj["seeds"][str(SEED)]["checkpoint_sha256"][str(b)] for b in BUDGETS}
    g["selector_sha256"] = {str(b): sha_file(sels[b]) for b in BUDGETS}
    g["reader_sha256"] = sha_file(reader_ck)
    g["thresholds_equal"] = (cps.GATE_SCORE == ers.CONF_GATE and cps.GATE_AREA == ers.MIN_FRAC
                             and cps.READ_CONF == ers.READ_CONF and cps.VLO == ers.VLO and cps.VHI == ers.VHI)
    g["thresholds"] = dict(detector=ers.CONF_GATE, min_fraction=ers.MIN_FRAC, reader_conf=ers.READ_CONF, value=[ers.VLO, ers.VHI])
    fz = json.loads(FREEZE.read_text(encoding="utf-8"))
    g["dc238_labels_sha_ok"] = sha_file(DC_LABELS) == fz["hash_bindings"]["dc238_labels_sha256"]
    g["datumo_labels_sha_in_freeze_ok"] = fz["hash_bindings"]["datumo_labels_sha256"] == EXP["labels"]
    g["gt_corrections_sha256"] = sha_file(HERE / "gt_corrections.jsonl")
    g["structure"] = dict(selector="diagnose_selector_wide_ab.SelectorWide (object 분기 3×3 conv(bias 없음)+ReLU, dilation(4,4), padding(4,4))",
                          reader="candidate_paths_smoke.CandidateBReader", seed=SEED, budgets=list(BUDGETS),
                          inference="compare_ab_real_path.run_b (predict_box → letterbox_to_original → crop_loader_path → reader) 단일 입력",
                          verdict="candidate_paths_smoke.classify_v2 + diagnose_transferred_stacks.classify 대조 + score_dc238_contract.contract_verdict")
    g["passed"] = bool(g["labels_sha_ok"] and g["freeze_sha_ok"] and g["band_sha_ok"] and g["w3seed_json_sha_ok"]
                       and g["reader_sha_ok"] and all(g["selector_sha_ok"].values()) and g["thresholds_equal"]
                       and g["dc238_labels_sha_ok"] and g["datumo_labels_sha_in_freeze_ok"])
    return g, dict(tj=tj, prev=prev, fz=fz, reader_ck=reader_ck, sels=sels)


def build_lists(fz, limit):
    """평가 목록 — 동결 목록 그대로. 누락·불일치는 목록으로 보고하고 분모를 줄이지 않는다."""
    lab = {r["id"]: r["reading"] for r in
           (json.loads(l) for l in (DATUMO / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    corrections = [json.loads(l) for l in (HERE / "gt_corrections.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    changed = []
    for j in corrections:                                  # 기존 우선 경로: labels.jsonl → gt_corrections
        if j["id"] in lab and str(lab[j["id"]]) != str(j["corrected"]):
            changed.append(j["id"])
            lab[j["id"]] = j["corrected"]
    dt_rows = [r for r in fz["rows"] if r["corpus"] == "datumo" and r["gt_status"] == "human"]
    dc_rows = [r for r in fz["rows"] if r["corpus"] == "dc238"]
    info = dict(datumo_denominator=len(dt_rows),
                datumo_excluded=[dict(id=r["id"], reason=r["excluded_reason"]) for r in fz["rows"]
                                 if r["corpus"] == "datumo" and r["gt_status"] != "human"],
                dc238_denominator=len(dc_rows), gt_corrections_rows=len(corrections),
                gt_corrections_applied_rows=changed)
    photos, label_mismatch = [], []
    for r in dt_rows:
        v = lab.get(r["id"])
        v = int(v) if v is not None and str(v).isdigit() else None
        if v is None or str(v) != str(r["gt_value"]):
            label_mismatch.append(dict(id=r["id"], labels_jsonl=lab.get(r["id"]), freeze_gt=r["gt_value"]))
        photos.append(dict(id=r["id"], corpus="datumo", path=str(DATUMO / "extracted" / "TILDE" / f"{r['id']}.jpg"),
                           gt=v if v is not None else int(r["gt_value"]), source="human", sha256=r["sha256"],
                           device_key=r["device_key"], band_labeled=r["band_labeled"]))
    dc_lab = [json.loads(l) for l in DC_LABELS.read_bytes().decode("utf-8-sig").splitlines() if l.strip()]
    assert len(dc_lab) == len(dc_rows) == 238, (len(dc_lab), len(dc_rows))
    fzd = {r["id"]: r for r in dc_rows}
    for j in dc_lab:
        stem = j["id"].split("/", 1)[1]
        fr = fzd[stem]
        status_ok = ((j["source"] == "human" and fr["gt_status"] == "human")
                     or (j["source"] == "skipped" and fr["gt_status"] == "unknown-skipped"))
        if str(j["value"]) != str(fr["gt_value"]) or not status_ok:
            label_mismatch.append(dict(id=stem, labels=j, freeze_gt=fr["gt_value"], status=fr["gt_status"]))
        photos.append(dict(id=stem, corpus="dc238", path=str(DC_IMG / f"{stem}.jpg"), gt=j["value"], source=j["source"],
                           sha256=fr["sha256"], device_key=None, band_labeled=False))
    if limit:
        photos = ([p for p in photos if p["corpus"] == "datumo"][:limit]
                  + [p for p in photos if p["corpus"] == "dc238"][:limit])
    missing = [p["id"] for p in photos if not Path(p["path"]).exists()]
    return photos, info, label_mismatch, missing


def verify_images(photos):
    bad = []
    for k, p in enumerate(photos, 1):
        actual = sha_file(p["path"])
        if actual != p["sha256"]:
            bad.append(dict(id=p["id"], expected=p["sha256"], actual=actual))
        if k % 500 == 0:
            print(f"  image sha {k}/{len(photos)}", flush=True)
    return bad


# ── 실촬 학습 투입 0: 학습 입력 manifest + 정적 도달 검사 ────────────────────
def static_reach(roots):
    """학습 진입점에서 도달 가능한 로컬 함수를 AST 로 모은 뒤 실촬 경로 토큰이 든 함수를 적는다.
    라이브러리 내부까지는 따라가지 않는다(한계) — 로컬 모듈 간 호출만 추적한다."""
    mods = dict(car=car, cs=cs, dbn=dbn, dab=dab, dw=dw, dctx=dctx, d3=d3, vpc=vpc, cps=cps)
    name_to_key = {m.__name__.rsplit(".", 1)[-1]: k for k, m in mods.items()}
    graph, resolve, src = {}, {}, {}
    for key, mod in mods.items():
        path = Path(mod.__file__)
        text = path.read_text(encoding="utf-8")
        tree, lines = ast.parse(text), text.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                base = node.module.rsplit(".", 1)[-1]
                for a in node.names:
                    resolve[(key, a.asname or a.name)] = (name_to_key[base], a.name) if base in name_to_key else None
            elif isinstance(node, ast.Import):
                for a in node.names:
                    base = a.name.rsplit(".", 1)[-1]
                    resolve[(key, a.asname or a.name)] = ("module", name_to_key[base]) if base in name_to_key else None
        bodies = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        bodies += [n for c in tree.body if isinstance(c, ast.ClassDef) for n in c.body if isinstance(n, ast.FunctionDef)]
        for sub in bodies:
            calls = set()
            for n in ast.walk(sub):
                if not isinstance(n, ast.Call):
                    continue
                f = n.func
                if isinstance(f, ast.Name):
                    r = resolve.get((key, f.id), (key, f.id))
                    calls.add(r if r and r[0] != "module" else (key, f.id))
                elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                    r = resolve.get((key, f.value.id))
                    if r and r[0] == "module":
                        calls.add((r[1], f.attr))
            graph[(key, sub.name)] = calls
            src[(key, sub.name)] = "\n".join(lines[sub.lineno - 1:sub.end_lineno])
    seen, stack = set(), list(roots)
    while stack:
        k, f = stack.pop()
        if (k, f) in seen or (k, f) not in graph:
            continue
        seen.add((k, f))
        stack += list(graph[(k, f)])
    hits = [dict(function=f"{k}.{f}", tokens=[t for t in REAL_TOKENS if t in src[(k, f)]])
            for k, f in sorted(seen) if any(t in src[(k, f)] for t in REAL_TOKENS)]
    return dict(reachable_functions=len(seen), real_photo_tokens=list(REAL_TOKENS), real_photo_token_hits=hits,
                functions=[f"{k}.{f}" for k, f in sorted(seen)],
                modules={k: dict(file=Path(m.__file__).name, sha256=sha_file(m.__file__)) for k, m in mods.items()})


def training_manifest(prev, pool_dir):
    hb = prev["hash_bindings"]
    pool = json.loads((pool_dir / "pool.json").read_text(encoding="utf-8"))
    rows = pool["rows"]
    seeds = sorted(r["seed"] for r in rows)
    reach = static_reach([("d3", "train_seed"), ("cs", "train_reader"), ("cs", "train_selector"), ("cs", "train_a")])
    return dict(
        statement=("채점 대상 체크포인트(W 선택자 2K/3K/4K, 시드 20261123)와 고정 리더 RDR_j50_2000 의 학습 입력은 "
                   "전부 합성 풀 _diag/scale_pool_20261123 이다. Datumo·DC238 실촬 픽셀은 학습·파인튜닝·오차 풀·"
                   "BN 재계산·임계 조정 어디에도 들어가지 않았다."),
        real_photos_in_training=0,
        pool=dict(dir=str(pool_dir.relative_to(ROOT)), n_rows=len(rows),
                  pool_json_sha256=sha_file(pool_dir / "pool.json"),
                  pool_inputs_sha256=sha_file(pool_dir / "pool_inputs.npz"),
                  pool_grays_sha256=sha_file(pool_dir / "pool_grays.npz"),
                  recorded_inputs_sha_ok=(sha_file(pool_dir / "pool.json") == hb["pool_json_sha256"]
                                          and sha_file(pool_dir / "pool_inputs.npz") == hb["pool_inputs_sha256"]),
                  seed_min=seeds[0], seed_max=seeds[-1],
                  all_rows_have_render_seed=all(isinstance(r.get("seed"), int) for r in rows),
                  provenance=("build_certified_pool.bake → certify_glyph_masks.render_cert(seed) → "
                              "synth_panel.render_panel(scene='device') — 시드로만 그린 합성 장면. 행마다 회색 원본·"
                              "프레임·크롭 텐서 해시가 적혀 있다."),
                  recipe_scripts={p: sha_file(HERE / p) for p in ("build_certified_pool.py", "synth_panel.py", "device_scene.py")}),
        reader_provenance="compare_scale_2k.train_reader — 같은 풀의 GT 크롭 + 지터(학습 장면의 선택자 오차)만",
        static_reachability=reach)


# ── 채점 ────────────────────────────────────────────────────────────────────
def band_diag(b, arr, p):
    """사람 밴드 상자(진단용) 대비 예측 상자·실제 크롭 범위 — 같은 표시 좌표계에서 교집합·IoU·양방향 비율."""
    if p["crop"] is None:
        return None
    q = np.asarray(b["quad"], np.float64)
    hx0, hy0, hx1, hy1 = float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())
    rng = crop_pixel_range(arr.shape, p["orig_box"])
    if rng is None:
        return None
    PX0, PY0, PX1, PY1 = rng
    bx0, by0, bx1, by1 = p["orig_box"]
    ix, iy = max(0.0, min(bx1, hx1) - max(bx0, hx0)), max(0.0, min(by1, hy1) - max(by0, hy0))
    inter = ix * iy
    ha, pa = (hx1 - hx0) * (hy1 - hy0), (bx1 - bx0) * (by1 - by0)
    return dict(intersection_px2=round(inter, 1),
                iou=round(inter / (ha + pa - inter), 4) if ha + pa - inter > 0 else 0.0,
                intersection_over_human=round(inter / ha, 4) if ha else None,
                intersection_over_prediction=round(inter / pa, 4) if pa else None,
                band_px_outside_crop=dict(left=round(max(0.0, PX0 - hx0), 1), right=round(max(0.0, hx1 - PX1), 1),
                                          top=round(max(0.0, PY0 - hy0), 1), bottom=round(max(0.0, hy1 - PY1), 1)))


def score_all(sels, rdr, photos, bands):
    rows = {b: [] for b in BUDGETS}
    stage_disagree = 0
    with torch.no_grad():
        for k, p in enumerate(photos, 1):
            arr, meta = load_display(p["path"])
            x, r, dx, dy = frame_tensor(arr)
            for b in BUDGETS:
                pb = car.run_b(sels[b], rdr, arr, x, r, dx, dy)
                label = dict(source=p["source"], value=p["gt"])
                v = classify_v2(pb["score"], pb["fraction"], pb["text"], pb["confidence"], label)
                c = contract_classify(label, pb["score"], pb["fraction"], pb["text"], pb["confidence"], pb["crop"] is not None)
                if v["stage"] != c["stage"] or v["value"] != c["value"] or v["positive"] != c["positive"]:
                    stage_disagree += 1
                crop_ok = pb["crop"] is not None
                rows[b].append(dict(
                    id=p["id"], corpus=p["corpus"], gt_value=p["gt"], label_source=p["source"], positive=v["positive"],
                    device_key=p.get("device_key"),
                    detector_score=round(pb["score"], 5), detector_fraction=round(pb["fraction"], 6),
                    score_pass=bool(pb["score"] >= ers.CONF_GATE), area_pass=bool(pb["fraction"] >= ers.MIN_FRAC),
                    gate_reason=sdc.gate_reason(pb["score"], pb["fraction"]), crop_ok=crop_ok,
                    reader_text=pb["text"], reader_confidence=round(pb["confidence"], 5),
                    reader_input_sha256=tensor_sha(pb["crop"]) if crop_ok else None,
                    predicted_value=v["value"], predicted_digit_n=len(pb["text"]) if pb["text"].isdigit() else None,
                    stage=v["stage"], outcome=v["outcome"], outcome_contract=c["outcome"],
                    verdict=sdc.contract_verdict(v["positive"], v["stage"], v["value"], p["gt"], pb["score"], pb["fraction"],
                                                crop_ok, pb["text"]),
                    pred_box_display=[round(t, 2) for t in pb["orig_box"]],
                    crop_range_display=list(crop_pixel_range(arr.shape, pb["orig_box"])) if crop_ok else None,
                    band_diag=(band_diag(bands[p["id"]], arr, pb) if p["id"] in bands else None),
                    **meta))
            if k % 250 == 0:
                print(f"  scored {k}/{len(photos)}", flush=True)
    return rows, stage_disagree


def summarize_pos(rs):
    return dict(n=len(rs), correct=sum(r["outcome"] == "correct" for r in rs), wrong=sum(r["outcome"] == "wrong" for r in rs),
                unconfirmed=sum(r["outcome"] == "unconfirmed" for r in rs),
                verdicts=dict(sorted(Counter(r["verdict"] for r in rs).items())),
                stages=dict(Counter(r["stage"] for r in rs)),
                gate_reasons=dict(Counter(r["gate_reason"] for r in rs if r["stage"] == "detector_gate")),
                raw_exact_any_gate=sum(1 for r in rs if r["reader_text"].isdigit() and int(r["reader_text"]) == r["gt_value"]),
                raw_wrong_nonblank_any_gate=sum(1 for r in rs if r["reader_text"].isdigit() and int(r["reader_text"]) != r["gt_value"]),
                wrong_ids=[r["id"] for r in rs if r["outcome"] == "wrong"],
                correct_ids=[r["id"] for r in rs if r["outcome"] == "correct"])


def device_table(rs):
    by = defaultdict(list)
    for r in rs:
        by[r.get("device_key") or "unknown"].append(r)
    t = {d: dict(n=len(v), correct=sum(r["outcome"] == "correct" for r in v), wrong=sum(r["outcome"] == "wrong" for r in v),
                 unconfirmed=sum(r["outcome"] == "unconfirmed" for r in v),
                 raw_exact_any_gate=sum(1 for r in v if r["reader_text"].isdigit() and int(r["reader_text"]) == r["gt_value"]))
         for d, v in by.items()}
    return dict(groups=dict(sorted(t.items(), key=lambda kv: (-kv[1]["n"], kv[0]))), n_groups=len(t),
                device_equalized_mean_correct=(round(float(np.mean([g["correct"] / g["n"] for g in t.values()])), 4) if t else None))


def paired(a_rows, b_rows):
    fa = {r["id"]: r["outcome"] == "correct" for r in a_rows}
    fb = {r["id"]: r["outcome"] == "correct" for r in b_rows}
    wa = {r["id"] for r in a_rows if r["outcome"] == "wrong"}
    wb = {r["id"] for r in b_rows if r["outcome"] == "wrong"}
    return dict(recovered=[i for i in fb if fb[i] and not fa[i]], regressed=[i for i in fb if fa[i] and not fb[i]],
                n_recovered=sum(1 for i in fb if fb[i] and not fa[i]), n_regressed=sum(1 for i in fb if fa[i] and not fb[i]),
                new_wrong_confirmed=sorted(wb - wa), resolved_wrong_confirmed=sorted(wa - wb))


def band_summary(rs):
    """사람 밴드 상자가 있는 장면만 — 오답 확정·정답 확정·미확정별 좌우/상하 절단."""
    d = [r for r in rs if r.get("band_diag")]
    out = dict(n_scored_with_band_box=len(d))
    for name, pred in (("wrong_confirmed", lambda r: r["outcome"] == "wrong"),
                       ("correct_confirmed", lambda r: r["outcome"] == "correct"),
                       ("unconfirmed", lambda r: r["outcome"] == "unconfirmed")):
        s = [r for r in d if pred(r)]
        cut = lambda r, sides: any(r["band_diag"]["band_px_outside_crop"][k] > 0 for k in sides)
        med = lambda k: (float(np.median([r["band_diag"][k] for r in s if r["band_diag"][k] is not None]))
                         if any(r["band_diag"][k] is not None for r in s) else None)
        out[name] = dict(n=len(s), left_or_right_cut=sum(cut(r, ("left", "right")) for r in s),
                         top_or_bottom_cut=sum(cut(r, ("top", "bottom")) for r in s),
                         band_box_fully_inside_crop=sum(1 for r in s if not any(v > 0 for v in r["band_diag"]["band_px_outside_crop"].values())),
                         median_iou=med("iou"), median_intersection_over_human=med("intersection_over_human"),
                         median_intersection_over_prediction=med("intersection_over_prediction"))
    return out


def panel(u8, h=IN_SIZE):
    w = int(round(u8.shape[1] * h / u8.shape[0]))
    interp = cv2.INTER_AREA if w < u8.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(u8, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def to_u8(t):
    return np.clip(np.round((np.asarray(t) + 0.5) * 255), 0, 255).astype(np.uint8)


def build_queue(out, photos, rows4, rdr, sel4, dev):
    """4K 체크포인트의 대표 익명 케이스 — [모델에 들어간 416 letterbox 입력 | 실제 top1 예측 크롭]."""
    by = {p["id"]: p for p in photos}
    rng = random.Random(20261203)
    dt = [r for r in rows4 if r["corpus"] == "datumo"]
    dc = [r for r in rows4 if r["corpus"] == "dc238"]
    strata = {
        "datumo:correct_confirmed": ([r for r in dt if r["outcome"] == "correct"], 8),
        "datumo:wrong_confirmed": ([r for r in dt if r["outcome"] == "wrong"], 16),
        "datumo:unconfirmed_detector_gate": ([r for r in dt if r["stage"] == "detector_gate"], 6),
        "datumo:unconfirmed_confidence": ([r for r in dt if r["stage"] == "confidence_gate"], 6),
        "datumo:unconfirmed_value_gate": ([r for r in dt if r["stage"] == "value_gate"], 4),
        "datumo:unconfirmed_reader": ([r for r in dt if r["stage"] == "reader"], 4),
        "dc238:positive_correct": ([r for r in dc if r["positive"] and r["outcome"] == "correct"], 4),
        "dc238:positive_wrong": ([r for r in dc if r["positive"] and r["outcome"] == "wrong"], 4),
        "dc238:positive_unconfirmed": ([r for r in dc if r["positive"] and r["outcome"] == "unconfirmed"], 6),
        "dc238:unlabeled_confirmed": ([r for r in dc if not r["positive"] and r["stage"] == "confirmed"], 8),
    }
    picks = []
    for kind, (cand, n) in strata.items():
        picks += [(kind, r) for r in rng.sample(cand, min(n, len(cand)))]
    q = out / "queue"
    q.mkdir()
    public, sealed, items = [], [], []
    with torch.no_grad():
        for kind, r in picks:
            arr, _ = load_display(by[r["id"]]["path"])
            x, rr, ddx, ddy = frame_tensor(arr)
            pb = car.run_b(sel4, rdr, arr, x, rr, ddx, ddy)
            again = tensor_sha(pb["crop"]) if pb["crop"] is not None else None
            if again != r["reader_input_sha256"]:
                raise RuntimeError(f"queue re-run drift {r['id']}")
            tiles = [panel(letterbox(arr, IN_SIZE)[0]),
                     panel(to_u8(pb["crop"])) if pb["crop"] is not None else np.zeros((IN_SIZE, 624, 3), np.uint8)]
            items.append(dict(kind=kind, img=np.hstack(tiles), sealed=dict(
                kind=kind, id=r["id"], corpus=r["corpus"], gt_value=r["gt_value"], predicted_value=r["predicted_value"],
                reader_text=r["reader_text"], confidence=r["reader_confidence"], stage=r["stage"], outcome=r["outcome"],
                verdict=r["verdict"], detector_score=r["detector_score"], detector_fraction=r["detector_fraction"],
                band_diag=r["band_diag"])))
    order = list(range(len(items)))
    random.Random(20261204).shuffle(order)
    for n, j in enumerate(order, 1):
        anon = f"r{n:03d}"
        png = q / f"{anon}.png"
        if not cv2.imwrite(str(png), items[j]["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        sealed.append(dict(anon=anon, **items[j]["sealed"]))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(public_rows=len(public), by_kind=dict(Counter(k for k, _ in picks)),
                strata_sizes={k: len(c) for k, (c, _n) in strata.items()},
                public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"),
                note="왼쪽 = 모델에 들어간 416 letterbox 입력(원본→EXIF→휘도), 오른쪽 = 실제 top1 예측 크롭(144×96 확대). 크롭이 없으면 검은 판.")


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 코퍼스마다 앞 N장만(이미지 SHA 전수 검사 생략)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 관문 ──
    g, ctx = gate(args)
    (out / "gate.json").write_text(json.dumps(vpc.jsonable(g), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate passed={g['passed']}", flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 파일·목록·체크포인트 해시가 기록과 다르다 (gate.json 참조)")
    photos, lists, label_mismatch, missing = build_lists(ctx["fz"], args.limit)
    (out / "lists.json").write_text(json.dumps(dict(lists, label_mismatch=label_mismatch, missing=missing), ensure_ascii=False, indent=2), encoding="utf-8")
    if lists["datumo_denominator"] != 2507 and not args.limit:
        raise SystemExit(f"Datumo 분모가 2,507 이 아니다: {lists['datumo_denominator']}")
    if missing:
        raise SystemExit(f"원본 파일 누락 {len(missing)}장 — 목록은 lists.json. 분모를 줄이지 않고 멈춘다.")
    if label_mismatch:
        raise SystemExit(f"라벨이 동결 목록과 다른 사진 {len(label_mismatch)}장 — lists.json 참조. 멈춘다.")
    sha_bad = [] if args.limit else verify_images(photos)
    if sha_bad:
        (out / "image_sha_mismatch.json").write_text(json.dumps(sha_bad, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(f"원본 SHA 가 동결 목록과 다른 사진 {len(sha_bad)}장 — 멈춘다.")
    exif_check = []
    for p in [p for p in photos if p["corpus"] == "dc238"][:12]:
        mine, meta = load_display(p["path"])
        exif_check.append(dict(id=p["id"], **meta,
                               equal_eval_real_judge_load_oriented=bool(np.array_equal(mine, load_oriented(p["id"]))),
                               equal_harness_load_display=bool(np.array_equal(mine, harness.load_display(p["path"])))))
    bands = {}
    for l in BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            if b.get("source") == "human":
                bands[b["id"]] = b
    band_ids = sorted(set(bands) & {p["id"] for p in photos if p["corpus"] == "datumo"})
    print(f"lists ok: datumo {sum(p['corpus']=='datumo' for p in photos)} dc238 {sum(p['corpus']=='dc238' for p in photos)} "
          f"image sha verified {0 if args.limit else len(photos)} band boxes in denominator {len(band_ids)}", flush=True)

    # ── 1) 모델 ──
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(ctx["reader_ck"], map_location=dev)["state"])
    sels = {b: d3.load_sel(ctx["sels"][b]) for b in BUDGETS}

    # ── 2) 채점 ──
    rows, stage_disagree = score_all(sels, rdr, photos, bands)
    dt = {b: [r for r in rows[b] if r["corpus"] == "datumo"] for b in BUDGETS}
    dcp = {b: [r for r in rows[b] if r["corpus"] == "dc238"] for b in BUDGETS}
    for corpus, split in (("datumo", dt), ("dc238", dcp)):
        for b in BUDGETS:
            with open(out / f"rows_{corpus}_{b}.jsonl", "w", encoding="utf-8") as f:
                for r in split[b]:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
    res = dict(scope="W 2K/3K/4K 실촬 채점 — Datumo 동결 2,507 + DC238 238 (개발용 실촬 평가)", device=dev,
               smoke=bool(args.limit), gate=g, lists=lists, model=g["structure"],
               exif_path_check=dict(n=len(exif_check),
                                    all_equal=all(c["equal_eval_real_judge_load_oriented"] and c["equal_harness_load_display"] for c in exif_check),
                                    rows=exif_check),
               stage_crosscheck=dict(disagreements=stage_disagree,
                                     note="classify_v2 와 diagnose_transferred_stacks.classify 의 stage·value·positive 대조"),
               training=training_manifest(ctx["prev"], args.pool.resolve()), datumo={}, dc238={}, paired={}, band={})
    for b in BUDGETS:
        res["datumo"][str(b)] = dict(**summarize_pos(dt[b]), devices=device_table(dt[b]))
        res["band"][str(b)] = band_summary(dt[b])
        pos, neg = [r for r in dcp[b] if r["positive"]], [r for r in dcp[b] if not r["positive"]]
        res["dc238"][str(b)] = dict(
            positives=summarize_pos(pos), target=dict(required_correct=math.ceil(.99 * len(pos)), n=len(pos)),
            unlabeled=dict(n=len(neg), confirmed=sum(r["stage"] == "confirmed" for r in neg),
                           unconfirmed=sum(r["stage"] != "confirmed" for r in neg),
                           stages=dict(Counter(r["stage"] for r in neg)),
                           confirmed_ids=[r["id"] for r in neg if r["stage"] == "confirmed"]))
        d, c_ = res["datumo"][str(b)], res["dc238"][str(b)]["positives"]
        print(f"[{b}] Datumo n={d['n']} correct {d['correct']} wrong {d['wrong']} unconfirmed {d['unconfirmed']} "
              f"stages {d['stages']} | DC238 positives correct {c_['correct']} wrong {c_['wrong']} unconfirmed {c_['unconfirmed']} "
              f"stages {c_['stages']} · unlabeled confirmed {res['dc238'][str(b)]['unlabeled']['confirmed']}", flush=True)
        (out / "score_w_real.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 3) 짝비교 — 예산 간, 기준선(동결 스택) 대비 ──
    for a, b in ((2000, 3000), (3000, 4000), (2000, 4000)):
        res["paired"][f"datumo:{a}->{b}"] = paired(dt[a], dt[b])
        res["paired"][f"dc238:{a}->{b}"] = paired(dcp[a], dcp[b])
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    base_dc = [dict(id=r["id"], outcome=("correct" if r["verdict"] == "정답 확정" else "wrong" if r["verdict"] == "오답 확정" else "unconfirmed"))
               for r in base["rows"]]
    for b in BUDGETS:
        res["paired"][f"dc238:baseline->{b}"] = dict(paired(base_dc, dcp[b]), baseline_correct=base["target"]["current_correct"])
    st = json.loads(STRATA.read_text(encoding="utf-8"))
    strat = {r["id"].split("/", 1)[1]: r["strata"][0] for r in st["dc238_rows"]}
    sk = json.loads(SKIPPED.read_text(encoding="utf-8"))
    ctxcat = {c["id"].split("/", 1)[1]: c["category"] for c in sk["cases"]}
    for b in BUDGETS:
        t, u = defaultdict(list), defaultdict(list)
        for r in dcp[b]:
            (t[strat.get(r["id"], "unknown")] if r["positive"] else u[ctxcat.get(r["id"], "unknown")]).append(r)
        res["dc238"][str(b)]["positives_by_rotation_tag"] = {
            k: dict(n=len(v), correct=sum(r["outcome"] == "correct" for r in v), wrong=sum(r["outcome"] == "wrong" for r in v),
                    unconfirmed=sum(r["outcome"] == "unconfirmed" for r in v)) for k, v in t.items()}
        res["dc238"][str(b)]["unlabeled_by_context"] = {k: dict(n=len(v), confirmed=sum(r["stage"] == "confirmed" for r in v)) for k, v in u.items()}
    meta_by_id = {r["id"]: r for r in rows[2000]}
    bf = Counter()
    for pid in band_ids:
        b, m = bands[pid], meta_by_id[pid]
        bf["ow_oh_equals_display_frame" if (b.get("ow"), b.get("oh")) == (m["disp_w"], m["disp_h"]) else
           ("ow_oh_equals_raw_frame" if (b.get("ow"), b.get("oh")) == (m["raw_w"], m["raw_h"]) else "neither")] += 1
    res["band_frame_check"] = dict(n=len(band_ids), **bf, note="band_boxes.jsonl 의 ow/oh 가 EXIF 적용 표시 프레임(disp) 인지 원본 센서 프레임(raw) 인지")
    res["first_line_table"] = [
        dict(model=f"W_{b}", real_photos_in_training=0, datumo_scored=len(dt[b]), dc238_scored=len(dcp[b]),
             datumo=f"{res['datumo'][str(b)]['correct']}·{res['datumo'][str(b)]['wrong']}·{res['datumo'][str(b)]['unconfirmed']}",
             datumo_required_for_99pct=math.ceil(.99 * len(dt[b])),
             dc238=(f"양성 정답 {res['dc238'][str(b)]['positives']['correct']}/{len([r for r in dcp[b] if r['positive']])}·"
                    f"오답 확정 {res['dc238'][str(b)]['positives']['wrong']}·무라벨 확정 {res['dc238'][str(b)]['unlabeled']['confirmed']}"
                    f"/{res['dc238'][str(b)]['unlabeled']['n']}"))
        for b in BUDGETS]
    res["queue"] = build_queue(out, photos, rows[4000], rdr, sels[4000], dev)
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev,
                              gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None))
    res["hash_bindings"] = dict(
        script_sha256=sha_file(Path(__file__)), w_3seed_json_sha256=EXP["w_3seed"], reader_sha256=g["reader_sha256"],
        selector_sha256=g["selector_sha256"], labels_jsonl_sha256=EXP["labels"], groups_freeze_sha256=EXP["freeze"],
        dc238_labels_sha256=sha_file(DC_LABELS), gt_corrections_sha256=g["gt_corrections_sha256"],
        band_boxes_sha256=EXP["band_boxes"], baseline_contract_score_sha256=sha_file(BASELINE),
        compare_ab_real_path_sha256=sha_file(HERE / "compare_ab_real_path.py"),
        candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
        eval_reject_stages_sha256=sha_file(HERE / "eval_reject_stages.py"),
        diagnose_transferred_stacks_sha256=sha_file(HERE / "diagnose_transferred_stacks.py"),
        score_dc238_contract_sha256=sha_file(HERE / "score_dc238_contract.py"),
        rows_datumo={str(b): sha_file(out / f"rows_datumo_{b}.jsonl") for b in BUDGETS},
        rows_dc238={str(b): sha_file(out / f"rows_dc238_{b}.jsonl") for b in BUDGETS})
    res["not_claimed"] = ["배포 후보 채택", "독립 최종 99% 달성", "mmol/L 소수 판독", "실기기 성적"]
    (out / "score_w_real.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), first_line=res["first_line_table"],
                          stage_disagree=stage_disagree, band_frame=res["band_frame_check"],
                          reach_hits=res["training"]["static_reachability"]["real_photo_token_hits"],
                          queue_rows=res["queue"]["public_rows"], sha256=sha_file(out / "score_w_real.json")),
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
