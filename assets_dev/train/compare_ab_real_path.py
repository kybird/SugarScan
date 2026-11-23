"""A/B 본 비교 v2 — 실운용 경로 준수 (2026-11-23).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 6차 QA 반영.
Codex 지적: "A CTC 학습·검증은 전체 장면이 아닌 144×96 크롭 사용, B 합성
검증도 예측 선택자를 우회해 같은 정답 크롭만 읽는다."

수정:
- **A(전체 장면)**: CTC 학습·검증 모두 전체 416 letterbox 프레임에서.
  인증 값 라벨은 정답으로 쓰되 입력은 전체 장면.
- **B(영역 경유)**: 리더 학습은 GT 크롭으로(선택자와 분리 학습은
  선등록 명세대로), 검증은 **선택자 예측 상자를 거쳐** 크롭 → 리더.
  선택자를 우회하지 않는다.
- 기기 장면(--device) 인증 통과행으로 확장.

2026-11-23 선행 카드 "판독 실험의 크롭과 학습 계약을 검증한다"(13:10 코드 QA):
- 합성 검증과 실촬 e2e 가 **run_b 하나**만 부른다(별도 gray slice 폐지).
- B size 손실은 GT 중심 양성 셀의 sigmoid(size) — 디코더와 같은 셀·스케일.
- B 리더의 학습 크롭도 crop_loader_path 로 자른다(인증 때의 텐서와 같은 규약).
- 보류 seed(HELD_SEEDS)는 split 전에 학습 풀에서 뺀다.
계약 검산은 verify_path_contract_32.py 가 먼저 돌고, 본 비교는 그 통과 뒤에 실행한다.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from candidate_paths_smoke import (
    CandidateA, CandidateBSelector, CandidateBReader,
    encode_label, greedy, ctc_conf, batch_frames, make_target,
    AuditedScenes, classify_v2, frame_tensor, crop_loader_path,
    set_deterministic, IMG as DC_IMG, IN_SIZE, GATE_SCORE, GATE_AREA,
)

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Codex 검수에서 보류(note·tentative)된 경계 큐 행의 seed (2026-11-23 13:10 코드 QA).
# 앞의 둘(2026112319=288, 2026112321=110)은 인증 통과행으로 남아 있어 split 전에 빼야 한다.
HELD_SEEDS = (2026112319, 2026112321, 2026112337, 2026112426, 2026112473,
              2026112525, 2026112540, 2026112544, 2026112562)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonable(v):
    """기록용 직렬화 — 행에 붙은 크롭 배열은 빼고 numpy 형은 파이썬 형으로."""
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items() if k != "crop"}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return None
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def dump_results(path, results):
    Path(path).write_text(json.dumps(jsonable(results), ensure_ascii=False, indent=2), encoding="utf-8")


def load_display(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("L"))


def render_frame(seed):
    """인증 seed → 전체 416 letterbox 프레임 + 값 (A 용)."""
    import synth_panel as synth
    synth.STROKE_IDS = False
    old = synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(seed)
        value = synth.sample_value(rng)
        out = synth.render_panel(value, rng, scene="device")
    finally:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old
    gray = out["panel"] if out["panel"].ndim == 2 else cv2.cvtColor(out["panel"], cv2.COLOR_BGR2GRAY)
    x, r, dx, dy = frame_tensor(gray)
    return x, str(out["label"]), gray, out["quad"], (r, dx, dy)


# ── 공용 B 경로 (2026-11-23 선행 카드 "판독 실험의 크롭과 학습 계약을 검증한다") ──
# 합성 검증과 실촬 e2e 가 아래 세 함수만 부른다. 예측 상자 복원·letterbox 역변환·
# 크롭이 한 군데에 있으므로 두 경로의 좌표와 텐서가 갈라질 수 없다.
# 평가 라벨은 이 경로의 인자가 아니다 — 라벨은 호출자가 판정에만 쓴다.

def predict_box(obj, size):
    """B 선택자 출력 → letterbox(IN_SIZE) 좌표의 예측 상자·점수·면적비·최고점 셀.
    크기는 최고점 셀의 sigmoid — 학습의 size 손실(size_loss_at_gt_cell)과 같은 스케일."""
    heat = torch.sigmoid(obj[0, 0])
    yi, xi = divmod(int(heat.argmax()), heat.shape[1])
    wh = torch.sigmoid(size[0, :, yi, xi]) * IN_SIZE
    G = heat.shape[0]
    cx, cy = (xi + .5) / G * IN_SIZE, (yi + .5) / G * IN_SIZE
    lbx = [cx - wh[0] / 2, cy - wh[1] / 2, cx + wh[0] / 2, cy + wh[1] / 2]
    return dict(lbx=[float(v) for v in lbx], score=float(heat.max()),
                fraction=float((lbx[2] - lbx[0]) * (lbx[3] - lbx[1]) / (IN_SIZE * IN_SIZE)),
                cell=(xi, yi), grid=G)


def letterbox_to_original(lbx, r, dx, dy):
    """letterbox 좌표 → 원본 좌표. train_band.letterbox 의 정방향 v*r+pad 의 역."""
    return [(lbx[0] - dx) / r, (lbx[1] - dy) / r, (lbx[2] - dx) / r, (lbx[3] - dy) / r]


def run_b(sel, rdr, im, x, r, dx, dy):
    """전체 프레임 → 선택자 → 원본 상자 → crop_loader_path → 리더.
    리더 출력은 게이트와 무관하게 함께 돌려준다(단계별 진단용). 판정은 호출자의 몫."""
    obj, size = sel(x.unsqueeze(0).to(DEVICE))
    out = predict_box(obj, size)
    out["orig_box"] = letterbox_to_original(out["lbx"], r, dx, dy)
    out["gate_pass"] = out["score"] >= GATE_SCORE and out["fraction"] >= GATE_AREA
    crop = crop_loader_path(im, out["orig_box"])
    out["crop_ok"] = crop is not None
    out["crop"] = crop                      # 검산(크롭 SHA·검수 PNG)용 — 판정에는 쓰지 않는다
    out["text"], out["confidence"] = "", 0.0
    if crop is not None:
        seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(DEVICE))
        out["text"] = greedy(seq[0].cpu().numpy())
        out["confidence"] = ctc_conf(seq[0])
    return out


def gt_cell(box, G):
    """GT 상자 중심이 드는 격자 셀 — make_target 과 같은 식."""
    cx = (box[0] + box[2]) / 2 / IN_SIZE * G
    cy = (box[1] + box[3]) / 2 / IN_SIZE * G
    xi, yi = int(cx), int(cy)
    return (xi, yi) if 0 <= xi < G and 0 <= yi < G else None


def size_loss_at_gt_cell(size, batch, G):
    """B size 손실: 양성 샘플의 GT 중심 셀에서 sigmoid(size)(정규화 폭·높이)를
    디코더와 같은 셀·같은 스케일로 MSE. 전역 평균을 쓰지 않는다."""
    preds, trues = [], []
    for i, b in enumerate(batch):
        if not (b["positive"] and b["box"] is not None):
            continue
        cell = gt_cell(b["box"], G)
        if cell is None:
            continue
        xi, yi = cell
        preds.append(torch.sigmoid(size[i, :, yi, xi]))
        trues.append(torch.tensor([(b["box"][2] - b["box"][0]) / IN_SIZE,
                                   (b["box"][3] - b["box"][1]) / IN_SIZE]))
    if not preds:
        return torch.tensor(0., device=size.device)
    return F.mse_loss(torch.stack(preds), torch.stack(trues).to(size.device))


def e2e_dc238(model, sel, rdr, arm):
    dc_labels = [json.loads(l) for l in
                 (HERE / "dc238_labels.jsonl").read_bytes().decode("utf-8-sig").splitlines() if l.strip()]
    rows = []
    for r in dc_labels:
        stem = r["id"].split("/", 1)[1]
        im = load_display(DC_IMG / (stem + ".jpg"))
        x, ra, dx, dy = frame_tensor(im)
        with torch.no_grad():
            if arm == "A":
                seq, gate = model(x.unsqueeze(0).to(DEVICE))
                score = float(torch.sigmoid(gate))
                text = greedy(seq[0].cpu().numpy())
                conf = ctc_conf(seq[0])
                fraction = 1.0
            else:
                b = run_b(sel, rdr, im, x, ra, dx, dy)
                score, fraction, text, conf = b["score"], b["fraction"], b["text"], b["confidence"]
        label = dict(source=r["source"], value=r["value"])
        v = classify_v2(score, fraction, text, conf, label)
        rows.append(dict(id=stem, text=text, gt=r["value"], **v))
    return dict(n=len(rows), outcomes=dict(Counter(x["outcome"] for x in rows)),
                correct_ids=[x["id"] for x in rows if x["outcome"] == "correct"])


def val_through_real_path(model, sel, rdr, arm, val_seeds, val_labels):
    """합성 검증: A=전체 프레임, B=선택자 예측 상자→크롭→리더.
    B 는 실촬 e2e 와 같은 run_b 를 부른다(별도 gray slice 없음). 라벨은 비교에만 쓴다."""
    hits = 0
    rows = []
    for seed, label in zip(val_seeds, val_labels):
        x_frame, _, gray, quad, (ra, dxa, dya) = render_frame(seed)
        with torch.no_grad():
            if arm == "A":
                seq, gate = model(x_frame.unsqueeze(0).to(DEVICE))
                text = greedy(seq[0].cpu().numpy())
                conf = ctc_conf(seq[0])
                row = dict(text=text, confidence=conf)
            else:
                row = run_b(sel, rdr, gray, x_frame, ra, dxa, dya)
        row.update(seed=seed, correct=bool(row["text"] == label))
        hits += int(row["correct"])
        rows.append(row)
    return hits, len(val_seeds), rows


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[20261123, 31337, 42424])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    set_deterministic()                 # 동결 기준선과 같은 결정성 설정(검산 재현용)

    # 기기 장면 인증 통과행 로드
    cert_dev = json.loads((HERE / "_diag/glyph_mask_cert_device_r2_20261123/cert.json").read_text(encoding="utf-8"))
    dev_cert_all = [r for r in cert_dev["rows"] if r["certified"]]
    # 보류 seed 는 split 전에 뺀다 — split 뒤에 빼면 train 에 남는다(2026-11-23 13:10 코드 QA).
    dev_cert = [r for r in dev_cert_all if r["seed"] not in HELD_SEEDS]
    held_removed = [r["seed"] for r in dev_cert_all if r["seed"] in HELD_SEEDS]
    rng_split = random.Random(20261123)
    rng_split.shuffle(dev_cert)
    split_n = int(len(dev_cert) * 0.85)
    train_cert = dev_cert[:split_n]
    val_cert = dev_cert[split_n:]
    print(f"device certified: train {len(train_cert)} val {len(val_cert)} "
          f"(held seeds removed before split: {held_removed})")

    audit = json.loads((HERE / "_diag/fromscratch_data_20261122_v3/fromscratch_audit.json").read_text(encoding="utf-8"))
    scenes = AuditedScenes(audit)

    results = dict(held_seeds_removed=held_removed, pool=dict(train=len(train_cert), val=len(val_cert)),
                   size_loss="GT 중심 양성 셀 sigmoid(size) — 디코더와 같은 셀·스케일",
                   b_crop_path="predict_box → letterbox_to_original → crop_loader_path (run_b)")
    for arm in ("A", "B"):
        results[arm] = {}
        for seed in args.seeds:
            torch.manual_seed(seed)
            rng = random.Random(seed)
            t0 = time.perf_counter()
            if arm == "A":
                model = CandidateA().to(DEVICE)
                sel = rdr = None
                opt = torch.optim.Adam(model.parameters(), lr=3e-3)
            else:
                model = None
                sel = CandidateBSelector().to(DEVICE)
                rdr = CandidateBReader().to(DEVICE)
                opt = torch.optim.Adam(list(sel.parameters()) + list(rdr.parameters()), lr=3e-3)
            sched = torch.optim.lr_scheduler.StepLR(opt, 3000, 0.5)
            updates = Counter()                  # 실제 opt.step() 호출 수
            for step in range(args.steps):
                # 장면 감독
                batch = []
                for _ in range(8):
                    src = scenes.pos if step % 2 == 0 else scenes.neg
                    batch.append(src[(step * 8 + len(batch)) % len(src)])
                xs = batch_frames(batch).to(DEVICE)
                loss_gate = torch.tensor(0., device=DEVICE)
                loss_size = torch.tensor(0., device=DEVICE)
                if arm == "A":
                    seq, gate = model(xs)
                    loss_gate = F.binary_cross_entropy_with_logits(
                        gate, torch.tensor([1. if b["positive"] else 0. for b in batch], device=DEVICE))
                else:
                    obj, size = sel(xs)
                    G = obj.shape[-1]
                    loss_gate = F.binary_cross_entropy_with_logits(
                        obj.squeeze(1), torch.stack([make_target(b, G) for b in batch]).to(DEVICE))
                    # size 손실: GT 중심 양성 셀의 sigmoid(size) — 디코더(predict_box)와 같은 셀·스케일
                    loss_size = size_loss_at_gt_cell(size, batch, G)
                # CTC: 실운용 경로 입력
                r = train_cert[rng.randrange(len(train_cert))]
                x_frame, label, gray, quad, _lb = render_frame(r["seed"])
                tgt = encode_label(label)
                if arm == "A":
                    # A 는 전체 프레임에서 직접 CTC
                    seq_cert, _ = model(x_frame.unsqueeze(0).to(DEVICE))
                else:
                    # B 리더: GT 상자 크롭에서 CTC(선택자와 분리 학습 — 선등록).
                    # 크롭은 공용 crop_loader_path 로 자른다 — 인증 때의 텐서와 같은 규약.
                    quad_a = np.asarray(quad, np.float32)
                    gt_box = [float(quad_a[:, 0].min()), float(quad_a[:, 1].min()),
                              float(quad_a[:, 0].max()), float(quad_a[:, 1].max())]
                    crop_r = crop_loader_path(gray, gt_box)
                    if crop_r is None:
                        raise ValueError(f"empty GT crop for certified seed {r['seed']}")
                    seq_cert = rdr(torch.from_numpy(crop_r).unsqueeze(0).unsqueeze(0).to(DEVICE))
                T = seq_cert.shape[-1]
                loss_ctc = torch.tensor(0., device=DEVICE)
                if T >= len(tgt) + 1:
                    loss_ctc = F.ctc_loss(seq_cert.permute(2, 0, 1).log_softmax(2),
                                          torch.tensor([tgt], device=DEVICE),
                                          torch.tensor([T], device=DEVICE),
                                          torch.tensor([len(tgt)], device=DEVICE),
                                          blank=10, zero_infinity=True)
                loss = loss_gate + loss_size + loss_ctc
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                updates[arm] += 1
            sec = round(time.perf_counter() - t0, 1)
            if arm == "A":
                model.eval()
            else:
                sel.eval(); rdr.eval()
            # 검증: 실운용 경로
            val_seeds = [r["seed"] for r in val_cert]
            val_labels = [r["value"] for r in val_cert]
            vh, vt, vrows = val_through_real_path(model, sel, rdr, arm, val_seeds, val_labels)
            e2e = e2e_dc238(model, sel, rdr, arm)
            results[arm][seed] = dict(
                steps=args.steps, seconds=sec, updates=updates,
                val_real_path=f"{vh}/{vt}",
                dc238=e2e,
                val_rows=vrows)
            print(f"{arm} seed {seed}: {sec}s val(real-path) {vh}/{vt} "
                  f"dc238 correct={e2e['outcomes'].get('correct', 0)}")
            # 런마다 저장(중단 보존): 끝난 런의 결과가 살아 있고, 팔·시드 수로 완결 여부를 가린다.
            dump_results(args.out, results)
    dump_results(args.out, results)
    print(json.dumps({arm: {str(s): dict(val=r["val_real_path"],
                                          dc238=r["dc238"]["outcomes"].get("correct", 0))
                           for s, r in results[arm].items()} for arm in ("A", "B")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
