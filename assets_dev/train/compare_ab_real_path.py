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
    IMG as DC_IMG, IN_SIZE, GATE_SCORE, GATE_AREA,
)

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
                obj, size = sel(x.unsqueeze(0).to(DEVICE))
                heat = torch.sigmoid(obj[0, 0])
                score = float(heat.max())
                yi, xi = divmod(int(heat.argmax()), heat.shape[1])
                wh = torch.sigmoid(size[0, :, yi, xi]) * IN_SIZE
                G = heat.shape[0]
                cx, cy = (xi + .5) / G * IN_SIZE, (yi + .5) / G * IN_SIZE
                lbx = [float(cx - wh[0] / 2), float(cy - wh[1] / 2),
                       float(cx + wh[0] / 2), float(cy + wh[1] / 2)]
                fraction = float((lbx[2] - lbx[0]) * (lbx[3] - lbx[1]) / (IN_SIZE * IN_SIZE))
                text, conf = "", 0.0
                if score >= GATE_SCORE and fraction >= GATE_AREA:
                    orig = [(v - d) / rr for v, d, rr in zip(lbx, (dx, dy, dx, dy), (ra, ra, ra, ra))]
                    crop = crop_loader_path(im, orig)
                    if crop is not None:
                        seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(DEVICE))
                        text = greedy(seq[0].cpu().numpy())
                        conf = ctc_conf(seq[0])
        label = dict(source=r["source"], value=r["value"])
        v = classify_v2(score, fraction, text, conf, label)
        rows.append(dict(id=stem, text=text, gt=r["value"], **v))
    return dict(n=len(rows), outcomes=dict(Counter(x["outcome"] for x in rows)),
                correct_ids=[x["id"] for x in rows if x["outcome"] == "correct"])


def val_through_real_path(model, sel, rdr, arm, val_seeds, val_labels):
    """검증: A=전체 프레임, B=선택자 예측 상자→크롭→리더(실운용 경로).
    B 의 크롭은 letterbox 416 좌표를 원본 gray 좌표로 역변환 후 자른다
    (7차 QA — lbx 를 원본 인덱스로 직접 쓴 좌표 오류 수정)."""
    hits = 0
    total = len(val_seeds)
    for seed, label in zip(val_seeds, val_labels):
        x_frame, _, gray, quad, (ra, dxa, dya) = render_frame(seed)
        with torch.no_grad():
            if arm == "A":
                seq, gate = model(x_frame.unsqueeze(0).to(DEVICE))
                text = greedy(seq[0].cpu().numpy())
            else:
                obj, size = sel(x_frame.unsqueeze(0).to(DEVICE))
                heat = torch.sigmoid(obj[0, 0])
                yi, xi = divmod(int(heat.argmax()), heat.shape[1])
                wh = torch.sigmoid(size[0, :, yi, xi]) * IN_SIZE
                G = heat.shape[0]
                cx, cy = (xi + .5) / G * IN_SIZE, (yi + .5) / G * IN_SIZE
                lbx = [cx - wh[0] / 2, cy - wh[1] / 2, cx + wh[0] / 2, cy + wh[1] / 2]
                # letterbox 416 → 원본 gray 좌표 역변환: orig = (lb - d) / r
                orig = [(v - d) / r for v, d, r in zip(lbx, (dxa, dya, dxa, dya), (ra, ra, ra, ra))]
                x0o, y0o, x1o, y1o = (int(v) for v in orig)
                crop = gray[max(0, y0o):max(0, y0o) + max(1, y1o - y0o),
                            max(0, x0o):max(0, x0o) + max(1, x1o - x0o)]
                if crop.size < 10:
                    text = ""
                else:
                    seq = rdr(torch.from_numpy(
                        cv2.resize(crop, (144, 96)).astype(np.float32) / 255.0 - 0.5
                    ).unsqueeze(0).unsqueeze(0).to(DEVICE))
                    text = greedy(seq[0].cpu().numpy())
        if text == label:
            hits += 1
    return hits, total


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[20261123, 31337, 42424])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # 기기 장면 인증 통과행 로드
    cert_dev = json.loads((HERE / "_diag/glyph_mask_cert_device_r2_20261123/cert.json").read_text(encoding="utf-8"))
    dev_cert = [r for r in cert_dev["rows"] if r["certified"]]
    rng_split = random.Random(20261123)
    rng_split.shuffle(dev_cert)
    split_n = int(len(dev_cert) * 0.85)
    train_cert = dev_cert[:split_n]
    val_cert = dev_cert[split_n:]
    print(f"device certified: train {len(train_cert)} val {len(val_cert)}")

    audit = json.loads((HERE / "_diag/fromscratch_data_20261122_v3/fromscratch_audit.json").read_text(encoding="utf-8"))
    scenes = AuditedScenes(audit)

    results = {}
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
                    pm = torch.tensor([b["positive"] and b["box"] is not None for b in batch], device=DEVICE)
                    if pm.any():
                        wh_pred = size.mean(dim=(2, 3))
                        wh_true = torch.stack([torch.tensor(
                            [(b["box"][2] - b["box"][0]) / IN_SIZE, (b["box"][3] - b["box"][1]) / IN_SIZE])
                            for b in batch if b["positive"] and b["box"] is not None]).to(DEVICE)
                        wh_pred = wh_pred[pm.bool()]
                        loss_size = (F.mse_loss(wh_pred, wh_true, reduction="none").mean(dim=1) * pm[pm.bool()]).sum() / pm.sum()
                # CTC: 실운용 경로 입력
                r = train_cert[rng.randrange(len(train_cert))]
                x_frame, label, gray, quad, _lb = render_frame(r["seed"])
                tgt = encode_label(label)
                if arm == "A":
                    # A 는 전체 프레임에서 직접 CTC
                    seq_cert, _ = model(x_frame.unsqueeze(0).to(DEVICE))
                else:
                    # B 리더: GT 상자 크롭에서 CTC(선택자와 분리 학습 — 선등록)
                    quad_a = np.asarray(quad, np.float32)
                    bx = [int(quad_a[:, 0].min()), int(quad_a[:, 1].min()),
                          int(quad_a[:, 0].max()), int(quad_a[:, 1].max())]
                    crop = gray[max(0, bx[1] - 2):bx[3] + 2, max(0, bx[0] - 2):bx[2] + 2]
                    if crop.size == 0:
                        continue
                    crop_r = cv2.resize(crop, (144, 96)).astype(np.float32) / 255.0 - 0.5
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
            sec = round(time.perf_counter() - t0, 1)
            if arm == "A":
                model.eval()
            else:
                sel.eval(); rdr.eval()
            # 검증: 실운용 경로
            val_seeds = [r["seed"] for r in val_cert]
            val_labels = [r["value"] for r in val_cert]
            vh, vt = val_through_real_path(model, sel, rdr, arm, val_seeds, val_labels)
            e2e = e2e_dc238(model, sel, rdr, arm)
            results[arm][seed] = dict(
                steps=args.steps, seconds=sec,
                val_real_path=f"{vh}/{vt}",
                dc238=e2e)
            print(f"{arm} seed {seed}: {sec}s val(real-path) {vh}/{vt} "
                  f"dc238 correct={e2e['outcomes'].get('correct', 0)}")
            # incremental 저장(2026-11-23 사용자 요청): 런마다 JSON 을 다시 쓴다.
            # 중단돼도 완료된 런의 결과가 살아 있고, 마지막 수정 시각으로 완결 여부를 가린다.
            args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({arm: {str(s): dict(val=r["val_real_path"],
                                          dc238=r["dc238"]["outcomes"].get("correct", 0))
                           for s, r in rs.items()} for arm, rs in results.items()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
