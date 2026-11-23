"""본 비교 — A/B 구조 3시드×2000 update·인증 타깃 학습 (2026-11-23).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". 경로 점검(120 update)
을 넘어 실제 값 판독 체크포인트가 있는 비교. 데이터: glyph-mask 인증 통과
974장 train + 장면 감독(audit v3 train 분할). 양 팔 같은 시드·스텝·노출.
"""
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

import sys
sys.path.insert(0, str(Path(__file__).parent))
from candidate_paths_smoke import (
    CandidateA, CandidateBSelector, CandidateBReader,
    encode_label, greedy, ctc_conf, batch_frames, make_target,
    AuditedScenes, classify_v2, frame_tensor, crop_loader_path,
    IMG as DC_IMG, IN_SIZE, GATE_SCORE, GATE_AREA,
)

HERE = Path(__file__).parent
SEEDS = [20261123, 31337, 42424]
STEPS = 2000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_display(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("L"))


def e2e_dc238(model, sel, rdr, arm):
    rows = []
    dc_labels = [json.loads(l) for l in
                 (HERE / "dc238_labels.jsonl").read_bytes().decode("utf-8-sig").splitlines() if l.strip()]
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
                correct_ids=[x["id"] for x in rows if x["outcome"] == "correct"],
                wrong_ids=[x["id"] for x in rows if x["outcome"] == "wrong"])


def main():
    train_dir = HERE / "_diag/certified_reader_scale_20261123/train"
    val_dir = HERE / "_diag/certified_reader_scale_20261123/val"
    t_rows = [json.loads(l) for l in (train_dir / "bound_targets_v2.jsonl").read_text().splitlines() if l.strip()]
    v_rows = [json.loads(l) for l in (val_dir / "bound_targets_v2.jsonl").read_text().splitlines() if l.strip()]
    audit = json.loads((HERE / "_diag/fromscratch_data_20261122_v3/fromscratch_audit.json").read_text(encoding="utf-8"))
    scenes = AuditedScenes(audit)

    results = {}
    for arm in ("A", "B"):
        results[arm] = {}
        for seed in SEEDS:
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
            updates = 0
            while updates < STEPS:
                batch = []
                for _ in range(8):
                    src = scenes.pos if updates % 2 == 0 else scenes.neg
                    batch.append(src[(updates * 8 + len(batch)) % len(src)])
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
                # CTC on certified
                r = t_rows[rng.randrange(len(t_rows))]
                sid = r["id"].split(":")[1]
                x_cert = np.load(str(train_dir / f"{sid}.npy"))
                tgt = encode_label(r["reader_label"])
                x_cert_t = torch.from_numpy(x_cert).unsqueeze(0).unsqueeze(0).to(DEVICE)
                if arm == "A":
                    f = model.enc(x_cert_t)
                    seq_cert = model.seq(f).mean(dim=2)
                else:
                    seq_cert = rdr(x_cert_t)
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
                updates += 1
            sec = round(time.perf_counter() - t0, 1)
            if arm == "A":
                model.eval()
            else:
                sel.eval(); rdr.eval()
            e2e = e2e_dc238(model, sel, rdr, arm)
            # val decode
            vh = 0
            with torch.no_grad():
                for r2 in v_rows:
                    sid2 = r2["id"].split(":")[1]
                    x2 = np.load(str(val_dir / f"{sid2}.npy"))
                    x2t = torch.from_numpy(x2).unsqueeze(0).unsqueeze(0).to(DEVICE)
                    if arm == "A":
                        s2 = model.seq(model.enc(x2t)).mean(dim=2)
                    else:
                        s2 = rdr(x2t)
                    if greedy(s2[0].cpu().numpy()) == r2["reader_label"]:
                        vh += 1
            results[arm][seed] = dict(
                steps=STEPS, seconds=sec, updates=updates,
                val_decode=f"{vh}/{len(v_rows)}",
                dc238=e2e)
            print(f"{arm} seed {seed}: {sec}s val {vh}/{len(v_rows)} "
                  f"dc238 correct={e2e['outcomes'].get('correct', 0)} wrong={e2e['outcomes'].get('wrong', 0)}")
    out = HERE / "_diag/comparison_2000_20261123.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({arm: {str(s): dict(val=r["val_decode"],
                                          dc238_correct=r["dc238"]["outcomes"].get("correct", 0))
                           for s, r in rs.items()} for arm, rs in results.items()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
