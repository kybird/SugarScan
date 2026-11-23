"""두 판독 구조 후보의 실제 배치 경로 점검 (2026-11-22).

카드 "두 판독 구조의 학습과 평가 연결을 시험한다". 전체 모델 비용을 쓰기
전에 A(전체 장면)/B(영역 경유) 두 경로가 초기화→forward→loss→optimizer→
checkpoint 저장/복원→끝단 채점까지 실제로 도는지 검증하고 실측(실제
update 수·노출·시간·GPU 메모리)을 기록한다.

- 데이터: 검수된 합성만. reader numeric 타깃은 승인된 first_batch 11행
  (전사·텐서 SHA Codex 승인, 사용 시 동일 해시 재검증) — 과적합 점수는
  경로 점검 의미만 갖는다. 장면 상자/음성 감독은 fromscratch_audit v3
  train 분할(계약 통과)을 쓴다.
- 구조는 기존 BandNet/CRNN 을 가정하지 않는 신규 최소 구현(선등록 명세
  docs/reports/reader-architecture-candidates-20261122.md 준거).
  A = 전체 프레임 직접 CTC + 장면 게이트(명시 상자 없음 — 면적 게이트
  부적용). B = 선택자(히트맵+크기 헤드) + 크롭 CTC 리더(하이브리드 분기).
- 프로토콜: 자체 초기화·양 팔 같은 시드·같은 업데이트 수·마지막
  체크포인트+해시가 완료 증거·AMP 미사용(모든 step 실제 update)·이 단계에서
  실촬으로 체크포인트를 고르지 않는다.
- 채점: 동결 개발 입구(원본→PIL EXIF→L)로 DC238 238장 끝단 판정(채점 계약
  어휘) — 성적은 경로 연결 기록이다.

사용:
  python -B -u assets_dev/train/candidate_paths_smoke.py \
      --audit assets_dev/train/_diag/fromscratch_data_20261122_v3/fromscratch_audit.json \
      --first-batch assets_dev/train/_diag/fromscratch_data_20261122_v3/first_batch_queue \
      --out assets_dev/train/_diag/candidate_paths_smoke_20261122
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # 결정적 cuBLAS (동결 기준선과 같은 값)

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_real_judge import IMG
from eval_reject_stages import conf_of
from train_band import letterbox

HERE = Path(__file__).resolve().parent
SEED = 20261122
STEPS = 120
IN_SIZE = 416
CROP_W, CROP_H = 144, 96
VLO, VHI = 10, 600
GATE_SCORE, GATE_AREA, READ_CONF = 0.25, 0.02, 0.85
CTX_DIRS = {"GEN10B": "GEN10B_TRAIN", "GEN10C": "GEN10C_TRAIN", "GEN9": "GEN9_READER"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def load_display(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("L"))


def frame_tensor(im):
    lb, r, dx, dy = letterbox(im, IN_SIZE)
    return torch.from_numpy(np.ascontiguousarray(lb)).float().div(255).unsqueeze(0), r, dx, dy


def crop_pixel_range(shape, box):
    """crop_loader_path 가 자르는 원본 픽셀 범위 (PX0,PY0,PX1,PY1). shape=(H,W). 비거나 거꾸로면 None.
    범위를 따로 쓰는 진단(예측 크롭이 GT 획을 통째로 담는지)은 이 함수만 부른다 —
    식을 베끼면 두 벌이 어긋날 때 조용히 틀린 판정이 나온다."""
    H, W = shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    PX0, PY0 = max(0, int(x0 - 2.0)), max(0, int(y0 - 2.0))
    PX1, PY1 = min(W, int(x1 + 2.0) + 1), min(H, int(y1 + 2.0) + 1)
    # 끝점이 음수이거나 시작점 앞이면 빈 범위다. numpy 는 음수 stop 을 '끝에서부터'로
    # 읽어 틀린 영역을 내므로(2026-11-23 80×140 fixture 적발) 여기서 None 을 돌린다.
    if not (PX0 < PX1 and PY0 < PY1):
        return None
    return PX0, PY0, PX1, PY1


def crop_loader_path(im, box):
    rng = crop_pixel_range(im.shape, box)
    if rng is None:
        return None
    PX0, PY0, PX1, PY1 = rng
    crop = im[PY0:PY1, PX0:PX1]
    return cv2.resize(crop, (CROP_W, CROP_H)).astype(np.float32) / 255.0 - 0.5


# ── 모델(신규 최소 구조 — BandNet/CRNN 비가정) ──────────────────────────
class CandidateA(nn.Module):
    """전체 프레임 → 열 시퀀스 CTC(값) + 전역 게이트(장면 양성/음성)."""

    def __init__(self, chars=11):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.enc = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 96))
        self.seq = nn.Conv2d(96, chars, 1)
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, 1))

    def forward(self, x):
        f = self.enc(x)
        return self.seq(f).mean(dim=2), self.gate(f).squeeze(1)   # (B,C,T), (B,)


class CandidateBSelector(nn.Module):
    def __init__(self):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.enc = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.obj = nn.Conv2d(64, 1, 1)
        self.size = nn.Conv2d(64, 2, 1)

    def forward(self, x):
        f = self.enc(x)
        return self.obj(f), self.size(f)


class CandidateBReader(nn.Module):
    def __init__(self, chars=11):
        super().__init__()

        def block(cin, cout, pool=True):
            layers = [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)
        self.enc = nn.Sequential(block(1, 24), block(24, 40), block(40, 64), block(64, 96, pool=False))
        self.proj = nn.Conv2d(96, 256, 1)
        self.seq = nn.Conv2d(256, chars, 1)

    def forward(self, x):                                   # (B,1,96,144) → (B,C,W)
        f = self.proj(self.enc(x))                          # (B,256,12,18)
        # 세로 풀링 → (B,256,1,W). adaptive_avg_pool2d(…,(1,W)) 와 수학적으로 같지만
        # 그 역전파는 CUDA 에서 비결정적이라 재현 가능한 mean 을 쓴다(2026-11-23).
        f = f.mean(dim=2, keepdim=True)
        return self.seq(f).squeeze(2)                       # (B,C,W)


def encode_label(s):
    return [int(c) for c in s]


def ctc_conf(seq_logits):
    """앱 규약 확신도 — eval_reject_stages.conf_of 에 (T,C) 로 넘긴다(정본 한 벌).
    입력은 (C,T). 2026-11-23 선행 카드 적발: 초판은 이 배치에서 dim=1(시간 축)으로
    정규화해 클래스 확률이 아닌 값을 돌려줬다 — 후보 모델의 확신도·confirmed 판정이
    전부 틀렸다(정답 문자열 판정은 영향 없음)."""
    arr = torch.as_tensor(seq_logits).cpu().numpy()
    if arr.ndim != 2:
        raise ValueError(f"expected (C,T) logits, got {arr.shape}")
    return float(conf_of(np.ascontiguousarray(arr.T)))


def set_deterministic():
    """동결 기준선(diagnose_transferred_stacks)과 같은 결정성 설정 — 검산 재현용."""
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def greedy(seq_logits):
    ids = torch.tensor(seq_logits).argmax(dim=0).tolist()
    out, prev = [], -1
    for i in ids:
        if i != prev and i != 10:
            out.append(str(i))
        prev = i
    return "".join(out)


# ── 데이터 ─────────────────────────────────────────────────────────────
class AuditedScenes:
    """fromscratch_audit v3 train 분할 — 장면 상자/음성 감독(양·음 균등 200+200)."""

    def __init__(self, audit, limit=200):
        train = [t for t in audit["targets"] if t["split"] == "train"]
        rng = random.Random(SEED)
        pos = [t for t in train if t["detector_target"] == "positive"]
        neg = [t for t in train if t["detector_target"] == "negative"]
        rng.shuffle(pos)
        rng.shuffle(neg)
        self.pos, self.neg = [], []
        for t in pos[:limit] + neg[:limit]:
            corpus, rid = t["id"].split(":", 1)
            im = load_display(HERE / "synth_coco" / CTX_DIRS[corpus] / "train2017" / f"{rid}.png")
            x, r, dx, dy = frame_tensor(im)
            b = t["gt_source_box"]
            # 정방향 매핑(train_band.CocoBand 규약): lb = orig*r + pad.
            # 2026-11-22 Codex 재작업 — 초판은 역식 (v-pad)/r 을 넣어 선택자
            # 정답 위치가 어긋났다. 왕복 정합을 매 항목에 검사한다.
            box = None if b is None else [b[0] * r + dx, b[1] * r + dy,
                                          b[2] * r + dx, b[3] * r + dy]
            if box is not None:
                back = [(v - d) / r for v, d in zip(box, (dx, dy, dx, dy))]
                if max(abs(back[i] - b[i]) for i in range(4)) > 1e-6:
                    raise ValueError(f"forward-inverse mismatch: {t['id']}")
                if not (0 <= box[0] < box[2] <= IN_SIZE and 0 <= box[1] < box[3] <= IN_SIZE):
                    raise ValueError(f"gt box outside letterbox: {t['id']}")
            item = dict(x=x, box=box, positive=t["detector_target"] == "positive", id=t["id"])
            (self.pos if item["positive"] else self.neg).append(item)


def load_first_batch(qdir):
    """승인 11행 — 사용 시점 동일 해시 재검증(승인 조건)."""
    sealed = json.loads((qdir / "manifest_sealed.json").read_text(encoding="utf-8"))["pairs"]
    review = json.loads((qdir / "codex_blind_review.json").read_text(encoding="utf-8"))
    review_sha = hashlib.sha256((qdir / "codex_blind_review.json").read_bytes()).hexdigest()
    if review_sha != "3c926ccd55b067aefa23e07e5e39ddd14abc968b0c2555ec8d2bfde93f0421f8":
        raise ValueError("codex first-batch review hash drift")
    items = []
    for p in sealed:
        corpus, rid = p["id"].split(":", 1)
        im = load_display(HERE / "synth_coco" / CTX_DIRS[corpus] / "train2017" / f"{rid}.png")
        box = json.loads((HERE / "_diag" / "fromscratch_data_20261122_v3" /
                          "fromscratch_audit.json").read_text(encoding="utf-8"))
        gt_box = next(t["gt_source_box"] for t in box["targets"] if t["id"] == p["id"])
        t = crop_loader_path(im, gt_box)
        sha = hashlib.sha256(np.ascontiguousarray(t.astype(np.float32)).tobytes()).hexdigest()
        if sha != p["tensor_sha256"]:
            raise ValueError(f"first-batch tensor hash drift: {p['id']}")
        items.append(dict(id=p["id"], label=p["label"],
                          frame=frame_tensor(im)[0], tensor=torch.from_numpy(t).unsqueeze(0)))
    return items, review_sha


# ── 학습(양 팔 같은 스텝·시드) ─────────────────────────────────────────
def batch_frames(batch):
    return torch.stack([b["x"] for b in batch])


def train_arm(arm, scenes, first_batch, out, device):
    torch.manual_seed(SEED)
    models = {"A": CandidateA().to(device),
              "B": (CandidateBSelector().to(device), CandidateBReader().to(device))}[arm]
    params = models.parameters() if arm == "A" else list(models[0].parameters()) + list(models[1].parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    updates, t0, exposure = 0, time.perf_counter(), Counter()
    rng = random.Random(SEED)
    while updates < STEPS:
        batch = []
        for _ in range(8):
            src = scenes.pos if updates % 2 == 0 else scenes.neg
            batch.append(src[(updates * 8 + len(batch)) % len(src)])
        xs = batch_frames(batch).to(device)
        loss_sel_gate = torch.tensor(0.0, device=device)
        loss_size = torch.tensor(0.0, device=device)
        if arm == "A":
            seq, gate = models(xs)
            loss_sel_gate = F.binary_cross_entropy_with_logits(
                gate, torch.tensor([1.0 if b["positive"] else 0.0 for b in batch], device=device))
        else:
            sel, rdr = models
            obj, size = sel(xs)
            G = obj.shape[-1]
            loss_sel_gate = F.binary_cross_entropy_with_logits(
                obj.squeeze(1), torch.stack([make_target(b, G) for b in batch]).to(device))
            pm = torch.tensor([b["positive"] and b["box"] is not None for b in batch], device=device)
            if pm.any():
                wh_pred = size.mean(dim=(2, 3))
                wh_true = torch.stack([torch.tensor([(b["box"][2] - b["box"][0]) / IN_SIZE,
                                                     (b["box"][3] - b["box"][1]) / IN_SIZE])
                                       for b in batch if b["positive"] and b["box"] is not None]).to(device)
                wh_pred = wh_pred[pm.bool()]
                loss_size = (F.mse_loss(wh_pred, wh_true, reduction="none").mean(dim=1) * pm[pm.bool()]).sum() / pm.sum()
        fb = rng.choice(first_batch)
        tgt = encode_label(fb["label"])
        loss_ctc = torch.tensor(0.0, device=device)
        if arm == "A":
            seq_b, _ = models(fb["frame"].unsqueeze(0).to(device))
        else:
            seq_b = models[1](fb["tensor"].unsqueeze(0).to(device))
        T = seq_b.shape[-1]
        if T >= len(tgt) + 1:
            loss_ctc = F.ctc_loss(seq_b.permute(2, 0, 1).log_softmax(2),  # (T,B,C)
                                  torch.tensor([tgt], device=device),
                                  torch.tensor([T], device=device),
                                  torch.tensor([len(tgt)], device=device),
                                  blank=10, zero_infinity=True)
            exposure[fb["id"]] += 1
        loss = loss_sel_gate + loss_size + loss_ctc
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
    ck = out / f"{arm.lower()}_last.pt"
    state = models.state_dict() if arm == "A" else dict(sel=models[0].state_dict(), rdr=models[1].state_dict())
    torch.save(dict(model=state, updates=updates, seed=SEED), ck)
    restored = {"A": CandidateA().to(device),
                "B": (CandidateBSelector().to(device), CandidateBReader().to(device))}[arm]
    st = torch.load(ck, map_location=device)["model"]
    if arm == "A":
        restored.load_state_dict(st)
        a, b = models.eval(), restored.eval()
        with torch.no_grad():
            same = torch.equal(a(scenes.pos[0]["x"].unsqueeze(0).to(device))[0],
                               b(scenes.pos[0]["x"].unsqueeze(0).to(device))[0])
    else:
        restored[0].load_state_dict(st["sel"])
        restored[1].load_state_dict(st["rdr"])
        a_sel, b_sel = models[0].eval(), restored[0].eval()
        a_rdr, b_rdr = models[1].eval(), restored[1].eval()
        with torch.no_grad():
            x0 = scenes.pos[0]["x"].unsqueeze(0).to(device)
            o1, s1 = a_sel(x0)
            o2, s2 = b_sel(x0)
            same_sel = torch.equal(o1, o2) and torch.equal(s1, s2)
            same = bool(same_sel and torch.equal(
                a_rdr(first_batch[0]["tensor"].unsqueeze(0).to(device)),
                b_rdr(first_batch[0]["tensor"].unsqueeze(0).to(device))))
    return dict(updates=updates, seconds=round(time.perf_counter() - t0, 1),
                checkpoint=ck.name, checkpoint_sha256=sha256(ck),
                restore_forward_identical=bool(same),
                exposure=dict(exposure), exposure_total=sum(exposure.values()))


def make_target(b, G):
    t = torch.zeros(G, G)
    if b["positive"]:
        cx = (b["box"][0] + b["box"][2]) / 2 / IN_SIZE * G
        cy = (b["box"][1] + b["box"][3]) / 2 / IN_SIZE * G
        xi, yi = int(cx), int(cy)
        if 0 <= xi < G and 0 <= yi < G:
            t[yi, xi] = 1.0
    return t


# ── 끝단 채점(DC238, 동결 개발 입구) ───────────────────────────────────
def classify_v2(score, fraction, text, conf, label):
    stage, value = "detector_gate", None
    if score >= GATE_SCORE and fraction >= GATE_AREA:
        stage = "reader"
        if text:
            stage = "value_gate"
            if text.isdigit() and VLO <= int(text) <= VHI:
                value = int(text)
                stage = "confidence_gate"
                if conf >= READ_CONF:
                    stage = "confirmed"
    positive = label["source"] == "human" and label["value"] is not None
    if positive:
        outcome = ("correct" if value == label["value"] else "wrong") if stage == "confirmed" else "unconfirmed"
    else:
        outcome = "unlabeled_confirmed" if stage == "confirmed" else "rejected"
    return dict(stage=stage, value=value, positive=positive, outcome=outcome,
                raw_correct=positive and text.isdigit() and int(text) == label["value"])


def e2e_score(arm, out, device):
    labels = {r["id"].split("/", 1)[1]: r for r in
              [json.loads(l) for l in (HERE / "dc238_labels.jsonl").read_bytes()
               .decode("utf-8-sig").splitlines() if l.strip()]}
    if arm == "A":
        model = CandidateA().to(device).eval()
        model.load_state_dict(torch.load(out / "a_last.pt", map_location=device)["model"])
    else:
        st = torch.load(out / "b_last.pt", map_location=device)["model"]
        sel = CandidateBSelector().to(device).eval()
        sel.load_state_dict(st["sel"])
        rdr = CandidateBReader().to(device).eval()
        rdr.load_state_dict(st["rdr"])
    rows = []
    for stem in sorted(labels):
        im = load_display(IMG / f"{stem}.jpg")
        x, r, dx, dy = frame_tensor(im)
        with torch.no_grad():
            if arm == "A":
                seq, gate = model(x.unsqueeze(0).to(device))
                score = float(torch.sigmoid(gate))
                text = greedy(seq[0].cpu().numpy())
                conf = ctc_conf(seq[0])
                fraction = 1.0   # A 는 명시 상자 없음 — 면적 게이트 부적용(기록)
            else:
                obj, size = sel(x.unsqueeze(0).to(device))
                heat = torch.sigmoid(obj[0, 0])
                score = float(heat.max())
                yi, xi = divmod(int(heat.argmax()), heat.shape[1])
                wh = torch.sigmoid(size[0, :, yi, xi]) * IN_SIZE
                G = heat.shape[0]
                cx, cy = (xi + .5) / G * IN_SIZE, (yi + .5) / G * IN_SIZE
                lbx = [cx - wh[0] / 2, cy - wh[1] / 2, cx + wh[0] / 2, cy + wh[1] / 2]
                fraction = float((lbx[2] - lbx[0]) * (lbx[3] - lbx[1]) / (IN_SIZE * IN_SIZE))
                text, conf = "", 0.0
                if score >= GATE_SCORE and fraction >= GATE_AREA:
                    orig = [(v - d) / r for v, d in zip(lbx, (dx, dy, dx, dy))]
                    crop = crop_loader_path(im, orig)
                    if crop is not None:
                        seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(device))
                        text = greedy(seq[0].cpu().numpy())
                        conf = ctc_conf(seq[0])
        verdict = classify_v2(score, fraction, text, conf, labels[stem])
        rows.append(dict(id=stem, score=score, fraction=fraction, text=text,
                         confidence=conf, gt=labels[stem]["value"], **verdict))
    return rows


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--first-batch", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    scenes = AuditedScenes(audit)
    first_batch, review_sha = load_first_batch(args.first_batch)

    results = dict(arms={}, constraints=dict(
        seed=SEED, steps=STEPS, in_size=IN_SIZE, device=device,
        gates="기준선 기록(가설 상수 아님): score 0.25·area 0.02·conf 0.85·값 10..600",
        amp="미사용 — 기록된 updates 는 전부 실제 optimizer step",
        real_photo_selection="이 단계에서 실촬으로 체크포인트를 고르지 않음",
        peak_gpu_mb=None))
    for arm in ("A", "B"):
        results["arms"][arm] = train_arm(arm, scenes, first_batch, args.out, device)
    # 경로 점검 — 승인 11행 디코드(과적합 점수는 경로 연결 기록)
    for arm in ("A", "B"):
        if arm == "A":
            model = CandidateA().to(device).eval()
            model.load_state_dict(torch.load(args.out / "a_last.pt", map_location=device)["model"])
            with torch.no_grad():
                hits = sum(1 for fb in first_batch
                           if greedy(model(fb["frame"].unsqueeze(0).to(device))[0][0].cpu().numpy()) == fb["label"])
        else:
            rdr = CandidateBReader().to(device).eval()
            rdr.load_state_dict(torch.load(args.out / "b_last.pt", map_location=device)["model"]["rdr"])
            with torch.no_grad():
                hits = sum(1 for fb in first_batch
                           if greedy(rdr(fb["tensor"].unsqueeze(0).to(device))[0].cpu().numpy()) == fb["label"])
        results["arms"][arm]["approved11_decode"] = f"{hits}/11"
        rows = e2e_score(arm, args.out, device)
        results["arms"][arm]["e2e"] = dict(n=len(rows),
                                           stages=dict(Counter(r["stage"] for r in rows)),
                                           outcomes=dict(Counter(r["outcome"] for r in rows)),
                                           note="경로 연결 기록 — 성적 해석 아님(120 update 경로 점검)")
        (args.out / f"{arm}_e2e_rows.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    # 재현: 학습 후 실배치에서 B 히트맵 최고점이 정답 상자 내부인지(지지율)
    sel = CandidateBSelector().to(device).eval()
    sel.load_state_dict(torch.load(args.out / "b_last.pt", map_location=device)["model"]["sel"])
    inside = total = 0
    with torch.no_grad():
        for it in scenes.pos[:40]:
            obj, _ = sel(it["x"].unsqueeze(0).to(device))
            heat = torch.sigmoid(obj[0, 0])
            yi, xi = divmod(int(heat.argmax()), heat.shape[1])
            G = heat.shape[0]
            cx, cy = (xi + .5) / G * IN_SIZE, (yi + .5) / G * IN_SIZE
            if it["box"][0] <= cx <= it["box"][2] and it["box"][1] <= cy <= it["box"][3]:
                inside += 1
            total += 1
    results["b_heatmap_support"] = dict(inside_gt_box=f"{inside}/{total}",
                                        note="학습 후 실배치 히트맵 최고점의 정답 상자 내부율(좌표 수정 효과 재현)")
    results["constraints"]["peak_gpu_mb"] = int(torch.cuda.max_memory_allocated() / 1e6) if device == "cuda" else None
    results["hash_bindings"] = dict(script_sha256=sha256(Path(__file__)),
                                    audit_sha256=sha256(args.audit),
                                    first_batch_review_sha256=review_sha)
    (args.out / "smoke.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
