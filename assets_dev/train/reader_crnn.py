"""CRNN + CTC 리더 — 옛 리더(ctc_reader_v2.py, TF)는 2026-09-11 재구축에서 폐기됐다.

이 카드는 **구현만** 한다. 본 학습은 다음 카드다.

torch 로 쓴다(옛 리더는 TF 2.10). 이유 셋: ①검출기가 torch 라 한 환경에서
끝단까지 돈다 ②온디바이스 경로가 ONNX 로 정해졌고(docs/DONE.md G28 — tflite
불가) torch→ONNX 가 짧다 ③이 환경의 TF 2.10 은 numpy 1.23 에 묶여 있어
(antipatterns/unpinned-pip-in-frozen-training-env) 더 얹지 않는 편이 낫다.

**크롭을 펴지 않는다.** 기울어진 숫자를 그대로 읽게 학습한다 — 쿼드 펴기는
이 마일스톤에서 폐기됐고, 검출기가 내놓는 것은 축정렬 상자뿐이다.

실행:
    python reader_crnn.py overfit              구현 확인(50장 과적합)
    python reader_crnn.py train --set synth_coco/B --epochs 30
    python reader_crnn.py eval  --set synth_coco/C --ckpt reader_crnn/best.pt
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent

# ─── 상수 한 곳 (AC#2) ────────────────────────────────────────────────────
# charset 은 0~9 뿐이다. HI/LO·소수점은 이 마일스톤 밖이고, 합성 코퍼스에
# 소수점 표본이 0건이다(audit_dot_unit_coverage.py, 2026-09-10).
CHARSET = "0123456789"
BLANK = len(CHARSET)             # 10. 맨 뒤에 둔다 — 그러면 0~9 의 인덱스가
NUM_CLASSES = len(CHARSET) + 1   # 곧 숫자 값이라 argmax 를 그대로 읽을 수 있다.
MAX_LABEL = 3                    # 합성 라벨은 2자리 210 · 3자리 790 (세트 B n=1000)

# 입력 크기. 종횡비 1.5 는 밴드 상자의 실측 중앙값이다. 재는 명령:
#   python reader_crnn.py measure --set synth_coco/A
#   python reader_crnn.py measure --set synth_coco/B --boxes _diag/synthband_v0/B.jsonl
# 세트 A 정답 상자 n=1000: p5 1.314 · p50 1.498 · p95 1.771
# 세트 B 예측 상자 n=999:  p5 1.348 · p50 1.496 · p95 1.710
# 높이 96 은 밴드 높이 중앙값 355px 을 0.27 배로 줄인다. 7-세그 획이 원본에서
# 30~60px 이므로 8~16px 로 남아 획이 뭉개지지 않는다.
# 2026-10-03 v9(128x192) 기각 후 96x144 복귀 — 끝단 85.0%(-4.9pp)·치환
# 160->210 · 누락 51->120. 96px 축소가 실촬 잡음을 지우는 저역통과
# 역할이었다(docs/raw/2026-10-03.md Case 12). 배포 리더 v8 체크포인트도
# 96 기준이다.
IN_H, IN_W = 96, 144
# 시간축은 폭을 4로 줄여 36. CTC 는 길이 3 라벨에 최소 2*3+1=7 스텝이 필요하니
# 넉넉하다. 너무 늘리면 blank 만 배우고 너무 줄이면 붙은 자리를 못 가른다.
TIME_STEPS = IN_W // 4

SEED = 20260916


def encode(label):
    return [CHARSET.index(c) for c in label]


def decode_greedy(logits):
    """CTC greedy — 연속 중복을 접고 blank 를 지운다."""
    best = logits.argmax(-1)
    out = []
    for seq in best:
        prev, s = -1, []
        for k in seq.tolist():
            if k != prev and k != BLANK:
                s.append(CHARSET[k])
            prev = k
        out.append("".join(s))
    return out


def decode_beam(logits, beam_width=5):
    """CTC prefix beam search — 자릿수 누락 감소용.

    2026-10-03 재작성(사람 승인 '진행'). 구판의 두 버그:
    ①같은 문자의 연속을 무조건 접었다 — CTC 에서 실제 연속(예: '77')은
    사이에 blank 가 있어야 성립하는데 상태를 안 들고 있어 그 경로를
    잃었다. ②경로가 같은 prefix 로 수렴할 때 max 로 받았다 — 합산이
    정석. 그래서 beam=1 조차 greedy 와 불일치(78% vs 92%)했다.
    재판: beam=1 은 greedy 와 정확히 일치해야 한다(CTC_sanity 검증).
    상태 = (prefix, 끝이 blank 인가) 두 확률 p_b/p_nb 를 선형 합산.
    """
    import math
    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    out = []
    for b in range(probs.shape[0]):
        lp = probs[b]                       # T x C
        T = lp.shape[0]
        # beams: prefix(tuple) -> [p_b, p_nb]  (blank로 끝남/끝나지 않음)
        beams = {(): [1.0, 0.0]}
        for t in range(T):
            nxt = {}
            for pre, (pb, pnb) in beams.items():
                p_tot = pb + pnb
                last = pre[-1] if pre else None
                # blank — 상태만 blank 로
                k = pre
                r = nxt.setdefault(k, [0.0, 0.0])
                r[0] += p_tot * lp[t, BLANK]
                for c in range(len(CHARSET)):
                    ch = CHARSET[c]
                    p = p_tot * lp[t, c]
                    if ch == last:
                        # 중복: 끝이 문자인 경로만 접힘(nb 유지),
                        # blank 뒤 재등장 = 실제 연속(nb 경로로 확장)
                        r = nxt.setdefault(pre, [0.0, 0.0])
                        r[1] += pnb * lp[t, c]
                        k2 = pre + (ch,)
                        r2 = nxt.setdefault(k2, [0.0, 0.0])
                        r2[1] += pb * lp[t, c]
                    else:
                        k2 = pre + (ch,)
                        r2 = nxt.setdefault(k2, [0.0, 0.0])
                        r2[1] += p_tot * lp[t, c]
            beams = dict(sorted(nxt.items(),
                                key=lambda kv: -(kv[1][0] + kv[1][1]))
                         [:beam_width])
        best = max(beams.items(), key=lambda kv: kv[1][0] + kv[1][1])
        out.append("".join(best[0]))
    return out


# ─── 데이터 ───────────────────────────────────────────────────────────────
class BandCrops(torch.utils.data.Dataset):
    """COCO 세트의 상자로 크롭해 (1,IN_H,IN_W) 회색조와 라벨을 낸다.

    상자 출처가 둘이다:
      - boxes=None        매니페스트의 정답 상자
      - boxes=<jsonl>     infer_synthband.py 가 낸 예측 상자
    다음 카드가 예측 상자로 학습하므로 여기서 갈래를 미리 열어 둔다.
    크롭은 **펴지 않고** IN_W×IN_H 로 늘린다 — 상자 종횡비가 1.31~1.84 로
    흩어져 있어 늘리는 것 자체가 리더가 견뎌야 할 변형이다.
    """

    def __init__(self, set_dir, split="train2017", boxes=None, limit=None,
                 jitter=0.0, aug=False, aug_paddle=False):
        self.root = Path(set_dir)
        self.split = split
        self.bound_targets_sha256 = None
        if (self.root / "bound_targets_v2.jsonl").exists():
            from certified_reader_inputs import load_bound_reader_set
            if boxes is not None or jitter or aug or aug_paddle or split != "train2017":
                raise ValueError("approved tensors require the original split, pixels and crop")
            self.items, self._certified, self.skipped, self.bound_targets_sha256 = load_bound_reader_set(
                self.root, IN_H, IN_W)
            if limit:
                self.items = random.Random(SEED).sample(self.items, min(limit,len(self.items)))
            self.jitter, self.aug, self.aug_paddle = 0., False, False
            return
        if (self.root / "targets_v2.jsonl").exists():
            raise ValueError("reader training needs adjudicated crops; raw v2 targets cannot use legacy labels")
        coco = json.loads((self.root / "annotations" /
                           f"instances_{split}.json").read_text(encoding="utf-8"))
        labels = {}
        has_band = {}
        for line in (self.root / "manifest.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                if m.get("target_schema_version") is not None:
                    raise ValueError("reader training needs bound targets for a versioned manifest")
                # 거절 학습(2026-11-15 설계 §4): 음성 행은 label=None —
                # 빈 문자열로 읽어 "길이 0 CTC 타깃"이 되게 한다.
                labels[f"{m['id']}.png"] = m["label"] or ""
                has_band[f"{m['id']}.png"] = bool(m.get("has_band", 1))

        if boxes:
            src = {}
            for line in Path(boxes).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r["pred"]:
                        src[r["file_name"]] = r["pred"]
            self.skipped = sum(1 for im in coco["images"]
                               if im["file_name"] not in src)
        else:
            src = {}
            gt = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
            for im in coco["images"]:
                if im["id"] not in gt:
                    # 정답 상자 모드는 양성만 — 음성 크롭 학습은 검출기 제안
                    # 상자 jsonl 경로로만 한다(설계 §4: 검출기가 속은 크롭).
                    continue
                b = gt[im["id"]]
                src[im["file_name"]] = [b[0], b[1], b[0] + b[2], b[1] + b[3]]
            self.skipped = 0

        self.items = [(f, src[f], labels[f]) for f in
                      (im["file_name"] for im in coco["images"]) if f in src]
        if limit:
            rng = random.Random(SEED)
            self.items = rng.sample(self.items, min(limit, len(self.items)))
        self.jitter = jitter
        # v10 축 1 — 같은 숫자 연속 오버샘플(2026-10-03). 실사진 연속 접힘
        # 13장(211→21·99→9): CTC 가 '11'을 blank 없이 접는 정렬을 학습한다.
        # 깨끗한 연속 크롭 71개 중 1건만 접혀 편향은 미미하지만 조건
        # 트리거(blur·저대비)에 대비해 연속 표본을 2배로 늘린다.
        # sample_value 의 실측 분포(정본)는 건드리지 않는다 — 복제만.
        if aug:
            import re as _re
            dups = [it for it in self.items
                    if _re.search(r"(.)", it[2])]
            self.items += dups
        self.aug = aug
        self.aug_paddle = aug_paddle
        self.aug_rng = random.Random(SEED + 7)  # 재현성 — 고정 시드
        # RAM 패딩 크롭 캐시(2026-11-18): 매 접근마다 전체 프레임(896×516
        # PNG ≈ 462KB)을 imread 해 GPU 가 23% 밖에 안 쓰던 데이터 병목을
        # 없앤다. 지터가 상자를 밀 수 있는 폭 + 여유 2px 을 포함해 미리
        # 잘라 두고(전체의 약 92MB), __getitem__ 은 프레임 좌표로 계산한
        # 뒤 캐시 좌표로 옮겨 자른다 — 좌표 계산은 구버전과 동일하다.
        # 검출기 상자가 프레임 밖으로 나온 극소수 행(전체 프레임 폴백)만
        # 프레임을 통째로 담는다.
        self._pc, self._full = {}, {}
        for f, box, _ in self.items:
            if f in self._pc or f in self._full:
                continue                      # aug 오버샘플 중복행은 공유
            img = cv2.imread(str(self.root / self.split / f), cv2.IMREAD_GRAYSCALE)
            x0, y0, x1, y1 = box
            W, H = img.shape[1], img.shape[0]
            bx0, by0, bx1, by1 = (int(v) for v in box)
            if not (0 <= bx0 < bx1 <= W and 0 <= by0 < by1 <= H):
                self._full[f] = img           # 지터 붕괴 폴백이 프레임 전체를 쓰는 행
                continue
            px = (x1 - x0) * self.jitter + 2.0
            py = (y1 - y0) * self.jitter + 2.0
            PX0 = max(0, int(x0 - px)); PY0 = max(0, int(y0 - py))
            PX1 = min(W, int(x1 + px) + 1); PY1 = min(H, int(y1 + py) + 1)
            self._pc[f] = (img[PY0:PY1, PX0:PX1], PX0, PY0, W, H)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        fname, box, label = self.items[i]
        if self.bound_targets_sha256 is not None:
            return (torch.from_numpy(self._certified[fname].copy()), torch.tensor(encode(label), dtype=torch.long),
                    len(label), label)
        if fname in self._pc:                  # RAM 캐시(2026-11-18)
            pad, PX0, PY0, W, H = self._pc[fname]
        else:                                  # 프레임 밖 상자 — 전체 폴백용
            pad = self._full[fname]; PX0 = PY0 = 0
            W, H = pad.shape[1], pad.shape[0]
        x0, y0, x1, y1 = box
        if self.jitter:
            w, h = x1 - x0, y1 - y0
            r = np.random.uniform(-self.jitter, self.jitter, 4)
            x0 += r[0] * w; x1 += r[1] * w; y0 += r[2] * h; y1 += r[3] * h
        x0 = max(0, int(x0)); y0 = max(0, int(y0))
        x1 = min(W, int(round(x1))); y1 = min(H, int(round(y1)))
        if x1 - x0 < 4 or y1 - y0 < 4:          # 지터가 상자를 뭉갠 경우
            x0, y0, x1, y1 = [int(v) for v in box]
        if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
            # 검출기 상자가 프레임 밖으로 완전히 나온 극단(음성 크롭 포함) —
            # 전체 프레임 크롭으로 떨어진다. 빈 배열을 resize 하는 즉사보다
            # 낫다(2026-11-15 스모크에서 실제로 냈다).
            x0, y0, x1, y1 = 0, 0, W, H
        crop = cv2.resize(pad[y0 - PY0:y1 - PY0, x0 - PX0:x1 - PX0],
                          (IN_W, IN_H))
        if self.aug_paddle:
            # 2026-11-19 — PaddleOCR RecAug 방식 대응(아이디어만, 자체 구현:
            # 라이선스 방침상 코드 복사 없음). 그쪽은 blur·noise·대비·crop
            # 을 각 40% 확률로 '리더가 받는 크롭'에 직접 입힌다. 우리 v10
            # 증강(15%x3)은 제품 파인튜닝 스택에서 역행(89.9→86.3)해 축소한
            # 값 — 밑바닥 합성 스택에서 재측정한다. 극성 반전은 Paddle 이
            # 랜덤으로 주지만 우리는 렌더 층 프로파일 속성으로 이미 다룬다
            # (여기 넣지 않는다). 연속 오버샘플도 끈다 — n 이 같아야 GEN9
            # 리더와 짝 비교가 된다. 분기 추첨 6개로 흐름 고정.
            g = self.aug_rng.random
            _a, _b, _c, _d, _e, _f = (g(), g(), g(), g(), g(), g())
            if _a < 0.40:                      # 대비 감소 0.5~0.9배
                f = self.aug_rng.uniform(0.5, 0.9)
                m = float(crop.mean())
                crop = np.clip(m + (crop.astype(np.float32) - m) * f,
                               0, 255).astype(np.uint8)
            if _b < 0.40:                      # 가우시안 blur(k=5, 고정)
                crop = cv2.GaussianBlur(crop, (5, 5), 1.0)
            if _c < 0.40:                      # 소각도 회전 ±6도
                ang = self.aug_rng.uniform(-6.0, 6.0)
                M = cv2.getRotationMatrix2D((IN_W/2, IN_H/2), ang, 1.0)
                crop = cv2.warpAffine(crop, M, (IN_W, IN_H),
                                      flags=cv2.INTER_LINEAR,
                                      borderValue=int(crop.mean()))
            if _d < 0.40:                      # 가우시안 노이즈 σ 3~12
                sg = self.aug_rng.uniform(3.0, 12.0)
                crop = np.clip(crop.astype(np.float32)
                               + np.random.normal(0.0, sg, crop.shape),
                               0, 255).astype(np.uint8)
            if _e < 0.40:                      # 상/하단 가장자리 crop 1~4px
                ch = int(round(self.aug_rng.uniform(1, 4)))
                crop = crop[ch:, :] if _f < 0.5 else crop[:-ch, :]
                crop = cv2.resize(crop, (IN_W, IN_H))
        elif self.aug:
            # v10 축 2~4 — 리더 크롭 조건 변형(2026-10-03). 실사진 오독
            # 지도(사람 순회 관찰 8건)의 축: 저대비 58장(2406·41: 대비 28~53
            # — 0이 7로, 1이 소실)·blur(347: 99→9 상단 흐림)·기울기(2366:
            # 178→78). 합성 패널이 아니라 **리더가 받는 크롭**에만 준다 —
            # 검출기 학습 데이터는 오염하지 않는다. rng 소비는 항상 4개
            # (값·분기 무관 — 흐름 보존).
            g = self.aug_rng.random
            # 2026-10-03 밤 강도 완화 — v10(35%x3)이 원본 분포를 희석해
            # 89.9->86.3 역행. 확률 15%·대비 하한 0.5·회전 ±6도.
            _a, _b, _c, _d = g(), g(), g(), g()
            if _a < 0.15:                      # 대비 감소 0.5~0.9배
                f = self.aug_rng.uniform(0.5, 0.9)
                m = float(crop.mean())
                crop = np.clip(m + (crop.astype(np.float32) - m) * f,
                               0, 255).astype(np.uint8)
            if _b < 0.15:                      # 가우시안 blur(약하게)
                k = 2 * int(round(self.aug_rng.uniform(1, 2.0))) + 1
                crop = cv2.GaussianBlur(crop, (k, k), 0)
            if _c < 0.15:                      # 소각도 회전 ±6도
                ang = self.aug_rng.uniform(-6.0, 6.0)
                M = cv2.getRotationMatrix2D((IN_W/2, IN_H/2), ang, 1.0)
                crop = cv2.warpAffine(crop, M, (IN_W, IN_H),
                                      flags=cv2.INTER_LINEAR,
                                      borderValue=int(crop.mean()))
        t = torch.from_numpy(crop).float().div_(255.).sub_(0.5).unsqueeze(0)
        return t, torch.tensor(encode(label)), len(label), label


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    ys = torch.cat([b[1] for b in batch])
    lens = torch.tensor([b[2] for b in batch])
    return xs, ys, lens, [b[3] for b in batch]


# ─── 모델 ─────────────────────────────────────────────────────────────────
class CRNN(nn.Module):
    """작은 CRNN. 높이는 전부 접고 폭만 4로 줄여 시간축으로 남긴다."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        def blk(i, o, pool):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(pool))

        self.cnn = nn.Sequential(
            blk(1, 32, (2, 2)),      # 48 x 72
            blk(32, 64, (2, 2)),     # 24 x 36
            blk(64, 128, (2, 1)),    # 12 x 36
            blk(128, 128, (2, 1)),   #  6 x 36
            blk(128, 256, (2, 1)),   #  3 x 36
        )
        # 높이는 5단 풀링(2^5=32)으로 접힌다 — 96→3, 128→4. 2026-10-03
        # v9 해상도 상향 때 256*3 하드코딩이 matmul shape 오류로 드러났다.
        self.proj = nn.Linear(256 * (IN_H // 32), 256)
        self.rnn = nn.LSTM(256, 192, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.1)
        self.head = nn.Linear(192 * 2, num_classes)

    def forward(self, x):
        f = self.cnn(x)                        # B,256,3,36
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)
        f = torch.relu(self.proj(f))
        f, _ = self.rnn(f)
        return self.head(f)                    # B,T,NUM_CLASSES


# ─── 학습 / 평가 ──────────────────────────────────────────────────────────
def _targets_subset(ys, lens, idx):
    """cat 된 타깃에서 idx 표본들의 가변길이 타깃만 다시 cat 한다."""
    if idx.numel() == 0:
        return ys.new_zeros((0,))
    off = torch.cat([torch.zeros(1, dtype=torch.long),
                     lens.cumsum(0)[:-1]])
    return torch.cat([ys[int(off[k]):int(off[k] + lens[k])]
                      for k in idx.tolist()])


def run_epoch(model, loader, crit, opt, dev):
    """빈 타깃(길이 0) 음성 크롭과 양성을 한 배치에서 **따로 평균**해 더한다
    (설계 §4 '양성·음성 loss를 별도로 평균내고 가중을 기록한다'). CTC 의
    reduction=mean 은 타깃 길이 합으로 나누므로 섞으면 음성(길이 0) 의
    기여가 양성 라벨 길이에 좌우된다 — 분리가 그 통제다."""
    model.train()
    tot = n = 0
    for xs, ys, lens, _ in loader:
        xs = xs.to(dev)
        logits = model(xs)
        lp = logits.log_softmax(-1).permute(1, 0, 2)       # T,B,C
        inl = torch.full((xs.size(0),), logits.size(1), dtype=torch.long)
        pos_m = lens > 0
        loss = 0.0
        if bool(pos_m.any()):
            i = torch.nonzero(pos_m).squeeze(1)
            loss = loss + crit(lp[:, i], _targets_subset(ys, lens, i),
                               inl[i], lens[i])
        if bool((~pos_m).any()):
            j = torch.nonzero(~pos_m).squeeze(1)
            loss = loss + crit(lp[:, j], ys.new_zeros((0,)),
                               inl[j], lens[j])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        tot += loss.item() * xs.size(0); n += xs.size(0)
    return tot / n


@torch.no_grad()
def evaluate(model, loader, dev, dump=None, beam=0):
    model.eval()
    ok = n = 0
    wrong = []
    for xs, _, _, labels in loader:
        logits = model(xs.to(dev)).cpu()
        pred = decode_beam(logits, beam) if beam > 0 else decode_greedy(logits)
        for p, g in zip(pred, labels):
            ok += int(p == g); n += 1
            if p != g and len(wrong) < 20:
                wrong.append((g, p))
    if dump and wrong:
        print(f"  오독 예시(최대 20): {wrong}")
    return ok / n, n


def loaders(ds, bs, shuffle=True, workers=8):
    # num_workers=8 + pin_memory(2026-11-17) — 그리고 2026-11-18 RAM 패딩
    # 크롭 캐시(BandCrops.__init__)로 매-접근 imread 를 없앴다. 리더는
    # 모델이 작아(2.3M·144×96) GPU 계산 자체는 ~60ms/iter 다 — 데이터
    # 경로가 곧 에폭 시간이다.
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle,
                                       collate_fn=collate, num_workers=workers,
                                  persistent_workers=workers > 0,
                                  pin_memory=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["overfit", "train", "eval", "measure"])
    ap.add_argument("--set", default=str(HERE / "synth_coco" / "B"))
    ap.add_argument("--split", default="train2017")
    ap.add_argument("--boxes", default=None, help="예측 상자 jsonl(없으면 정답 상자)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--paddle-aug", action="store_true",
                    help="PaddleOCR RecAug급 크롭 증강(각 40%: 대비·blur·"
                         "회전·노이즈·가장자리crop). 2026-11-19 재측정 실험.")
    ap.add_argument("--aug", action="store_true",
                    help="v10 크롭 변형(대비·blur·회전)+연속 오버샘플")
    ap.add_argument("--out", default=str(HERE / "reader_crnn"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--beam", type=int, default=0,
                    help=">0 이면 beam search(k=값)로 디코딩")
    ap.add_argument("--save-epoch-every", type=int, default=5,
                    help="N에폭마다 ep<N>.pt 저장(에폭 곡선용, 0=끔)")
    ap.add_argument("--resume", default=None,
                    help="이 체크포인트에서 학습을 잇는다 — --epochs 는 총 "
                         "목표 에폭. opt·sched 상태가 있으면 완전 이어받기, "
                         "없으면(옛 형식) 가중치 웜스타트")
    args = ap.parse_args()

    if args.cmd == "measure":
        # IN_H/IN_W 의 종횡비 근거를 내는 자. 상수를 바꾸려면 이걸 먼저 돌린다.
        ds = BandCrops(args.set, args.split, args.boxes, jitter=args.jitter, aug=args.aug, aug_paddle=args.paddle_aug)
        ar = np.array([(b[2] - b[0]) / (b[3] - b[1]) for _, b, _ in ds.items])
        lens = np.array([len(l) for _, _, l in ds.items])
        print(f"모집단 {args.set}/{args.split} · 상자 {args.boxes or '정답'} "
              f"· n={len(ar)} (건너뜀 {ds.skipped})")
        print("  종횡비 " + " ".join(f"p{q}={np.percentile(ar, q):.3f}"
                                   for q in (5, 25, 50, 75, 95)))
        print(f"  라벨 길이 " + " ".join(
            f"{k}자리={int((lens == k).sum())}" for k in sorted(set(lens.tolist()))))
        print(f"  현재 상수: IN_H={IN_H} IN_W={IN_W} (종횡비 {IN_W/IN_H:.3f}) "
              f"· TIME_STEPS={TIME_STEPS} · MAX_LABEL={MAX_LABEL}")
        return 0

    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model = CRNN().to(dev)
    crit = nn.CTCLoss(blank=BLANK, zero_infinity=True)

    if args.cmd == "overfit":
        # 구현이 학습되는지만 본다. 성적이 아니다(AC#1).
        ds = BandCrops(args.set, args.split, args.boxes, limit=50)
        ld = loaders(ds, 16)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        print(f"과적합 확인: {len(ds)}장 (모집단 {args.set}/{args.split})")
        for ep in range(1, 801):
            loss = run_epoch(model, ld, crit, opt, dev)
            if ep % 20 == 0 or ep == 1:
                acc, n = evaluate(model, loaders(ds, 32, False), dev)
                print(f"  ep{ep:3d} loss {loss:.4f}  완전일치 {acc*100:.1f}% (n={n})")
                if acc >= 1.0:
                    print(f"과적합 도달: 완전일치 100% / {n}장 · {ep} 에폭")
                    torch.save({"model": model.state_dict()}, out / "overfit50.pt")
                    return 0
        print("과적합 실패 — 구현을 의심할 것")
        return 1

    if args.cmd == "eval":
        model.load_state_dict(torch.load(args.ckpt, map_location=dev)["model"])
        ds = BandCrops(args.set, args.split, args.boxes)
        acc, n = evaluate(model, loaders(ds, 64, False), dev, dump=True, beam=args.beam)
        print(f"완전일치 {acc*100:.2f}% (n={n}, 모집단 {args.set}/{args.split}, "
              f"상자 {args.boxes or '정답'}, 건너뜀 {ds.skipped})")
        return 0

    # 2026-11-19 결함 수정(사람 지시서 §2): 이 train 경로가 aug/aug_paddle 을
    # 전달하지 않아 --paddle-aug 실험이 증강 없이 재학습됐다(당시 기각 기록은
    # 무효 처리). measure 경로만 전달하고 있던 것이 본결함.
    ds = BandCrops(args.set, args.split, args.boxes, jitter=args.jitter,
                   aug=args.aug, aug_paddle=args.paddle_aug)
    print(f"학습 {len(ds)}장 (모집단 {args.set}, 상자 {args.boxes or '정답'}, "
          f"건너뜀 {ds.skipped})")
    # 체크포인트에 학습 인자를 남긴다(2026-11-19 GEN10D 감사 §5-1): rdr10d
    # 소심화의 원인을 체크포인트로 확인 못 했다 — epoch/acc 만으로는 두 학습의
    # 인자 동일성을 증명할 수 없다. 검출기(train_band)는 예전부터 저장함.
    # 명령행 인자(args)와 데이터셋에 실제 적용된 설정(ds)을 구분해 저장 —
    # 전달 결함이 다시 생기면 두 값이 어긋나는 것으로 잡힌다.
    ck_args = {"cli": {k: v for k, v in vars(args).items()
                       if isinstance(v, (int, float, str, bool, type(None)))},
               "dataset": {"jitter": ds.jitter, "aug": ds.aug,
                           "aug_paddle": ds.aug_paddle, "n_items": len(ds),
                           "boxes": str(args.boxes), "bound_targets_sha256": ds.bound_targets_sha256}}

    ld = loaders(ds, args.batch, workers=4)
    # RAM 캐시(2026-11-18) 이후 항목당 비용이 ~0.4ms 로 떨어져 워커 수가
    # 크게 필요 없다. 학습 4기(데이터와 GPU 를 겹치게), 평가 0기(싱글
    # 스레드로도 2초 — 스폰 시 92MB 피클을 8번 나르던 비용이 사라진다).
    ld_eval = loaders(ds, 64, False, workers=0)   # 루프 밖 1회 — 매 에폭 새
                                       # 로더는 워커를 에폭마다 재생성했다
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    best = -1.0
    start_ep = 1
    if args.resume:
        # 학습 이어받기(2026-10-06 사람: "학습완료하면 우리학습에 이어하기
        # 가능하도록 만들자") — --resume <ckpt> 로 이전 학습을 잇는다.
        # 옵티마이저·스케줄러 상태가 있으면(아래 저장 형식) 완전 이어받기,
        # 없으면(옛 체크포인트) 가중치 웜스타트로 출발. --epochs 는
        # '총 목표 에폭'이다 — ep60 에서 재개해 --epochs 300 을 주면
        # 61~300 을 돈다.
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        start_ep = int(ck.get("epoch", 0)) + 1
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            print(f"이어받기(완전): {args.resume} ep{ck.get('epoch')}부터 "
                  f"-> ep{start_ep}~{args.epochs}")
        else:
            print(f"이어받기(웜스타트, 옵티마이저 상태 없음): {args.resume} "
                  f"가중치만, ep{start_ep}~{args.epochs} (스케줄 신규)")
        best = float(ck.get("acc", -1.0))
    if start_ep > args.epochs:
        raise SystemExit(f"재개 지점(ep{start_ep})이 목표({args.epochs})보다 "
                         f"크다 — --epochs 를 늘려라")
    for ep in range(start_ep, args.epochs + 1):
        loss = run_epoch(model, ld, crit, opt, dev)
        sched.step()
        acc, n = evaluate(model, ld_eval, dev)
        print(f"  ep{ep:3d} loss {loss:.4f}  학습셋 완전일치 {acc*100:.2f}% (n={n})")
        # 에폭 간격 저장(2026-10-06 사람: "최대 데이터에서 에포크를 여러번 뽑는
        # 게 좋아보인다") — best 선정('첫 100% 에폭')이 유일한 선택이던 것을
        # 재 측정 가능한 곡선으로 바꾼다. 검출기 --save-every 와 같은 역할.
        # 기본 켬(5): 전량점이 체인이 굽는 그대로 에폭 체크포인트를 남기게.
        if args.save_epoch_every and ep % args.save_epoch_every == 0:
            torch.save({"model": model.state_dict(), "epoch": ep, "acc": acc,
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "args": ck_args},
                       out / f"ep{ep}.pt")
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "epoch": ep, "acc": acc,
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "args": ck_args},
                       out / "best.pt")
    torch.save({"model": model.state_dict(), "epoch": args.epochs,
                "acc": acc, "opt": opt.state_dict(),
                "sched": sched.state_dict(), "args": ck_args},
               out / "last.pt")
    print(f"최고 학습셋 완전일치 {best*100:.2f}% -> {out/'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
