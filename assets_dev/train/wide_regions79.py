"""79차 모델 — 넓은 LCD 리더가 세로 위치를 유지하도록: 72차 WideReader 의 CTC 쪽 세로 풀링만 겹치는 세로 구획 평균으로 바꾼다 (2026-11-29).
카드 "넓은 LCD 리더가 세로 위치를 유지하도록 학습한다" (AC#1).

72차 WideReader 의 enc/proj/seq/aux·생성 순서·가중치 이름을 그대로 물려받는다(같은 시드 → 같은 초기 텐서, 같은 파라미터 수).
바뀌는 것은 features [B,256,20,32] 를 seq 에 넣기 전의 세로 집계뿐이다:
  72차 B(원본): 전체 높이 평균 — f.mean(dim=2, keepdim=True) → [B,256,1,32]
  79차 G      : 채널을 순서대로 64씩 4그룹. 그룹 0은 세로 인덱스 [0:20], 그룹 1 [0:12], 그룹 2 [4:16], 그룹 3 [8:20] 에서
                각각 height mean(keepdim=True), 채널 순서대로 이어 붙여 [B,256,1,32] → 같은 seq(1×1 conv) 에 넣는다.
                0-based, end-exclusive. 위치 힌트·새 파라미터·게이트 없음.
aux(보조 획 헤드)는 종전처럼 평균 전 전체 feature 에 연결한다. forward 와 forward_aux 의 CTC 경로는 같은 함수(self.ctc)를 쓴다.
입력 256×160(가로×세로) 회색/255−0.5 — 학습 입력·손실·시드·계획은 train_wide_regions79.py 가 72차 와 같게 유지한다.
"""
import torch

from train_wide_glyph_72 import WideReader

REGIONS = ((0, 20), (0, 12), (4, 16), (8, 20))     # (시작, 끝) — 세로 인덱스, end-exclusive
GROUP = 64                                          # 채널 그룹 크기 (256 / 4)
FEAT_H = 20                                         # features 의 세로 길이 (160 / 8)


def region_pool(f):
    """[B,256,20,32] → [B,256,1,32]. 채널 g*64:(g+1)*64 은 REGIONS[g] 세로 구획의 평균. 구획을 벗어난 세로 위치는 그 그룹에 0 으로 들어간다(평균 범위 밖)."""
    B, C, H, W = f.shape
    assert C == GROUP * len(REGIONS) and H == FEAT_H, (f.shape, REGIONS)
    return torch.cat([f[:, g * GROUP:(g + 1) * GROUP, a:b].mean(dim=2, keepdim=True) for g, (a, b) in enumerate(REGIONS)], dim=1)


class RegionReader(WideReader):
    """72차 WideReader 와 같은 층·초기화 — 세로 집계만 region_pool."""

    def pool(self, f):
        return region_pool(f)

    def ctc(self, f):
        """CTC 경로의 유일한 함수 — forward·forward_aux 모두 여기를 지난다."""
        return self.seq(self.pool(f)).squeeze(2)                # (B,C,W)

    def forward(self, x):                                       # 배포 경로 — 보조 헤드 무관
        return self.ctc(self.features(x))

    def forward_aux(self, x):
        f = self.features(x)
        return self.ctc(f), self.aux(f).squeeze(1)


class MeanReader(WideReader):
    """72차 B 원본 경로(전체 높이 평균)를 같은 식으로 쓴 것 — 제어 학습·스모크 대조용. WideReader.forward 와 비트 동치여야 한다."""

    def pool(self, f):
        return f.mean(dim=2, keepdim=True)

    def ctc(self, f):
        return self.seq(self.pool(f)).squeeze(2)

    def forward(self, x):
        return self.ctc(self.features(x))

    def forward_aux(self, x):
        f = self.features(x)
        return self.ctc(f), self.aux(f).squeeze(1)
