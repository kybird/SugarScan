"""80차 정본 평가 — 전량만 돌린다(--limit 인자 없음). 출력은 _diag/wide_regions_replication80_20261129/eval/ 하나다 (카드 AC#1: 정본 평가 기본값은 전량으로 강제).
연기는 별도 파일 eval_wide_regions80_smoke.py 가 eval_smoke/ 에만 쓴다(물리적 분리). 평가 내용은 eval_wide_regions80_core.run 참조.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_wide_regions80.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import eval_wide_regions80_core as core

if __name__ == "__main__":
    core.run(core.CANON, 0, False)
