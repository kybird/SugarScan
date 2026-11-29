"""80차 평가 연기 — 학습 스모크 체크포인트(smoke80/ckpt/RDR_{B,G}_200.pt)로 평가·재집계·판정 코드 경로만 돌려 본다. 판정 수치는 의미 없다.
--limit 은 필수이고 출력은 _diag/wide_regions_replication80_20261129/eval_smoke/ 하나다 — 정본 eval/ 에는 쓰지 않는다(물리적 분리).
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_wide_regions80_smoke.py --smoke --limit 12
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import eval_wide_regions80_core as core

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", required=True)
    ap.add_argument("--limit", type=int, required=True, help="집합마다 앞 N장만")
    a = ap.parse_args()
    assert a.limit > 0, "--limit 은 1 이상"
    core.run(core.SMOKEDIR, a.limit, True)
