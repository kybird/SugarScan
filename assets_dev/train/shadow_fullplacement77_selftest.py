"""77차 전 위치 탐색 단위 검사 — 무작위 작은 배열에서 FFT 후보 탐색과 독립 전수 탐색의 적격 이동 집합이 정확히 같은지, 선택 이동이 직접 검사를 통과하는지.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_fullplacement77_selftest.py
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shadow_fullplacement77 as f

rng = np.random.default_rng(77)
t_fft = t_ex = 0.0
n_cases = mism = tot_adm = n_sel = 0
for case in range(60):
    H, W = int(rng.integers(30, 70)), int(rng.integers(30, 70))
    soft = np.zeros((H, W), np.float32)                         # 임의 위치의 작은 블러 사각형(soft>0 지지집합)
    h, w = int(rng.integers(4, 14)), int(rng.integers(4, 14))
    cx, cy = int(rng.integers(w, W - w)), int(rng.integers(h, H - h))
    cv2.rectangle(soft, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), 0.08, -1)
    soft = cv2.GaussianBlur(soft, (5, 5), 0)
    free = rng.random((H, W)) > rng.uniform(0.05, 0.6)
    if case % 2 == 0:                                            # 절반은 큰 자유 영역을 둬서 적격 이동이 생기게 한다
        y0, x0 = int(rng.integers(0, H - 20)), int(rng.integers(0, W - 20))
        free[y0:y0 + 20, x0:x0 + 20] = True
    t = time.perf_counter()
    A = f.admissible_shifts(soft, free)
    t_fft += time.perf_counter() - t
    t = time.perf_counter()
    B = f.exhaustive_shifts(soft, free)
    t_ex += time.perf_counter() - t
    n_cases += 1
    tot_adm += len(B)
    if A != B:
        mism += 1
        print("MISMATCH", case, len(A), len(B), sorted(A - B)[:3], sorted(B - A)[:3])
    sel = f.select_shift(B)
    if sel is not None:
        n_sel += 1
        glass = np.ones((H, W), bool)
        v = f.verify_shift(soft, sel[0], sel[1], glass, glass, ~free)
        assert f.passed(v), (case, sel, v)
        # 고정 순서 (제곱거리, dy, dx): 선택이 집합 안에서 최소인지
        assert sel == min(B, key=lambda d: (d[0] * d[0] + d[1] * d[1], d[1], d[0]))
print("cases", n_cases, "mismatch", mism, "admissible total", tot_adm, "selected", n_sel, "fft s", round(t_fft, 3), "exhaustive s", round(t_ex, 3))
print("order check", f.select_shift({(3, 4), (-3, -4), (0, -5), (5, 0)}))
