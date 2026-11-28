"""58차 사전 확인(모델 호출 없음) — 입력 정의·반올림·풀 프레임 동일성 (2026-11-26).

재현(assets_dev/train, melotts python -B -u): precheck_input_58.py
보는 것: ① 57차 합성 A 가 쓴 letterbox(pool.gray(i)) 가 풀에 저장된 실제 프레임 frames_u8[i] 와 같은지
        ② uint8 → float32/255 → *255 의 반올림(astype truncation 대 rint)
        ③ 57차 판 5장의 저장 입력 PNG 를 같은 경로로 다시 만들어 픽셀 비교
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from candidate_paths_smoke import frame_tensor          # noqa: E402
from train_band import letterbox                        # noqa: E402
import compare_scale_2k as cs                           # noqa: E402
import score_w_real as sw                               # noqa: E402

D57 = HERE / "_diag" / "scoregap57_20261126"
pool = cs.Pool(HERE / "_diag" / "scale_pool_20261123")
rows = json.loads((D57 / "rows_synth.json").read_text(encoding="utf-8"))
by_seed = {r["seed"]: r for r in pool.rows}
same, diff, lb_diff, tensor_diff = 0, [], [], []
for r in rows:
    i = by_seed[r["seed"]]["i"]
    assert i == r["i"], (i, r["i"])
    g = pool.gray(i)
    lb, rr, dx, dy = letterbox(g, 416)
    f = pool.frames_u8[i]
    if np.array_equal(lb, f):
        same += 1
    else:
        d = lb.astype(np.int16) - f.astype(np.int16)
        diff.append((i, int(np.abs(d).max()), int(np.count_nonzero(d))))
    pr = pool.rows[i]["letterbox"]
    lb_diff.append((abs(pr["r"] - rr), abs(pr["dx"] - dx), abs(pr["dy"] - dy)))
    t1 = frame_tensor(g)[0].numpy()
    t2 = torch.from_numpy(f).float().div(255).numpy()
    tensor_diff.append(int(np.count_nonzero(t1 != t2)))
print("synth 120: letterbox(gray)==frames_u8", same, "| differ", len(diff), diff[:8])
print("letterbox param max diff r/dx/dy", np.max(np.abs(np.array(lb_diff)), axis=0).tolist())
print("tensor count_nonzero(t_gray != t_frame) total", int(sum(tensor_diff)), "max per scene", max(tensor_diff))

v = np.arange(256, dtype=np.uint8)                       # uint8 왕복: (u8/255)*255 를 그냥 astype(uint8) 했을 때 틀리는 값
back = torch.from_numpy(v).float().div(255).numpy() * 255
bad_trunc = v[back.astype(np.uint8) != v]
bad_rint = v[np.rint(back).astype(np.uint8) != v]
print("astype(uint8) truncation wrong values:", bad_trunc.size, bad_trunc[:20].tolist())
print("rint wrong values:", bad_rint.size, bad_rint[:20].tolist())

p57 = D57 / "panels"
man = json.loads((D57 / "scoregap57.json").read_text(encoding="utf-8"))["panels"]["manifest"]
fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
photos, _i, _m, _miss = sw.build_lists(fz, None)
by_id = {p["id"]: p for p in photos}
for m in man:
    p = by_id[m["id"]]
    arr, _meta = sw.load_display(p["path"])
    lb, rr, dx, dy = letterbox(arr, 416)
    stored = np.asarray(Image.open(p57 / m["input_416"]))
    a = stored.astype(np.int16) - lb.astype(np.int16)
    print("57 panel", m["panel"], m["corpus"], "stored-vs-rederived: equal", np.array_equal(stored, lb), "| max|d|", int(np.abs(a).max()),
          "| n diff px", int(np.count_nonzero(a)), "| pad-val px in rederived", int(np.count_nonzero(lb == 114)),
          "| image area", (dx, dy, int(round(arr.shape[1] * rr)), int(round(arr.shape[0] * rr))))
