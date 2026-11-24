"""W 3시드 체크포인트에서 리더 확신도가 높아도 획이 잘리는 장면을 센다 (2026-11-24, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 15차. Codex 2026-11-24 00:41 판정:
"현재 자료에서 예측 confidence 가 높아도 좌우 절단이나 CODE 확정이 남음을 명시."

diagnose_w_3seed.py 는 선택자 top1 점수 기준으로만 잘림을 셌다 — 그 점수는 중앙값이
0.13~0.33 이라 "높은 confidence" 기준이 되지 못한다. 여기서는 **리더 확신도**(앱 규약,
0.85 이상 = 확정)로 가른다: 확신도 0.85 이상 가운데 (a) 좌우로 획이 잘린 장면 (b) 그중
틀리게 읽은 장면 (c) 게이트를 통과해 최종 확정된 장면 가운데 좌우 잘림·오답.

사용(assets_dev/train, melotts):
  python -B -u diagnose_w_conf_cut.py --pool _diag/scale_pool_20261123 --run _diag/scale_2k_20261123 \\
      --three _diag/w_3seed_20261124 --out _diag/w_3seed_conf_cut_20261124.json
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_wide_ab as dw
import diagnose_w_width_decomp as dwde
import verify_path_contract_32 as vpc
from candidate_paths_smoke import (
    CandidateBReader, CandidateBSelector, classify_v2, crop_pixel_range, set_deterministic,
    READ_CONF,
)

HERE = Path(__file__).resolve().parent
DEVICE = cs.DEVICE
BUDGETS = (2000, 3000, 4000)
LEVELS = (0.5, 0.85, 0.95, 0.99)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_sel(path):
    m = dw.SelectorWide(CandidateBSelector().to(DEVICE).eval(), (4, 4), (4, 4)).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE)["state"])
    return m.eval()


def rows_for(sel, rdr, pool, idxs):
    rows = []
    with torch.no_grad():
        for i in idxs:
            x = cs.frame_x(pool.frames_u8, [i])
            obj, sz = sel(x)
            p = car.predict_box(obj, sz)
            orig = car.letterbox_to_original(p["lbx"], *pool.lb(i))
            sides = dwde.cut_sides(pool, i, crop_pixel_range(pool.gray(i).shape, orig)) or {}
            rb = car.run_b(sel, rdr, pool.gray(i), x[0], *pool.lb(i))
            v = classify_v2(p["score"], p["fraction"], rb["text"], rb["confidence"],
                            dict(source="human", value=int(pool.rows[i]["value"])))
            rows.append(dict(i=i, confidence=rb["confidence"], raw_exact=rb["text"] == pool.rows[i]["value"],
                             text=rb["text"], value=pool.rows[i]["value"],
                             lr=sides.get("left", 0) + sides.get("right", 0),
                             tb=sides.get("top", 0) + sides.get("bottom", 0),
                             score=p["score"], outcome=v["outcome"], stage=v["stage"]))
    return rows


def summarize(rows):
    out = {}
    for t in LEVELS:
        hi = [r for r in rows if r["confidence"] >= t]
        lr = [r for r in hi if r["lr"] > 0]
        out[str(t)] = dict(
            n=len(hi), lr_cut=len(lr), tb_cut=sum(1 for r in hi if r["tb"] > 0), any_cut=sum(1 for r in hi if r["lr"] + r["tb"] > 0),
            lr_cut_and_wrong=sum(1 for r in lr if not r["raw_exact"]),
            lr_cut_and_correct=sum(1 for r in lr if r["raw_exact"]),
            wrong=sum(1 for r in hi if not r["raw_exact"]), correct=sum(1 for r in hi if r["raw_exact"]))
    fin = [r for r in rows if r["outcome"] in ("correct", "wrong")]
    out["final_confirmed"] = dict(
        n=len(fin), exact=sum(r["outcome"] == "correct" for r in fin), wrong=sum(r["outcome"] == "wrong" for r in fin),
        lr_cut=sum(1 for r in fin if r["lr"] > 0), lr_cut_and_wrong=sum(1 for r in fin if r["lr"] > 0 and r["outcome"] == "wrong"),
        lr_cut_and_exact=sum(1 for r in fin if r["lr"] > 0 and r["outcome"] == "correct"),
        wrong_digit_length=sum(1 for r in fin if r["outcome"] == "wrong" and len(r["text"]) != len(r["value"])),
        wrong_ids=[r["i"] for r in fin if r["outcome"] == "wrong"])
    return out


def main():
    global DEVICE
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"출력 파일이 이미 있다: {args.out}")
    DEVICE = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = DEVICE
    set_deterministic()
    t0 = time.perf_counter()
    pool = cs.Pool(args.pool.resolve())
    run, three = args.run.resolve(), args.three.resolve()
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    tj = json.loads((three / "w_3seed.json").read_text(encoding="utf-8"))
    prev_last = prev["design"]["checkpoints"][-1]
    reader_ck = run / "ckpt" / f"RDR_j50_{prev_last}.pt"
    assert prev["reader"]["j50"]["checkpoint_sha256"][str(prev_last)] == sha_file(reader_ck)
    seeds = tj["design"]["training_seeds"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    assert len(va_idx) == 280
    rdr = CandidateBReader().to(DEVICE).eval()
    rdr.load_state_dict(torch.load(reader_ck, map_location=DEVICE)["state"])
    res = dict(scope="리더 확신도가 높아도 좌우 절단·CODE 확정이 남는 장면 (3시드×2K/3K/4K, 무학습)", gate=dict(reader_sha_ok=True),
               reader=dict(file=reader_ck.name, sha256=sha_file(reader_ck)), seeds=seeds, budgets=BUDGETS,
               rule="확신도 = 앱 규약(eval_reject_stages.conf_of). 좌우 잘림 = 실제 top1 크롭 픽셀 범위 밖으로 나간 획 픽셀이 왼쪽 또는 오른쪽 변에 1개라도 있는 장면.",
               table={}, wrong_texts={})
    for seed in seeds:
        for b in BUDGETS:
            ck = three / f"seed_{seed}" / "ckpt" / f"SEL_w_{b}.pt"
            assert tj["seeds"][str(seed)]["checkpoint_sha256"][str(b)] == sha_file(ck), f"checkpoint hash drift {ck}"
            rows = rows_for(load_sel(ck), rdr, pool, va_idx)
            s = summarize(rows)
            res["table"][f"{seed}:{b}"] = s
            wrong = [r for r in rows if r["outcome"] == "wrong"]
            res["wrong_texts"][f"{seed}:{b}"] = dict(
                n=len(wrong), digit_length_mismatch=sum(1 for r in wrong if len(r["text"]) != len(r["value"])),
                with_lr_cut=sum(1 for r in wrong if r["lr"] > 0),
                examples=[dict(scene=r["i"], value=r["value"], text=r["text"], confidence=round(r["confidence"], 4), lr=r["lr"]) for r in wrong[:12]])
            f = s["final_confirmed"]
            print(f"[{seed} {b}] conf≥0.85: n {s['0.85']['n']} lr_cut {s['0.85']['lr_cut']}(wrong {s['0.85']['lr_cut_and_wrong']}) "
                  f"tb_cut {s['0.85']['tb_cut']} | conf≥0.99: n {s['0.99']['n']} lr_cut {s['0.99']['lr_cut']}(wrong {s['0.99']['lr_cut_and_wrong']}) "
                  f"| final confirmed {f['n']} exact {f['exact']} wrong {f['wrong']} · wrong with lr_cut {f['lr_cut_and_wrong']} "
                  f"· wrong digit-length mismatch {f['wrong_digit_length']}", flush=True)
    res["environment"] = dict(torch=torch.__version__, device=DEVICE)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), w_3seed_json_sha256=sha_file(three / "w_3seed.json"))
    args.out.write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), sha256=sha_file(args.out))), flush=True)


if __name__ == "__main__":
    main()
