"""36차 3단계 — 리더 A/B 재학습 (2026-11-25).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 14:21 판정(원문): "훈련: 기존 r5k와 같은 Reader
구조·초기 시드·지터·5000 스텝·배치 8. 신규 저대비 노출은 양팔 공통 약 12% 실험 목표이며 양팔 샘플 순서, 노출 총량,
GT/지터 슬롯, 크롭 좌표, 모델/초기화 완전 동일. OFF/ON 한 변수만 다름. 기존 r5k는 참고 수치로만 두고 A/B 모두 재학습.
동일 최종 스텝을 실촬 전에 선택 고정." 14:53: "교차 증명과 시각 검수 통과하면 36차 두 팔 5K 학습과 고정 평가 그대로 실행."

- 팔 A: 확장 풀(기존 1,865 + 신규 저대비 224) 그대로 — 모든 행 OFF.
- 팔 B: 같은 확장 풀에서 저대비 행(c_deg<0.40, 263행)만 ON 회색·크롭(pool_on_lowc.npz)으로 바꾼다. 나머지 행·상자·라벨은 같다.
- 두 팔은 같은 cs.make_plan(train, 5000) 계획, 같은 지터 오차풀(SEL_2000), 같은 초기화, 같은 저장점을 쓴다(cs.train_reader 코드 경로).
- 관문(--arm gate): 기존 풀과 r5k 계획의 앞 250스텝을 같은 경로로 학습해 RDR_j50_250.pt 와 텐서가 같은지 본다 — 하네스가 r5k 경로와
  같다는 증명. 평가는 별도 스크립트(lowc_eval_36.py)다.

사용(assets_dev/train, melotts python -B -u): lowc_train_36.py --arm gate|a|b --ext _diag/lowc_pool_36_20261125 --orig
    _diag/scale_pool_20261123 --run _diag/scale_2k_20261123 --three _diag/w_3seed_20261124 --r5k _diag/reader_budget_20261125 --out <새 폴더>
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, set_deterministic
from lowc_bake_36 import read_npz

HERE = Path(__file__).resolve().parent
STEPS = 5000
CKPTS = [250, 500, 1000, 1500, 2000, 2500, 3000, 3750, 4000, 5000]      # r5k 와 같은 저장점


def sha_file(path):
    return d3.sha_file(path)


def tsha(t):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def init_state():
    """r5k(train_reader_budget)와 같은 난수 소비 순서 — 선택자를 먼저 만든 뒤 리더 초기화."""
    torch.manual_seed(cs.SEED)
    _sel = CandidateBSelector()
    return cs.clone_state(CandidateBReader())


def load_sel(run, dev):
    sel = CandidateBSelector().to(dev).eval()
    sel.load_state_dict(torch.load(run / "ckpt" / "SEL_2000.pt", map_location=dev)["state"])
    return sel


def error_pool_check(pool_rows, rec):
    e = np.abs(np.array([r["e"] for r in pool_rows]))
    return dict(n=len(pool_rows) == rec["n"], iou50=sum(r["iou"] >= .5 for r in pool_rows) == rec["iou50"],
                stroke_full=sum(r["stroke_full"] for r in pool_rows) == rec["stroke_full"],
                median_iou_eq=abs(float(np.median([r["iou"] for r in pool_rows])) - rec["median_iou"]) < 1e-12,
                edge_medians_eq=all(abs(a - b) < 1e-12 for a, b in zip(np.median(e, axis=0), rec["edge_abs_median"])))


class PoolOn:
    """팔 B 용 풀 — 저대비 행만 ON 회색·크롭으로 바꾼다. 그 외 행·메타는 확장 풀 그대로."""

    def __init__(self, base, on):
        self.base, self.on, self._gray = base, on, {}
        self._crops = base.crops.copy()
        self._rows = [dict(r) for r in base.rows]
        for r in self._rows:
            if "crop_tensor_sha256_on" in r:
                self._crops[r["i"]] = on[f"c{r['i']:04d}"]
                r["crop_tensor_sha256"] = r["crop_tensor_sha256_on"]

    @property
    def crops(self):
        return self._crops

    @property
    def rows(self):
        return self._rows

    def gray(self, i):
        if "crop_tensor_sha256_on" not in self.base.rows[i]:
            return self.base.gray(i)
        if i not in self._gray:
            self._gray[i] = self.on[f"g{i:04d}"]
        return self._gray[i]

    def __getattr__(self, name):
        return getattr(self.base, name)


def gates(args, prev):
    r5 = json.loads((args.r5k / "reader_budget.json").read_text(encoding="utf-8"))
    g = dict(reader_2k_sha_ok=sha_file(args.run / "ckpt" / "RDR_j50_2000.pt") == prev["reader"]["j50"]["checkpoint_sha256"]["2000"],
             sel_2000_sha_ok=sha_file(args.run / "ckpt" / "SEL_2000.pt") == prev["selector"]["checkpoint_sha256"]["2000"],
             design_constants_ok=(cs.SEED == prev["design"]["seed"] and cs.PLAN_SEED == prev["design"]["plan_seed"]
                                  and cs.JITTER_SEED == prev["design"]["jitter_seed"] and cs.LR == prev["design"]["lr"]
                                  and cs.BATCH == prev["design"]["batch"] and cs.JIT_SLOTS == 4),
             compare_scale_2k_sha_ok=sha_file(HERE / "compare_scale_2k.py") == r5["hash_bindings"]["compare_scale_2k_sha256"])
    g["passed"] = all(g.values())
    return g


def run_gate(args, out, dev, prev):
    """하네스 동치 관문 — 기존 풀·r5k 계획 앞 250스텝을 같은 경로로 학습해 r5k 의 250 과 텐서를 비교한다."""
    pool = cs.Pool(args.orig)
    tr = [r["i"] for r in pool.rows if r["split"] == "train"]
    plan = cs.make_plan(tr, STEPS)[:250]
    pe = cs.selector_rows(load_sel(args.run, dev), pool, tr)
    err_ok = error_pool_check(pe, prev["selector"]["error_pool"])
    (out / "ckpt").mkdir()
    t0 = time.perf_counter()
    cs.train_reader("j50", cs.JIT_SLOTS, init_state(), pool, plan, [250], [r["e"] for r in pe], out)
    mine = torch.load(out / "ckpt" / "RDR_j50_250.pt", map_location=dev)["state"]
    orig = torch.load(args.r5k / "ckpt" / "RDR_j50_250.pt", map_location=dev)["state"]
    ident = bool(d3.same_state(mine, orig))
    res = dict(scope="36차 학습 하네스 동치 관문 — 기존 풀·r5k 계획 앞 250스텝", error_pool_rebuilt=err_ok, identical_to_r5k_250=ident,
               passed=ident and all(err_ok.values()), seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "gate.json", res)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    if not res["passed"]:
        raise SystemExit("하네스 동치 관문 미통과 — r5k 의 250스텝과 텐서가 다르다 (gate.json 참조)")


def run_arm(args, out, dev, prev, arm):
    """팔 학습 — 두 팔이 같은 계획·오차풀·초기화·저장점을 쓴다. B 만 저대비 행의 입력이 ON 이다."""
    pool = cs.Pool(args.ext)
    tr = [r["i"] for r in pool.rows if r["split"] == "train"]
    va = [r["i"] for r in pool.rows if r["split"] == "val"]
    plan = cs.make_plan(tr, STEPS)
    pe = cs.selector_rows(load_sel(args.run, dev), pool, tr)
    n_ex_tr = sum(1 for r in pool.rows if r["split"] == "train" and not r["new36"])
    err_ok = error_pool_check(pe[:n_ex_tr], prev["selector"]["error_pool"])
    lowc = [r["i"] for r in pool.rows if "crop_tensor_sha256_on" in r]
    va_lowc = {i for i in lowc if pool.rows[i]["split"] == "val"}
    assert all(pool.rows[i]["split"] == "train" for b in plan for i in b), "계획에 train 이 아닌 행이 있다"
    assert not any(i in va_lowc for b in plan for i in b), "val 저대비 행이 계획에 들어갔다"
    p, smoke = pool, None
    if arm == "b":
        p = PoolOn(pool, read_npz(args.ext / "pool_on_lowc.npz"))
        assert all(tsha(p.crops[i]) == pool.rows[i]["crop_tensor_sha256_on"] for i in lowc), "B 의 저대비 크롭이 ON 기록과 다르다"
        assert all(np.array_equal(p.crops[i], pool.crops[i]) for i in range(len(pool.rows)) if i not in set(lowc)), "B 의 정상 대비 크롭이 A 와 다르다"
        # 연기 검증(Codex 15:58) — 지터 슬롯이 ON 회색 픽셀을 실제로 소비하는가: 같은 지터 시드로 OFF 풀과 B 풀에서 잘라 비교
        smoke = []
        pool_e = [r["e"] for r in pe]
        for i in [r["i"] for r in pool.rows if "crop_tensor_sha256_on" in r and r["split"] == "train"][:24]:
            c_on, info = cs.jitter_crop(random.Random(777), pool_e, i, p, p.rows[i]["crop_tensor_sha256"])
            c_off, _ = cs.jitter_crop(random.Random(777), pool_e, i, pool, pool.rows[i]["crop_tensor_sha256"])
            smoke.append(dict(i=i, fallback=bool(info.get("fallback")), differs=not bool(np.array_equal(c_on, c_off)), sha_on=tsha(c_on), sha_off=tsha(c_off)))
    (out / "ckpt").mkdir(parents=True)
    t0 = time.perf_counter()
    shas, info = cs.train_reader(arm, cs.JIT_SLOTS, init_state(), p, plan, CKPTS, [r["e"] for r in pe], out)
    res = dict(scope=f"36차 리더 재학습 — 팔 {arm.upper()}", arm=arm, train_rows=len(tr), val_rows=len(va), lowc_rows=len(lowc),
               lowc_train=sum(1 for i in lowc if pool.rows[i]["split"] == "train"), plan_train_only=True, val_lowc_rows=len(va_lowc), val_lowc_exposure=0,
               jitter_smoke=dict(n=len(smoke) if smoke else 0, differs=sum(s["differs"] for s in smoke) if smoke else 0,
                                 fallbacks=sum(s["fallback"] for s in smoke) if smoke else 0, rows=smoke) if smoke else None,
               plan_sha256=hashlib.sha256(json.dumps(plan).encode()).hexdigest(), checkpoints=CKPTS, updates=info["updates"],
               loss_window_means=info["ctc_loss_window_means"], exposures=info["exposures"], error_pool_existing=err_ok,
               seconds=round(time.perf_counter() - t0, 1), checkpoint_sha256={str(c): v for c, v in shas.items()},
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"),
                                  pool_json_sha256=sha_file(args.ext / "pool.json"),
                                  pool_on_lowc_sha256=sha_file(args.ext / "pool_on_lowc.npz") if arm == "b" else None))
    write_json(out / "train.json", res)
    print(json.dumps(dict(arm=arm, updates=res["updates"], loss=res["loss_window_means"], lowc_train=res["lowc_train"],
                          seconds=res["seconds"], final_sha=res["checkpoint_sha256"]["5000"][:16]), ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", choices=("gate", "a", "b"), required=True)
    ap.add_argument("--ext", type=Path, required=True, help="확장 풀 폴더")
    ap.add_argument("--orig", type=Path, required=True, help="기존 풀 폴더(--arm gate)")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--r5k", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for a in ("ext", "orig", "run", "three", "r5k"):
        setattr(args, a, getattr(args, a).resolve())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    g = gates(args, prev)
    write_json(out / "hash_gate.json", g)
    print(f"gate {json.dumps(g)}", flush=True)
    if not g["passed"]:
        raise SystemExit("해시 관문 미통과 (hash_gate.json 참조)")
    if args.arm == "gate":
        run_gate(args, out, dev, prev)
    else:
        run_arm(args, out, dev, prev, args.arm)


if __name__ == "__main__":
    main()

