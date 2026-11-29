"""79차 학습 기록 재구성 — 학습 본체는 끝났지만(제어 5K 동치 34/34 → G 20K 1회, 체크포인트 3개·train_G.json 저장) 학습 자가
마지막 train79.json 조립 줄에서 중복 키워드 인자(TypeError: dict() got multiple values for keyword argument 'train72_json')로 끝났다.
**학습을 다시 돌리지 않는다.** 저장된 산출(prereg79.json·train_ctrl.json·ckpt_ctrl/RDR_mean_5000.pt·train_G.json·ckpt/RDR_G_{step}.pt)에서
train79.json 을 같은 구조로 재구성한다. 원인·고친 학습 자 해시를 기록에 남긴다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u train_wide_regions79_finalize.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
D79 = HERE / "_diag" / "wide_vertical_regions79_20261129"
CKPTS = [5000, 10000, 20000]
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha_file = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out = D79 / "train79.json"
    if out.exists():
        raise SystemExit("train79.json 이 이미 있다 — 덮어쓰지 않는다.")
    pre, ctrl, armG, tr72 = J(D79 / "prereg79.json"), J(D79 / "train_ctrl.json"), J(D79 / "train_G.json"), J(D72 / "train72.json")
    hb = dict(pre["hash_bindings"])
    ref_path = D72 / "ckpt" / "RDR_B_5000.pt"
    assert hb["RDR_B_5000_72"] == sha_file(ref_path), "72차 RDR_B_5000.pt 이 봉인 뒤 바뀌었다"
    a = torch.load(D79 / "ckpt_ctrl" / "RDR_mean_5000.pt", map_location="cpu")["state"]
    b = torch.load(ref_path, map_location="cpu")["state"]
    assert list(a) == list(b)
    cmp1 = dict(n=len(a), n_equal=sum(int(torch.equal(a[k], b[k])) for k in a), max_abs=float(max((a[k].float() - b[k].float()).abs().max().item() for k in a)))
    b72 = tr72["arms"]["B"]
    fx = pre["fixtures"]
    ok = bool(all(v is True for k, v in fx.items() if isinstance(v, bool)))
    gate = dict(setup=True, fixtures_ok=ok, control_status="identical" if cmp1["n_equal"] == cmp1["n"] and cmp1["max_abs"] == 0.0 else "differs",
                control_tensor_identity=bool(cmp1["n_equal"] == cmp1["n"] and cmp1["max_abs"] == 0.0),
                init_eq_72B=bool(armG["init_sha256"] == b72["init_sha256"]), input_eq_72B=bool(armG["input_sha256"] == b72["input_sha256"]),
                target_eq_72B=bool(armG["target_sha256"] == b72["target_sha256"]), exposures_eq_72B=bool(armG["exposures"] == b72["exposures"]),
                ckpts_saved=bool(all(str(c) in armG["checkpoints"] and (D79 / "ckpt" / f"RDR_G_{c}.pt").is_file() and armG["checkpoints"][str(c)]["sha256"] == sha_file(D79 / "ckpt" / f"RDR_G_{c}.pt") for c in CKPTS)))
    gate["passed"] = bool(all(v is True for k, v in gate.items() if k != "control_status"))
    res = dict(scope="79차 학습 — 세로 구획 풀링 G 20K, 대조 72차 B20K 저장 행", device="cuda", smoke=False, gate=gate, control=cmp1, arm_G=armG,
               prereg_sha256=sha_file(D79 / "prereg79.json"), fixtures=fx,
               hash_bindings=dict(**hb, **{f"RDR_G_{p}": sha_file(D79 / "ckpt" / f"RDR_G_{p}.pt") for p in CKPTS}),
               seconds=round(ctrl["seconds"] + armG["seconds"], 1), created=time.strftime("%Y-%m-%d %H:%M:%S"),
               finalization=dict(
                   why="학습 자(train_wide_regions79.py) 가 제어 5K 동치 확인 뒤 G 20K 을 1회 학습하고 체크포인트·train_G.json 을 모두 남긴 뒤, 마지막 train79.json 의 hash_bindings 조립에서 "
                       "중복 키워드 인자(train72_json) 로 TypeError 로 끝났다(2026-11-29 04:41, train79.log 말미). 학습은 다시 돌리지 않았다",
                   error="TypeError: dict() got multiple values for keyword argument 'train72_json'",
                   train_script_sha256_at_run=hb["script_sha256"], train_script_sha256_now=sha_file(HERE / "train_wide_regions79.py"),
                   train_script_fix="마지막 dict 의 중복 train72_json 키워드 1개를 뺐다(학습 과정·수식·하이퍼파라미터 변화 없음). 실행된 학습 자는 at_run 해시 쪽이다",
                   rebuilt_from=["prereg79.json", "train_ctrl.json", "ckpt_ctrl/RDR_mean_5000.pt", "train_G.json", "ckpt/RDR_G_5000.pt", "ckpt/RDR_G_10000.pt", "ckpt/RDR_G_20000.pt", "train79.log"],
                   log_sha256=sha_file(D79 / "train79.log")))
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("train79.json rebuilt", sha_file(out)[:16], "| gate", json.dumps(gate), "| control", cmp1, "| script at_run", hb["script_sha256"][:16], "now", res["finalization"]["train_script_sha256_now"][:16])


if __name__ == "__main__":
    main()
