"""69차 결과 진단(학습 없음·추론만, 2026-11-28) — 봉인 코드 크롭 457 개와 val280 GT 크롭을 리더 A(r12)·B(cb69)로 읽되
BatchNorm 을 eval 모드(running stat 정규화 = 실제 추론)와 train 모드(표본 1 의 배치 통계 정규화, running stat 갱신 없음 = 학습 음성 forward 의 조건)로
가르러 판독문 분포를 본다. 69차 학습 음성 forward 는 train 모드 배치 통계로 돌았기 때문에, 학습된 빈 타깃 손실의 감소가 어느 정규화의
함수에서 일어났는지를 가르는 근거로 쓴다(원인 단정 아님). 실촬은 쓰지 않는다.

사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u diag_bn_mode_69.py
출력: _diag/reader_codeblank69_20261127/eval/diag_bn_mode69.json
"""
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D69 = HERE / "_diag" / "reader_codeblank69_20261127"
D68 = HERE / "_diag" / "reader_ratio68_20261127"
MODES = ("eval_running_stat", "train_batch_stats")
ARMS = {"r12": D68 / "train" / "ckpt" / "RDR_r12_5000.pt", "cb69": D69 / "train" / "ckpt" / "RDR_cb69_5000.pt"}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import compare_ab_real_path as car
    import compare_scale_2k as cs
    import diagnose_bn_stats as dbn
    import verify_path_contract_32 as vpc
    import candidate_paths_smoke as cps
    from candidate_paths_smoke import CandidateBReader, set_deterministic
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    out_p = D69 / "eval" / "diag_bn_mode69.json"
    if out_p.exists():
        raise SystemExit("diag_bn_mode69.json 이 이미 있다 — 덮어쓰지 않는다.")
    J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    sj = J(D69 / "seal" / "code_seal69.json")
    z = np.load(D69 / "seal" / "code_crops69.npz")
    crops = np.ascontiguousarray(z["crops"]).astype(np.float32)
    sealed = sj["sealed"]
    pool = cs.Pool(HERE / "_diag" / "scale_pool_20261123")
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]

    def read(path, xs, mode):
        m = CandidateBReader().to(dev)
        m.load_state_dict(torch.load(path, map_location=dev)["state"])
        bns = [b for b in m.modules() if isinstance(b, torch.nn.modules.batchnorm._BatchNorm)]
        if mode == "train_batch_stats":
            m.train()
            for b in bns:
                b.momentum = 0.0
        else:
            m.eval()
        outs = []
        with torch.no_grad():
            for x in xs:
                seq = m(torch.from_numpy(np.asarray(x, np.float32)).to(dev).unsqueeze(0).unsqueeze(1))
                s_ = seq[0].cpu().numpy()
                outs.append((car.greedy(s_), float(dbn.ctc_conf(s_))))
        return outs

    res = dict(scope="69차 결과 진단(학습 없음) — 봉인 코드 크롭·val280 GT 크롭을 BN eval 모드와 train 모드(배치 통계)로 가르러 읽은 판독문 분포",
               device=dev, modes=list(MODES), sealed={}, val280={}, environment=dict(python=platform.python_version(), torch=torch.__version__, device=dev))
    for arm, path in ARMS.items():
        for mode in MODES:
            outs = read(path, crops, mode)
            st, confs, blank, exact, conf_ok = Counter(), [], 0, 0, 0
            for row, (text, conf) in zip(sealed, outs):
                v = cps.classify_v2(row["score"], row["fraction"], text, conf, dict(source="synthetic_negative", value=None))
                st[v["stage"]] += 1
                confs.append(conf)
                blank += not text.strip()
                exact += text.strip() == f"{row['code_value']:03d}"
            res["sealed"][f"{arm}|{mode}"] = dict(n=len(outs), stage=dict(st), confirmed=st.get("confirmed", 0), blank=blank, reads_code_label3=exact,
                                                  mean_conf=round(float(np.mean(confs)), 5))
            outs_v = read(path, [pool.crops[i] for i in va_idx], mode)
            vals = pool.values(va_idx)
            vv = [cps.classify_v2(1.0, 1.0, t, c, dict(source="human", value=int(val))) for (t, c), val in zip(outs_v, vals)]
            res["val280"][f"{arm}|{mode}"] = dict(n=len(outs_v), exact=sum(t.strip() == val for (t, _c), val in zip(outs_v, vals)),
                                                  confirmed_correct=sum(x["outcome"] == "correct" for x in vv), blank=sum(1 for t, _c in outs_v if not t.strip()),
                                                  mean_conf=round(float(np.mean([c for _t, c in outs_v])), 5))
    res["hash_bindings"] = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                r12_ckpt=hashlib.sha256(ARMS["r12"].read_bytes()).hexdigest(), cb69_ckpt=hashlib.sha256(ARMS["cb69"].read_bytes()).hexdigest(),
                                code_seal69_json=hashlib.sha256((D69 / "seal" / "code_seal69.json").read_bytes()).hexdigest(),
                                code_crops69_npz=hashlib.sha256((D69 / "seal" / "code_crops69.npz").read_bytes()).hexdigest())
    res["seconds"] = round(time.perf_counter() - t0, 1)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(sealed=res["sealed"], val280=res["val280"], seconds=res["seconds"], sha=hashlib.sha256(out_p.read_bytes()).hexdigest()[:16]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
