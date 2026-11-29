"""77차 평가 — shadow_eval75 의 추론·집계·판정 코드를 그대로 쓰고(바뀐 것은 입력 폴더·prereg 이름·봉인 관문·보조 표뿐) 고정 리더 72차 B20K(256×160)·74차 R20K(384×240)로
같은 장면의 A(원본)·B(넓고 옅은 그림자 8%·36%, 숫자 사이)·C(같은 마스크의 대조 위치 — 전 위치 탐색)를 한 번만 읽어 짝 집계한다 (카드 AC#2, 2026-11-29).
학습·검출기 재추론·체크포인트 변경 0.
관문: 짝 생성 관문 통과·코드·입력·체크포인트 해시 = 봉인 기록, A 입력 = 72·74차 저장 크롭(비트), A 판독문 = 저장 행(curve_rows72 B/20000/val280·
curve_rows74 R_20000/val280) 과 동치(conf 차이 ≤ 1e-6). 어긋나면 집계하지 않고 종료 코드 3.
집계·판정은 75차 사전 판정 조건(J1∧J2·McNemar exact) 그대로(사후 변경 없음). 76차 유지 22장과 전 위치 탐색 추가 적격은 보조 표로 따로.
이 결과가 실촬 194 의 오독 원인을 입증한다고 보고하지 않는다.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_eval77.py [--smoke --name smoke]
출력 _diag/shadow_fullplacement77_20261129/ — eval77.json·rows77.jsonl (연기는 <name>/eval77_smoke.json). n>=60 일 때만 돌린다.
"""
import argparse
import json
import math
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import eval_wide_glyph_72 as e72
import shadow_pairs75 as sp
import candidate_paths_smoke as cps
import compare_ab_real_path as car
import diagnose_bn_stats as dbn

D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
D74 = HERE / "_diag" / "wide_lcd_resolution74_20261128"
ROOT77 = HERE / "_diag" / "shadow_fullplacement77_20261129"
T0 = time.perf_counter()
sha_file, write_json = e72.sha_file, e72.write_json
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
CK = dict(B20K_256=dict(ckpt=D72 / "ckpt" / "RDR_B_20000.pt", key="a256", size=(160, 256), input="256×160 — 72차 B20K"),
          R20K_384=dict(ckpt=D74 / "ckpt74" / "RDR_R_20000.pt", key="a384", size=(240, 384), input="384×240 — 74차 R20K"))


def load(path, dev):
    from train_wide_glyph_72 import WideReader
    m = WideReader().to(dev).eval()
    ck = torch.load(path, map_location=dev)
    m.load_state_dict(ck["state"])
    assert int(ck["step"]) == 20000, ck["step"]
    return m


def read(m, crops, dev):
    """한 장씩 순전파(greedy·ctc_conf) — eval_wide_res74.read 와 같은 경로(비트 동일). 배치화는 conf 를 흔들려 하지 않는다."""
    assert car.greedy is cps.greedy and dbn.ctc_conf is cps.ctc_conf, "판독·확신도 함수가 고정 규칙(candidate_paths_smoke) 이 아니다"
    ts, cs_ = [], []
    with torch.no_grad():
        for crop in crops:
            seq = m.forward(torch.from_numpy(np.ascontiguousarray(crop, np.float32)).to(dev).reshape(1, 1, *crop.shape))
            s_ = seq[0].cpu().numpy()
            ts.append(car.greedy(s_))
            cs_.append(float(dbn.ctc_conf(s_)))
    return ts, np.array(cs_, np.float64)


def outcome(text, value, conf):
    """판독 하나의 분류 — exact / wrong_same / wrong_short / wrong_long / blank, 오답 확신(classify_v2 로 confirmed, 점수·면적은 통과로 고정)."""
    raw = ("" if text is None else str(text)).strip()
    j = cps.classify_v2(cps.GATE_SCORE, cps.GATE_AREA, raw, float(conf), dict(source="human", value=int(value)))
    confirmed = j["stage"] == "confirmed"
    exact, blank = raw == value, raw == ""
    kind = "exact" if exact else "blank" if blank else "wrong_same" if len(raw) == len(value) else "wrong_short" if len(raw) < len(value) else "wrong_long"
    return dict(text=raw, conf=float(conf), kind=kind, exact=bool(exact), wrong=bool(raw != "" and not exact), blank=bool(blank),
                confirmed=bool(confirmed), wrong_confident=bool(raw != "" and not exact and confirmed))


def mcnemar_exact(b, c):
    """정확 McNemar — 이항 검정 two-sided: p = min(1, 2·Σ_{k≤min(b,c)} C(n,k)·0.5^n), n=b+c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k + 1)) / 2.0 ** n))


def paired(recs):
    """같은 장면 짝 집계 — 주 판정은 A 정답 장면만, 보조는 전체 적격 장면의 A→B·A→C 전이. 판정 문구는 prereg analysis 그대로."""
    ae = [r for r in recs if r["A"]["exact"]]
    nb, nc = sum(1 for r in ae if not r["B"]["exact"]), sum(1 for r in ae if not r["C"]["exact"])
    d_bc = sum(1 for r in ae if not r["B"]["exact"] and r["C"]["exact"])
    d_cb = sum(1 for r in ae if not r["C"]["exact"] and r["B"]["exact"])
    p = mcnemar_exact(d_bc, d_cb)
    j1, j2 = bool(nb > nc), bool(d_bc > d_cb and p < 0.05)
    verdict = "supported" if (j1 and j2) else ("direction_only" if j1 else "not_supported")
    out = dict(
        n=len(recs), n_A_exact=len(ae),
        marginal={arm: dict(n=len(recs), exact=sum(r[arm]["exact"] for r in recs), wrong=sum(r[arm]["wrong"] for r in recs), blank=sum(r[arm]["blank"] for r in recs),
                            wrong_confident=sum(r[arm]["wrong_confident"] for r in recs), kinds=dict(Counter(r[arm]["kind"] for r in recs)),
                            mean_conf=round(float(np.mean([r[arm]["conf"] for r in recs])), 6)) for arm in "ABC"},
        primary_A_exact=dict(n=len(ae), broken_by_B=nb, broken_by_C=nc, both_broken=sum(1 for r in ae if not r["B"]["exact"] and not r["C"]["exact"]),
                             d_BC_B_wrong_C_right=d_bc, d_CB_C_wrong_B_right=d_cb, mcnemar_p=round(p, 6), J1=j1, J2=j2, verdict=verdict,
                             broken_kinds=dict(B=dict(Counter(r["B"]["kind"] for r in ae if not r["B"]["exact"])), C=dict(Counter(r["C"]["kind"] for r in ae if not r["C"]["exact"]))),
                             new_wrong_confident=dict(B=sum(r["B"]["wrong_confident"] for r in ae), C=sum(r["C"]["wrong_confident"] for r in ae)),
                             new_blank=dict(B=sum(r["B"]["blank"] for r in ae), C=sum(r["C"]["blank"] for r in ae)),
                             B_texts=sorted(Counter(f'{r["value"]}->{r["B"]["text"]}' for r in ae if not r["B"]["exact"]).items()),
                             C_texts=sorted(Counter(f'{r["value"]}->{r["C"]["text"]}' for r in ae if not r["C"]["exact"]).items()),
                             wrong_dir=dict(B_shorter=sum(1 for r in ae if r["B"]["kind"] in ("wrong_short", "blank")), B_longer=sum(1 for r in ae if r["B"]["kind"] == "wrong_long"),
                                            B_same=sum(1 for r in ae if r["B"]["kind"] == "wrong_same"), C_shorter=sum(1 for r in ae if r["C"]["kind"] in ("wrong_short", "blank")),
                                            C_longer=sum(1 for r in ae if r["C"]["kind"] == "wrong_long"), C_same=sum(1 for r in ae if r["C"]["kind"] == "wrong_same"))),
        all_scenes={arm: dict(exact_kept=sum(1 for r in recs if r["A"]["exact"] and r[arm]["exact"]), exact_lost=sum(1 for r in recs if r["A"]["exact"] and not r[arm]["exact"]),
                              exact_gained=sum(1 for r in recs if not r["A"]["exact"] and r[arm]["exact"]), still_not_exact=sum(1 for r in recs if not r["A"]["exact"] and not r[arm]["exact"]),
                              blank_new=sum(1 for r in recs if not r["A"]["blank"] and r[arm]["blank"]), blank_recovered=sum(1 for r in recs if r["A"]["blank"] and not r[arm]["blank"]),
                              wrong_confident_new=sum(1 for r in recs if not r["A"]["wrong_confident"] and r[arm]["wrong_confident"]),
                              wrong_confident_resolved=sum(1 for r in recs if r["A"]["wrong_confident"] and not r[arm]["wrong_confident"]),
                              kind_changes=dict(sorted(Counter(f'{r["A"]["kind"]}->{r[arm]["kind"]}' for r in recs if r[arm]["kind"] != r["A"]["kind"]).items())),
                              text_changed=sum(1 for r in recs if r[arm]["text"] != r["A"]["text"]),
                              conf_abs_delta_mean=round(float(np.mean([abs(r[arm]["conf"] - r["A"]["conf"]) for r in recs])), 6),
                              conf_abs_delta_median=round(float(np.median([abs(r[arm]["conf"] - r["A"]["conf"]) for r in recs])), 6),
                              conf_abs_delta_max=round(float(max(abs(r[arm]["conf"] - r["A"]["conf"]) for r in recs)), 6)) for arm in "BC"},
        paired_B_vs_C_all=dict(d_BC=sum(1 for r in recs if not r["B"]["exact"] and r["C"]["exact"]), d_CB=sum(1 for r in recs if not r["C"]["exact"] and r["B"]["exact"]),
                               texts_differ=sum(1 for r in recs if r["B"]["text"] != r["C"]["text"]),
                               mcnemar_p=round(mcnemar_exact(sum(1 for r in recs if not r["B"]["exact"] and r["C"]["exact"]), sum(1 for r in recs if not r["C"]["exact"] and r["B"]["exact"])), 6)))
    out["insensitive"] = bool(max(out["all_scenes"]["B"]["text_changed"], out["all_scenes"]["C"]["text_changed"]) == 0)
    return out


def strata(recs, keyf):
    """층별(기술 통계) — 접촉·C 위치·반전·자릿수·날짜/시간 포함. 같은 짝 계수를 층 안에서 다시 센다(검정은 하지 않는다)."""
    res = {}
    groups = {}
    for r in recs:
        groups.setdefault(str(keyf(r)), []).append(r)
    for name, rs in sorted(groups.items()):
        ae = [r for r in rs if r["A"]["exact"]]
        bw = [r for r in ae if not r["B"]["exact"]]
        cw = [r for r in ae if not r["C"]["exact"]]
        res[name] = dict(
            n=len(rs), n_A_exact=len(ae),
            broken_by_B=len(bw), broken_by_C=len(cw),
            d_BC=sum(1 for r in bw if r["C"]["exact"]),
            d_CB=sum(1 for r in cw if r["B"]["exact"]),
            text_changed_B=sum(1 for r in rs if r["B"]["text"] != r["A"]["text"]),
            text_changed_C=sum(1 for r in rs if r["C"]["text"] != r["A"]["text"]))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--name", default="smoke")
    args = ap.parse_args()
    out = ROOT77 / (args.name if args.smoke else "")
    pj = J(out / ("pairs77_smoke.json" if args.smoke else "pairs77.json"))
    res_name = "eval77_smoke.json" if args.smoke else "eval77.json"
    seal = J(ROOT77 / "prereg77_seal.json") if (ROOT77 / "prereg77_seal.json").is_file() else None
    assert bool(args.smoke) or (seal is not None and seal["branch"]["n"] == pj["summary"]["n_eligible"] and seal["branch"]["n"] >= 60), "판독 전 봉인의 n>=60 분기가 아니다"
    if (out / res_name).exists():
        raise SystemExit(f"{res_name} 이 이미 있다 — 덮어쓰지 않는다.")
    assert bool(pj["smoke"]) is bool(args.smoke), "연기 표시가 어긋난다"
    hb = pj["hash_bindings"]
    files = dict(shadow_pairs75=HERE / "shadow_pairs75.py", shadow_build77=HERE / "shadow_build77.py")
    prereg = J(ROOT77 / "prereg77_settings.json")
    gate = dict(
        build_gate_passed=bool(pj["gate"]["passed"] is True),
        code_eq_build=bool(all(sha_file(files[k]) == hb["code"][files[k].name] for k in ("shadow_pairs75", "shadow_build77"))),
        gate_exhaustive_ok=bool(pj["gate"]["exhaustive_all_equal"] and pj["gate"]["direct_check_pass_all"] and pj["gate"]["kept_76_positions_and_crops_equal"]),
        prereg_settings_sha_ok=bool(sha_file(ROOT77 / "prereg77_settings.json") == hb["prereg77_settings_sha256"]),
        sealed_pairs_ok=bool(args.smoke or (seal is not None and sha_file(out / "pairs77.json") == seal["hashes"]["pairs77_json"] and sha_file(out / "pairs77.npz") == seal["hashes"]["pairs77_npz"])),
        inputs_eq_prereg=bool(all(sha_file(HERE / v["path"]) == v["sha256"] for v in hb["prereg_inputs"].values())),
        pairs_npz_sha_ok=bool(sha_file(out / ("pairs77_smoke.npz" if args.smoke else "pairs77.npz")) == pj["outputs"]["pairs_npz"]),
        ckpt_sha_ok=bool(sha_file(CK["B20K_256"]["ckpt"]) == J(D72 / "train72.json")["arms"]["B"]["checkpoints"]["20000"]["sha256"]
                         and sha_file(CK["R20K_384"]["ckpt"]) == J(D74 / "train74.json")["arm_R"]["checkpoints"]["20000"]["sha256"]))
    gate["passed"] = bool(all(gate.values()))
    print("gate", json.dumps(gate, ensure_ascii=False), flush=True)
    if not gate["passed"]:
        write_json(out / res_name.replace(".json", "_gatefail.json"), dict(gate=gate, created=time.strftime("%Y-%m-%d %H:%M:%S")))
        raise SystemExit(3)
    import compare_scale_2k as cs
    from candidate_paths_smoke import set_deterministic
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(out / ("pairs77_smoke.npz" if args.smoke else "pairs77.npz"))
    idx = [int(v) for v in z["idx"]]
    arrs = {k: z[k] for k in ("a256", "b256", "c256", "a384", "b384", "c384")}       # NpzFile 멤버는 1회만 읽는다
    prow = {int(r["i"]): r for r in pj["rows"]}
    stored = dict(B20K_256={int(r["k"]): r for r in jsonl(D72 / "eval" / "curve_rows72.jsonl") if r["arm"] == "B" and r["step"] == 20000 and r["set"] == "val280"},
                  R20K_384={int(r["k"]): r for r in jsonl(D74 / "eval" / "curve_rows74.jsonl") if r["arm"] == "R_20000" and r["set"] == "val280"})
    poolc = dict(B20K_256=np.load(D72 / "pool" / "wide_inputs.npz"), R20K_384=np.load(D74 / "pool" / "wide_inputs74.npz"))
    results, rows = {}, []
    eq = {}
    for ck, info in CK.items():
        m = load(info["ckpt"], dev)
        pre = poolc[ck]
        pos = {int(v): k for k, v in enumerate(pre["idx"])}
        stored_crops = pre["crops"]
        texts, confs = {}, {}
        for arm in "abc":
            t, c = read(m, arrs[f"{arm}{info['key'][1:]}"], dev)
            texts[arm], confs[arm] = t, c
        # ── A 동치: 입력 비트 = 저장 크롭, 판독문 = 저장 행, conf ≤ 1e-6 ──
        inp_eq = all(bool(np.array_equal(arrs[f"a{info['key'][1:]}"][j], stored_crops[pos[k]])) for j, k in enumerate(idx))
        txt_eq = all(texts["a"][j] == stored[ck][k]["text"] for j, k in enumerate(idx))
        dconf = max((abs(float(confs["a"][j]) - float(stored[ck][k]["conf"])) for j, k in enumerate(idx)), default=0.0)
        eq[ck] = dict(input_bits_equal_stored=bool(inp_eq), a_text_equal_stored=bool(txt_eq), a_conf_max_abs_diff=round(float(dconf), 9), conf_tol=1e-6,
                      a_conf_within_tol=bool(dconf <= 1e-6), n=len(idx))
        recs = []
        for j, k in enumerate(idx):
            v = str(prow[k]["value"])
            rec = dict(k=k, value=v, contact=prow[k]["contact"], c_zone=prow[k]["c"]["zone"], inverted=prow[k]["inverted"], digit_n=prow[k]["digit_n"],
                       time_or_date_included=prow[k]["time_or_date_included"], profile=prow[k]["profile"], source=prow[k]["source"], c_shift=[prow[k]["c"]["dx"], prow[k]["c"]["dy"]])
            for arm in "ABC":
                rec[arm] = outcome(texts[arm.lower()][j], v, confs[arm.lower()][j])
                rows.append(dict(ckpt=ck, arm=arm, k=k, value=v, text=rec[arm]["text"], conf=rec[arm]["conf"], kind=rec[arm]["kind"], exact=rec[arm]["exact"],
                                 wrong_confident=rec[arm]["wrong_confident"], source=rec["source"], c_shift=rec["c_shift"]))
            recs.append(rec)
        results[ck] = paired(recs)
        results[ck]["strata"] = dict(contact=strata(recs, lambda r: r["contact"]), c_zone=strata(recs, lambda r: r["c_zone"]), inverted=strata(recs, lambda r: r["inverted"]),
                                    digit_n=strata(recs, lambda r: r["digit_n"]), time_or_date=strata(recs, lambda r: r["time_or_date_included"]))
        results[ck]["aux_by_source"] = {"kept_76": paired([r for r in recs if r["source"] == "kept_76"]), "full_search": paired([r for r in recs if r["source"] == "full_search"])}
        results[ck]["input"] = info["input"]
        pr = results[ck]["primary_A_exact"]
        print(f"  {ck}: n {results[ck]['n']} A-exact {pr['n']} broken B {pr['broken_by_B']} C {pr['broken_by_C']} d_BC {pr['d_BC_B_wrong_C_right']} d_CB {pr['d_CB_C_wrong_B_right']} "
              f"p {pr['mcnemar_p']} {pr['verdict']} | text changed B {results[ck]['all_scenes']['B']['text_changed']} C {results[ck]['all_scenes']['C']['text_changed']} "
              f"| A eq {eq[ck]}", flush=True)
    gate["a_equivalence"] = eq
    gate["passed"] = bool(gate["passed"] and all(v["input_bits_equal_stored"] and v["a_text_equal_stored"] and v["a_conf_within_tol"] for v in eq.values()))
    rname = "rows77_smoke.jsonl" if args.smoke else "rows77.jsonl"
    with open(out / rname, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))
    res = dict(scope="77차 평가 — 넓고 옅은 합성 그림자(8%·36%) 숫자 통과(B) 대 전 위치 탐색 대조(C), 고정 리더 72차 B20K·74차 R20K — 한 번만 판독", smoke=bool(args.smoke), device=dev, gate=gate,
               n_eligible=pj["summary"]["n_eligible"], min_eligible_80=bool(pj["summary"]["n_eligible"] >= 80),
               eligibility_summary=pj["summary"], results=results,
               not_claimed=prereg["analysis"]["not_claimed"],
               hash_bindings=dict(script_sha256=sha_file(HERE / "shadow_eval77.py"), shadow_pairs75=sha_file(HERE / "shadow_pairs75.py"), shadow_build77=sha_file(HERE / "shadow_build77.py"),
                                  shadow_fullplacement77=sha_file(HERE / "shadow_fullplacement77.py"),
                                  pairs_json=sha_file(out / ("pairs77_smoke.json" if args.smoke else "pairs77.json")),
                                  pairs_npz=pj["outputs"]["pairs_npz"], rows77=sha_file(out / rname),
                                  prereg77_settings=sha_file(ROOT77 / "prereg77_settings.json"), prereg77_seal=(sha_file(ROOT77 / "prereg77_seal.json") if not args.smoke else None),
                                  RDR_B_20000=sha_file(CK["B20K_256"]["ckpt"]), RDR_R_20000=sha_file(CK["R20K_384"]["ckpt"]),
                                  curve_rows72_jsonl=sha_file(D72 / "eval" / "curve_rows72.jsonl"), curve_rows74_jsonl=sha_file(D74 / "eval" / "curve_rows74.jsonl")),
               environment=dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
               reproduce=["cd assets_dev/train", "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_build77.py      # 이미 정본이 있다 — 재실행 금지",
                          "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_eval77.py", "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount77.py"],
               seconds=round(time.perf_counter() - T0, 1), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(out / res_name, res)
    print("eval", res_name, sha_file(out / res_name)[:16], f"{res['seconds']}s", "gate", gate["passed"], flush=True)
    if not gate["passed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
