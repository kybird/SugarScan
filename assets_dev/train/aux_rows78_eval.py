"""78차 평가 — 72차 B20K(256×160) 하나로 A(원래 날짜·시간 숫자)·B(같은 잉크 상자의 빗금)를 한 번만 판독해 짝을 모은다 (카드 AC#2, 2026-11-29).
추론·분류·McNemar·모델 적재는 shadow_eval75 의 것을 그대로 부른다(같은 직렬 경로·greedy·ctc_conf). 학습·검출기 재추론·체크포인트 변경 0.
관문: 짝 생성 관문 통과·코드·생성자·입력·체크포인트 해시 = 봉인 기록, 봉인된 짝 파일과 같음, A 입력 = 72차 저장 크롭(비트),
A 판독문·확신 = 저장 행(curve_rows72 B/20000/val280). 어긋나면 집계하지 않고 종료 코드 3.
판정·집계는 prereg78_settings.json analysis 그대로(사후 변경 없음). 실촬 인과·제품 채택으로 확대하지 않는다.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u aux_rows78_eval.py [--smoke --name smoke]
출력 _diag/wide_aux_rows78_20261129/ — eval78.json·rows78.jsonl (연기는 <name>/eval78_smoke.json).
"""
import argparse
import hashlib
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
import shadow_eval75 as e75
import candidate_paths_smoke as cps
import aux_rows78 as ax

ROOT78 = HERE / "_diag" / "wide_aux_rows78_20261129"
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
CK = "B20K_256"
T0 = time.perf_counter()
sha_file, write_json = e75.sha_file, e75.write_json
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
q = lambda v: {k: round(float(x), 4) for k, x in zip(("min", "p5", "p50", "p95", "max"), np.quantile(v, [0, .05, .5, .95, 1]))} if len(v) else None


def digits(s):
    return "".join(ch for ch in str(s) if ch.isdigit())


def lcs_len(a, b):
    """가장 긴 공통 부분 문자열의 길이."""
    best = 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def row_match(text, row_digits):
    """보조 지표 — 판독문의 숫자가 그 장면 날짜·시간 줄 숫자와 연속 2자리 이상 공유하는가(우연 일치를 차단하지 못한다)."""
    return bool(row_digits) and lcs_len(digits(text), row_digits) >= 2


def row_set(texts):
    """그 장면의 날짜·시간 줄 구성 — 시각만·날짜만·둘 다(줄 텍스트의 시각·날짜 패턴으로 가른다)."""
    has_t = any(ax.ROW_TEXT_RES[0].search(t) or ax.ROW_TEXT_RES[2].search(t) for t in texts)
    has_d = any(ax.ROW_TEXT_RES[1].search(t) for t in texts)
    return "both" if (has_t and has_d) else "time_only" if has_t else "date_only"


def analyze(recs):
    n = len(recs)
    A_wrong = [r for r in recs if not r["A"]["exact"]]
    gains = [r for r in A_wrong if r["B"]["exact"]]
    losses = [r for r in recs if r["A"]["exact"] and not r["B"]["exact"]]
    p = e75.mcnemar_exact(len(gains), len(losses))
    verdict = "supported" if (len(gains) > len(losses) and p < 0.05) else ("direction_only" if len(gains) > len(losses) else "not_supported")
    bw = [r for r in A_wrong if not r["B"]["exact"]]
    out = dict(
        n=n, n_A_exact=n - len(A_wrong), n_A_wrong=len(A_wrong),
        marginal={arm: dict(exact=sum(r[arm]["exact"] for r in recs), wrong=sum(r[arm]["wrong"] for r in recs), blank=sum(r[arm]["blank"] for r in recs),
                            wrong_confident=sum(r[arm]["wrong_confident"] for r in recs), kinds=dict(Counter(r[arm]["kind"] for r in recs)),
                            mean_conf=round(float(np.mean([r[arm]["conf"] for r in recs])), 6)) for arm in "AB"},
        primary=dict(gains=len(gains), losses=len(losses), mcnemar_p=round(p, 6),
                     verdict=verdict, rule="B 정답 획득 > 상실 이고 McNemar exact p<0.05 일 때만 '이 합성 조건에서 글자 형태 혼동 지지'",
                     gain_ids=sorted(r["k"] for r in gains), loss_ids=sorted(r["k"] for r in losses),
                     gain_texts=[f'{r["value"]}:A {r["A"]["text"]}→B {r["B"]["text"]}' for r in sorted(gains, key=lambda r: r["k"])],
                     loss_texts=[f'{r["value"]}:A {r["A"]["text"]}→B {r["B"]["text"]}' for r in sorted(losses, key=lambda r: r["k"])],
                     loss_kinds_B=dict(Counter(r["B"]["kind"] for r in losses)), gain_kinds_A=dict(Counter(r["A"]["kind"] for r in gains))),
        both_wrong=dict(n=len(bw), text_changed=sum(r["A"]["text"] != r["B"]["text"] for r in bw)),
        transitions=dict(blank_new=sum(r["A"]["blank"] is False and r["B"]["blank"] for r in recs), blank_resolved=sum(r["A"]["blank"] and not r["B"]["blank"] for r in recs),
                         wrong_confident_new=sum((not r["A"]["wrong_confident"]) and r["B"]["wrong_confident"] for r in recs),
                         wrong_confident_resolved=sum(r["A"]["wrong_confident"] and not r["B"]["wrong_confident"] for r in recs),
                         kind_changes=dict(sorted(Counter(f'{r["A"]["kind"]}->{r["B"]["kind"]}' for r in recs if r["A"]["kind"] != r["B"]["kind"]).items())),
                         text_changed=sum(r["A"]["text"] != r["B"]["text"] for r in recs),
                         conf_abs_delta_mean=round(float(np.mean([abs(r["B"]["conf"] - r["A"]["conf"]) for r in recs])), 6),
                         conf_abs_delta_median=round(float(np.median([abs(r["B"]["conf"] - r["A"]["conf"]) for r in recs])), 6),
                         conf_abs_delta_max=round(float(max(abs(r["B"]["conf"] - r["A"]["conf"]) for r in recs)), 6)),
        aux_match=dict(rule="판독문 숫자가 날짜·시간 줄 숫자와 연속 2자리 이상 공유 — 우연 일치를 차단할 수 없는 보조 지표",
                       A_misreads=dict(n=len(A_wrong), matched=sum(row_match(r["A"]["text"], r["row_digits"]) for r in A_wrong)),
                       B_misreads=dict(n=len(bw), matched=sum(row_match(r["B"]["text"], r["row_digits"]) for r in bw)),
                       A_matched_then_B_exact=sum(1 for r in A_wrong if row_match(r["A"]["text"], r["row_digits"]) and r["B"]["exact"]),
                       A_matched_texts=[f'{r["value"]}:A {r["A"]["text"]} (rows {r["row_texts"]})→B {r["B"]["text"]}' for r in sorted(A_wrong, key=lambda r: r["k"]) if row_match(r["A"]["text"], r["row_digits"])][:40]))
    for key in ("row_set", "side", "inverted", "digit_n"):
        g = {}
        for r in recs:
            g.setdefault(str(r[key]), []).append(r)
        out[f"by_{key}"] = {k: dict(n=len(v), A_exact=sum(r["A"]["exact"] for r in v), B_exact=sum(r["B"]["exact"] for r in v),
                                     gains=sum((not r["A"]["exact"]) and r["B"]["exact"] for r in v), losses=sum(r["A"]["exact"] and not r["B"]["exact"] for r in v)) for k, v in sorted(g.items())}
    prof = {}
    for r in recs:
        prof.setdefault(r["profile"], []).append(r)
    out["by_profile"] = {k: dict(n=len(v), gains=sum((not r["A"]["exact"]) and r["B"]["exact"] for r in v), losses=sum(r["A"]["exact"] and not r["B"]["exact"] for r in v)) for k, v in sorted(prof.items())}
    out["geometry"] = dict(h_ratio=q([r["h_ratio"] for r in recs]), row_h_in=q([r["row_h_in"] for r in recs]), glu_h_in=q([r["glu_h_in"] for r in recs]),
                           dy_glu_h=q([r["dy_glu_h"] for r in recs]), dx_band_w=q([r["dx_band_w"] for r in recs]), input_changed_px=q([r["input_changed_px"] for r in recs]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--name", default="smoke")
    args = ap.parse_args()
    out = ROOT78 / (args.name if args.smoke else "")
    stem = "pairs78_smoke" if args.smoke else "pairs78"
    res_name = "eval78_smoke.json" if args.smoke else "eval78.json"
    if (out / res_name).exists():
        raise SystemExit(f"{res_name} 이 이미 있다 — 덮어쓰지 않는다.")
    pj = J(out / f"{stem}.json")
    assert bool(pj["smoke"]) is bool(args.smoke), "연기 표시가 어긋난다"
    pre = J(ROOT78 / "prereg78_settings.json")
    hb = pj["hash_bindings"]
    gate = dict(build_gate_passed=bool(pj["gate"]["passed"] is True),
                code_eq_build=bool(all(sha_file(HERE / k) == hb["code"][k] for k in ("aux_rows78.py", "aux_rows78_build.py"))),
                generator_unchanged=bool(all(sha_file(HERE / k) == v for k, v in pre["generator_hashes"].items())),
                inputs_eq_prereg=bool(all(sha_file(HERE / v["path"]) == v["sha256"] for v in pre["inputs"].values())),
                pairs_npz_sha_ok=bool(sha_file(out / f"{stem}.npz") == pj["outputs"]["pairs_npz"]),
                ckpt_sha_ok=bool(sha_file(D72 / "ckpt" / "RDR_B_20000.pt") == J(D72 / "train72.json")["arms"]["B"]["checkpoints"]["20000"]["sha256"]))
    if not args.smoke:
        seal = J(ROOT78 / "prereg78_seal.json")
        gate.update(sealed_pairs_ok=bool(sha_file(out / "pairs78.json") == seal["hashes"]["pairs78_json"] and sha_file(out / "pairs78.npz") == seal["hashes"]["pairs78_npz"]
                                         and sha_file(ROOT78 / "prereg78_settings.json") == seal["hashes"]["prereg78_settings"]
                                         and all(sha_file(HERE / k) == seal["hashes"][k] for k in ("synth_panel.py", "confuse_axis_38.py", "device_scene.py"))),
                    seal_n_matches=bool(seal["branch"]["n"] == pj["summary"]["n_eligible"] >= 60))
    gate["passed"] = bool(all(gate.values()))
    print("gate", json.dumps(gate, ensure_ascii=False), flush=True)
    if not gate["passed"]:
        write_json(out / res_name.replace(".json", "_gatefail.json"), dict(gate=gate, created=time.strftime("%Y-%m-%d %H:%M:%S")))
        raise SystemExit(3)
    from candidate_paths_smoke import set_deterministic
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(out / f"{stem}.npz")
    idx = [int(v) for v in z["idx"]]
    a256, b256 = z["a256"], z["b256"]                                       # NpzFile 멤버는 1회만 읽는다
    z72 = np.load(D72 / "pool" / "wide_inputs.npz")
    c72, pos = z72["crops"], {int(v): k for k, v in enumerate(z72["idx"])}
    a_bits = all(bool(np.array_equal(a256[j], c72[pos[k]])) for j, k in enumerate(idx))
    prow = {int(r["i"]): r for r in pj["rows"] if r["eligible"]}
    stored = {int(r["k"]): r for r in jsonl(D72 / "eval" / "curve_rows72.jsonl") if r["arm"] == "B" and r["step"] == 20000 and r["set"] == "val280"}
    from train_wide_glyph_72 import WideReader                   # 72차 B20K 적재(eval_wide_res74.load_B 와 같은 식)
    m = WideReader().to(dev).eval()
    ck = torch.load(D72 / "ckpt" / "RDR_B_20000.pt", map_location=dev)
    m.load_state_dict(ck["state"])
    assert int(ck["step"]) == 20000
    ta, ca = e75.read(m, a256, dev)
    tb, cb = e75.read(m, b256, dev)
    eq = dict(a_input_bits_equal_stored=bool(a_bits), a_text_equal_stored=bool(all(ta[j] == stored[k]["text"] for j, k in enumerate(idx))),
              a_conf_max_abs_diff=round(float(max((abs(float(ca[j]) - float(stored[k]["conf"])) for j, k in enumerate(idx)), default=0.0)), 9))
    eq["a_conf_within_tol"] = bool(eq["a_conf_max_abs_diff"] <= 1e-6)
    gate["a_equivalence"] = eq
    gate["passed"] = bool(gate["passed"] and eq["a_input_bits_equal_stored"] and eq["a_text_equal_stored"] and eq["a_conf_within_tol"])
    recs, rows = [], []
    for j, k in enumerate(idx):
        p = prow[k]
        v = str(p["value"])
        rec = dict(k=k, value=v, profile=p["profile"], inverted=p["inverted"], digit_n=p["digit_n"], row_digits=p["row_digits"], row_texts=[r["text"] for r in p["rows"]],
                   row_set=row_set([r["text"] for r in p["rows"]]), side=p["geometry_in"]["side"].split("_")[0], h_ratio=p["geometry_in"]["h_ratio"], row_h_in=p["geometry_in"]["row_h"], glu_h_in=p["geometry_in"]["glu_h"],
                   dy_glu_h=p["geometry_in"]["dy_glu_h"], dx_band_w=p["geometry_in"]["dx_band_w"], input_changed_px=p["visibility"]["input_changed_px"])
        for arm, t, c in (("A", ta[j], ca[j]), ("B", tb[j], cb[j])):
            rec[arm] = e75.outcome(t, v, c)
            rows.append(dict(ckpt=CK, arm=arm, k=k, value=v, text=rec[arm]["text"], conf=rec[arm]["conf"], kind=rec[arm]["kind"], exact=rec[arm]["exact"],
                             wrong_confident=rec[arm]["wrong_confident"], row_digits=p["row_digits"]))
        recs.append(rec)
    res = analyze(recs)
    rname = "rows78_smoke.jsonl" if args.smoke else "rows78.jsonl"
    with open(out / rname, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))
    outj = dict(scope="78차 평가 — 넓은 LCD 입력(256×160)에서 날짜·시간 줄 숫자(A) 대 같은 상자 빗금(B), 72차 B20K 한 번만 판독", smoke=bool(args.smoke), device=dev, gate=gate,
                n_eligible=len(idx), results=res, not_claimed=pre["analysis"]["not_claimed"],
                hash_bindings=dict(script_sha256=sha_file(HERE / "aux_rows78_eval.py"), shadow_eval75=sha_file(HERE / "shadow_eval75.py"), aux_rows78=sha_file(HERE / "aux_rows78.py"), aux_rows78_build=sha_file(HERE / "aux_rows78_build.py"),
                                   pairs_json=sha_file(out / f"{stem}.json"), pairs_npz=pj["outputs"]["pairs_npz"], rows78=sha_file(out / rname),
                                   prereg78_settings=sha_file(ROOT78 / "prereg78_settings.json"), prereg78_seal=(sha_file(ROOT78 / "prereg78_seal.json") if not args.smoke else None),
                                   RDR_B_20000=sha_file(D72 / "ckpt" / "RDR_B_20000.pt"), curve_rows72_jsonl=sha_file(D72 / "eval" / "curve_rows72.jsonl")),
                environment=dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
                reproduce=["cd assets_dev/train", "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u aux_rows78_eval.py      # 이미 정본이 있다 — 재실행 금지",
                           "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount78.py"],
                seconds=round(time.perf_counter() - T0, 1), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(out / res_name, outj)
    pr = res["primary"]
    print(f"A exact {res['n_A_exact']}/{res['n']} B exact {res['marginal']['B']['exact']} | gains {pr['gains']} losses {pr['losses']} p {pr['mcnemar_p']} {pr['verdict']} | text changed {res['transitions']['text_changed']} | "
          f"aux match A {res['aux_match']['A_misreads']}/B {res['aux_match']['B_misreads']} | A eq {eq} | {outj['seconds']}s", flush=True)
    if not gate["passed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
