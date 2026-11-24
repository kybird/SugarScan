"""18차 숫자 줄 외관 측정의 인용용 요약 — measure_digit_appearance.py 산출물에서 보고서에 적는 수치를 낸다.

보고서 §18차 에 인용하는 표는 이 자로 낸다(임시 계산으로 적은 수치는 인용하지 않는다 — CLAUDE.md
"수치를 인용하기 전에"). 모델을 돌리지 않는다.

집합 이름(measure_digit_appearance.py 와 같다):
- clean  = 측정 실패 깃발(no_ink·ink_high·small)이 없음. 획이 맞다는 뜻은 아니다.
- strict = clean 이면서 숫자 줄 밖 잉크 없음 + 잉크 비율 10~40% + 숫자 높이가 밴드 높이의 55~100% +
           숫자 줄 종횡비가 자릿수에 어울림.
- truth 통과(합성만) = 활성 획 참값 대조 깃발이 없음.

내는 것:
- 자 검산(합성, 활성 획 참값): 척도별 참값 실패율·실패 종류, clean·strict 집합 안의 미검출 실패율,
  참값 통과 표본의 측정/참값 비, 극성 교차표.
- 실촬 대 합성 비교표: 척도·코퍼스별 clean / strict / (합성) 참값 통과.
- 극성별(합성 416), 기기별(Datumo 416), DC238 작은 값 층, 표시 좌표 음성 대조, 장면 분모.

사용(assets_dev/train, melotts):
  python -B -u summarize_digit_appearance.py --run _diag/digit_appearance_20261124_v3
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

TF = ("purity<0.9", "core_miss>0.1", "stroke_err>25%", "height_err>15%", "region_miss>5%")
FAIL = ("no_ink", "ink_high", "small(<8px)")
INFO = ("extra_ink", "near_border", "region_fallback", "ruler_none", "one_not_measured", "no_one", "low_contrast")
CORPORA = ("synthetic", "datumo", "dc238")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def q(vals, ps=(5, 25, 50, 75, 95)):
    v = np.asarray([x for x in vals if x is not None], np.float64)
    return dict(n=int(len(v)), **{f"p{p}": round(float(np.percentile(v, p)), 3) for p in ps}) if len(v) else dict(n=0)


SELECT = {
    "clean": lambda r: not r["fail"],
    "strict": lambda r: r["strict"],
    "truth_ok": lambda r: not r["truth_fail"],
    "clean_and_truth_ok": lambda r: not r["fail"] and not r["truth_fail"],
}


def table(rows, name="clean"):
    """1 관련 축은 1 을 잰 장면만."""
    ok = [r for r in rows if SELECT[name](r) and r.get("stroke_px") is not None]
    one = [r for r in ok if r.get("one_gap_px") is not None]
    sl = [r["one_ruler_slant_deg"] for r in one if "one_ruler_slant_deg" in r]
    share = lambda key, val: (round(float(np.mean([bool(r[key]) == val for r in ok if r.get(key) is not None])), 4)
                              if any(r.get(key) is not None for r in ok) else None)
    return dict(n=len(rows), selected=len(ok),
                digit_h_px=q([r["digit_h"] for r in ok]), digit_h_over_rect=q([r["digit_h"] / r["rect_h"] for r in ok], (5, 50, 95)),
                stroke_px=q([r["stroke_px"] for r in ok]), stroke_le4px_share=(round(float(np.mean([r["stroke_px"] <= 4.0 for r in ok])), 4) if ok else None),
                stroke_ratio=q([r["stroke_ratio"] for r in ok]), row_w_over_h=q([r["row_w_over_h"] for r in ok], (5, 50, 95)),
                sweep_rel=q([r["stroke_threshold_sweep_rel"] for r in ok if r.get("stroke_threshold_sweep_rel") is not None], (5, 50, 95)),
                ink_frac=q([r["ink_frac"] for r in ok], (5, 50, 95)),
                abs_contrast=q([abs(r["contrast"]) for r in ok if r.get("contrast") is not None], (5, 50, 95)),
                ink_darker_share=share("ink_darker", True), polarity_light_share=share("polarity_hat", "light"),
                ruler_stroke=q([r["ruler_stroke"] for r in ok if "ruler_stroke" in r], (5, 50, 95)),
                one_n=len(one), one_gap_px=q([r["one_gap_px"] for r in one], (5, 25, 50, 75, 95)), one_gap_ratio=q([r["one_gap_ratio"] for r in one], (5, 50, 95)),
                one_gap_zero_share=(round(float(np.mean([r["one_gap_px"] == 0 for r in one])), 4) if one else None),
                one_w_over_h=q([r["one_w_over_h"] for r in one], (5, 50, 95)), one_ruler_gap=q([r["one_ruler_gap"] for r in one if "one_ruler_gap" in r], (5, 50, 95)),
                one_slant_abs_deg=q([abs(v) for v in sl], (5, 50, 95)))


def sets(rows):
    return {name: table(rows, name) for name in ("clean", "strict") if any(not r["fail"] for r in rows) or name == "clean"}


def audit(syn):
    out = {}
    for sc in ("orig", "lb"):
        s = [r for r in syn if r["scale"] == sc and "t_purity" in r]
        good = [r for r in s if SELECT["clean_and_truth_ok"](r)]
        rel = [(r["stroke_px"] - r["t_stroke_px"]) / r["t_stroke_px"] for r in good if r.get("t_stroke_px")]
        tf = lambda rs: sum(any(f in TF for f in r["flags"]) for r in rs)
        out[sc] = dict(n=len(s), truth_fail=tf(s), truth_fail_by_kind=dict(Counter(f for r in s for f in r["flags"] if f in TF)),
                       fail_flag_n=sum(r["fail"] for r in s), fail_flag_truth_fail=tf([r for r in s if r["fail"]]),
                       ink_high_n=sum("ink_high" in r["flags"] for r in s), ink_high_truth_fail=tf([r for r in s if "ink_high" in r["flags"]]),
                       clean_n=sum(SELECT["clean"](r) for r in s), clean_truth_fail=tf([r for r in s if SELECT["clean"](r)]),
                       strict_n=sum(r["strict"] for r in s), strict_truth_fail=tf([r for r in s if r["strict"]]),
                       good_n=len(good), good_stroke_rel_err=q(rel), good_stroke_rel_err_abs=q([abs(x) for x in rel], (50, 75, 90, 95)),
                       good_true_stroke_ratio=q([r["t_stroke_px"] / r["t_digit_h"] for r in good if r.get("t_stroke_px")], (5, 50, 95)),
                       good_measured_stroke_ratio=q([r["stroke_ratio"] for r in good], (5, 50, 95)),
                       true=dict(digit_h_px=q([r["t_digit_h"] for r in s], (5, 50, 95)), stroke_px=q([r["t_stroke_px"] for r in s if r.get("t_stroke_px")]),
                                 stroke_ratio=q([r["t_stroke_px"] / r["t_digit_h"] for r in s if r.get("t_stroke_px")], (5, 50, 95)),
                                 one_gap_ratio=q([r["one_t_gap_px"] / r["t_digit_h"] for r in s if r.get("one_t_gap_px") is not None], (5, 50, 95))),
                       one_coverage=q([r["one_t_coverage"] for r in s if "one_t_coverage" in r], (5, 50, 95)),
                       polarity=dict(Counter(f"inverted={r['inverted']}|ink_darker={r.get('ink_darker')}" for r in s if r.get("ink_darker") is not None)))
    return out


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    run = args.run.resolve()
    rows = [json.loads(l) for l in (run / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    base = json.loads((run / "digit_appearance.json").read_text(encoding="utf-8"))
    syn = [r for r in rows if r["corpus"] == "synthetic"]
    lb = lambda c: [r for r in rows if r["corpus"] == c and r["scale"] == "lb"]
    devices = {r["device"] for r in lb("datumo")}
    res = dict(scope="18차 인용용 요약 — 숫자 줄 외관, 실촬 대 합성", set_names="clean=측정 실패 깃발 없음 · strict=clean+숫자 줄 밖 잉크 없음+잉크 비율·숫자 높이·종횡비 범위 · truth_ok=합성 참값 대조 깃발 없음",
               audit_synthetic=audit(syn),
               comparison={f"{c}|{sc}|{name}": table([r for r in rows if r["corpus"] == c and r["scale"] == sc], name)
                           for c in CORPORA for sc in ("orig", "lb") for name in ("clean", "strict")},
               synthetic_truth_ok={sc: table([r for r in syn if r["scale"] == sc], "truth_ok") for sc in ("orig", "lb")},
               synthetic_by_polarity_lb={f"inverted={k}": dict(clean=table(v, "clean"), strict=table(v, "strict"))
                                         for k, v in sorted(((k, [r for r in lb("synthetic") if r["inverted"] == k]) for k in (False, True)), key=lambda kv: str(kv[0]))},
               datumo_by_device_lb={str(k): dict(clean=table(v, "clean"), strict=table(v, "strict"))
                                    for k, v in sorted(((k, [r for r in lb("datumo") if r["device"] == k]) for k in devices), key=lambda kv: (-len(kv[1]), str(kv[0])))},
               dc238_small_layer=dict(
                   lb_small=table([r for r in lb("dc238") if r["below_synth_min"]], "clean"), lb_small_strict=table([r for r in lb("dc238") if r["below_synth_min"]], "strict"),
                   orig_small=table([r for r in rows if r["corpus"] == "dc238" and r["scale"] == "orig" and r["below_synth_min"]], "clean"),
                   lb_rest=table([r for r in lb("dc238") if not r["below_synth_min"]], "clean"), lb_rest_strict=table([r for r in lb("dc238") if not r["below_synth_min"]], "strict")),
               display_coordinate_control=base["real"]["display_coordinate_control"],
               scenes_by_corpus=base["real"]["scenes_by_corpus"], synthetic_scenes=base["synthetic"]["scenes"],
               frame_identity=base["synthetic"]["frame_identity"], qa=base["qa"], bundle=base["bundle"],
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), digit_appearance_json_sha256=sha_file(run / "digit_appearance.json"),
                                  rows_sha256=sha_file(run / "rows.jsonl"), real_scenes_sha256=sha_file(run / "real_scenes.jsonl"),
                                  ruler_script_sha256=base["hash_bindings"]["script_sha256"]))
    (run / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    for k, v in res["comparison"].items():
        print(f"{k:26s} n {v['n']:4d} sel {v['selected']:4d} | h {v['digit_h_px']['p5']}/{v['digit_h_px']['p50']}/{v['digit_h_px']['p95']} | stroke {v['stroke_px']['p5']}/{v['stroke_px']['p50']}/{v['stroke_px']['p95']} ≤4px {v['stroke_le4px_share']} "
              f"| stroke/h {v['stroke_ratio']['p5']}/{v['stroke_ratio']['p50']}/{v['stroke_ratio']['p95']} | 1 n {v['one_n']} gap {v['one_gap_px']['p5']}/{v['one_gap_px']['p50']}/{v['one_gap_px']['p95']} zero {v['one_gap_zero_share']} slant {v['one_slant_abs_deg']['p5']}/{v['one_slant_abs_deg']['p50']}/{v['one_slant_abs_deg']['p95']} "
              f"| |c| {v['abs_contrast']['p5']}/{v['abs_contrast']['p50']}/{v['abs_contrast']['p95']} darker {v['ink_darker_share']}")
    for sc, v in res["synthetic_truth_ok"].items():
        print(f"synth truth_ok {sc:4s} n {v['n']} sel {v['selected']} | h {v['digit_h_px']['p5']}/{v['digit_h_px']['p50']}/{v['digit_h_px']['p95']} | stroke {v['stroke_px']['p5']}/{v['stroke_px']['p50']}/{v['stroke_px']['p95']} | stroke/h {v['stroke_ratio']['p5']}/{v['stroke_ratio']['p50']}/{v['stroke_ratio']['p95']} | 1 gap {v['one_gap_px']['p5']}/{v['one_gap_px']['p50']}/{v['one_gap_px']['p95']} zero {v['one_gap_zero_share']} | |c| {v['abs_contrast']['p5']}/{v['abs_contrast']['p50']}/{v['abs_contrast']['p95']}")
    print("audit", json.dumps(res["audit_synthetic"], ensure_ascii=False, default=str))
    print(json.dumps(dict(summary_sha256=sha_file(run / "summary.json"))))


if __name__ == "__main__":
    main()
