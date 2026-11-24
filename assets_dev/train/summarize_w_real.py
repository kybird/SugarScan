"""W 실촬 채점 부가 요약 — score_w_real.py 의 사진별 행 파일에서 (2026-11-24).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 16차. 보고서에 인용하는 수치는 이 자로 낸다:
검출 점수·면적 분포, 게이트 통과 분해, 오답 확정의 자릿수·확신도, 사람 밴드 상자 겹침(위치 진단),
기기별 표, EXIF 방향 분포, DC238 양성의 정답·오답 목록. 모델을 돌리지 않는다.

사용(assets_dev/train, melotts):
  python -B -u summarize_w_real.py --run _diag/w_real_score_20261124
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

BUDGETS = (2000, 3000, 4000)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(run, corpus, b):
    return [json.loads(l) for l in (run / f"rows_{corpus}_{b}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def raw_exact(x):
    return x["reader_text"].isdigit() and int(x["reader_text"]) == x["gt_value"]


def med(v):
    return round(float(np.median(v)), 4) if len(v) else None


def pct(v, p):
    return round(float(np.percentile(v, p)), 4) if len(v) else None


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    run = args.run.resolve()
    out = args.out or run / "extra_summary.json"
    res = dict(scope="W 실촬 채점 부가 요약", datumo={}, dc238={}, band_overlap={}, devices={}, exif={})
    for b in BUDGETS:
        r = rows(run, "datumo", b)
        sc, fr = [x["detector_score"] for x in r], [x["detector_fraction"] for x in r]
        passed = [x for x in r if x["stage"] != "detector_gate"]
        dg = [x for x in r if x["stage"] == "detector_gate"]
        wrong, correct = [x for x in r if x["outcome"] == "wrong"], [x for x in r if x["outcome"] == "correct"]
        res["datumo"][str(b)] = dict(
            n=len(r),
            detector_score=dict(median=med(sc), p90=pct(sc, 90), max=round(max(sc), 4)),
            detector_fraction=dict(median=med(fr), p90=pct(fr, 90)),
            gate_passed=len(passed), gate_passed_fraction_median=med([x["detector_fraction"] for x in passed]),
            detector_gate=dict(score_only=sum(1 for x in dg if not x["score_pass"] and x["area_pass"]),
                               area_only=sum(1 for x in dg if x["score_pass"] and not x["area_pass"]),
                               both=sum(1 for x in dg if not x["score_pass"] and not x["area_pass"])),
            among_gate_passed=dict(raw_exact=sum(map(raw_exact, passed)),
                                   blank_or_crop_fail=sum(1 for x in passed if x["stage"] == "reader"),
                                   value_gate_fail=sum(1 for x in passed if x["stage"] == "value_gate"),
                                   confidence_gate_fail=sum(1 for x in passed if x["stage"] == "confidence_gate"),
                                   confirmed=sum(1 for x in passed if x["stage"] == "confirmed")),
            wrong_confirmed=dict(n=len(wrong), digit_length_differs=sum(1 for x in wrong if x["predicted_digit_n"] != len(str(x["gt_value"]))),
                                 confidence_median=med([x["reader_confidence"] for x in wrong]),
                                 examples=[dict(id=x["id"], gt=x["gt_value"], text=x["reader_text"], confidence=round(x["reader_confidence"], 4))
                                           for x in wrong[:8]]),
            correct_confirmed=[dict(id=x["id"], gt=x["gt_value"], text=x["reader_text"], confidence=round(x["reader_confidence"], 4),
                                    detector_score=round(x["detector_score"], 4),
                                    band_iou=(x["band_diag"]["iou"] if x["band_diag"] else None)) for x in correct],
            gate_passed_ids_sha256=hashlib.sha256(json.dumps(sorted(x["id"] for x in passed)).encode()).hexdigest(),
            gate_passed_ids_count=len(passed))
        bb = [x for x in r if x["band_diag"]]
        pb = [x for x in bb if x["stage"] != "detector_gate"]
        ious, ious_all = [x["band_diag"]["iou"] for x in pb], [x["band_diag"]["iou"] for x in bb]
        res["band_overlap"][str(b)] = dict(
            n_with_band_box=len(bb), gate_passed=len(pb),
            gate_passed_iou_gt0=sum(1 for v in ious if v > 0), gate_passed_iou_ge05=sum(1 for v in ious if v >= .5),
            gate_passed_median_iou=med(ious), gate_passed_median_intersection_over_human=med([x["band_diag"]["intersection_over_human"] for x in pb]),
            all_iou_gt0=sum(1 for v in ious_all if v > 0), all_iou_ge05=sum(1 for v in ious_all if v >= .5), all_median_iou=med(ious_all),
            all_band_fully_inside_crop=sum(1 for x in bb if not any(v > 0 for v in x["band_diag"]["band_px_outside_crop"].values())))
        by = defaultdict(list)
        for x in r:
            by[x["device_key"] or "unknown"].append(x)
        t = sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        res["devices"][str(b)] = dict(
            table=[dict(device=k, n=len(v), correct=sum(x["outcome"] == "correct" for x in v), wrong=sum(x["outcome"] == "wrong" for x in v),
                        gate_passed=sum(x["stage"] != "detector_gate" for x in v), raw_exact=sum(map(raw_exact, v))) for k, v in t],
            devices_with_correct=[k for k, v in t if any(x["outcome"] == "correct" for x in v)],
            devices_with_zero_gate_passed=[k for k, v in t if all(x["stage"] == "detector_gate" for x in v)],
            gate_passed_device_equalized_mean=(round(float(np.mean([sum(x["stage"] != "detector_gate" for x in v) / len(v) for _k, v in t])), 4)))
        dc = rows(run, "dc238", b)
        pos = [x for x in dc if x["positive"]]
        res["dc238"][str(b)] = dict(
            positives=dict(n=len(pos), detector_score_median=med([x["detector_score"] for x in pos]),
                           gate_passed=sum(1 for x in pos if x["stage"] != "detector_gate"), raw_exact=sum(map(raw_exact, pos))),
            correct=[dict(id=x["id"], gt=x["gt_value"], text=x["reader_text"], confidence=round(x["reader_confidence"], 4)) for x in pos if x["outcome"] == "correct"],
            wrong=[dict(id=x["id"], gt=x["gt_value"], text=x["reader_text"], confidence=round(x["reader_confidence"], 4)) for x in pos if x["outcome"] == "wrong"],
            unlabeled_gate_passed=sum(1 for x in dc if not x["positive"] and x["stage"] != "detector_gate"))
        if b == BUDGETS[0]:
            res["exif"] = dict(
                datumo=dict(orientation=dict(Counter(str(x["exif_orientation"]) for x in r)),
                            raw_landscape=sum(1 for x in r if x["raw_w"] > x["raw_h"]), display_portrait=sum(1 for x in r if x["disp_w"] < x["disp_h"])),
                dc238=dict(orientation=dict(Counter(str(x["exif_orientation"]) for x in dc)),
                           raw_landscape=sum(1 for x in dc if x["raw_w"] > x["raw_h"]), display_portrait=sum(1 for x in dc if x["disp_w"] < x["disp_h"])))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)),
                                rows={f"{c}_{b}": sha_file(run / f"rows_{c}_{b}.jsonl") for c in ("datumo", "dc238") for b in BUDGETS})
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for b in BUDGETS:
        d, bo = res["datumo"][str(b)], res["band_overlap"][str(b)]
        print(f"[{b}] Datumo score med/p90/max {d['detector_score']} fraction {d['detector_fraction']} gate-passed {d['gate_passed']} "
              f"of which {d['among_gate_passed']} | wrong {d['wrong_confirmed']['n']} (digit-len differs {d['wrong_confirmed']['digit_length_differs']}, "
              f"conf med {d['wrong_confirmed']['confidence_median']}) correct {len(d['correct_confirmed'])} | band(346) gate-passed {bo['gate_passed']} "
              f"IoU>0 {bo['gate_passed_iou_gt0']} IoU≥.5 {bo['gate_passed_iou_ge05']} all IoU>0 {bo['all_iou_gt0']} fully-inside {bo['all_band_fully_inside_crop']} | "
              f"devices w/ correct {len(res['devices'][str(b)]['devices_with_correct'])}, zero-gate-passed devices {len(res['devices'][str(b)]['devices_with_zero_gate_passed'])} | "
              f"DC238 {res['dc238'][str(b)]['positives']} correct {res['dc238'][str(b)]['correct']} wrong {res['dc238'][str(b)]['wrong']}", flush=True)
    print("exif", json.dumps(res["exif"], ensure_ascii=False), "| out", sha_file(out), flush=True)


if __name__ == "__main__":
    main()
