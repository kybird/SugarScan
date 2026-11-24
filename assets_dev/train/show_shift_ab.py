"""train_shift_ab.py 결과 JSON 에서 보고서 §20차 가 인용하는 숫자만 다시 찍는다(재현 명령용). 새로 재지 않는다.

사용(assets_dev/train, melotts):
  python -B show_shift_ab.py _diag/w_shift_ab_<날짜>/shift_ab.json
"""
import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arm(ev, name):
    v = ev[name]
    return (f"n {v['n']} raw_exact {v['raw_exact']} stroke_full {v['stroke_full']} IoU≥.5 {v['iou50']} IoU≥.75 {v['iou75']} "
            f"cell_hit {v['cell_hit']} gate_pass {v['gate_pass']} final {v['final_exact']}/{v['final_wrong']}/{v['final_gate_rejected']} "
            f"hcw {v['raw_highconf_wrong']} lowconf_exact {v['raw_lowconf_exact']} err {[round(x, 2) if x is not None else None for x in v['median_abs_center_err_px']]} "
            f"size_ratio {[round(x, 3) for x in v['median_size_ratio']]} score top1/gt {v['score']['top1_median']}/{v['score']['gt_cell_median']}")


def main():
    path = Path(sys.argv[1])
    d = json.loads(path.read_text(encoding="utf-8"))
    print("json_sha256", sha(path))
    print("gate passed", d["gate"]["passed"], "| parity", d["parity"]["identical_to_A"], "| B ckpt", {k: v[:12] for k, v in d["arms"]["B"]["checkpoint_sha256"].items()})
    print("design", {k: d["design"][k] for k in ("seed", "batch", "lr", "budgets", "sets", "shifted_in_train_slice", "val_frames_identical", "unshifted_frames_identical")})
    print("assignment", d["design"]["assignment"]["sha256"][:12], d["design"]["assignment"]["shifted"], "/", d["design"]["assignment"]["candidates"], d["design"]["assignment"]["not_shifted_reasons"])
    print("gate loss windows A(retrain)", [round(x, 5) for x in d["parity"]["training"]["gate_loss_window_means"]][::3])
    print("gate loss windows B         ", [round(x, 5) for x in d["arms"]["B"]["training"]["gate_loss_window_means"]][::3])
    for b, ev in d["eval"].items():
        print(f"===== budget {b}")
        for name in ("val280", "val277", "train_slice"):
            for a in ("A", "B"):
                print(f"  {name:12s} {a} {arm(ev[a], name)}")
        for a in ("A", "B"):
            w = ev[a]["width_val280"]
            print(f"  width280 {a} ge110 n {w['ge110']['n']} full {w['ge110']['stroke_full']} exact {w['ge110']['raw_exact']} iou50 {w['ge110']['iou50']} | "
                  f"ge130 n {w['ge130']['n']} full {w['ge130']['stroke_full']} exact {w['ge130']['raw_exact']} iou50 {w['ge130']['iou50']}")
            n = ev[a]["negatives"]
            print(f"  negatives {a} pass {sum(k['gate_pass'] for k in n.values())} confirmed {sum(len(k['confirmed']) for k in n.values())} "
                  f"code_confirmed {len(n['code']['confirmed'])} by_kind_pass " + str({k: v["gate_pass"] for k, v in n.items()}) + " confirmed " + str({k: len(v["confirmed"]) for k, v in n.items()}))
            print(f"  conf_cut {a} " + json.dumps(ev[a]["conf_cut_val280"]))
        for name in ("val280", "val277", "train_slice"):
            print(f"  paired {name}")
            for k, p in ev["paired"][name].items():
                print(f"     {k:20s} both {p['both']} gained {p['gained']} lost {p['lost']} neither {p['neither']}")
        print("  strata val280 (숫자 줄 중심 x × 프로파일) — A → B: n, stroke_full, raw_exact, iou50, iou0, gate_pass, final exact/wrong/rejected, hcw | paired gained/lost")
        for s, v in ev["strata_val280"].items():
            f = lambda t: f"{t['n']} {t['stroke_full']} {t['raw_exact']} {t['iou50']} {t['iou0']} {t['gate_pass']} {t['final_exact']}/{t['final_wrong']}/{t['final_gate_rejected']} {t['raw_highconf_wrong']}"
            print(f"     {s:20s} A [{f(v['a'])}] B [{f(v['b'])}] " + " ".join(f"{k} {v['paired'][k]['gained']}/{v['paired'][k]['lost']}" for k in ("raw_exact", "stroke_full", "final_correct", "final_wrong", "iou50")))
        print("  train_slice cross (n, stroke_full, raw_exact, iou50, gate_pass, final exact/wrong/rejected):")
        for k, t in ev["train_slice_cross"].items():
            print(f"     {k:20s} {t['n']} {t['stroke_full']} {t['raw_exact']} {t['iou50']} {t['gate_pass']} {t['final_exact']}/{t['final_wrong']}/{t['final_gate_rejected']}")


if __name__ == "__main__":
    main()
