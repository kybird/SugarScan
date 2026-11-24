"""score_shift_ab.py 결과 JSON 에서 보고서 §20차 가 인용하는 숫자만 다시 찍는다(재현 명령용). 새로 재지 않는다.

사용(assets_dev/train, melotts):
  python -B show_shift_score.py _diag/w_shift_score_<날짜>/score_shift_ab.json
"""
import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def line(t):
    return (f"n {t['n']} correct {t['correct']} wrong {t['wrong']} unconfirmed {t['unconfirmed']} rejected {t['rejected']} "
            f"confirmed {t['confirmed']} raw_exact {t['raw_exact_any_gate']} raw_wrong {t['raw_wrong_nonblank_any_gate']} "
            f"band {t['band_labeled']} band_iou0 {t['band_iou0']} gatepass_iou0 {t['gate_pass_band_iou0']}")


def main():
    path = Path(sys.argv[1])
    d = json.loads(path.read_text(encoding="utf-8"))
    print("json_sha256", sha(path))
    print("gate round16", d["gate"]["round16_assertions"]["passed"], "| arm_b", d["gate"]["arm_b"]["passed"],
          "| A ckpt", d["gate"]["arm_b"]["a_ckpt_sha256"][:12], "| B ckpt", d["gate"]["arm_b"]["b_ckpt_sha256"][:12], "| reader", d["gate"]["arm_b"]["reader_sha256"][:12])
    print("A re-score vs round16", d["a_rescore_vs_round16"], "| matched", d["matched"], "| stage disagreements", d["stage_crosscheck_disagreements"])
    print("lists", {k: d["lists"][k] for k in ("datumo_denominator", "dc238_denominator")}, "| geometry", d["geometry"], "| small", d["small_width_members_in_denominator"])
    for t in d["first_line_table"]:
        print("first_line", t)
    for a in ("A", "B"):
        u = d["datumo"][a]
        print(f"datumo {a}: n {u['n']} correct {u['correct']} wrong {u['wrong']} unconfirmed {u['unconfirmed']} stages {u['stages']} "
              f"verdicts {u['verdicts']} raw_exact_any_gate {u['raw_exact_any_gate']} raw_wrong_nonblank {u['raw_wrong_nonblank_any_gate']} "
              f"device_equalized_mean_correct {u['devices']['device_equalized_mean_correct']}")
        print(f"   band {a}: " + json.dumps({k: v for k, v in u["band"].items()}, ensure_ascii=False))
        c = d["dc238"][a]
        print(f"dc238 {a}: positives n {c['positives']['n']} correct {c['positives']['correct']} wrong {c['positives']['wrong']} unconfirmed {c['positives']['unconfirmed']} "
              f"stages {c['positives']['stages']} verdicts {c['positives']['verdicts']} raw_exact_any_gate {c['positives']['raw_exact_any_gate']} "
              f"| unlabeled n {c['unlabeled']['n']} confirmed {c['unlabeled']['confirmed']} stages {c['unlabeled']['stages']} confirmed_ids {c['unlabeled']['confirmed_ids']}")
        print(f"   band(positives) {a}: " + json.dumps(c["band"], ensure_ascii=False))
        dev = u["devices"]["groups"]
        top = sorted(dev.items(), key=lambda kv: -kv[1]["n"])[:8]
        print("   devices top8 " + " ".join(f"{k or 'unknown'}:{v['n']}/{v['correct']}/{v['wrong']}" for k, v in top)
              + " | devices with any correct or wrong: " + " ".join(f"{k or 'unknown'}:{v['n']}/{v['correct']}/{v['wrong']}" for k, v in dev.items() if v["correct"] or v["wrong"]))
    for k, p in d["paired"].items():
        print(f"paired {k}: recovered {p['n_recovered']} regressed {p['n_regressed']} new_wrong_confirmed {len(p['new_wrong_confirmed'])} "
              f"resolved_wrong_confirmed {len(p['resolved_wrong_confirmed'])}")
    for corpus, st in d["strata"].items():
        for s in st:
            p = s["paired"]
            print(f"strata [{corpus}] {s['name']}: A [{line(s['A'])}] → B [{line(s['B'])}] recovered {p['n_recovered']} regressed {p['n_regressed']} "
                  f"new_wrong {len(p['new_wrong_confirmed'])} resolved_wrong {len(p['resolved_wrong_confirmed'])}")
    q = d["queue"]
    print("queue", q["public_rows"], q["by_category"], "| public", q["public_sha256"][:12], "| sealed", q["sealed_sha256"][:12])
    print("exposure", json.dumps(d["exposure"], ensure_ascii=False))


if __name__ == "__main__":
    main()
