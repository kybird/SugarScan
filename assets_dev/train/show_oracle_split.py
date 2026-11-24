"""oracle_split_real.py 결과 JSON 에서 보고서 §21차 가 인용하는 숫자만 다시 찍는다(재현 명령용). 새로 재지 않는다.

사용(assets_dev/train, melotts):
  python -B show_oracle_split.py _diag/oracle_split_<날짜>/oracle_split.json
"""
import hashlib
import json
import sys
from pathlib import Path

V = ("model", "gt", "gt_centre_model_size", "model_centre_gt_size")


def one(c):
    return (f"n {c['n']} raw_exact {c['raw_exact']} ({100 * c['raw_exact'] / c['n']:.1f}%) exact_conf {c['exact_conf']} exact_low {c['exact_low']} "
            f"wrong_conf {c['wrong_conf']} wrong_low {c['wrong_low']} empty {c['empty']}")


def main():
    path = Path(sys.argv[1])
    d = json.loads(path.read_text(encoding="utf-8"))
    print("json_sha256", hashlib.sha256(path.read_bytes()).hexdigest())
    p = d["population"]
    print("gate", d["gate_round16_passed"], "| population", {k: p[k] for k in ("human_coords", "datumo", "dc238", "verified", "verified_by_corpus", "no_human_coords", "excluded",
                                                                       "band_frame", "band_frame_excluded", "all_crop_ranges_inside_frame", "parity_model_path_vs_round16",
                                                                       "gt_repeat_stable", "ruler_in_gt_box", "exif_orientation")})
    print("unlabeled_31", {k: p["unlabeled_31"][k] for k in ("n", "with_quad", "model_stage", "model_outcome")})
    for v in V:
        print(f"variant {v:22s} ALL {one(d['variants'][v])}")
        for c in ("datumo", "dc238"):
            print(f"   {c:7s} {one(d['variants_by_corpus'][c][v])}")
    l = d["limits"]
    print("limits all", l["all"], "| by corpus", l["by_corpus"], "| det_split", l["det_split"], "| reader_limited gt kinds", l["reader_limited_gt_kinds"])
    n = d["new_at_gt"]
    print("new_at_gt", {k: n[k] for k in ("n", "by_corpus", "datumo_horizontal", "datumo_not_horizontal", "repeat_stable", "by_model_stage")})
    print("lost_at_gt", d["lost_at_gt"]["n"])
    print("transitions model->gt", dict(sorted(d["transitions_model_to_gt"].items(), key=lambda kv: -kv[1])))
    print("strata (n | model raw exact | gt raw exact | gt exact_conf/wrong_conf/empty | read/det_limited/reader_limited):")
    for name, t in d["strata"].items():
        m, g = t["model"], t["gt"]
        print(f"   {name:38s} {t['n']:4d} | {m['raw_exact']:4d} | {g['raw_exact']:4d} | {g['exact_conf']}/{g['wrong_conf']}/{g['empty']} | "
              f"{t['limits'].get('read', 0)}/{t['limits'].get('det_limited', 0)}/{t['limits'].get('reader_limited', 0)}")
    q = d["queue"]
    print("queue", q["public_rows"], q["by_tag"], "| public", q["public_sha256"][:12], "| sealed", q["sealed_sha256"][:12])
    print("rectification", d["rectification_variant"])
    print("hash_bindings", {k: (v[:12] if isinstance(v, str) else {kk: vv[:12] for kk, vv in v.items()}) for k, v in d["hash_bindings"].items()})


if __name__ == "__main__":
    main()
