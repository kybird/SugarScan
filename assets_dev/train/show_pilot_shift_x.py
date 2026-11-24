"""pilot_shift_x.py 결과 JSON 에서 보고서 §19차 가 인용하는 숫자만 다시 찍는다(재현 명령용). 새로 재지 않는다.

사용(assets_dev/train, melotts):
  python -B show_pilot_shift_x.py _diag/pilot_shift_x_<날짜>/pilot_shift_x.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def f(v, keys=None):
    if not isinstance(v, dict) or not v.get("n"):
        return "—"
    return " ".join(f"{k}={v[k]}" for k in (keys or ("p5", "p50", "p95", "p100")) if k in v)


def main():
    path = Path(sys.argv[1])
    d = json.loads(path.read_text(encoding="utf-8"))
    print("json_sha256", hashlib.sha256(path.read_bytes()).hexdigest())
    for k, v in d["hash_bindings"].items():
        print(f"  {k} {v[:16]}")
    print("[lever]", d["lever"]["option"], "default", d["lever"]["default"], "| 기존 허용 키", d["lever"]["existing_allow_list_before"])
    pr = d["probe_offcenter"]
    print(f"[probe] n={pr['n']} pixel_identical={pr['pixel_identical']} differs={[(r['seed'], r['profile'], r['W'], r['H'], r['zoom']) for r in pr['differs']]}")
    print("[identity]", d["identity_without_option"])
    mc = d["margin_census"]
    print(f"[census] n={mc['n']} shift_px={mc['shift_px']} allows={mc['allows_shift']} by_profile={mc['allows_shift_by_profile']} "
          f"right_margin {f(mc['right_margin'], ('p5', 'p25', 'p50', 'p75', 'p95'))} left_margin {f(mc['left_margin'], ('p5', 'p25', 'p50', 'p75', 'p95'))} "
          f"touch_right={mc['touches_right_edge']} touch_left={mc['touches_left_edge']}")
    P = d["pairs"]
    for name in ("pilot.wide", "lowc_supplement", "grain_constraint_probe"):
        w = d["pilot"]["wide"] if name == "pilot.wide" else d[name]
        print(f"[{name}] n={w['n']} outcomes={w['outcomes']}")
        for k in ("letterbox_digit_cx_a", "letterbox_digit_cx_b", "letterbox_digit_cx_b_treated_ok", "shift_x_px_letterbox", "glass_centre_dx_native",
                  "glass_area_ratio", "stroke_kept", "device_core_max_abs_diff_nongrain", "device_border_ring_max_abs_diff", "device_border_ring_share_gt1",
                  "glyph_plane_check_a", "glyph_plane_check_b", "glyph_plane_check_b_unshifted_rect", "device_core_z_max_grain", "device_core_share_z_gt4_grain", "input416_shift_px",
                  "input416_core_mean_abs_diff", "input416_core_max_abs_diff", "pure_background_max_abs_diff", "native_crop_diff_max",
                  "device_right_margin_a", "device_left_margin_a", "distractor_moved_share", "exposed_px", "device_area_lost_px", "device_covered_px",
                  "device_body_entered_px", "exposed_mean_a", "exposed_mean_b", "background_mean_a", "background_mean_b"):
            print(f"   {k:34s} {f(w[k])}")
        print("   counts", {k: w[k] for k in ("recipe_same", "stroke_ids_same", "grain_scenes", "device_core_exact", "margin_allows_dx", "distractor_canvas_same")})
        print("   not_ok", [(r["anon"], r["outcome"], r["device_right_margin_a"], r["device_area_lost_px"], r["device_area_lost_share"]) for r in w["not_ok"]])
    c = d["pilot"]["portrait_control"]
    C = [p for p in P if not p["treat"]]
    print("[control]", c["n"], c["pixel_identical"], c["recipe_same"], "cx_a", f(c["letterbox_digit_cx_a"]), "cx_b",
          " ".join(f"p{q}={round(float(v), 3)}" for q, v in zip((5, 50, 95), np.percentile([p["letterbox_digit_cx_b"] for p in C], (5, 50, 95)))),
          "profiles", len({p["profile"] for p in C}))
    T = [p for p in P if p["group"] == "wide"]
    ok = [p for p in T if p["outcome"] == "treated_ok"]
    print("[wide treated_ok]", len(ok), "lost_px max", max(p["device_area_lost_px"] for p in ok), "entered_px max", max(p["device_body_entered_px"] for p in ok),
          "right_margin min", min(p["device_right_margin_a"] for p in ok), "left_margin min", min(p["device_left_margin_a"] for p in ok))
    bc = [p for p in T if p["outcome"] == "body_clipped"]
    print("[wide body_clipped]", len(bc), "glass_inside_b all", all(p["glass_inside_b"] for p in bc), "digit box inside all", all(p["digit_box_unclipped_inside_b"] for p in bc),
          "stroke_kept min", min(p["stroke_kept"] for p in bc), "lost share % ", f({"n": len(bc), **{f"p{q}": round(float(v) * 100, 2) for q, v in zip((5, 50, 95, 100), np.percentile([p["device_area_lost_px"] / p["device_area_a"] for p in bc], (5, 50, 95, 100)))}}),
          "right margin", f({"n": len(bc), **{f"p{q}": round(float(v), 1) for q, v in zip((0, 50, 100), np.percentile([p["device_right_margin_a"] for p in bc], (0, 50, 100)))}}))
    print("[profiles wide]", {k: sum(1 for p in T if p["profile"] == k) for k in sorted({p["profile"] for p in T})},
          "frame", sorted({p["W"] for p in T}), "H range", min(p["H"] for p in T), max(p["H"] for p in T))
    print("[non-exact core]", [(p["anon"], p["device_core_max_abs_diff"], p["device_core_diff_n"], p["device_core_diff_pixels"], p.get("device_core_diff_third_render"))
                               for p in T if p["device_core_max_abs_diff"] > 0])
    # 잡음 제약 프로브: 기기 내부 차이가 σ√2 가우시안인지 — |차이| 평균 / (σ√2) 의 기댓값은 √(2/π) = 0.798, z 표준편차는 1
    Q = [p for p in P if p["group"] == "lowc_grain_on" and p.get("grain")]
    if Q:
        rt = [(round(p["device_core_mean_abs_diff"] / (p["grain_sigma"] * 2 ** 0.5), 3), p["device_core_px"]) for p in Q]
        print("[grain probe gaussian check] n", len(Q), "mean|d|/(σ√2) min/p50/max", round(min(r for r, _ in rt), 3), round(float(np.median([r for r, _ in rt])), 3),
              round(max(r for r, _ in rt), 3), "(기댓값 0.798) | core px min/max", min(n for _, n in rt), max(n for _, n in rt),
              "| z_max p50", f(d["grain_constraint_probe"]["device_core_z_max_grain"], ("p50", "p95", "p100")),
              "| share z>4", f(d["grain_constraint_probe"]["device_core_share_z_gt4_grain"], ("p50", "p95")))
    print("[grid]", {k: v for k, v in d["grid"].items() if k != "legend"})
    pub = json.loads((path.parent / "grid" / "manifest_public.json").read_text(encoding="utf-8"))["rows"]
    print("[grid anon]", [(r["anon_id"], r["group"]) for r in pub])
    sup = json.loads((path.parent / "grid_supplement_lowc" / "manifest_public.json").read_text(encoding="utf-8"))["rows"]
    print("[supplement anon]", [(r["anon_id"], r["group"]) for r in sup])


if __name__ == "__main__":
    main()
