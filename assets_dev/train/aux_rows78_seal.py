"""78차 판독 전 봉인 — 짝 생성(판독 없음) 뒤·판독 전에 매니페스트·해시·제외 사유·실제 n 을 prereg78_seal.json 으로 한 번만 적는다(덮어쓰지 않는다).
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u aux_rows78_seal.py [--superseded-note "<첫 빌드 결함 기록>"]
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).resolve().parent
R = H / "_diag" / "wide_aux_rows78_20261129"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--superseded-note", default="")
    args = ap.parse_args()
    out = R / "prereg78_seal.json"
    if out.exists():
        raise SystemExit(f"{out} 이 이미 있다 — 덮어쓰지 않는다.")
    pj = J(R / "pairs78.json")
    s, g = pj["summary"], pj["gate"]
    assert g["passed"] is True and pj["smoke"] is False, "정본 빌드 관문이 통과하지 않았다"
    assert not (R / "eval78.json").exists() and not (R / "rows78.jsonl").exists(), "이미 판독 산출이 있다"
    el = [x for x in pj["rows"] if x["eligible"]]
    ex = [x for x in pj["rows"] if not x["eligible"]]
    ov = dict(Counter(k for x in ex if "E7_overlap_elements" in x["reasons"] for k in x["overlap"]["elements"]))
    rec = dict(
        scope="78차 판독 전 봉인 — 짝 생성(판독 없음) 뒤·판독 전. 매니페스트·해시·제외 사유·실제 n",
        created=time.strftime("%Y-%m-%d %H:%M:%S"), worker="GLM-5.3",
        branch=dict(n=len(el), threshold=60, decision=("n>=60 — 72차 B20K 하나로 A/B 를 한 번만 판독한다" if len(el) >= 60 else "n<60 — 판독 없이 진단·근거 판만 handoff"), eval_run=False, readings_seen=0),
        exclusion=dict(reasons=s["exclusion_reasons"], overlap_elements_kinds=ov,
                        e3_ids=sorted(x["i"] for x in ex if "E3_lcd_change_outside_row" in x["reasons"]),
                        e6_visibility=[x["visibility"]["region_in_crop"] for x in ex if "E6_row_not_visible_in_input" in x["reasons"]],
                        e7_ids=sorted(x["i"] for x in ex if "E7_overlap_elements" in x["reasons"])),
        manifest=dict(scenes_with_rows=s["scenes_with_rows"], row_kinds=s["row_kinds"], row_kinds_eligible=s["row_kinds_eligible"], n_rows_eligible=s["n_rows_eligible"],
                      eligible_ids=sorted(x["i"] for x in el), row_texts=s["row_texts"],
                      profile_eligible=s["profile_eligible"], inverted_eligible=s["inverted_eligible"], digit_n_eligible=s["digit_n_eligible"],
                      ink_px_digits=s["ink_px_digits"], ink_px_stripes=s["ink_px_stripes"], stripes_over_digits=s["stripes_over_digits"], stripes_matched=s["stripes_matched"],
                      lum_changed_mean_A=s["lum_changed_mean_A"], lum_changed_mean_B=s["lum_changed_mean_B"], lum_changed_min_A=s["lum_changed_min_A"], lum_changed_min_B=s["lum_changed_min_B"],
                      region_mean_A=s["region_mean_A"], region_mean_B=s["region_mean_B"],
                      h_ratio=s["h_ratio"], row_h_in=s["row_h_in"], glu_h_in=s["glu_h_in"], dy_glu_h=s["dy_glu_h"], dx_band_w=s["dx_band_w"], side=s["side"],
                      visibility=s["visibility"], input_changed_px=s["input_changed_px"], frame_changed_px=s["frame_changed_px"], spread_ok=s["spread_ok"],
                      glare_scenes_eligible=s["glare_scenes_eligible"]),
        gates={k: v for k, v in g.items() if k != "note"},
        hashes=dict(prereg78_settings=sha(R / "prereg78_settings.json"), pairs78_json=sha(R / "pairs78.json"), pairs78_npz=sha(R / "pairs78.npz"), build78_log=sha(R / "build78.log"),
                    **{k: v for k, v in pj["hash_bindings"]["code"].items() if k in ("aux_rows78.py", "aux_rows78_build.py", "synth_panel.py", "synth_lcd.py", "confuse_axis_38.py", "device_scene.py", "certify_glyph_masks.py")}),
        smoke_note="smoke/·survey/ — 연기(앞 24장)·봉인 전 기하 조사. 정본 아님. 판독 0")
    if args.superseded_note:
        old = J(R / "superseded1_selfoverlap" / "pairs78.json")
        rec["superseded_first_build"] = dict(folder="superseded1_selfoverlap/", n_eligible_first=old["summary"]["n_eligible"], note=args.superseded_note)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("sealed", out.name, sha(out)[:16], "| n", len(el), "| overlap kinds", ov, "| e7", rec["exclusion"]["e7_ids"])


if __name__ == "__main__":
    main()
