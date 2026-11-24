"""train_reader_budget.py·eval_reader_budget_real.py 결과에서 보고서 §22차 가 인용하는 숫자만 다시 찍는다. 새로 재지 않는다.

사용(assets_dev/train, melotts):
  python -B show_reader_budget.py _diag/reader_budget_20261125 _diag/reader_budget_real_20261125
"""
import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tax(t):
    return (f"n {t['n']} exact {t['exact']} ({100 * t['exact'] / t['n']:.1f}%) exact_conf {t.get('exact_conf', '-')} wrong_conf {t.get('wrong_conf', '-')} "
            f"empty {t.get('empty', 0)} fewer {t.get('fewer_digits', 0)} more {t.get('more_digits', 0)} "
            f"1diff {t.get('one_digit_diff', 0)} lead0 {t['leading_zero_wrong']} dbl {t['doubled_char_wrong']}")


def main():
    rb, real = Path(sys.argv[1]), Path(sys.argv[2])
    d = json.loads((rb / "reader_budget.json").read_text(encoding="utf-8"))
    print("== reader_budget.json", sha(rb / "reader_budget.json"))
    print("parity", d["parity"]["identical_to_original_2k"], "| repro prefix", d["repro"]["prefix_ok"], d["repro"]["plan2k_sha_ok"], "| errpool", d["repro"]["error_pool_rebuilt"])
    print("ckpt 2K", d["training"]["checkpoint_sha256"]["2000"][:12], "| 5K", d["training"]["checkpoint_sha256"]["5000"][:12])
    print("curve (GT val280 exact / real(W4) val280 exact / wrong_conf):")
    for c in sorted(d["eval"], key=int):
        e = d["eval"][c]
        print(f"   {c:>5s} GT {e['gt_val280']['exact']:3d} real {e['real_val280']['exact']:3d} "
              f"real_wc {e['real_val280']['wrong_confirmed']:3d} GT_wc {e['gt_val280']['wrong_confirmed']:3d} "
              f"train GT {e['gt_train_slice']['exact']:3d}")
    print("arms", json.dumps({k: {kk: (len(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()} for k, v in d["arms"].items()}))
    for c in ("2000", "5000"):
        e = d["eval"][c]
        for k in ("gt_val280", "real_val280"):
            t = e[k]["taxonomy"]
            print(f"   {c} {k}: {tax(t)} | conf_bins " + " ".join(f"{b}:{v['exact']}/{v['n']}" for b, v in t["conf_bins"].items()) + f" | 2v3 {t['two_vs_three']}")
    r = json.loads((real / "reader_budget_real.json").read_text(encoding="utf-8"))
    print("== reader_budget_real.json", sha(real / "reader_budget_real.json"))
    o = r["oracle"]
    print("oracle n", o["n"], "sha assertions", o["crop_sha_assertions"])
    for arm in ("r2k", "r5k"):
        v = o["by_arm"][arm]
        print(f"   {arm} gt : {tax(v['gt'])}")
        print(f"   {arm} mdl: {tax(v['model'])} | limits {v['limits']} | gated {o['gated_model'][arm]}")
        print(f"        gt conf_bins " + " ".join(f"{b}:{x['exact']}/{x['n']}" for b, x in v["gt"]["conf_bins"].items()) + f" | 2v3 {v['gt']['two_vs_three']}")
    for c in ("datumo", "dc238"):
        for arm in ("r2k", "r5k"):
            v = o["by_corpus"][c][arm]
            print(f"   [{c} {arm}] gt exact {v['gt']['exact']}/{v['gt']['n']} wrong_conf {v['gt']['wrong_conf']} | model exact {v['model']['exact']} | limits {v['limits']}")
    print("oracle transitions gt", dict(sorted(o["transitions"]["gt"].items(), key=lambda kv: -kv[1])[:10]))
    print("changed gt", len(o["changed_gt"]), "changed model", len(o["changed_model"]))
    # 21차 대비: gt 크롭에서 새로 맞힌/잃은 (r2k 가 21차 리더와 같으므로 r5k 전이가 곧 변화)
    rows = o["rows"]
    print("r5k vs r2k at gt: gained", sum(1 for x in rows if x["arms"]["r5k"]["gt"]["exact"] and not x["arms"]["r2k"]["gt"]["exact"]),
          "lost", sum(1 for x in rows if x["arms"]["r2k"]["gt"]["exact"] and not x["arms"]["r5k"]["gt"]["exact"]))
    print("r5k vs r2k at model: gained", sum(1 for x in rows if x["arms"]["r5k"]["model"]["exact"] and not x["arms"]["r2k"]["model"]["exact"]),
          "lost", sum(1 for x in rows if x["arms"]["r2k"]["model"]["exact"] and not x["arms"]["r5k"]["model"]["exact"]))
    print("limits move (r2k→r5k):", {k: sum(1 for x in rows if x["limit_22"] == k) for k in ("read", "det_limited", "reader_limited")},
          "->", {k: sum(1 for x in rows if x["limit_22_r5k"] == k) for k in ("read", "det_limited", "reader_limited")})
    f = r["full"]
    print("full matched", f["matched"], "| r2k parity vs round16", f["r2k_parity_vs_round16"], "| stage disagree", f["stage_crosscheck_disagreements"])
    for t in f["first_line_table"]:
        print("first_line", t)
    for arm in ("r2k", "r5k"):
        v = f["by_arm"][arm]
        print(f"   [{arm}] stages", v["datumo"]["stages"], "verdicts", v["datumo"]["verdicts"])
        print(f"        band", {k: v["datumo"]["band"][k]["n"] for k in ("wrong_confirmed", "correct_confirmed", "unconfirmed")})
    for k, p in f["paired"].items():
        print(f"paired {k}: recovered {p['n_recovered']} regressed {p['n_regressed']} new_wrong {len(p['new_wrong_confirmed'])} resolved {len(p['resolved_wrong_confirmed'])}")
    print("queue", f["queue"]["public_rows"], f["queue"]["by_category"], "| public", f["queue"]["public_sha256"][:12], "| sealed", f["queue"]["sealed_sha256"][:12])
    print("hashes", {k: (v[:12] if isinstance(v, str) else {kk: vv[:12] for kk, vv in v.items()}) for k, v in r["hash_bindings"].items()})


if __name__ == "__main__":
    main()
