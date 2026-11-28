"""43차 — 오확정·이탈 전이의 유형 집계 (2026-11-26, 읽기 전용 — 저장된 rows_*.jsonl 에서 다시 센다).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 00:02: "오확정 전이와 현장 크롭 사례를 handoff."
큐 판 눈검의 인상("잘린 숫자가 많다")을 숫자로 적기 위한 자다.

새 오확정(Z43B 만 wrong) 의 판독문 유형 — 정답 문자열 g 와 판독문 t 로:
  cut_front(t 가 g 의 접미사 — 앞자리가 잘림)·cut_back(t 가 g 의 접두사 — 뒷자리가 잘림)·cut_middle(그 밖의 부분 문자열)·
  extra_digit(g 가 t 의 부분 문자열 — 자리가 늘어남)·misread_same_len(길이가 같고 다름)·non_digit(숫자가 아님)·other.
사람 밴드가 있는 사진(Datumo 346·DC238 207)은 band_diag.iou == 0 (숫자 줄 밖) 도 따로 적는다.
이탈(REF 정답 → Z43B 비정답) 은 Z43B 의 stage·게이트 사유와 판독문 유형으로 적는다.

사용(assets_dev/train, melotts python -B -u): zoom_43_transition_types.py --eval _diag/zoom_43_eval_20261126 --out <json 경로>
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kind(text, gt):
    t, g = str(text), str(gt)
    if not t.isdigit():
        return "non_digit"
    if t == g:
        return "same"
    if len(t) < len(g):
        return "cut_front" if g.endswith(t) else ("cut_back" if g.startswith(t) else "cut_middle")
    if len(t) > len(g):
        return "extra_digit" if g in t else "extra_other"
    return "misread_same_len"


def rows(path):
    return {r["id"]: r for r in (json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip())}


def types(rs, ids):
    out = dict(n=len(ids), kinds=dict(Counter(kind(r["reader_text"], r["gt_value"]) for r in (rs[i] for i in ids))),
               with_band_diag=sum(1 for i in ids if rs[i].get("band_diag")), off_band_iou0=sum(1 for i in ids if rs[i].get("band_diag") and rs[i]["band_diag"]["iou"] == 0),
               stages=dict(Counter(rs[i]["stage"] for i in ids)), gate_reasons=dict(Counter(rs[i].get("gate_reason") for i in ids)),
               score_q=None, rows=[dict(id=i, gt=rs[i]["gt_value"], text=rs[i]["reader_text"], stage=rs[i]["stage"], gate=rs[i].get("gate_reason"),
                                        score=rs[i]["detector_score"], band_iou=(rs[i]["band_diag"]["iou"] if rs[i].get("band_diag") else None),
                                        device=rs[i].get("device_key")) for i in ids])
    sc = sorted(rs[i]["detector_score"] for i in ids)
    if sc:
        out["score_q"] = dict(min=round(sc[0], 4), p50=round(sc[len(sc) // 2], 4), max=round(sc[-1], 4))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ev = json.loads((args.eval / "eval43.json").read_text(encoding="utf-8"))
    R = {(a, c): rows(args.eval / f"rows_{c}_{a}.jsonl") for a in ("Z43B", "REF") for c in ("datumo", "dc238")}
    res = dict(scope="43차 — 오확정·이탈 전이 유형(저장 행에서 재계산)", corpus={},
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), eval43_json_sha256=sha_file(args.eval / "eval43.json"),
                                  rows={f"{c}_{a}": sha_file(args.eval / f"rows_{c}_{a}.jsonl") for a in ("Z43B", "REF") for c in ("datumo", "dc238")}))
    for cname, c in (("datumo", "datumo"), ("dc238_positive", "dc238")):
        tr = ev["transitions"][f"{cname}:Z43B_vs_REF"]
        z, f = R[("Z43B", c)], R[("REF", c)]
        d = dict(new_wrong_Z43B=types(z, tr["new_wrong_ids"]), regressed_Z43B=types(z, tr["regressed_ids"]),
                 regressed_REF_was=types(f, tr["regressed_ids"]), resolved_wrong_REF_was=types(f, tr["resolved_wrong_ids"]),
                 recovered_Z43B=types(z, tr["recovered_ids"]), recovered_REF_was=types(f, tr["recovered_ids"]),
                 wrong_all_REF=types(f, [i for i, r in f.items() if r["outcome"] == "wrong"]), wrong_all_Z43B=types(z, [i for i, r in z.items() if r["outcome"] == "wrong"]),
                 correct_all_REF=types(f, [i for i, r in f.items() if r["outcome"] == "correct"]), correct_all_Z43B=types(z, [i for i, r in z.items() if r["outcome"] == "correct"]))
        for k in ("regressed_Z43B", "recovered_Z43B"):
            d[k + "_by_stage_gate_text"] = dict(Counter(f"{z[i]['stage']}|{z[i].get('gate_reason')}|{kind(z[i]['reader_text'], z[i]['gt_value'])}" for i in (tr["regressed_ids"] if k == "regressed_Z43B" else tr["recovered_ids"])))
        d["recovered_REF_was_by_stage_gate_text"] = dict(Counter(f"{f[i]['stage']}|{f[i].get('gate_reason')}|{kind(f[i]['reader_text'], f[i]['gt_value'])}" for i in tr["recovered_ids"]))
        res["corpus"][cname] = d
        brief = lambda t: {k: t[k] for k in ("n", "kinds", "with_band_diag", "off_band_iou0", "stages", "gate_reasons", "score_q")} if t["n"] else dict(n=0)
        print(f"== {cname}")
        for k in ("new_wrong_Z43B", "resolved_wrong_REF_was", "wrong_all_REF", "wrong_all_Z43B", "regressed_Z43B", "recovered_Z43B", "recovered_REF_was"):
            print(f"  {k}: {json.dumps(brief(d[k]), ensure_ascii=False)}")
        print("  regressed_Z43B by stage|gate|text:", json.dumps(d["regressed_Z43B_by_stage_gate_text"], ensure_ascii=False))
        print("  recovered_Z43B by stage|gate|text:", json.dumps(d["recovered_Z43B_by_stage_gate_text"], ensure_ascii=False))
        print("  recovered_REF_was by stage|gate|text:", json.dumps(d["recovered_REF_was_by_stage_gate_text"], ensure_ascii=False))
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("out", args.out, sha_file(args.out)[:16])


if __name__ == "__main__":
    main()
