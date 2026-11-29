"""80차 전이 분류 (카드 AC#3) — 새 시드 짝 B10K→G10K 의 Datumo·DC238 실경로 확정 오답 변화를 자리 누락/치환/추가와 확신도 구간으로 가른다.
저장 행만 읽는다(모델 호출 0). 필드 이름에 팔을 붙인다(B_text·G_text·B_outcome·G_outcome·G_conf …) — 79차 에 B 행의 판독문을 G 인 것처럼 읽은 결함의 재발 방지.
79차 오확정 32장(Datumo)·2장(DC238) 과의 교집합은 사후 설명으로만 적는다(판정에 쓰지 않는다).
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u transitions80.py [_diag/wide_regions_replication80_20261129/eval | …/eval_smoke]
산출: <eval 폴더>/transitions80.json (이미 있으면 덮어쓰지 않는다)."""
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
sys.stdout.reconfigure(encoding="utf-8")
d = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else R / "_diag" / "wide_regions_replication80_20261129" / "eval"
D72 = R / "_diag" / "wide_lcd_glyph72_20261128"
E72 = D72 / "eval"
D79 = R / "_diag" / "wide_vertical_regions79_20261129"
D80 = R / "_diag" / "wide_regions_replication80_20261129"
OUT = d / "transitions80.json"
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
COARSE = dict(blank="blank", exact="exact", digit_drop_first="digit_drop", digit_drop_last="digit_drop", digit_drop_pure_other="digit_drop", digit_drop_other="digit_drop",
              substitution_1pos="substitution", substitution_2plus="substitution", addition="addition")


def fine(text, gt):
    """판독문 오류 형태(세분) — 길이와 내용으로만 정한다. 판독문이 비었거나 정답이면 blank·exact."""
    t = ("" if text is None else str(text)).strip()
    g = str(gt)
    if not t:
        return "blank"
    if t == g:
        return "exact"
    if len(t) < len(g):
        if t == g[1:]:
            return "digit_drop_first"
        if t == g[:-1]:
            return "digit_drop_last"
        return "digit_drop_pure_other" if any(t == g[:i] + g[i + 1:] for i in range(len(g))) else "digit_drop_other"
    if len(t) > len(g):
        return "addition"
    return "substitution_1pos" if sum(a != b for a, b in zip(t, g)) == 1 else "substitution_2plus"


def conf_bin(c):
    """확신도 구간 — 확정 문턱 0.85 를 바닥으로 세 구간."""
    return "ge_0.98" if c >= 0.98 else ("0.90_0.98" if c >= 0.90 else "0.85_0.90")


def load():
    if OUT.exists():
        raise SystemExit("transitions80.json 이 이미 있다 — 덮어쓰지 않는다")
    smoke = (d / "reader80_smoke.json").is_file() and not (d / "reader80.json").is_file()
    name = "reader80_smoke.json" if smoke else "reader80.json"
    rb = {x["id"]: x for x in jsonl(d / "rows_real80_B.jsonl")}
    rg = {x["id"]: x for x in jsonl(d / "rows_real80_G.jsonl")}
    assert set(rb) == set(rg)
    r72 = {x["id"]: x for x in jsonl(E72 / "rows_real72_B_20000.jsonl")}
    fb79 = J(D79 / "eval" / "failure_breakdown79.json")
    w79 = dict(datumo=[r["id"] for r in fb79["datumo"]["new_wrong_rows"]], dc238=[r["id"] for r in fb79["dc238"]["new_wrong_rows"]])
    return name, rb, rg, r72, w79


def main():
    T0 = time.perf_counter()
    name, rb, rg, r72, w79 = load()
    isw = lambda r: r["outcome"] == "wrong"
    isc = lambda r: r["outcome"] == "correct"

    def row(i):
        """한 장면의 두 팔 값 — 이름에 팔을 붙인다."""
        return dict(id=i, gt=rg[i]["gt"], B_stage=rb[i]["stage"], B_outcome=rb[i]["outcome"], B_text=rb[i]["text"], B_conf=round(rb[i]["conf"], 4),
                    B_fine=fine(rb[i]["text"], rb[i]["gt"]), G_stage=rg[i]["stage"], G_outcome=rg[i]["outcome"], G_text=rg[i]["text"], G_conf=round(rg[i]["conf"], 4),
                    G_fine=fine(rg[i]["text"], rg[i]["gt"]))

    def fine_c(rows, k):
        f = Counter(r[k] for r in rows)
        return dict(n=sum(f.values()), coarse={c: sum(v for kk, v in f.items() if COARSE.get(kk, kk) == c) for c in ("digit_drop", "substitution", "addition", "blank", "exact") if any(COARSE.get(kk, kk) == c for kk in f)}, fine=dict(f))

    out = dict(scope="80차 전이 분류 — 새 시드 짝 B10K→G10K, 저장 행만 읽음(모델 호출 0). 교집합은 사후 설명", real_n=len(rg), smoke=bool(smoke_of(name)),
               n79=dict(datumo=len(w79["datumo"]), dc238=len(w79["dc238"])))
    for corp in ("datumo", "dc238"):
        ids = [i for i in sorted(rg) if rg[i]["corpus"] == corp and rg[i]["positive"]]
        in72 = [i for i in ids if i in r72]
        new_wrong = [i for i in ids if not isw(rb[i]) and isw(rg[i])]
        res_wrong = [i for i in ids if isw(rb[i]) and not isw(rg[i])]
        new_ok = [i for i in ids if not isc(rb[i]) and isc(rg[i])]
        lost_ok = [i for i in ids if isc(rb[i]) and not isc(rg[i])]
        bw, gw = [i for i in ids if isw(rb[i])], [i for i in ids if isw(rg[i])]
        nw_rows, rs_rows, ok_rows, lo_rows = [row(i) for i in new_wrong], [row(i) for i in res_wrong], [row(i) for i in new_ok], [row(i) for i in lost_ok]
        bc, gc = sum(isc(rb[i]) for i in ids), sum(isc(rg[i]) for i in ids)
        s79 = set(w79[corp])
        out[corp] = dict(
            n=len(ids),
            B_confirmed=dict(correct=bc, wrong=len(bw), precision=round(bc / (bc + len(bw)), 4) if bc + len(bw) else None),
            G_confirmed=dict(correct=gc, wrong=len(gw), precision=round(gc / (gc + len(gw)), 4) if gc + len(gw) else None),
            new_confirmed_wrong=dict(n=len(new_wrong), G_etype=fine_c(nw_rows, "G_fine"),
                                     by_G_conf_bin=dict(sorted(Counter(conf_bin(rg[i]["conf"]) for i in new_wrong).items())),
                                     by_B_stage=dict(sorted(Counter(rb[i]["stage"] for i in new_wrong).items())),
                                     by_digit_n=dict(sorted(Counter(len(str(rg[i]["gt"])) for i in new_wrong).items())), rows=nw_rows),
            resolved_wrong=dict(n=len(res_wrong), B_etype=fine_c(rs_rows, "B_fine"),
                                by_B_conf_bin=dict(sorted(Counter(conf_bin(rb[i]["conf"]) for i in res_wrong).items())),
                                by_G_outcome=dict(sorted(Counter(rg[i]["outcome"] for i in res_wrong).items())),
                                by_G_stage=dict(sorted(Counter(rg[i]["stage"] for i in res_wrong).items())), rows=rs_rows),
            new_confirmed_correct=dict(n=len(new_ok), by_B_stage=dict(sorted(Counter(rb[i]["stage"] for i in new_ok).items())), rows=ok_rows),
            lost_correct=dict(n=len(lost_ok), by_G_stage=dict(sorted(Counter(rg[i]["stage"] for i in lost_ok).items())),
                              G_text_still_exact=sum(rg[i]["text"] == str(rg[i]["gt"]) for i in lost_ok), rows=lo_rows),
            vs_72B20K_stored=dict(n_stored=len(in72), stored_wrong_n=sum(isw(r72[i]) for i in in72),
                                  stored_wrong_still_wrong=dict(B=sum(isw(r72[i]) and isw(rb[i]) for i in in72), G=sum(isw(r72[i]) and isw(rg[i]) for i in in72)),
                                  stored_wrong_resolved=dict(B=sum(isw(r72[i]) and not isw(rb[i]) for i in in72), G=sum(isw(r72[i]) and not isw(rg[i]) for i in in72)),
                                  wrong_not_in_stored=dict(B=sum(isw(rb[i]) and not isw(r72[i]) for i in in72), G=sum(isw(rg[i]) and not isw(r72[i]) for i in in72))),
            overlap_79=dict(note="79차(옛 시드 G20K 대 72차 B20K) 새 오확정 장면과의 교집합 — 사후 설명, 판정에 쓰지 않는다", n79=len(s79),
                            G80_wrong_in_79=sum(isw(rg[i]) for i in ids if i in s79), B80_wrong_in_79=sum(isw(rb[i]) for i in ids if i in s79),
                            new_wrong80_in_79=len(set(new_wrong) & s79), new_wrong80_n=len(new_wrong),
                            new_wrong80_in_79_ids=sorted(set(new_wrong) & s79), new_wrong80_not_in_79_ids=sorted(set(new_wrong) - s79)))
    out["hash_bindings"] = dict(script_sha256=sha(Path(__file__)), rows_real80_B=sha(d / "rows_real80_B.jsonl"), rows_real80_G=sha(d / "rows_real80_G.jsonl"),
                                reader80=sha(d / name), rows_real72_B_20000=sha(E72 / "rows_real72_B_20000.jsonl"), failure_breakdown79=sha(D79 / "eval" / "failure_breakdown79.json"))
    out["seconds"] = round(time.perf_counter() - T0, 1)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for corp in ("datumo", "dc238"):
        o = out[corp]
        print(f"== {corp} n {o['n']}: 확정 정/오 B {o['B_confirmed']['correct']}/{o['B_confirmed']['wrong']} → G {o['G_confirmed']['correct']}/{o['G_confirmed']['wrong']}"
              f" (정밀도 {o['B_confirmed']['precision']} → {o['G_confirmed']['precision']}) | 새 오답 {o['new_confirmed_wrong']['n']}·오답 해소 {o['resolved_wrong']['n']}"
              f"·새 정답 {o['new_confirmed_correct']['n']}·정답 상실 {o['lost_correct']['n']}")
        print("   새 오답 형태", json.dumps(o["new_confirmed_wrong"]["G_etype"], ensure_ascii=False), "| G 확신도", o["new_confirmed_wrong"]["by_G_conf_bin"],
              "| B 단계", o["new_confirmed_wrong"]["by_B_stage"], "| 자릿수", o["new_confirmed_wrong"]["by_digit_n"])
        print("   오답 해소 — B 형태", json.dumps(o["resolved_wrong"]["B_etype"]["coarse"], ensure_ascii=False), "| B 확신도", o["resolved_wrong"]["by_B_conf_bin"],
              "| G 결과", o["resolved_wrong"]["by_G_outcome"], o["resolved_wrong"]["by_G_stage"])
        print("   72차 B20K 저장 대비", json.dumps(o["vs_72B20K_stored"], ensure_ascii=False))
        print("   79차 오확정과 교집합", json.dumps({k: v for k, v in o["overlap_79"].items() if not k.endswith("_ids")}, ensure_ascii=False))
    print("written", OUT.name, sha(OUT)[:16], f"{out['seconds']}s")


def smoke_of(name):
    return name.endswith("_smoke.json")


if __name__ == "__main__":
    main()
