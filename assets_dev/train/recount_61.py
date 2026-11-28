"""61차 저장 행 독립 재집계 — lcd_texture_61 의 요약·판정 함수를 부르지 않고 저장 파일만으로 다시 센다.
사용(assets_dev/train): melotts python -B -u recount_61.py _diag/texture61_20261127
불일치 그룹이 하나라도 있으면 종료 코드 1. 분모는 도메인별 장면 수(봉인된 적격 n)다."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
res = json.loads((d / "texture61.json").read_text(encoding="utf-8"))
pre = json.loads((d / "prereg61.json").read_text(encoding="utf-8"))
DOMS = ("datumo", "dc238", "synth")
METRICS = ("rms", "acx", "acy")
rows = {c: [json.loads(l) for l in (d / f"rows_{c}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] for c in DOMS}
bad = 0
BOOT_N, MIN_SIDE = 2000, 3
med = lambda v: (lambda a: float(np.median(a)) if a.size else None)(np.array([x for x in v if x is not None], dtype=np.float64))
same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-12)


def boot(a, b, seed):
    a = np.array([x for x in a if x is not None], dtype=np.float64)
    b = np.array([x for x in b if x is not None], dtype=np.float64)
    if a.size < MIN_SIDE or b.size < MIN_SIDE:
        return None
    rng = np.random.default_rng(seed)
    gaps = np.median(a[rng.integers(0, a.size, (BOOT_N, a.size))], axis=1) - np.median(b[rng.integers(0, b.size, (BOOT_N, b.size))], axis=1)
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return dict(n_real=int(a.size), n_synth=int(b.size), gap=float(np.median(a) - np.median(b)), lo=float(lo), hi=float(hi), cls=("support" if lo > 0 else "oppose" if hi < 0 else "inconclusive"))


seed_of = lambda dom, cell, m, r_: 20261127 + int(hashlib.sha256(f"61b|{dom}|{cell}|{m}|{r_}".encode("utf-8")).hexdigest()[:8], 16) % (2 ** 30)

# ① 표본 — 봉인된 선택 키 목록과 저장 행이 같은가
for c in DOMS:
    ok = [r["key"] for r in rows[c]] == [x["key"] for x in pre["domains"][c]["selected"]]
    bad += not ok
    print(f"sample {c}: rows {len(rows[c])} | sealed n_selected {pre['domains'][c]['n_selected']} | ==seal {ok}")
# ② 도메인 요약 중앙값 — 저장 행에서 다시 (416·원본, rms·acx·acy)
for c in DOMS:
    for rn in ("res416", "native"):
        for m in METRICS:
            mine, theirs = med([r[rn]["summary"][m + "_median"] for r in rows[c]]), res["domains"]["summary"][c][rn][m]["median"]
            ok = same(mine, theirs)
            bad += not ok
            print(f"summary {c} {rn} {m}: median {mine} | texture61 {theirs} | 일치 {ok}")
# ③ 타일 수
for c in DOMS:
    t = res["domains"]["tiles"][c]
    mine = dict(scenes=len(rows[c]), res416_tiles=sum(r["res416"]["n_tiles"] for r in rows[c]), res416_kept=sum(r["res416"]["n_kept"] for r in rows[c]),
                native_tiles=sum(r["native"]["n_tiles"] for r in rows[c]), native_kept=sum(r["native"]["n_kept"] for r in rows[c]))
    ok = all(mine[k] == t[k] for k in mine)
    bad += not ok
    print(f"tiles {c}: {mine} | 일치 {ok}")
# ④ 칸별 격차·부트스트랩 구간·방향 — 같은 시드식으로 다시
n_cells, cells_ok = 0, True
for c in res["cells"]:
    rn = "res416" if c["res"] == "416" else "native"
    a = [r[rn]["summary"][c["metric"] + "_median"] for r in rows[c["domain"]] if r["cell"] == c["cell"]]
    b = [r[rn]["summary"][c["metric"] + "_median"] for r in rows["synth"] if r["cell"] == c["cell"]]
    mine = boot(a, b, seed_of(c["domain"], c["cell"], c["metric"], c["res"]))
    theirs = c["boot"]
    ok = (mine is None and theirs is None) or (mine is not None and theirs is not None and all(mine[k] == theirs[k] for k in ("n_real", "n_synth", "cls")) and same(mine["lo"], theirs["lo"]) and same(mine["hi"], theirs["hi"]) and same(mine["gap"], theirs["gap"]))
    ok = ok and c["n_real_scenes"] == len(a) and c["n_synth_scenes"] == len(b)
    bad += not ok
    cells_ok &= ok
    n_cells += 1
print(f"cells: {n_cells} rows (416 {sum(1 for c in res['cells'] if c['res'] == '416')}, native {sum(1 for c in res['cells'] if c['res'] == 'native')}) | 전부 일치 {cells_ok}")
for p in res["pooled"]:
    rn = "res416" if p["res"] == "416" else "native"
    mine = boot([r[rn]["summary"][p["metric"] + "_median"] for r in rows[p["domain"]]], [r[rn]["summary"][p["metric"] + "_median"] for r in rows["synth"]], seed_of(p["domain"], "pooled", p["metric"], p["res"]))
    ok = all(mine[k] == p["boot"][k] for k in ("n_real", "n_synth", "cls")) and same(mine["lo"], p["boot"]["lo"]) and same(mine["hi"], p["boot"]["hi"])
    bad += not ok
    print(f"pooled {p['domain']} {p['res']} {p['metric']}: {mine['cls']} gap {mine['gap']:.4g} [{mine['lo']:.4g},{mine['hi']:.4g}] n {mine['n_real']}/{mine['n_synth']} | 일치 {ok}")
# ⑤ 판정 — 저장된 칸 행(416)만으로 규칙을 다시 적용
verdict = {}
for dom in ("datumo", "dc238"):
    cnt = {m: [c["boot"]["cls"] for c in res["cells"] if c["domain"] == dom and c["metric"] == m and c["res"] == "416" and c["boot"] is not None] for m in METRICS}
    n = {m: len(cnt[m]) for m in METRICS}
    sup = {m: cnt[m].count("support") for m in METRICS}
    opp = {m: cnt[m].count("oppose") for m in METRICS}
    enough = all(v >= 4 for v in n.values())
    verdict[dom] = dict(n=n, support=sup, oppose=opp,
                        rms_ok=bool(enough and sup["rms"] > n["rms"] / 2 and opp["rms"] == 0),
                        lag_ok=bool(enough and any(sup[m] > n[m] / 2 for m in ("acx", "acy"))),
                        rms_oppose=bool(enough and opp["rms"] > n["rms"] / 2))
n_ok = all(pre["domains"][c]["eligible_ok"] for c in DOMS)
mine = ("insufficient_n" if not n_ok else "learn" if all(verdict[x]["rms_ok"] and verdict[x]["lag_ok"] for x in verdict)
        else "other_direction" if any(verdict[x]["rms_oppose"] for x in verdict) else "insufficient_evidence")
ok = mine == res["decision"]
bad += not ok
for x in verdict:
    print(f"decision {x}: 평가 칸 {verdict[x]['n']} support {verdict[x]['support']} oppose {verdict[x]['oppose']} rms_ok {verdict[x]['rms_ok']} lag_ok {verdict[x]['lag_ok']} rms_oppose {verdict[x]['rms_oppose']}")
print(f"decision: 재계산 {mine} | texture61 {res['decision']} | 일치 {ok}")
# ⑥ 판 — 파일·sha·자동 검사 기록
man = json.loads((d / "panels" / "manifest_public.json").read_text(encoding="utf-8"))["rows"]
okP = all((d / "panels" / m["png"]).is_file() and hashlib.sha256((d / "panels" / m["png"]).read_bytes()).hexdigest() == m["sha256"] for m in man) and len(man) == res["panels"]["n"] <= 6
bad += not okP
print(f"panels: {len(man)} files sha ok {okP} | 자동 검사 기록 all_pass {res['panels']['all_pass']} n {res['panels']['n']}")
print("mismatch groups", bad)
sys.exit(1 if bad else 0)
