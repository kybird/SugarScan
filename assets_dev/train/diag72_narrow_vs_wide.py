"""72차 보조 진단 — 같은 장면을 좁은 크롭(71차 리더, 밴드 크롭 144×96)으로 읽은 저장 행과 넓은 크롭(72차 리더, 256×160)으로 읽은 저장 행을
장면 단위로 짝지어 어느 장면을 틀리는지 센다. 추론 0·판정·선택에 쓰지 않는다(두 회차의 팔은 다른 축이다 — 71차 b0/b12 는 국소 대비 0%/12.5%, 72차 A/B 는 보조 가중치 0/0.10).
짝 증명: ① 보호 280 — 71차 행의 i 는 장면 인덱스 그 자체다. 72차 val 행의 장면 인덱스를 '\\n' 으로 이어 해시한 값이 71차 set_identity.json 의 val280 idx_digest 와 같고,
              두 회차 행의 장면 인덱스 목록이 원소·순서까지 같아야 한다.
          ② 사람 밴드 위치 553 — 71차 행의 i 는 목록 위치다. 72차 행의 id 목록이 71차 봉인 human553_crops.npz 의 id 목록과 같아야 한다. ③ 짝마다 값(정답)이 같아야 한다.
산출: _diag/wide_lcd_glyph72_20261128/eval/diag72_narrow_vs_wide.json (이미 있으면 멈춘다)
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u diag72_narrow_vs_wide.py"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
E = D72 / "eval"
D71 = HERE / "_diag" / "reader_budget_curve71_20261128"
E71 = D71 / "eval"
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
digest = lambda items: hashlib.sha256("\n".join(str(x) for x in items).encode()).hexdigest()
W72, N71 = ("A", "B"), ("b0", "b12")
NAME = dict(A="72차 A(넓은 크롭, 보조 가중치 0)", B="72차 B(넓은 크롭, 보조 가중치 0.10)", b0="71차 b0(좁은 밴드 크롭, 국소 대비 0%)", b12="71차 b12(좁은 밴드 크롭, 국소 대비 12.5%)")
PT = (5000, 10000, 20000)
out = E / "diag72_narrow_vs_wide.json"
if out.exists():
    raise SystemExit("diag72_narrow_vs_wide.json 이 이미 있다 — 덮어쓰지 않는다.")
r72 = J(E / "reader72.json")
assert r72["gate"]["passed"] is True and r72["smoke"] is False, "정본 평가 결과가 아니다"
c72, h72 = jsonl(E / "curve_rows72.jsonl"), jsonl(E / "human_rows72.jsonl")
c71 = jsonl(E71 / "curve_rows71.jsonl")
sid = J(E71 / "set_identity.json")
hz71 = np.load(D71 / "human553_crops.npz")
wrows = {x["i"]: x for x in J(D72 / "pool" / "wide_pool.json")["rows"]}


def pairs(wide, narrow):
    """장면 단위 짝 — 둘 다 정답·좁은 크롭만·넓은 크롭만·둘 다 오답. 불일치 짝 수가 충분하면 정확 이항검정(양측) p."""
    ks = sorted(wide)
    assert set(ks) == set(narrow)
    assert all(wide[k][2] == narrow[k][2] for k in ks), "짝마다 정답 값이 달라서는 안 된다"
    b = [k for k in ks if wide[k][0] and narrow[k][0]]
    no = [k for k in ks if narrow[k][0] and not wide[k][0]]
    wo = [k for k in ks if wide[k][0] and not narrow[k][0]]
    nn = [k for k in ks if not wide[k][0] and not narrow[k][0]]
    nd, wd = len(no), len(wo)
    n_ = nd + wd
    p = (min(1.0, 2 * sum(math.comb(n_, j) for j in range(min(nd, wd) + 1)) / 2 ** n_) if n_ else 1.0)
    return dict(n=len(ks), narrow_exact=len(b) + nd, wide_exact=len(b) + len(wo), both=len(b), narrow_only=nd, wide_only=len(wo), neither=len(nn),
                union_exact=len(b) + nd + len(wo), discordant_p_two_sided=round(p, 6), narrow_only_ids=no, wide_only_ids=wo)


# ── 보호 280 ──
val = dict(pairing={}, rows={})
wv = {(a, p): [x for x in c72 if x["arm"] == a and x["step"] == p and x["set"] == "val280"] for a in W72 for p in PT}
nv = {(a, p): sorted((x for x in c71 if x["arm"] == a and x["step"] == p and x["set"] == "val280"), key=lambda x: x["i"]) for a in N71 for p in PT}
va72 = [x["k"] for x in wv[("A", 5000)]]
dg = dict(narrow_val280_idx_digest=sid["computed"]["val280"]["idx_digest"], wide_val280_idx_digest=digest(va72),
          wide_idx_digest_same_for_all_arms_points=all([x["k"] for x in wv[(a, p)]] == va72 for a in W72 for p in PT),
          narrow_rows_i_equals_wide_scene_list_all=all([x["i"] for x in nv[(a, p)]] == va72 for a in N71 for p in PT),
          narrow_rows_i_is_scene_index=True, n=len(va72))
dg["digest_equal"] = dg["narrow_val280_idx_digest"] == dg["wide_val280_idx_digest"]
val["pairing"] = dg
assert dg["digest_equal"] and dg["wide_idx_digest_same_for_all_arms_points"] and dg["narrow_rows_i_equals_wide_scene_list_all"] and dg["n"] == 280, dg
for a in W72:
    for na in N71:
        for p in PT:
            wide = {x["k"]: (x["text"] == x["value"], x["text"], x["value"]) for x in wv[(a, p)]}
            narrow = {x["i"]: (x["text"] == x["value"], x["text"], x["value"]) for x in nv[(na, p)]}
            val["rows"][f"{a}|{na}|{p}"] = dict(wide=NAME[a], narrow=NAME[na], step=p, **pairs(wide, narrow))
# 층(20K): 넓은 크롭만 틀린 장면이 어느 층에 있나 — 분모 고정 층
def stratum(k):
    r = wrows[k]
    td = "time_or_date_included" if any(("time" in e["kind"] or "date" in e["kind"]) and e["included"] for e in r["elements"]) else "without"
    return dict(rot=str(r["rot"]), time_date=td, profile=str(r["profile"]), digit_n=len(str(r["value"])), clipped="clipped" if any(r["clipped"]) else "unclipped")


val["strata_20k"] = {}
for a in W72:
    for na in N71:
        wide = {x["k"]: (x["text"] == x["value"], x["text"], x["value"]) for x in wv[(a, 20000)]}
        narrow = {x["i"]: (x["text"] == x["value"], x["text"], x["value"]) for x in nv[(na, 20000)]}
        st = {}
        for ax in ("rot", "time_date", "profile", "digit_n", "clipped"):
            d = {}
            for k in wide:
                s = stratum(k)[ax]
                c = d.setdefault(str(s), dict(n=0, both=0, narrow_only=0, wide_only=0, neither=0))
                c["n"] += 1
                c[{(True, True): "both", (True, False): "narrow_only", (False, True): "wide_only", (False, False): "neither"}[(narrow[k][0], wide[k][0])]] += 1
            st[ax] = dict(sorted(d.items()))
        val["strata_20k"][f"{a}|{na}"] = st
# ── 사람 밴드 위치 553 ──
hum = dict(pairing={}, rows={})
id71 = [str(s) for s in hz71["id"]]
wh = {(a, p): [x for x in h72 if x["arm"] == a and x["step"] == p] for a in W72 for p in PT}
nh = {(a, p): sorted((x for x in c71 if x["arm"] == a and x["step"] == p and x["set"] == "human553"), key=lambda x: x["i"]) for a in N71 for p in PT}
hp = dict(narrow_id_digest=sid["computed"]["human553"]["id_digest"], wide_id_digest=digest([x["id"] for x in wh[("A", 5000)]]),
          wide_ids_equal_npz_71=[x["id"] for x in wh[("A", 5000)]] == id71, wide_ids_same_for_all_arms_points=all([x["id"] for x in wh[(a, p)]] == id71 for a in W72 for p in PT),
          narrow_positions_0_to_552_all=all([x["i"] for x in nh[(a, p)]] == list(range(553)) for a in N71 for p in PT), n=len(id71))
hp["ok"] = bool(hp["wide_ids_equal_npz_71"] and hp["wide_ids_same_for_all_arms_points"] and hp["narrow_positions_0_to_552_all"] and hp["n"] == 553 and hp["narrow_id_digest"] == hp["wide_id_digest"])
hum["pairing"] = hp
assert hp["ok"], hp
for a in W72:
    for na in N71:
        for p in PT:
            wide = {x["id"]: (x["text"] == x["gt"], x["text"], x["gt"]) for x in wh[(a, p)]}
            narrow = {id71[x["i"]]: (x["text"] == x["value"], x["text"], x["value"]) for x in nh[(na, p)]}
            hum["rows"][f"{a}|{na}|{p}"] = dict(wide=NAME[a], narrow=NAME[na], step=p, **pairs(wide, narrow))
res = dict(scope="72차 보조 진단 — 같은 장면을 좁은 밴드 크롭(71차 리더)과 넓은 크롭(72차 리더)으로 읽은 저장 행의 장면 단위 짝. 추론 0. 판정·선택에 쓰지 않는다.",
           note="두 회차의 팔은 다른 축이다(71차 b0/b12 = 국소 대비 0%/12.5%, 72차 A/B = 보조 획 헤드 가중치 0/0.10). 입력 크기·학습 입력이 다른 두 리더의 읽기 비교이지 한 축의 A/B 가 아니다. "
                "discordant_p_two_sided 는 '좁은 크롭만 정답' 대 '넓은 크롭만 정답' 장면 수의 정확 이항검정(양측)이다.",
           val280=val, human553=hum, names=NAME,
           hash_bindings=dict(script_sha256=sha(Path(__file__)), reader72_json=sha(E / "reader72.json"), curve_rows72=sha(E / "curve_rows72.jsonl"), human_rows72=sha(E / "human_rows72.jsonl"),
                              curve71_jsonl=sha(E71 / "curve_rows71.jsonl"), set_identity71=sha(E71 / "set_identity.json"), human553_crops_npz_71=sha(D71 / "human553_crops.npz"),
                              wide_pool_json=sha(D72 / "pool" / "wide_pool.json")),
           seconds=round(time.perf_counter() - T0, 1))
out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("pairing val280", val["pairing"]["digest_equal"], "| human553", hum["pairing"]["ok"])
for k, v in val["rows"].items():
    print(f"  val280 {k:16s} 좁은 {v['narrow_exact']:3d} 넓은 {v['wide_exact']:3d} | 둘 다 {v['both']:3d} 좁은만 {v['narrow_only']:3d} 넓은만 {v['wide_only']:3d} 둘 다 오답 {v['neither']:3d} | p {v['discordant_p_two_sided']:.2e}")
for k, v in hum["rows"].items():
    print(f"  human  {k:16s} 좁은 {v['narrow_exact']:3d} 넓은 {v['wide_exact']:3d} | 둘 다 {v['both']:3d} 좁은만 {v['narrow_only']:3d} 넓은만 {v['wide_only']:3d} 둘 다 오답 {v['neither']:3d} | p {v['discordant_p_two_sided']:.2e}")
print("written", out.name, sha(out)[:16], f"{res['seconds']}s")
