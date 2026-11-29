"""79차 미달 조건(c3a Datumo·c3b DC238 확정 오답 증가)의 원인 분류 — 저장 행만 읽는다(모델 호출·재추론 0).
질문: G20K 가 새로 확정한 오답은 어떤 오독인가, 그 장면을 사람 위치 넓은 크롭으로 읽으면 정답인가(상자 기원) 아니면 같은 오독인가(리더 기원).
입력: _diag/wide_vertical_regions79_20261129/eval/rows_real79_G_20000.jsonl·human_rows79.jsonl 와 72차 저장 행 rows_real72_B_20000.jsonl·human_rows72.jsonl(B20K)
산출: _diag/wide_vertical_regions79_20261129/eval/failure_breakdown79.json
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u failure_breakdown79.py
"""
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
E72 = D72 / "eval"
D79 = HERE / "_diag" / "wide_vertical_regions79_20261129"
E79 = D79 / "eval"
OUT = E79 / "failure_breakdown79.json"
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def etype(r):
    """판독문 오류 형태 — 저장 행의 불리언 플래그와 길이로만 정한다."""
    t = r["text"] or ""
    if not t:
        return "blank"
    if r.get("more_digits"):
        return "more_digits"
    if r.get("fewer_digits"):
        return "first_missing" if r.get("first_missing") and not r.get("last_missing") else ("last_missing" if r.get("last_missing") and not r.get("first_missing") else "fewer_digits")
    return "same_length"


def etype_h(r):
    """사람 위치 행(플래그 없음) — 길이로만."""
    t = r["text"] or ""
    g = str(r["gt"])
    if not t:
        return "blank"
    return "same_length" if len(t) == len(g) else ("more_digits" if len(t) > len(g) else "fewer_digits")


def main():
    if OUT.exists():
        raise SystemExit("failure_breakdown79.json 이 이미 있다 — 덮어쓰지 않는다.")
    T0 = time.perf_counter()
    gb = {x["id"]: x for x in jsonl(E72 / "rows_real72_B_20000.jsonl")}
    gg = {x["id"]: x for x in jsonl(E79 / "rows_real79_G_20000.jsonl")}
    hb = {x["id"]: x for x in jsonl(E72 / "human_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000}
    hg = {x["id"]: x for x in jsonl(E79 / "human_rows79.jsonl") if x["arm"] == "G_20000"}
    assert set(gb) == set(gg) and set(hb) == set(hg)
    res = dict(scope="79차 미달 조건 원인 분류 — 저장 행(20K G 대 72차 B20K), 모델 호출 0", real_n=len(gg), human_n=len(hg))

    def real_block(corp):
        ids = [i for i in sorted(gg) if gg[i]["corpus"] == corp and gg[i]["positive"]]
        new_wrong = [i for i in ids if gb[i]["outcome"] != "wrong" and gg[i]["outcome"] == "wrong"]
        rec_wrong = [i for i in ids if gb[i]["outcome"] == "wrong" and gg[i]["outcome"] != "wrong"]
        new_ok = [i for i in ids if gb[i]["outcome"] != "correct" and gg[i]["outcome"] == "correct"]
        lost_ok = [i for i in ids if gb[i]["outcome"] == "correct" and gg[i]["outcome"] != "correct"]
        rows = lambda L, R: [dict(id=i, gt=R[i]["gt"], text=R[i]["text"], conf=round(R[i]["conf"], 4), detector_score=R[i]["detector_score"], detector_fraction=R[i]["detector_fraction"], etype=etype(R[i]),
                                  B_stage=gb[i]["stage"], B_text=gb[i]["text"], human_B=(hb[i]["text"] if i in hb else None), human_G=(hg[i]["text"] if i in hg else None),
                                  human_G_exact=(bool(hg[i]["text"] == str(hg[i]["gt"])) if i in hg else None), human_B_exact=(bool(hb[i]["text"] == str(hb[i]["gt"])) if i in hb else None)) for i in L]

        def hpos(i):
            """사람 위치 넓은 크롭에서의 G 판독 — 사람 밴드 라벨이 없는 장면은 no_human_position_label."""
            if i not in hg:
                return "no_human_position_label"
            return "human_position_correct" if hg[i]["text"] == str(hg[i]["gt"]) else "human_position_" + etype_h(hg[i])
        hcls = lambda L, R: dict(Counter(hpos(i) for i in L))
        return dict(n=len(ids), new_confirmed_wrong=len(new_wrong), recovered_wrong=len(rec_wrong), new_confirmed_correct=len(new_ok), lost_correct=len(lost_ok),
                    new_wrong_by_B_stage=dict(Counter(gb[i]["stage"] for i in new_wrong)),
                    new_wrong_by_etype=dict(Counter(etype(gg[i]) for i in new_wrong)),
                    new_wrong_by_human_position_G=hcls(new_wrong, gg),
                    new_wrong_by_digit_n=dict(Counter(len(str(gg[i]["gt"])) for i in new_wrong)),
                    recovered_wrong_by_G_stage=dict(Counter(gg[i]["stage"] for i in rec_wrong)),
                    new_correct_by_human_position_G=hcls(new_ok, gg),
                    new_correct_by_B_stage=dict(Counter(gb[i]["stage"] for i in new_ok)),
                    new_wrong_rows=rows(new_wrong, gg), recovered_wrong_rows=rows(rec_wrong, gb), new_correct_rows=rows(new_ok, gg), lost_correct_rows=rows(lost_ok, gb))

    res["datumo"] = real_block("datumo")
    res["dc238"] = real_block("dc238")

    # 사람 553 위치 넓은 입력의 짝(획득 88·상실 53) 오류 형태
    gains = [i for i in sorted(hg) if hb[i]["text"] != str(hb[i]["gt"]) and hg[i]["text"] == str(hg[i]["gt"])]
    losses = [i for i in sorted(hg) if hb[i]["text"] == str(hb[i]["gt"]) and hg[i]["text"] != str(hg[i]["gt"])]
    res["human553"] = dict(gained=len(gains), gained_from=dict(Counter(etype_h(hb[i]) for i in gains)),
                           lost=len(losses), lost_to=dict(Counter(etype_h(hg[i]) for i in losses)),
                           lost_to_G_conf_ge_0_98=sum(int(hg[i]["conf"] >= 0.98) for i in losses),
                           gained_G_conf_ge_0_98=sum(int(hg[i]["conf"] >= 0.98) for i in gains),
                           lost_rows=[dict(id=i, gt=hg[i]["gt"], B=hb[i]["text"], G=hg[i]["text"], conf=round(hg[i]["conf"], 4)) for i in losses],
                           gained_rows=[dict(id=i, gt=hg[i]["gt"], B=hb[i]["text"], G=hg[i]["text"], conf=round(hg[i]["conf"], 4)) for i in gains])
    # 사람 위치와 실경로(C 상자)의 교차 — Datumo 실경로에서 새로 확정된 오답의 사람 위치 판독
    dw = res["datumo"]["new_wrong_rows"]
    res["datumo"]["new_wrong_human_vs_real"] = dict(
        human_G_correct=sum(int(r["human_G_exact"] is True) for r in dw), human_G_same_wrong=sum(int(r["human_G_exact"] is False and r["human_G"] == r["text"]) for r in dw),
        human_G_other_wrong=sum(int(r["human_G_exact"] is False and r["human_G"] != r["text"]) for r in dw), no_human_position_label=sum(int(r["human_G_exact"] is None) for r in dw), n=len(dw))
    res["hash_bindings"] = dict(script_sha256=sha(Path(__file__)), rows_real79_G_20000=sha(E79 / "rows_real79_G_20000.jsonl"), rows_real72_B_20000=sha(E72 / "rows_real72_B_20000.jsonl"),
                                human_rows79=sha(E79 / "human_rows79.jsonl"), human_rows72=sha(E72 / "human_rows72.jsonl"), reader79_json=sha(E79 / "reader79.json"))
    res["seconds"] = round(time.perf_counter() - T0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for corp in ("datumo", "dc238"):
        b = res[corp]
        print(f"== {corp} n {b['n']}: 새 확정 오답 {b['new_confirmed_wrong']}·오답 풀림 {b['recovered_wrong']}·새 확정 정답 {b['new_confirmed_correct']}·정답 상실 {b['lost_correct']}")
        for k in ("new_wrong_by_B_stage", "new_wrong_by_etype", "new_wrong_by_human_position_G", "new_wrong_by_digit_n", "recovered_wrong_by_G_stage", "new_correct_by_human_position_G", "new_correct_by_B_stage"):
            print("   ", k, json.dumps(b[k], ensure_ascii=False))
        if corp == "dc238":
            for k in ("new_wrong_rows", "recovered_wrong_rows"):
                for r in b[k]:
                    print("     ", k, r["id"], "gt", r["gt"], "text", r["text"], r["conf"], r["etype"], "| B", r["B_stage"], repr(r["B_text"]), "| human B/G", r["human_B"], r["human_G"])
    print("== datumo new_wrong_human_vs_real", json.dumps(res["datumo"]["new_wrong_human_vs_real"], ensure_ascii=False))
    h = res["human553"]
    print("== human553 gained", h["gained"], json.dumps(h["gained_from"], ensure_ascii=False), "| lost", h["lost"], json.dumps(h["lost_to"], ensure_ascii=False), "| lost conf>=0.98", h["lost_to_G_conf_ge_0_98"], "gained conf>=0.98", h["gained_G_conf_ge_0_98"])
    print("written", OUT.name, sha(OUT)[:16], f"{res['seconds']}s")


if __name__ == "__main__":
    main()
