"""38차 — 혼동 영역 계획(풀 전체 수확, 학습·평가 없음, 2026-11-25).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". 후속 A/B 의 굽기 계획을 먼저 세운다(계획 우선 코퍼스 생성).
장면마다 수준을 정한 순서대로 시도해 처음 통과하는 수준이 그 장면의 혼동 영역이다:
  rows(시간·날짜 줄을 aux_h_frac 로 키움) → lcd(액정 빈 자리 7세그 숫자 0.60~0.30·dh) → bezel(베젤 인쇄 숫자) → none.
통과 조건(두 팔을 렌더해 confuse_pairs_38.verify 로 잰다 — 하나라도 어긋나면 그 수준은 실패로 세고 다음 수준):
  영역 있음·고정 조건 전부 동치·영역 밖 차이 0·영역∩GT 밴드 0·GT 밴드 안 차이 0·획 픽셀 위 차이 0·영역이 캔버스 안·
  빗금 면적 일치(matched)·rows 면 다른 보조 글자가 혈당 숫자 획 픽셀을 덮지 않음(aux_other_glyph_hit = 0).
none 은 두 팔이 같은 장면(혼동 영역 없음)이다. 실제 사진·패치는 쓰지 않는다.

사용(assets_dev/train, melotts python -B -u): confuse_plan_38.py --pool _diag/scale_pool_20261123 --out <새 폴더>
    [--rows-frac 0.40] [--limit N]
"""
import argparse
from collections import Counter
from pathlib import Path
import time

import confuse_pairs_38 as c38

LEVEL_ORDER = ("rows", "lcd", "bezel")


def try_level(seed, name, rows_frac):
    """한 수준의 두 팔을 렌더해 통과 여부와 사유를 돌린다."""
    spec = dict(c38.LEVELS["rows40" if rows_frac >= 0.35 else "rows30"]) if name == "rows" else dict(c38.LEVELS[name])
    spec["aux_h_frac"] = rows_frac if name == "rows" else None
    B, rb = c38.render(seed, dict(spec, arm="digits"))
    base = dict(level=name, status=rb["status"], text=(rb.get("text") or [x["text"] for x in rb.get("rows", [])]))
    if not c38.has_region(rb):
        return False, dict(base, reason=("skipped" if rb.get("skipped") else "no_room")), rb, None
    A, ra = c38.render(seed, dict(spec, arm="pattern"))
    v, _ = c38.verify(A, B, rb)
    c = v["canvas"]
    checks = dict(fixed=all(v["fixed"].values()), outside_0=c["diff_outside_region"] == 0, band_overlap_0=c["region_band_overlap_px"] == 0,
                  band_diff_0=c["diff_in_band"] == 0, glyph_diff_0=c["diff_in_glyph"] == 0, corners_in=c["region_corners_outside_canvas"] == 0,
                  matched=c38.matched_pair(ra, rb), other_aux_no_hit=v["aux"]["other_glyph_hit"] == 0)
    failed = [k for k, ok in checks.items() if not ok]
    extra = dict(pos=rb.get("pos"), h_frac=rb.get("h_frac"), rows_skipped=len(rb.get("skipped", [])),
                 input416_diff_px=v["input416"]["diff_px"], gt_crop_same=v["reader_crop"]["same"], region_px=c["region_px"])
    return (not failed), dict(base, reason=("ok" if not failed else "+".join(failed)), **extra), rb, v


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows-frac", type=float, default=0.40, help="rows 수준의 보조 글자 높이 비율(0.35 이상이면 rows40 사다리)")
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 앞 N장만")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    pool = __import__("json").loads((args.pool.resolve() / "pool.json").read_text(encoding="utf-8"))
    rows = pool["rows"][:args.limit] if args.limit else pool["rows"]
    plan = []
    for n, r in enumerate(rows, 1):
        rec = dict(i=r["i"], seed=r["seed"], split=r["split"], profile=r["profile"], value=r["value"])
        tries = []
        for name in LEVEL_ORDER:
            ok, info, _rb, _v = try_level(r["seed"], name, args.rows_frac)
            tries.append(info)
            if ok:
                rec.update(level=name, info=info)
                break
        else:
            rec.update(level="none", info=None)
        rec["tries"] = tries
        plan.append(rec)
        if n % 200 == 0:
            print(f"plan {n}/{len(rows)} {round(time.perf_counter() - t0, 1)}s", flush=True)
    by = Counter((p["split"], p["level"]) for p in plan)
    byp = Counter((p["profile"], p["level"]) for p in plan)
    fail = Counter((t["level"], t["reason"]) for p in plan for t in p["tries"] if t["reason"] != "ok")
    res = dict(scope="38차 혼동 영역 계획(수확, 학습·평가 없음)", rows_frac=args.rows_frac, n=len(plan),
               by_split_level={f"{s}:{l}": v for (s, l), v in sorted(by.items())},
               by_profile_level={f"{p}:{l}": v for (p, l), v in sorted(byp.items())},
               fail_by_level_reason={f"{l}:{reason}": v for (l, reason), v in sorted(fail.items())},
               hash_bindings=dict(synth_panel_sha256=c38.sha_file(c38.HERE / "synth_panel.py"),
                                  confuse_axis_38_sha256=c38.sha_file(c38.HERE / "confuse_axis_38.py"),
                                  confuse_pairs_38_sha256=c38.sha_file(c38.HERE / "confuse_pairs_38.py"),
                                  pool_json_sha256=c38.sha_file(args.pool / "pool.json")),
               seconds=None, plan=plan)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    c38.write_json(out / "plan.json", res)
    print(__import__("json").dumps({k: v for k, v in res.items() if k != "plan"}, ensure_ascii=False), flush=True)
    print("sha256", c38.sha_file(out / "plan.json"), flush=True)


if __name__ == "__main__":
    main()
