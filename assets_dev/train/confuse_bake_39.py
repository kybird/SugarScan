"""39차 — 혼동 영역 단일축 A/B 풀 굽기 (rows 0.30, 2026-11-25).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 21:39 지시(원문):
"첫 A/B는 기존 LCD 시간·날짜 줄 rows 0.30 단일 수준만 실행한다. 0.30은 실촬 대표 높이의 주장 없이 이번 실험의 고정 강도다.
이미 저장한 r30 계획의 rows 통과 항목만 사용하고 lcd·bezel·none 항목은 두 팔 모두 원래 이미지 그대로. 추가 높이·캐스케이드
실험, 계획 재스캔은 필요 없다. … 그려진 줄과 416 입력 차이가 존재하고 GT 밴드·획 픽셀 고정, 초과영역 차이 0, 잉크 매칭,
타 보조 글자 획 침범 0인 쌍만 사용한다."

하는 일:
1. 변경 행 = r30 계획(confuse_plan_38.py)에서 split=train 이고 수준이 rows 인 장면. 그 장면만 다시 렌더해 A(빗금)·B(숫자)
   두 팔의 풀 배열(회색 패널·416 letterbox 프레임·GT 크롭)을 만든다. 나머지 행은 원본 풀 배열을 **바이트 그대로** 본뱃한다.
2. 평판 재현 관문 — 원본 풀에서 걸음으로 뽑은 장면을 confuse 없이 같은 경로로 구워 pool.json 의 해시 5종(회색·프레임 u8·
   프레임 텐서·크롭 텐서·획 좌표)과 GT 상자가장별로 같은지 본다.
3. 쌍 검증 — 두 팔을 confuse_pairs_38.verify 로 다시 재고(고정 동치·영역 밖 차이 0·영역∩밴드 0·밴드 안 차이 0·획 픽셀 위
   차이 0·빗금 면적 일치·다른 보조 글자 획 겹침 0), GT 상자·letterbox·라벨·획 좌표 SHA 가 원본 풀 행과 같은지, 416 프레임이
   두 팔에서 다른지. 어긋난 행은 쓰지 않고 목록으로 남긴다.
4. 쓴 뒤 디스크에서 다시 읽어 원본 대조(변경 없는 행 동치·변경 행 해시)를 한다. 실제 사진·패치는 쓰지 않는다.

산출: <out>/A/, <out>/B/ (pool.json·pool_inputs.npz·pool_grays.npz — cs.Pool 이 그대로 읽는다), <out>/bake39.json.
사용(assets_dev/train, melotts python -B -u): confuse_bake_39.py --pool _diag/scale_pool_20261123
    --plan _diag/confuse_38_plan_r30_20261125/plan.json --out <새 폴더> [--workers 6] [--plain-n 300] [--limit N]
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

import compare_scale_2k as cs
import confuse_pairs_38 as c38

ROWS_FRAC = 0.30


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def quad_box(quad):
    q = np.asarray(quad, np.float32)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def tensorize(o):
    """build_certified_pool.bake 와 같은 식 — 회색 패널·416 letterbox u8·GT 크롭·획 좌표."""
    gray = np.ascontiguousarray(o["panel"])
    ids = [sid for entry in o["stroke_registry"] for sid in entry["ids"]]
    ys, xs = np.nonzero(np.isin(o["stroke_plane"], ids))
    x, r, dx, dy = c38.frame_tensor(gray)
    lb = c38.letterbox(gray, c38.IN_SIZE)[0]
    if not np.array_equal(np.clip(np.round(x.numpy()[0] * 255), 0, 255).astype(np.uint8), lb):
        raise ValueError("frame tensor does not round-trip to letterbox u8")
    box = quad_box(o["quad"])
    crop = c38.crop_loader_path(gray, box)
    if crop is None:
        raise ValueError("empty crop")
    return dict(gray=gray, lb=np.ascontiguousarray(lb), crop=crop, ys=ys.astype(np.int32), xs=xs.astype(np.int32),
                r=float(r), dx=int(dx), dy=int(dy), box=box, label=o["label"])


def hashes(b):
    x = torch.from_numpy(np.ascontiguousarray(b["lb"])).float().div(255)
    return dict(gray_sha256=sha_bytes(b["gray"].tobytes()), frame_u8_sha256=sha_bytes(b["lb"].tobytes()),
                frame_tensor_sha256=cs.tensor_sha(x.numpy()), crop_tensor_sha256=cs.tensor_sha(b["crop"]),
                stroke_coords_sha256=sha_bytes(b["ys"].tobytes() + b["xs"].tobytes()))


def job(args):
    kind, i, seed = args
    cv2_set_threads()
    if kind == "plain":
        o, _res = c38.render(seed)
        b = tensorize(o)
        return dict(kind="plain", i=i, hashes=hashes(b), box=b["box"], letterbox=[b["r"], b["dx"], b["dy"]], hw=list(b["gray"].shape), label=b["label"])
    spec = dict(region="rows", aux_h_frac=ROWS_FRAC)
    A, ra = c38.render(seed, dict(spec, arm="pattern"))
    B, rb = c38.render(seed, dict(spec, arm="digits"))
    ba, bb = tensorize(A), tensorize(B)
    v, _polys = c38.verify(A, B, rb)
    c = v["canvas"]
    checks = dict(rows_drawn=bool(rb["rows"]), fixed=all(v["fixed"].values()), outside_0=c["diff_outside_region"] == 0,
                  band_overlap_0=c["region_band_overlap_px"] == 0, band_diff_0=c["diff_in_band"] == 0, glyph_diff_0=c["diff_in_glyph"] == 0,
                  corners_in=c["region_corners_outside_canvas"] == 0, matched=c38.matched_pair(ra, rb),
                  other_aux_no_hit=v["aux"]["other_glyph_hit"] == 0, frame416_differs=bool(np.any(ba["lb"] != bb["lb"])))
    return dict(kind="pair", i=i, checks=checks, hashes=dict(A=hashes(ba), B=hashes(bb)), box=dict(A=ba["box"], B=bb["box"]),
                letterbox=[ba["r"], ba["dx"], ba["dy"]], hw=list(ba["gray"].shape), label=dict(A=ba["label"], B=bb["label"]),
                stroke_same=sha_bytes(ba["ys"].tobytes() + ba["xs"].tobytes()) == sha_bytes(bb["ys"].tobytes() + bb["xs"].tobytes()),
                input416_diff_px=v["input416"]["diff_px"], rows=[x["text"] for x in rb["rows"]],
                A=dict(gray=ba["gray"], lb=ba["lb"], crop=ba["crop"]), B=dict(gray=bb["gray"], lb=bb["lb"], crop=bb["crop"]))


def cv2_set_threads():
    import cv2
    cv2.setNumThreads(1)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def lb_of(row):
    return [row["letterbox"]["r"], row["letterbox"]["dx"], row["letterbox"]["dy"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--plain-n", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 변경 행 앞 N장만")
    args = ap.parse_args()
    import multiprocessing as mp
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    pool_dir = args.pool.resolve()
    meta = json.loads((pool_dir / "pool.json").read_text(encoding="utf-8"))
    rows = meta["rows"]
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    level = {p["i"]: p["level"] for p in plan["plan"]}
    planned = [int(r["i"]) for r in rows if r["split"] == "train" and level[int(r["i"])] == "rows"]
    changed = planned[:args.limit] if args.limit else planned
    plain = [int(r["i"]) for r in rows[::max(1, len(rows) // args.plain_n)][:args.plain_n]]
    jobs = [("plain", i, rows[i]["seed"]) for i in plain] + [("pair", i, rows[i]["seed"]) for i in changed]
    res = {}
    with mp.Pool(args.workers) as mp_:
        for k, r in enumerate(mp_.imap_unordered(job, jobs, chunksize=4), 1):
            res[(r["kind"], r["i"])] = r
            if k % 200 == 0 or k == len(jobs):
                print(f"bake {k}/{len(jobs)} {round(time.perf_counter() - t0, 1)}s", flush=True)

    # ① 평판 재현 관문 — confuse 없이 구운 풀이 기존 풀 기록과 장별로 같은가
    keys = ("gray_sha256", "frame_u8_sha256", "frame_tensor_sha256", "crop_tensor_sha256", "stroke_coords_sha256")
    plain_bad = []
    for i in plain:
        r, row = res[("plain", i)], rows[i]
        bad = [k for k in keys if r["hashes"][k] != row[k]]
        if r["box"] != row["gt_box_orig"] or r["letterbox"] != lb_of(row) or r["hw"] != row["gray_hw"] or r["label"] != row["value"]:
            bad.append("geometry_or_label")
        if bad:
            plain_bad.append(dict(i=i, seed=row["seed"], bad=bad))

    # ② 쌍 검증 — 통과한 행만 두 팔을 바꾼다. 탈락 행은 두 팔 모두 원본 그대로
    used, records = [], {}
    for i in changed:
        r, row = res[("pair", i)], rows[i]
        failed = [k for k, ok in r["checks"].items() if not ok]
        for arm in ("A", "B"):
            if r["box"][arm] != row["gt_box_orig"]:
                failed.append(f"{arm}:box")
            if r["label"][arm] != row["value"]:
                failed.append(f"{arm}:label")
            if r["hashes"][arm]["stroke_coords_sha256"] != row["stroke_coords_sha256"]:
                failed.append(f"{arm}:strokes")
        if r["letterbox"] != lb_of(row) or r["hw"] != row["gray_hw"]:
            failed.append("geometry")
        records[i] = dict(i=i, seed=row["seed"], profile=row["profile"], passed=not failed, failed=failed, rows=r["rows"],
                          input416_diff_px=r["input416_diff_px"], hashes=r["hashes"])
        if not failed:
            used.append(i)
    used.sort()
    rejected = [i for i in changed if records[i]["failed"]]
    print(f"plain gate {len(plain) - len(plain_bad)}/{len(plain)} | pairs used {len(used)}/{len(changed)} rejected {len(rejected)}", flush=True)

    # ③ 두 팔 풀 쓰기 — 변경 행만 바꾸고 나머지는 원본 배열 그대로
    zi = np.load(pool_dir / "pool_inputs.npz")
    zg = np.load(pool_dir / "pool_grays.npz")
    frames, crops, thumbs = zi["frames_u8"], zi["crops"], zi["thumbs"]
    skeys = dict(stroke_ys=zi["stroke_ys"], stroke_xs=zi["stroke_xs"], stroke_offsets=zi["stroke_offsets"])
    n = len(rows)
    grays = {f"g{i:04d}": zg[f"g{i:04d}"] for i in range(n)}
    for arm in ("A", "B"):
        d = out / arm
        d.mkdir()
        shutil.copyfile(pool_dir / "pool.json", d / "pool.json")
        f, c, g = frames.copy(), crops.copy(), dict(grays)
        for i in used:
            b = res[("pair", i)][arm]
            f[i], c[i], g[f"g{i:04d}"] = b["lb"], b["crop"], b["gray"]
        np.savez_compressed(d / "pool_inputs.npz", frames_u8=f, crops=c, thumbs=thumbs, **skeys)
        np.savez_compressed(d / "pool_grays.npz", **g)
        print(f"wrote {arm} {round(time.perf_counter() - t0, 1)}s", flush=True)

    # ④ 디스크에서 다시 읽어 대조
    verify, disk = {}, {}
    used_set = set(used)
    for arm in ("A", "B"):
        z, g = np.load(out / arm / "pool_inputs.npz"), np.load(out / arm / "pool_grays.npz")
        fa, ca = z["frames_u8"], z["crops"]
        disk[arm] = (fa, ca, g)
        same = [i for i in range(n) if i not in used_set]
        unchanged_ok = sum(bool(np.array_equal(fa[i], frames[i]) and np.array_equal(ca[i], crops[i])
                                and np.array_equal(g[f"g{i:04d}"], grays[f"g{i:04d}"])) for i in same)
        changed_ok = 0
        for i in used:
            x = torch.from_numpy(np.ascontiguousarray(fa[i])).float().div(255)
            h = dict(gray_sha256=sha_bytes(np.ascontiguousarray(g[f"g{i:04d}"]).tobytes()), frame_u8_sha256=sha_bytes(fa[i].tobytes()),
                     frame_tensor_sha256=cs.tensor_sha(x.numpy()), crop_tensor_sha256=cs.tensor_sha(ca[i]))
            changed_ok += all(h[k] == records[i]["hashes"][arm][k] for k in h)
        verify[arm] = dict(unchanged_rows_equal_original=f"{unchanged_ok}/{len(same)}", changed_rows_match_record=f"{changed_ok}/{len(used)}",
                           strokes_copied=bool(np.array_equal(z["stroke_ys"], skeys["stroke_ys"]) and np.array_equal(z["stroke_xs"], skeys["stroke_xs"])
                                               and np.array_equal(z["stroke_offsets"], skeys["stroke_offsets"])))
    fa, ca, ga = disk["A"]
    fb, cb, gb = disk["B"]
    ab_diff = sum(bool(np.any(fa[i] != fb[i])) for i in used)
    ab_same = sum(bool(np.array_equal(fa[i], fb[i])) for i in range(n) if i not in used_set)
    verify["A_vs_B"] = dict(changed_frames_differ=f"{ab_diff}/{len(used)}", unchanged_frames_identical=f"{ab_same}/{n - len(used)}",
                            crops_differ=sum(not np.array_equal(ca[i], cb[i]) for i in used))
    passed = bool(not plain_bad and verify["A"]["unchanged_rows_equal_original"] == f"{n - len(used)}/{n - len(used)}"
                  and verify["B"]["unchanged_rows_equal_original"] == f"{n - len(used)}/{n - len(used)}"
                  and verify["A"]["changed_rows_match_record"] == f"{len(used)}/{len(used)}"
                  and verify["B"]["changed_rows_match_record"] == f"{len(used)}/{len(used)}"
                  and ab_diff == len(used) and ab_same == n - len(used))
    doc = dict(scope="39차 혼동 영역 단일축 A/B 풀 굽기(rows 0.30 — r30 계획의 rows 통과 항목만, 나머지는 원본 그대로)", rows_frac=ROWS_FRAC,
               n_rows=n, n_train=sum(r["split"] == "train" for r in rows), planned_changed=len(planned), used=len(used), changed_indices=used,
               rejected=[records[i] for i in rejected], rejected_indices=rejected,
               by_profile=dict(Counter(rows[i]["profile"] for i in used)),
               pair_checks={k: sum(bool(res[("pair", i)]["checks"][k]) for i in changed) for k in next(iter(res[("pair", i)]["checks"] for i in changed), {})}
               if changed else {},
               input416_diff_px=dict(min=min((records[i]["input416_diff_px"] for i in changed), default=0),
                                     median=float(np.median([records[i]["input416_diff_px"] for i in changed])) if changed else None,
                                     max=max((records[i]["input416_diff_px"] for i in changed), default=0)),
               plain_gate=dict(n=len(plain), ok=len(plain) - len(plain_bad), bad=plain_bad, keys=list(keys)),
               verify=verify, passed=passed, records={str(i): records[i] for i in used},
               hash_bindings=dict(pool_json_sha256=sha_file(pool_dir / "pool.json"), pool_inputs_sha256=sha_file(pool_dir / "pool_inputs.npz"),
                                  pool_grays_sha256=sha_file(pool_dir / "pool_grays.npz"), plan_json_sha256=sha_file(args.plan),
                                  arms={arm: {k: sha_file(out / arm / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")} for arm in ("A", "B")},
                                  scripts={k: sha_file(Path(__file__).parent / k) for k in
                                           ("confuse_bake_39.py", "confuse_pairs_38.py", "confuse_axis_38.py", "synth_panel.py")}),
               seconds=None, smoke=bool(args.limit), not_used=["r30 계획의 lcd·bezel·none 항목", "rows 0.40", "val 행(학습 안 함)"])
    doc["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "bake39.json", doc)
    print(json.dumps(dict(passed=passed, used=len(used), planned=len(planned), plain=f"{len(plain) - len(plain_bad)}/{len(plain)}",
                          verify=verify, seconds=doc["seconds"], sha256=sha_file(out / "bake39.json")), ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit("굽기 관문 미통과 — bake39.json 참조")


if __name__ == "__main__":
    main()
