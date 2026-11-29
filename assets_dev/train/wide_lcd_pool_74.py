"""74차 입력 집합 — 72차 풀의 동일 장면·좌표·split·값으로 384×240 직접 샘플링 (AC#1, 2026-11-28).
카드 "넓은 LCD를 원본에서 더 높은 해상도로 읽도록 학습한다".

72차 wide_pool.json 의 각 장면을 ① 256×160 복원 SHA 재검증(원본 gray SHA·256 크롭 SHA = 72차 저장) ② 같은 픽셀 범위를
384×240 으로 직접 샘플링(같은 resize 방식·회색/255−0.5) ③ 획 마스크를 같은 원본 격자에서 30×48(8×8 max) 로 만든다.
입력 차원만 바꾼다 — 그림자·반사·대비·회전·선명화·패딩·상자 수정·색상 변환은 없다. 회전·원근·주변 요소는 그대로.
원본 컷이 두 크기보다 작은 케이스(가로<256 또는 세로<160)와 384 에서만 업샘플되는 케이스(가로<384 또는 세로<240)를
장면별로 기록한다. 보호 음성 288 은 같은 원본/종류/seed/좌표/점수로 256 복원 동치(69차 캐시 crop_sha) 확인 뒤 384 크롭을 만든다.

사용(assets_dev/train, melotts): python -B -u wide_lcd_pool_74.py [--limit N]
출력 _diag/wide_lcd_resolution74_20261128/pool/ (wide_inputs74.npz·neg_wide_crops74.npz·pool74.json) — 연기는 pool_smoke74/.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import compare_scale_2k as cs
import wide_lcd_pool_72 as wp

HERE = Path(__file__).resolve().parent
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
OUT = HERE / "_diag" / "wide_lcd_resolution74_20261128"
W74, H74 = 384, 240
HEAD74 = (H74 // 8, W74 // 8)              # (30, 48)
T0 = time.perf_counter()
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()
def q(v):
    """분위수 요약(min·p5·중앙·p95·max) — 없으면 None."""
    if not len(v):
        return None
    return {k: round(float(x), 4) for k, x in zip(("min", "p5", "p50", "p95", "max"), np.quantile(v, [0, .05, .5, .95, 1]))}
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def crop74(gray, rng):
    PX0, PY0, PX1, PY1 = rng[:4]
    return cv2.resize(gray[PY0:PY1, PX0:PX1], (W74, H74)).astype(np.float32) / 255.0 - 0.5


def mask_input74(mask_u8, rng):
    PX0, PY0, PX1, PY1 = rng[:4]
    return (cv2.resize(mask_u8[PY0:PY1, PX0:PX1].astype(np.float32), (W74, H74), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)


def head_target74(m):
    return m.reshape(HEAD74[0], 8, HEAD74[1], 8).max(axis=(1, 3)).astype(np.uint8)


def raster_mask(shape, xs, ys):
    m = np.zeros(shape, np.uint8)
    m[ys, xs] = 1
    return m


def wide_crop_256(gray, rng):
    return wp.wide_crop(gray, rng)


def mask_input_256(mask_u8, rng):
    return wp.mask_input(mask_u8, rng)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=0, help="연기 — 앞 N장(pool_smoke74 에 쓴다, 정본 아님)")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    wpool = J(D72 / "pool" / "wide_pool.json")
    rows = wpool["rows"][: args.limit or None]
    z72 = np.load(D72 / "pool" / "wide_inputs.npz")
    pos72 = {int(i): k for k, i in enumerate(z72["idx"])}
    pool = cs.Pool(wp.POOL_DIR)
    out = OUT / ("pool_smoke74" if args.limit else "pool")
    if out.exists():
        raise SystemExit(f"{out} 이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True)

    bakes, errors = [], []
    for k, row in enumerate(rows, 1):
        i = row["i"]
        gray = pool.gray(i)
        rng = row["range"]                                    # 72차 저장 픽셀 범위 [PX0,PY0,PX1,PY1]
        PX0, PY0, PX1, PY1 = rng
        # ① 256×160 복원 SHA 재검증 — 원본 gray SHA·256 크롭 = 72차 저장
        c256 = wide_crop_256(gray, rng)
        c256_sha = sha_bytes(np.ascontiguousarray(c256, np.float32).tobytes())
        gray_sha = sha_bytes(np.ascontiguousarray(pool.gray(i)).tobytes())
        c72 = np.ascontiguousarray(z72["crops"][pos72[i]])
        c72_sha = sha_bytes(c72.tobytes())
        # ② 같은 범위에서 384×240 직접 샘플링 + 마스크 30×48
        c384 = crop74(gray, rng)
        sxs, sys_ = pool.strokes(i)                            # 원본 격자의 혈당 획 픽셀(25차 풀 저장 — 72차 재렌더 대조에서 동일 입증)
        mask_all = raster_mask(gray.shape, sxs, sys_)
        m384 = mask_input74(mask_all, rng)
        h384 = head_target74(m384)
        m256 = wp.mask_input(mask_all, rng)
        h256 = wp.head_target(m256)
        bakes.append(dict(i=i, seed=row['seed'], value=row['value'], split=row['split'], profile=row['profile'],
                          gray_eq=bool(gray_sha == row['gray_sha256']), crop256_eq=bool(c256_sha == row['crop_sha256'] == c72_sha),
                          head256_eq=bool(np.array_equal(h256, z72['heads'][pos72[i]])),
                          src_w=int(PX1 - PX0), src_h=int(PY1 - PY0),
                          upsample_both=bool(PX1 - PX0 < 256 or PY1 - PY0 < 160),
                          upsample_at_384=bool(PX1 - PX0 < 384 or PY1 - PY0 < 240),
                          c384=c384, m384=m384, h384=h384))
        if k % 200 == 0 or k == len(rows):
            print(f"baked {k}/{len(rows)} {round(time.perf_counter() - T0, 1)}s", flush=True)

    # ── 보호 음성 288 — 같은 원본/종류/seed/좌표/점수, 256 복원 동치 → 384 ──
    import score_w_real as sw
    from candidate_paths_smoke import crop_loader_path
    from lcd_eval_60 import build_negatives_lcd
    z72neg = np.load(D72 / "eval" / "neg_wide_crops.npz")
    cache = J(HERE / "_diag/reader_codeblank69_20261127/eval/protected_cache69.json")["neg"]
    groups, meta = build_negatives_lcd(8)
    assert meta["rerender_identical_all"], meta["mismatches"][:3]
    kinds = ("no_meter", "off_lcd", "code")
    neg_items, neg_bad, neg_rows = {}, [], []
    for kind in kinds:
        assert len(groups[kind]) == len(cache[kind]) == 96, (kind, len(groups[kind]), len(cache[kind]))
        neg_items[kind] = []
        for j, it in enumerate(groups[kind]):
            cc = cache[kind][j]
            assert it["seed"] == cc["seed"], (kind, j, it["seed"], cc["seed"])
            gray = it["gray"]
            band = crop_loader_path(gray, cc["box_orig"]) if cc["crop_sha"] else None
            ok = (cc["crop_sha"] is None) or (band is not None and sw.tensor_sha(band) == cc["crop_sha"])
            rng = wp.wide_range(gray.shape, cc["box_orig"])
            if rng is None:
                neg_bad.append(dict(kind=kind, seed=cc["seed"], reason="empty_range"))
                neg_items[kind].append(dict(seed=cc["seed"], score=cc["score"], fraction=cc["fraction"], band256_eq=False, crop384=None))
                continue
            c384 = crop74(gray, rng)
            c256 = wp.wide_crop(gray, rng)
            c256_sha = sha_bytes(np.ascontiguousarray(c256, np.float32).tobytes())
            band256_eq = bool(ok and c256_sha == sha_bytes(np.ascontiguousarray(z72neg[f"crops_{kind}"][j]).tobytes()))
            neg_items[kind].append(dict(seed=cc["seed"], score=cc["score"], fraction=cc["fraction"], band256_eq=band256_eq,
                                        crop384=c384, range=list(rng[:4])))
            neg_rows.append(dict(kind=kind, seed=cc["seed"], src_w=int(rng[2] - rng[0]), src_h=int(rng[3] - rng[1]),
                                 upsample_at_384=bool(rng[2] - rng[0] < 384 or rng[3] - rng[1] < 240)))
    # ── 관문·요약·저장 ──
    gate = dict(
        render_repro_ok=bool(bakes) and all(b["gray_eq"] and b["crop256_eq"] and b["head256_eq"] for b in bakes),
        neg_rerender_ok=bool(meta["rerender_identical_all"]),
        neg_256_equiv_ok=bool(neg_items) and all(x["band256_eq"] for kind_ in kinds for x in neg_items[kind_]),
        neg_no_empty_range=not neg_bad,
        masks384_nonempty=bool(bakes) and all(b["m384"].any() and b["h384"].any() for b in bakes),
        scene_data_eq_72=bool(all(b["seed"] == row["seed"] and b["value"] == row["value"] and b["split"] == row["split"] for b, row in zip(bakes, rows))),
        split_separated=not (set(b["seed"] for b in bakes if b["split"] == "train") & set(b["seed"] for b in bakes if b["split"] == "val")))
    gate["passed"] = bool(all(v is True for v in gate.values()))
    up_both = [b for b in bakes if b["upsample_both"]]
    up_384 = [b for b in bakes if b["upsample_at_384"] and not b["upsample_both"]]
    summary = dict(n=len(bakes), train=sum(b["split"] == "train" for b in bakes), val=sum(b["split"] == "val" for b in bakes),
                   upsample_both_n=len(up_both), upsample_at_384_only_n=len(up_384),
                   masks384_nonempty=sum(bool(b["m384"].any()) for b in bakes),
                   neg_src_w=q([r_["src_w"] for r_ in neg_rows]), neg_src_h=q([r_["src_h"] for r_ in neg_rows]),
                   environment=dict(device="cpu", python=platform.python_version(), cv2=cv2.__version__, numpy=np.__version__))

    # 업샘플 케이스 보고(장면별 식별자·원본 크기·crop SHA — AC#1)
    by_row = {row["i"]: row for row in rows}
    small_report = [dict(i=b["i"], seed=b["seed"], split=b["split"], src=[b["src_w"], b["src_h"]],
                         crop_sha=by_row[b["i"]]["crop_sha256"], gray_sha=by_row[b["i"]]["gray_sha256"]) for b in up_both]
    # npz 저장(crop SHA 는 행마다 기록)
    crops384 = np.stack([b["c384"] for b in bakes]).astype(np.float32)
    masks384 = np.stack([b["m384"] for b in bakes]).astype(np.uint8)
    heads384 = np.stack([b["h384"] for b in bakes]).astype(np.uint8)
    for b in bakes:
        b["crop384_sha256"] = sha_bytes(np.ascontiguousarray(b["c384"], np.float32).tobytes())
        b.pop("c384"), b.pop("m384"), b.pop("h384")
    np.savez_compressed(out / "wide_inputs74.npz", crops=crops384, masks=masks384, heads=heads384, idx=np.array([b["i"] for b in bakes], np.int64))
    np.savez_compressed(out / "neg_wide_crops74.npz", **{f"crops_{k}": np.stack([x["crop384"] for x in neg_items[k] if x["crop384"] is not None]).astype(np.float32) for k in kinds})
    rec = dict(scope="74차 입력 집합 — 72차 장면의 동일 범위 384×240 직접 샘플링 + 256 복원 SHA 재검증", smoke=bool(args.limit), gate=gate, summary=summary,
               rule=dict(input="384×240(가로×세로) 회색/255−0.5, 같은 픽셀 범위·같은 resize 방식(기본 보간)",
                         mask="같은 원본 격자 획 픽셀 → INTER_AREA>0 → 240×384 → 8×8 max → 30×48", head_hw=list(HEAD74),
                         negatives="같은 원본/종류/seed/좌표/점수 — 69차 캐시 밴드 SHA + 72차 넓은 크롭 SHA 동치 확인 뒤 384"),
               small_report=small_report, neg_rows=neg_rows,
               hash_bindings=dict(script_sha256=sha_bytes(Path(__file__).read_bytes()), wide_pool_json=sha_bytes((D72 / "pool" / "wide_pool.json").read_bytes()),
                                  wide_inputs_npz_72=sha_bytes((D72 / "pool" / "wide_inputs.npz").read_bytes()),
                                  protected_cache69=sha_bytes((HERE / "_diag/reader_codeblank69_20261127/eval/protected_cache69.json").read_bytes()),
                                  wide_inputs74_npz=sha_bytes((out / "wide_inputs74.npz").read_bytes()),
                                  neg_wide_crops74_npz=sha_bytes((out / "neg_wide_crops74.npz").read_bytes()),
                                  wide_inputs_npz=sha_bytes((D72 / "pool" / "wide_inputs.npz").read_bytes())),
               rows=[{k: v for k, v in b.items() if k != "c384"} for b in bakes],
               seconds=round(time.perf_counter() - T0, 1))
    (out / "pool74.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(dict(gate=gate, n=summary["n"], train=summary["train"], val=summary["val"],
                          upsample_both=summary["upsample_both_n"], upsample_at_384_only=summary["upsample_at_384_only_n"],
                          masks_nonempty=summary["masks384_nonempty"], seconds=rec["seconds"]), ensure_ascii=False), flush=True)
    if not args.limit and not gate["passed"]:
        print("GATE FAILED", json.dumps({k: v for k, v in gate.items() if v is not True}, ensure_ascii=False), flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
