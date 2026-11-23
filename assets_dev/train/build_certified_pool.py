"""2K/5K/10K 단계 공용 풀 — 인증 기기 장면 텐서 캐시·학습/보호 분할·익명 큐 (2026-11-23).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 8차. Codex 2026-11-23 20:56 판정:
"4,000 기기 렌더와 학습/보호 분할 85/15 목표 승인. 인증 통과수는 실제 n 으로, 기존 보호
127과 근접 그룹은 학습에 포함하지 않는다. 같은 seed 의 변형 및 유사 그룹은 같은 split,
보류와 훼손 획은 ignore. 균등 대표/경계/실패 익명 큐 및 이미지/마스크/학습 텐서 해시를
먼저 보존."

하는 일:
1) 인증 통과행 가운데 보류 seed(HELD_SEEDS)와 훼손 획이 있는 행(registry feat
   kill/subtle 이 붙은 획)을 ignore 로 빼고, 나머지를 인증과 같은 STROKE_IDS 렌더로
   한 번에 굽는다 — 회색 원본·416 letterbox 프레임(A 의 입력)·GT 크롭(B 리더의
   입력)·획 픽셀 좌표·썸네일. 크롭 텐서 SHA 가 인증 기록과 다르면 멈춘다.
   동결 32장 가운데 훼손 획이 있는 1장은 Codex 익명 전사로 승인된 학습 장면이라
   그대로 둔다.
2) 분할: 동결 32장은 train, 기존 보호 127장은 val 로 고정. 나머지는 근접 그룹(32×32
   썸네일 상관 ≥ NEAR_CORR)을 단위로 층화(자릿수×distractor family) 추출해 val 이
   전체의 15% 가 되게 한다. 보호 127장과 한 그룹인 장면은 train 에 두지 않는다.
3) 익명 큐: 균등 대표·경계(통과 최저 마진 / 기각 최고 마진)·실패 행을
   [전체 프레임 | GT 크롭 | 획 마스크] 합성 PNG 로 남기고 공개 manifest(익명 ID·SHA)와
   봉인 manifest(시드·값·split·해시)를 나눈다. 이미지(회색 원본)·마스크(획 좌표)·
   학습 텐서(프레임·크롭) 해시를 장마다 기록한다.

사용(assets_dev/train, melotts):
  python -B -u build_certified_pool.py --cert _diag/glyph_mask_cert_device_scale_20261123/cert.json \\
      --frozen _diag/path_contract_32_final_20261123 --protected _diag/bn_stats_20261123/protected_val.json \\
      --out _diag/scale_pool_20261123
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np
import torch

import certify_glyph_masks as cgm
import compare_ab_real_path as car
from candidate_paths_smoke import IN_SIZE, crop_loader_path, crop_pixel_range, frame_tensor
from train_band import letterbox

HERE = Path(__file__).resolve().parent
CROP_HW = (96, 144)
SPLIT_SEED = 20261126
VAL_SHARE = 0.15
NEAR_CORR = 0.90               # 썸네일 상관이 이 값 이상이면 근접 그룹(같은 split)
REPRESENTATIVE, BOUNDARY, FAILED = 24, 16, 16
THUMB = 32


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha(t):
    return sha_bytes(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes())


def quad_box(quad):
    q = np.asarray(quad, np.float32)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# ── 굽기 ──────────────────────────────────────────────────────────────────
def _worker_init():
    cv2.setNumThreads(1)


def bake(seed):
    """한 장면을 인증과 같은 렌더(STROKE_IDS)로 굽는다. 프레임 텐서는 car.render_frame 이
    쓰는 frame_tensor 를 그대로 부른다 — A 의 입력과 B 의 크롭이 같은 렌더에서 나온다."""
    cv2.setNumThreads(1)
    cgm.SCENE = "device"
    o = cgm.render_cert(seed)
    gray = np.ascontiguousarray(o["panel"])
    ids = [sid for entry in o["stroke_registry"] for sid in entry["ids"]]
    ys, xs = np.nonzero(np.isin(o["stroke_plane"], ids))
    x, r, dx, dy = frame_tensor(gray)
    lb = letterbox(gray, IN_SIZE)[0]
    if not np.array_equal(np.clip(np.round(x.numpy()[0] * 255), 0, 255).astype(np.uint8), lb):
        raise ValueError(f"frame tensor does not round-trip to letterbox u8: {seed}")
    box = quad_box(o["quad"])
    crop = crop_loader_path(gray, box)
    if crop is None:
        raise ValueError(f"empty crop: {seed}")
    diag = o.get("camera_diagnostic") or {}
    return dict(
        seed=seed, label=o["label"], gray=gray, lb=np.ascontiguousarray(lb), crop=crop,
        ys=ys.astype(np.int32), xs=xs.astype(np.int32), r=float(r), dx=int(dx), dy=int(dy), box=box,
        thumb=cv2.resize(lb, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(np.float32),
        meta=dict(profile=o["profile"], family=o["distractor_family"], inverted=bool(o["inverted"]),
                  bezel=o.get("bezel"), zoom=diag.get("requested_zoom"), c_deg=o.get("c_deg"),
                  seg_axis=o.get("seg_axis") or "", label_kinds=sorted({e["ch"] for e in o["stroke_registry"]})),
        n_strokes=len(ids))


def bake_all(seeds, workers):
    t0 = time.perf_counter()
    with mp.Pool(workers, initializer=_worker_init) as pool:
        out = {}
        for k, b in enumerate(pool.imap_unordered(bake, seeds, chunksize=8), 1):
            out[b["seed"]] = b
            if k % 400 == 0 or k == len(seeds):
                print(f"baked {k}/{len(seeds)} {round(time.perf_counter() - t0, 1)}s", flush=True)
    return out


# ── 근접 그룹 ──────────────────────────────────────────────────────────────
def near_groups(thumbs, corr):
    """32×32 썸네일(장별 표준화)의 상관이 corr 이상인 쌍을 합쳐 그룹으로 만든다.
    반환: 각 장의 그룹 번호 배열, 상관 행렬."""
    z = thumbs - thumbs.mean(axis=1, keepdims=True)
    n = np.linalg.norm(z, axis=1, keepdims=True)
    n[n == 0] = 1.0
    z = z / n
    c = z @ z.T
    parent = list(range(len(thumbs)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    iu = np.triu_indices(len(thumbs), 1)
    for i, j in zip(*iu):
        if c[i, j] >= corr:
            parent[find(i)] = find(j)
    g = np.array([find(i) for i in range(len(thumbs))])
    _, g = np.unique(g, return_inverse=True)
    return g, c


# ── 익명 큐 ────────────────────────────────────────────────────────────────
def composite(b):
    """[전체 프레임 | GT 크롭 | 획 마스크(크롭과 같은 픽셀 범위)] — 높이 416, 크롭·마스크는 NEAREST 확대."""
    crop_u8 = np.clip(np.round((b["crop"] + 0.5) * 255), 0, 255).astype(np.uint8)
    big_wh = (int(round(crop_u8.shape[1] * IN_SIZE / crop_u8.shape[0])), IN_SIZE)
    mask = np.zeros(b["gray"].shape, np.uint8)
    mask[b["ys"], b["xs"]] = 255
    PX0, PY0, PX1, PY1 = crop_pixel_range(b["gray"].shape, b["box"])
    m = cv2.resize(mask[PY0:PY1, PX0:PX1], big_wh, interpolation=cv2.INTER_NEAREST)
    m = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    m[:, :, :2] = 0                                          # BGR — 마스크는 빨강
    panel = np.full((IN_SIZE, big_wh[0] * 2, 3), 40, np.uint8)
    panel[:, :big_wh[0]] = cv2.cvtColor(cv2.resize(crop_u8, big_wh, interpolation=cv2.INTER_NEAREST),
                                        cv2.COLOR_GRAY2BGR)
    panel[:, big_wh[0]:] = m
    return np.hstack([cv2.cvtColor(b["lb"], cv2.COLOR_GRAY2BGR), panel])


def build_review(out_dir, queue, bakes, by_seed, split_of, hashes):
    """queue: (kind, seed) 리스트. 익명 순서는 고정 시드로 섞는다."""
    items = []
    for kind, seed in queue:
        b, c = bakes[seed], by_seed[seed]
        img = composite(b)
        items.append(dict(kind=kind, img=img, sealed=dict(
            seed=seed, value=c["value"], certified=c["certified"], min_sep=c["min_sep"],
            fail_reasons=c["fail_reasons"], split=split_of.get(seed, "ignored" if c["certified"] else "failed"),
            n_strokes=b["n_strokes"], **hashes[seed])))
    order = list(range(len(items)))
    random.Random(SPLIT_SEED + 1).shuffle(order)
    rev = out_dir / "review"
    rev.mkdir()
    public, sealed = [], []
    for n, j in enumerate(order, 1):
        anon = f"q{n:03d}"
        png = rev / f"{anon}.png"
        if not cv2.imwrite(str(png), items[j]["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        sealed.append(dict(anon=anon, kind=items[j]["kind"],
                           png_roundtrip_identical=bool(np.array_equal(back, items[j]["img"])),
                           **items[j]["sealed"]))
    write_json(rev / "manifest_public.json", dict(rows=public))
    write_json(rev / "manifest_sealed.json", dict(rows=sealed))
    return dict(public_rows=len(public), by_kind=dict(Counter(it["kind"] for it in items)),
                public_sha256=sha_file(rev / "manifest_public.json"),
                sealed_sha256=sha_file(rev / "manifest_sealed.json"),
                all_png_roundtrip_identical=all(s["png_roundtrip_identical"] for s in sealed))


# ── 본문 ──────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--cert", type=Path, required=True)
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--protected", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, min(12, (mp.cpu_count() or 2) - 4)))
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    cv2.setNumThreads(1)

    cert = json.loads(args.cert.read_text(encoding="utf-8"))
    by_seed = {r["seed"]: r for r in cert["rows"]}
    certified = [r for r in cert["rows"] if r["certified"]]
    frozen_rows = json.loads((args.frozen.resolve() / "frozen32.json").read_text(encoding="utf-8"))["rows"]
    frozen_seeds = {r["seed"] for r in frozen_rows}
    prot_rows = json.loads(args.protected.resolve().read_text(encoding="utf-8"))["rows"]
    prot_seeds = {r["seed"] for r in prot_rows}
    if not prot_seeds <= {r["seed"] for r in certified}:
        raise SystemExit("기존 보호 127장 중 인증 통과행이 아닌 장이 있다")
    if not frozen_seeds <= {r["seed"] for r in certified}:
        raise SystemExit("동결 32장 중 인증 통과행이 아닌 장이 있다")

    def is_damaged(r):
        return any(s.get("dimmed") for s in r["strokes"])

    held = [r["seed"] for r in certified if r["seed"] in car.HELD_SEEDS]
    damaged = [r["seed"] for r in certified
               if r["seed"] not in car.HELD_SEEDS and r["seed"] not in frozen_seeds and is_damaged(r)]
    frozen_with_damaged = [r["seed"] for r in certified if r["seed"] in frozen_seeds and is_damaged(r)]
    pool_seeds = sorted(r["seed"] for r in certified if r["seed"] not in held and r["seed"] not in damaged)
    print(f"certified {len(certified)} · held {len(held)} · damaged(ignored) {len(damaged)} · "
          f"frozen-with-damaged(kept, approved) {len(frozen_with_damaged)} · pool {len(pool_seeds)}", flush=True)

    # ── 1) 익명 큐 후보 먼저 고르고(분할과 무관한 규칙), 큐 seed 까지 함께 굽는다 ──
    failed = [r for r in cert["rows"] if r["certified"] is False]
    rng = random.Random(SPLIT_SEED)
    queue = [("representative", s) for s in sorted(rng.sample(pool_seeds, REPRESENTATIVE))]
    low = sorted((r for r in certified if r["seed"] in set(pool_seeds)), key=lambda r: r["min_sep"])[:BOUNDARY // 2]
    near = sorted((r for r in failed if r["fail_reasons"] and
                   all(f in ("contrast_ambiguous", "stroke_lost_after_resize") for f in r["fail_reasons"])),
                  key=lambda r: -r["min_sep"])[:BOUNDARY // 2]
    queue += [("boundary_pass_lowest_margin", r["seed"]) for r in low]
    queue += [("boundary_fail_highest_margin", r["seed"]) for r in near]
    by_reason = defaultdict(list)
    for r in failed:
        key = "boundary_cut" if "boundary_cut" in (r["fail_reasons"] or []) else (
            "row_level/offghost" if (r["offghost_row"] or not r["fail_reasons"] or "no_pixels" in r["fail_reasons"])
            else "contrast_ambiguous")
        by_reason[key].append(r)
    for key, n in (("boundary_cut", 6), ("row_level/offghost", 5), ("contrast_ambiguous", FAILED - 11)):
        cand = sorted(by_reason[key], key=lambda r: r["seed"])
        queue += [(f"failed:{key}", r["seed"]) for r in rng.sample(cand, min(n, len(cand)))]
    queue_seeds = sorted({s for _, s in queue} - set(pool_seeds))
    bakes = bake_all(pool_seeds + queue_seeds, args.workers)

    # ── 2) 무결성 관문: 풀의 모든 크롭 텐서가 인증 기록과 같아야 한다 ──
    bad = [s for s in pool_seeds if tensor_sha(bakes[s]["crop"]) != by_seed[s]["tensor_sha256"]]
    if bad:
        write_json(out / "gate_failed.json", dict(crop_sha_mismatch=bad))
        raise SystemExit(f"크롭 텐서 SHA 가 인증 기록과 다른 장 {len(bad)}개 (gate_failed.json)")

    # ── 3) 장별 해시·배열 ──
    hashes, rows = {}, []
    frames_u8, crops, thumbs, ys_all, xs_all, offs = [], [], [], [], [], [0]
    for i, s in enumerate(pool_seeds):
        b, c = bakes[s], by_seed[s]
        x = torch.from_numpy(np.ascontiguousarray(b["lb"])).float().div(255)
        hashes[s] = dict(gray_sha256=sha_bytes(b["gray"].tobytes()), frame_u8_sha256=sha_bytes(b["lb"].tobytes()),
                         frame_tensor_sha256=tensor_sha(x.numpy()), crop_tensor_sha256=tensor_sha(b["crop"]),
                         stroke_coords_sha256=sha_bytes(b["ys"].tobytes() + b["xs"].tobytes()))
        rows.append(dict(i=i, seed=s, value=c["value"], digit_n=c["digit_n"], min_sep=c["min_sep"],
                         stroke_px=int(len(b["ys"])), n_strokes=b["n_strokes"], gt_box_orig=b["box"],
                         gt_box_letterbox=[b["box"][0] * b["r"] + b["dx"], b["box"][1] * b["r"] + b["dy"],
                                           b["box"][2] * b["r"] + b["dx"], b["box"][3] * b["r"] + b["dy"]],
                         letterbox=dict(r=b["r"], dx=b["dx"], dy=b["dy"]), gray_hw=list(b["gray"].shape),
                         frozen=s in frozen_seeds, protected127=s in prot_seeds, **b["meta"], **hashes[s]))
        frames_u8.append(b["lb"])
        crops.append(b["crop"])
        thumbs.append(b["thumb"])
        ys_all.append(b["ys"])
        xs_all.append(b["xs"])
        offs.append(offs[-1] + len(b["ys"]))
    np.savez_compressed(out / "pool_inputs.npz", frames_u8=np.stack(frames_u8), crops=np.stack(crops),
                        thumbs=np.stack(thumbs), stroke_ys=np.concatenate(ys_all), stroke_xs=np.concatenate(xs_all),
                        stroke_offsets=np.asarray(offs, np.int64))
    np.savez_compressed(out / "pool_grays.npz", **{f"g{i:04d}": bakes[s]["gray"] for i, s in enumerate(pool_seeds)})
    print(f"pool arrays saved {round(time.perf_counter() - t0, 1)}s", flush=True)

    # ── 4) 근접 그룹·분할 ──
    thumbs = np.stack(thumbs).reshape(len(pool_seeds), -1)      # (N, 32×32)
    group, corr = near_groups(thumbs, NEAR_CORR)
    iu = np.triu_indices(len(pool_seeds), 1)
    top = corr[iu]
    hist = {str(t): int((top >= t).sum()) for t in (0.98, 0.95, 0.90, 0.85, 0.80)}
    gsize = Counter(group.tolist())
    print(f"near groups: pairs>=corr {hist} max {float(top.max()):.3f} groups(2+) "
          f"{sum(1 for v in gsize.values() if v > 1)} scenes {sum(v for v in gsize.values() if v > 1)} "
          f"largest {max(gsize.values())}", flush=True)
    frozen_flags = np.array([s in frozen_seeds for s in pool_seeds])
    prot_flags = np.array([s in prot_seeds for s in pool_seeds])
    split = np.array([""] * len(pool_seeds), dtype=object)
    for g in sorted(set(group.tolist())):
        m = group == g
        if prot_flags[m].any():
            split[m] = "val"                       # 보호 127장과 한 그룹이면 모두 val (학습에 넣지 않는다)
        elif frozen_flags[m].any():
            split[m] = "train"
    # 분할되지 않은 그룹을 층화 추출 — val 목표 = 전체의 15% (고정 val 127장 포함)
    n_total = len(pool_seeds)
    val_target = int(round(VAL_SHARE * n_total))
    unassigned = [i for i in range(n_total) if split[i] == ""]
    free_val = max(0, val_target - int((split == "val").sum()))
    # 할당 단위는 그룹 전체다 — 그룹이 층을 넘어 구성되면(썸네일이 비슷하고 자릿수가 다른 장면)
    # 한 층에서만 넣으면 남은 멤버가 train 으로 떨어져 그룹이 split 을 넘는다.
    groups_un = sorted({group[i] for i in unassigned})
    members = {g: [i for i in unassigned if group[i] == g] for g in groups_un}
    strata = defaultdict(list)
    for g in groups_un:
        strata[(rows[members[g][0]]["digit_n"], rows[members[g][0]]["family"])].append(g)
    order = random.Random(SPLIT_SEED)
    chosen = []
    n_un = len(unassigned)
    quota = {k: free_val * sum(len(members[g]) for g in gs) / n_un for k, gs in strata.items()}
    take = {k: int(np.floor(q)) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: -(quota[k] - take[k]))[:max(0, free_val - sum(take.values()))]:
        take[k] += 1
    for k, gs in strata.items():
        order.shuffle(gs)
        got = 0
        for g in gs:
            if got + len(members[g]) <= take[k] or (got == 0 and members[g]):
                chosen += members[g]
                got += len(members[g])
    for i in chosen:
        split[i] = "val"
    for i in range(n_total):
        if split[i] == "":
            split[i] = "train"
    assert not (set(np.array(pool_seeds)[split == "train"]) & prot_seeds), "보호 127장이 train 에 들어갔다"
    for g in sorted(set(group.tolist())):
        assert len(set(split[group == g].tolist())) == 1, f"근접 그룹 {g} 가 split 을 넘는다"
    train_values = {rows[i]["value"] for i in range(n_total) if split[i] == "train"}
    for i, r in enumerate(rows):
        r.update(split=split[i], near_group=int(group[i]), value_seen_in_train=r["value"] in train_values
                 if split[i] == "val" else None)

    # ── 5) 익명 큐 ──
    split_of = {s: r["split"] for s, r in zip(pool_seeds, rows)}
    qhash = {s: dict(gray_sha256=sha_bytes(b["gray"].tobytes()), frame_u8_sha256=sha_bytes(b["lb"].tobytes()),
                     crop_tensor_sha256=tensor_sha(b["crop"]),
                     stroke_coords_sha256=sha_bytes(b["ys"].tobytes() + b["xs"].tobytes())) for _, s in queue}
    review = build_review(out, queue, bakes, by_seed, split_of, qhash)

    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    summary = dict(
        scope="2K/5K/10K 단계 공용 풀 — 인증 기기 장면 텐서 캐시·학습/보호 분할·익명 큐",
        source=dict(cert=str(args.cert.resolve().relative_to(HERE)), cert_sha256=sha_file(args.cert)),
        counts=dict(certified=len(certified),
                    held_ignored=len(held), damaged_ignored=len(damaged), frozen_with_damaged_kept=len(frozen_with_damaged),
                    pool=n_total, train=len(tr), val=len(va), val_share=round(len(va) / n_total, 4), val_target=val_target),
        rules=dict(
            ignore="보류 seed(car.HELD_SEEDS)와 훼손 획 행(registry feat kill/subtle 이 붙은 획이 1개라도 있는 행). "
                   "동결 32장은 승인된 학습 장면이라 훼손 획이 있어도 둔다.",
            fixed="동결 32장 = train, 기존 보호 127장(bn_stats_20261123/protected_val.json) = val",
            near_group=f"32×32 letterbox 썸네일(장별 표준화) 상관 ≥ {NEAR_CORR} 인 장면을 한 그룹으로 — 같은 split. "
                       "보호 127장과 한 그룹이면 모두 val.",
            split=f"val 목표 = 전체의 {VAL_SHARE:.0%}(고정 val 포함). 남은 그룹을 자릿수×distractor family 층별 "
                  "몫만큼 SPLIT_SEED 로 섞어 뽑는다. 같은 값의 train/val 교차는 허용(값은 30~599 균등 추출).",
            seed=SPLIT_SEED),
        near_groups=dict(threshold=NEAR_CORR, pairs_at_or_above=hist, max_pair_corr=float(top.max()),
                         groups_with_2plus=sum(1 for v in gsize.values() if v > 1),
                         scenes_in_groups=sum(v for v in gsize.values() if v > 1),
                         groups_touching_protected=sum(1 for g in set(group.tolist())
                                                       if prot_flags[group == g].any() and (gsize[g] > 1))),
        strata=dict(train=dict(Counter(f"d{r['digit_n']}/{r['family']}" for r in tr)),
                    val=dict(Counter(f"d{r['digit_n']}/{r['family']}" for r in va)),
                    val_by_profile=dict(Counter(r["profile"] for r in va)),
                    train_by_profile=dict(Counter(r["profile"] for r in tr))),
        val_value_overlap=dict(val_scenes=len(va), val_value_seen_in_train=sum(1 for r in va if r["value_seen_in_train"]),
                               val_value_unseen_in_train=sum(1 for r in va if not r["value_seen_in_train"]),
                               distinct_train_values=len(train_values)),
        frozen_in_train=int(sum(r["frozen"] for r in tr)), protected_in_val=int(sum(r["protected127"] for r in va)),
        review=review,
        environment=dict(python=platform.python_version(), torch=torch.__version__, workers=args.workers),
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), synth_panel_sha256=sha_file(HERE / "synth_panel.py"),
                           certify_glyph_masks_sha256=sha_file(HERE / "certify_glyph_masks.py"),
                           candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
                           compare_ab_real_path_sha256=sha_file(HERE / "compare_ab_real_path.py"),
                           train_band_sha256=sha_file(HERE / "train_band.py"),
                           frozen32_json_sha256=sha_file(args.frozen.resolve() / "frozen32.json"),
                           protected_val_json_sha256=sha_file(args.protected.resolve()),
                           pool_inputs_sha256=sha_file(out / "pool_inputs.npz"),
                           pool_grays_sha256=sha_file(out / "pool_grays.npz")))
    write_json(out / "pool.json", dict(summary=summary, ignored=dict(held=held, damaged=damaged), rows=rows))
    print(json.dumps(dict(counts=summary["counts"], near=summary["near_groups"], overlap=summary["val_value_overlap"],
                          frozen_in_train=summary["frozen_in_train"], protected_in_val=summary["protected_in_val"],
                          review=review, seconds=round(time.perf_counter() - t0, 1),
                          pool_json_sha256=sha_file(out / "pool.json")), ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
