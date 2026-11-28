"""45차 — 혼합 줌 캐시 조립 (2026-11-26, 렌더 0·학습 0).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 09:14 RESUMED(원문):
"45차 혼합 줌 4K 실행 승인. … 기존 43차 원본 캐시(현행 줌 A)와 확대 캐시(0.70~1.0 B)를 행 단위로 섞는다. 새 렌더는 필요 없다.
train 1,585개만 프로파일 안에서 sha256('zoom45:'+seed) 오름차순으로 뽑아 각 프로파일 앞 floor(n/2)는 B, 나머지는 A. 43차에서
원본 대체한 B 행은 그대로 유지하고 다시 뽑지 않는다. val 280 및 음성 288은 기존 그대로. 행 샘플의 텐서와 라벨을 반드시 같은
캐시에서 가져오고 ID/seed/순서 일치, 보호셋 바이트 불변, 변동 행 수 및 manifest SHA를 검증한다."

하는 일:
1. 배정 — 훈련 행만 프로파일별로 sha256('zoom45:'+seed) 오름차순(동점은 seed) 정렬, 앞 floor(n/2) 를 B(43차 확대 캐시), 나머지 A(원본).
   val 행은 전부 A. 결과(효과 크기)는 보지 않는다.
2. 조립 — 각 행의 라벨(pool.json 행)·프레임·크롭·썸네일·회색 패널·획 좌표를 **배정된 한 캐시에서만** 가져온다.
3. 쓴 뒤 디스크에서 다시 읽어 검증 — 세 캐시의 ID/seed/순서 일치, 행마다 배정 캐시와 바이트 동치, 보호셋(val 280) 원본 바이트 불변,
   원본과 달라진 행 집합이 B 배정 행 안에만 있음(변동 행 수), 43차 적용 행과의 대조, 산출 파일 3종·배정 매니페스트 SHA.

산출: <out>/M/ (pool.json·pool_inputs.npz·pool_grays.npz), <out>/mix45_assignment.json, <out>/mix45.json
사용(assets_dev/train, melotts python -B -u):
  zoom_mix_bake_45.py --orig _diag/scale_pool_20261123 --zoomb _diag/zoom_43_bake_b_20261126/B --bake43 _diag/zoom_43_bake_b_20261126/bake43.json --out <새 폴더>
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

TAG = "zoom45:"
IDK = ("i", "seed", "value", "digit_n", "profile", "split")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sort_key(row):
    return (hashlib.sha256(f"{TAG}{row['seed']}".encode()).hexdigest(), row["seed"])


def load_pool(d):
    meta = json.loads((d / "pool.json").read_text(encoding="utf-8"))
    z = np.load(d / "pool_inputs.npz")
    arr = {k: z[k] for k in z.files}                      # 멤버는 한 번만 읽는다
    g = np.load(d / "pool_grays.npz")
    return meta, arr, {k: g[k] for k in g.files}


def seg(arr, i):
    a, b = int(arr["stroke_offsets"][i]), int(arr["stroke_offsets"][i + 1])
    return arr["stroke_ys"][a:b], arr["stroke_xs"][a:b]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--orig", type=Path, required=True, help="원본 풀(현행 줌 A)")
    ap.add_argument("--zoomb", type=Path, required=True, help="43차 확대 캐시 B 폴더")
    ap.add_argument("--bake43", type=Path, required=True, help="43차 굽기 기록(bake43.json)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    metaA, arrA, gA = load_pool(args.orig.resolve())
    metaB, arrB, gB = load_pool(args.zoomb.resolve())
    bake43 = json.loads(args.bake43.read_text(encoding="utf-8"))
    assert bake43["passed"] and not bake43["smoke"], "43차 굽기 기록이 통과 상태가 아니다"
    rowsA, rowsB = metaA["rows"], metaB["rows"]
    n = len(rowsA)
    assert len(rowsB) == n == 1865, (n, len(rowsB))
    assert all(rowsA[i][k] == rowsB[i][k] for i in range(n) for k in IDK), "두 캐시의 ID/seed/순서가 다르다"
    # 1) 배정
    assign = ["A"] * n
    by = defaultdict(list)
    for i, r in enumerate(rowsA):
        if r["split"] == "train":
            by[r["profile"]].append(i)
    for p in sorted(by):
        idx = sorted(by[p], key=lambda i: sort_key(rowsA[i]))
        for i in idx[:len(idx) // 2]:
            assign[i] = "B"
    # 2) 조립 — 한 행의 모든 조각을 배정된 한 캐시에서
    F, C, T = np.empty_like(arrA["frames_u8"]), np.empty_like(arrA["crops"]), np.empty_like(arrA["thumbs"])
    rows, grays, ys_all, xs_all, offs = [], {}, [], [], [0]
    for i in range(n):
        arr, g, rs = (arrB, gB, rowsB) if assign[i] == "B" else (arrA, gA, rowsA)
        F[i], C[i], T[i] = arr["frames_u8"][i], arr["crops"][i], arr["thumbs"][i]
        grays[f"g{i:04d}"] = g[f"g{i:04d}"]
        ys, xs = seg(arr, i)
        ys_all.append(ys)
        xs_all.append(xs)
        offs.append(offs[-1] + len(ys))
        rows.append(dict(rs[i]))
    d = out / "M"
    d.mkdir()
    np.savez_compressed(d / "pool_inputs.npz", frames_u8=F, crops=C, thumbs=T, stroke_ys=np.concatenate(ys_all), stroke_xs=np.concatenate(xs_all),
                        stroke_offsets=np.asarray(offs, np.int64))
    np.savez_compressed(d / "pool_grays.npz", **grays)
    meta = dict(metaA)
    meta["rows"] = rows
    meta["summary"] = dict(metaA["summary"], arm_z45m=dict(
        what="45차 혼합 줌 팔 — 훈련 행만 프로파일별 sha256('zoom45:'+seed) 오름차순 앞 floor(n/2) 를 43차 확대 캐시(0.70~1.0) 행으로, 나머지와 val 행은 원본 그대로.",
        rule="train rows only; per profile sort by sha256('zoom45:'+seed); first floor(n/2) -> B cache row, rest -> A (original); val -> original",
        assigned_B=sum(1 for a in assign if a == "B")))
    (d / "pool.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"assembled {round(time.perf_counter() - t0, 1)}s", flush=True)
    assignment = dict(tag=TAG, n=n, rows=[dict(i=i, seed=rowsA[i]["seed"], profile=rowsA[i]["profile"], split=rowsA[i]["split"], source=assign[i]) for i in range(n)])
    canon = json.dumps(assignment, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    manifest_sha = hashlib.sha256(canon).hexdigest()
    (out / "mix45_assignment.json").write_bytes(canon)
    # 3) 디스크에서 다시 읽어 검증
    metaM, arrM, gM = load_pool(d)
    rowsM = metaM["rows"]
    bad, changed = [], []
    for i in range(n):
        arr, g, rs = (arrB, gB, rowsB) if assign[i] == "B" else (arrA, gA, rowsA)
        ys, xs = seg(arr, i)
        my, mx = seg(arrM, i)
        same = (rowsM[i] == rs[i] and np.array_equal(arrM["frames_u8"][i], arr["frames_u8"][i]) and np.array_equal(arrM["crops"][i], arr["crops"][i])
                and np.array_equal(arrM["thumbs"][i], arr["thumbs"][i]) and np.array_equal(gM[f"g{i:04d}"], g[f"g{i:04d}"])
                and np.array_equal(my, ys) and np.array_equal(mx, xs) and len(my) == rowsM[i]["stroke_px"])
        if not same:
            bad.append(i)
        if (not np.array_equal(arrM["frames_u8"][i], arrA["frames_u8"][i]) or rowsM[i] != rowsA[i]
                or not np.array_equal(gM[f"g{i:04d}"], gA[f"g{i:04d}"])):
            changed.append(i)
    val = [i for i in range(n) if rowsA[i]["split"] != "train"]
    val_ok = sum(1 for i in val if assign[i] == "A" and rowsM[i] == rowsA[i] and np.array_equal(arrM["frames_u8"][i], arrA["frames_u8"][i])
                 and np.array_equal(arrM["crops"][i], arrA["crops"][i]) and np.array_equal(gM[f"g{i:04d}"], gA[f"g{i:04d}"]))
    b43 = set(int(x) for x in bake43["changed_indices"])
    train = [i for i in range(n) if rowsA[i]["split"] == "train"]
    per_profile = {p: dict(n=len(by[p]), B=sum(1 for i in by[p] if assign[i] == "B"), A=sum(1 for i in by[p] if assign[i] == "A")) for p in sorted(by)}
    assignedB = [i for i in train if assign[i] == "B"]
    verify = dict(id_seed_order_equal_all_caches=True, rows_identical_to_assigned_cache=f"{n - len(bad)}/{n}", rows_bad=bad[:8],
                  protected_val_rows_equal_original=f"{val_ok}/{len(val)}", val_all_assigned_A=bool(all(assign[i] == "A" for i in val)),
                  offsets_ok=bool(len(arrM["stroke_offsets"]) == n + 1 and arrM["stroke_offsets"][-1] == len(arrM["stroke_ys"]) == len(arrM["stroke_xs"])),
                  keys_match=bool(sorted(arrM) == sorted(arrA) and sorted(gM) == sorted(gA)))
    verify["passed"] = bool(not bad and val_ok == len(val) and verify["val_all_assigned_A"] and verify["offsets_ok"] and verify["keys_match"])
    res = dict(scope="45차 — 혼합 줌 캐시 조립(원본 A + 43차 확대 B, 행 단위; 렌더 0)", tag=TAG, n=n, n_train=len(train), n_val=len(val),
               assigned_B=len(assignedB), assigned_A=len(train) - len(assignedB), per_profile=per_profile,
               assigned_B_that_were_43_applied=sum(1 for i in assignedB if i in b43), assigned_B_that_equal_original_43=sum(1 for i in assignedB if i not in b43),
               changed_rows_vs_original=len(changed), changed_all_inside_B=bool(all(assign[i] == "B" for i in changed)),
               changed_outside_B=[i for i in changed if assign[i] != "B"][:8],
               changed_that_were_43_applied=sum(1 for i in changed if i in b43), changed_not_43_applied=sum(1 for i in changed if i not in b43),
               verify=verify, manifest=dict(assignment_json="mix45_assignment.json", assignment_sha256=manifest_sha),
               hash_bindings=dict(orig={k: sha_file(args.orig / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")},
                                  zoomb={k: sha_file(args.zoomb / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")},
                                  bake43_json=sha_file(args.bake43), M={k: sha_file(d / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")},
                                  script=sha_file(Path(__file__))),
               seconds=round(time.perf_counter() - t0, 1))
    (out / "mix45.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(passed=verify["passed"], verify=verify, assigned_B=len(assignedB), assigned_A=len(train) - len(assignedB),
                          changed_rows_vs_original=len(changed), changed_all_inside_B=res["changed_all_inside_B"],
                          changed_that_were_43_applied=res["changed_that_were_43_applied"], assigned_B_that_were_43_applied=res["assigned_B_that_were_43_applied"],
                          manifest_sha256=manifest_sha[:16], seconds=res["seconds"], sha256=sha_file(out / "mix45.json")[:16]), ensure_ascii=False), flush=True)
    if not verify["passed"]:
        raise SystemExit("혼합 캐시 검증 미통과 — mix45.json 참조")


if __name__ == "__main__":
    main()
