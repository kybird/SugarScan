"""65차 — 64차 A64 의 추가 양성 슬롯 3,200개를 '같은 배치 안에 같은 장면 ID 가 없도록' 결정적으로 재배치한다 (2026-11-27).
검토자 발급 카드 "같은 배치의 합성 장면 중복 노출 효과를 평가한다"(원문은 카드): 추가 슬롯의 장면 ID 멀티셋·step 별 추가 개수(배치 크기)·
원래 8슬롯은 A64 와 같고, 추가 슬롯끼리·그 step 의 원래 8슬롯과 같은 장면 ID 가 없어야 한다. 새 장면 추가·장면별 노출 횟수 변경·재렌더 없음.

solve(plan, demand, supply, seed): demand = {step: 추가 개수}, supply = 장면 ID 멀티셋(리스트). 유닛(장면, 회차)마다 결정적 시작점에서 step 을 돌며
빈 자리를 찾고(1단계), 없으면 그 자리에 든 다른 장면을 다른 step 으로 옮기는 교체 사슬(2단계)로 넣는다. 못 넣으면 None(제약 해 없음 — 조건 완화 없이 handoff).
사용: C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u ondedup_assign_65.py --selftest
"""
import random
import sys
from collections import Counter

SEED65 = 20261127


def solve(plan, demand, supply, seed=SEED65, order=None, max_aug=100000, stats=None):
    """{step: [장면 ID, …]} — step 안 순서는 배정 순서. 불가능하면 None. stats(dict)를 넘기면 교체 횟수를 기록한다."""
    rng = random.Random(seed)
    steps = sorted(demand)
    n = len(steps)
    base = {s: frozenset(int(i) for i in plan[s - 1]) for s in steps}
    units = [int(i) for i in supply] if order is None else [int(i) for i in order]
    if order is None:
        units.sort()
        rng.shuffle(units)                                   # 안정 순서(정렬) 뒤 고정 시드 셔플 — 결과는 시드와 입력만으로 정해진다
    starts = [rng.randrange(n) for _ in units]               # 유닛마다 결정적 출발 step — 같은 장면의 여러 회차가 시간상 몰리지 않게 한다
    assigned = {s: [] for s in steps}
    aug = [0]

    def place(i, st, visited):
        for t in range(n):                                   # 1단계: 빈 자리(그 step 기본 슬롯·이미 든 추가 장면과 겹치지 않게)
            s = steps[(st + t) % n]
            if s in visited or i in base[s] or i in assigned[s] or len(assigned[s]) >= demand[s]:
                continue
            assigned[s].append(i)
            return True
        for t in range(n):                                   # 2단계: 교체 사슬 — 이 step 의 다른 장면 j 를 다른 step 으로 옮기고 i 를 넣는다
            s = steps[(st + t) % n]
            if s in visited or i in base[s] or i in assigned[s] or not assigned[s]:
                continue
            visited.add(s)
            for j in list(assigned[s]):
                if aug[0] >= max_aug:
                    return False
                assigned[s].remove(j)
                if place(j, starts[(j * 7919 + s) % len(starts)], visited):
                    aug[0] += 1
                    assigned[s].append(i)
                    return True
                assigned[s].append(j)
        return False

    sys.setrecursionlimit(max(10000, 10 * len(units)))
    for i, st in zip(units, starts):
        if not place(i, st, set()):
            return None
    if stats is not None:
        stats.update(augmentations=aug[0])
    return assigned


def checks(plan, ex_c, ex_a, n_total_steps):
    """봉인 검사 — 기본 슬롯·배치 크기·추가 위치·장면별 빈도·배치 내 중복·총 노출을 A64 와 대조. ex_*: {step: [(pos, i), …]} 또는 {step: [i, …]}."""
    ids = lambda ex: {s: [int(x[1]) if isinstance(x, (tuple, list)) else int(x) for x in v] for s, v in ex.items()}
    C, A = ids(ex_c), ids(ex_a)
    hist = lambda ex: Counter(int(i) for s in range(1, n_total_steps + 1) for i in plan[s - 1]) + Counter(i for v in ex.values() for i in v)   # 장면별 총 노출(기본+추가)
    flat = lambda ex: sorted(i for v in ex.values() for i in v)
    dup = lambda ex: sum(len(plan[s - 1]) + len(v) - len({int(i) for i in plan[s - 1]} | set(v)) for s, v in ex.items())
    base_dup = sum(len(plan[s - 1]) - len({int(i) for i in plan[s - 1]}) for s in range(1, n_total_steps + 1))
    return dict(
        n_steps=n_total_steps, base_exposures=sum(len(b) for b in plan), base_in_batch_duplicates=base_dup,
        steps_with_extras_equal=sorted(C) == sorted(A),
        batch_size_per_step_equal=all(len(C.get(s, [])) == len(A.get(s, [])) for s in set(C) | set(A)),
        extras_per_step_hist=dict(sorted(Counter(len(v) for v in C.values()).items())),
        extra_multiset_equal=flat(C) == flat(A), n_extras=len(flat(C)), n_distinct_extra_scenes=len(set(flat(C))),
        per_scene_exposure_hist_equal=hist(C) == hist(A),
        n_distinct_scenes=len(hist(C)), per_scene_exposure_hist=dict(sorted(Counter(hist(C).values()).items())),
        c_in_batch_duplicates=dup(C), a64_in_batch_duplicates=dup(A),
        c_extras_inside_base=sum(1 for s, v in C.items() for i in v if i in {int(x) for x in plan[s - 1]}),
        c_extras_repeated_in_step=sum(1 for s, v in C.items() if len(v) != len(set(v))),
        c_total_exposures=sum(len(b) for b in plan) + len(flat(C)), a64_total_exposures=sum(len(b) for b in plan) + len(flat(A)))


def _selftest():
    res = {}
    # (1) 장면이 그 step 기본 슬롯에 있으면 다른 step 으로 간다
    r = solve([[1, 2], [3, 4]], {1: 1, 2: 1}, [1, 4], seed=1, order=[1, 4])
    assert r == {1: [4], 2: [1]}, r
    res["avoid_base"] = "ok"
    # (2) 제약 해 없음 → None (조건 완화 없음)
    assert solve([[1, 2, 3], [4, 5, 6]], {1: 2}, [1, 2], seed=1, order=[1, 2]) is None
    res["infeasible_none"] = "ok"
    # (3) 교체 사슬: 장면 5 는 step 2 에만 갈 수 있고 step 2 가 먼저 차면, 7 을 step 1 로 옮기고 5 를 넣는다
    plan = [[5], [9]]
    got = None
    for sd in range(400):
        st = {}
        r = solve(plan, {1: 1, 2: 1}, [7, 5], seed=sd, order=[7, 5], stats=st)
        assert r is not None and sorted(r[1] + r[2]) == [5, 7] and 5 not in r[1] and 9 not in r[1] + r[2], r
        if st["augmentations"] > 0:
            got = sd
            break
    assert got is not None, "교체 사슬이 한 번도 걸리지 않았다"
    res["displacement_chain"] = f"ok (seed {got})"
    # (4) 큰 입력 — 무작위 계획에서 유효 해를 찾고 검사 통과
    rng = random.Random(7)
    plan = [rng.sample(range(200), 8) for _ in range(600)]
    demand = {s: rng.choice([0, 0, 1, 1, 2, 3]) for s in range(1, 601)}
    demand = {s: d for s, d in demand.items() if d}
    supply = [rng.randrange(200) for _ in range(sum(demand.values()))]
    r = solve(plan, demand, supply, seed=SEED65)
    assert r is not None and all(sorted(r[s]) == sorted(set(r[s])) and len(r[s]) == demand[s] and not (set(r[s]) & set(plan[s - 1])) for s in demand), "big case invalid"
    r2 = solve(plan, demand, supply, seed=SEED65)
    assert r == r2, "같은 시드인데 결과가 다르다"
    res["big_valid_deterministic"] = f"ok (units {len(supply)}, steps {len(demand)})"
    # (5) checks(): C 는 중복 0, 같은 슬롯을 그대로 두면(A64 식) 추가 슬롯마다 중복 1
    ex_c = {s: [(k, i) for k, i in enumerate(r[s])] for s in r}
    ex_a = {s: [(k, plan[s - 1][k % 8]) for k in range(demand[s])] for s in demand}
    c = checks(plan, ex_c, ex_a, 600)
    assert c["c_in_batch_duplicates"] == 0 and c["a64_in_batch_duplicates"] == len(supply) and c["batch_size_per_step_equal"], c
    res["checks"] = "ok"
    print("selftest", res)
    return res


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(__doc__)
