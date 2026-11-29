"""77차 사전 봉인 — 설정·규칙·판정 조건·입력 해시를 prereg77_settings.json 으로 한 번만 적는다(덮어쓰지 않는다).
전 위치 C 탐색을 돌리기 전(판독은 더 나중에 n≥60 일 때만) 봉인한다. 76차(prereg76_settings.json)의 설정·규칙을 그대로 가져오고
바뀌는 것은 C 위치 탐색(4방향 → 정수 이동 전체·고정 순서 선택)과 그 검증뿐이다.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_prereg77.py
카드 "같은 그림자 대조를 놓을 수 있는 모든 위치를 탐색한다"(검토자 2026-11-29 03:32:08 발급).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import shadow_fullplacement77 as f

ROOT77 = HERE / "_diag" / "shadow_fullplacement77_20261129"
ROOT76 = HERE / "_diag" / "shadow_profile76_20261129"


def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out = ROOT77 / "prereg77_settings.json"
    if out.exists():
        raise SystemExit(f"{out} 이 이미 있다 — 덮어쓰지 않는다.")
    pre76 = json.loads((ROOT76 / "prereg76_settings.json").read_text(encoding="utf-8"))
    inputs = {k: HERE / v["path"] for k, v in pre76["inputs"].items()}
    inputs.update(dict(prereg76_settings=ROOT76 / "prereg76_settings.json", prereg76_seal=ROOT76 / "prereg76_seal.json", pairs76_json=ROOT76 / "pairs76.json",
                       pairs76_npz=ROOT76 / "pairs76.npz", cspace76_json=ROOT76 / "cspace76.json"))
    rec = dict(
        scope="77차 사전 봉인 — 76차 그림자 프로파일(최대 감쇠 8%·폭 밴드 너비 36%)·대상 장면 고정, C 위치 탐색 누락만 해소(정수 이동 전체 탐색), 무학습",
        card="같은 그림자 대조를 놓을 수 있는 모든 위치를 탐색한다",
        created=time.strftime("%Y-%m-%d %H:%M:%S"), worker="GLM-5.3", readings_seen_before_seal="없음",
        settings=f.SETTINGS,
        settings_text=dict(
            unchanged_vs_76="그림자 프로파일(K_DEPTH 0.08·W_FRAC 0.36)·길이·커널·숫자 줄 수직·B 대상 위치·원본·크롭·분리·문턱·생성기 — 76차 와 같다",
            changed="C 위치 탐색만: 76차 E7(C 자리 없음) 254장에 대해 4방향 직선 탐색 대신 정수 이동 전체를 본다"),
        placement=dict(
            scope="76차 적격 22장은 기존 C 위치 그대로(다시 계산해 76차 기록과 같은지 확인). 76차 E7 254장만 전 위치 탐색. 76차 E7b 3장·E6 단독 1장은 대상 밖(기록 그대로)",
            admissible="정수 이동 (dx, dy) 에서 원래 B 알파(soft 필드)의 지지집합(soft>0) 전체가 ①유리 다각형 안 ②같은 넓은 크롭 픽셀 범위 안(잘리지 않음) ③제외 구역(혈당 획 ∪ 밴드 외 요소 사각형, 1px 확장)과 겹치지 않음 — 셋 다 만족",
            selection="고정 순서 (dx²+dy², dy, dx) 최솟값 — 최초 적격 C",
            fast_search="FFT 상관로 위반 픽셀 수가 0 인 이동 전체를 한 번에 구한다(프레임 밖은 위반으로 센다, 지지집합 상자가 프레임 안에 머무는 이동만). 최종 C 는 직접 픽셀 검사를 거친다",
            direct_check="선택 이동의 지지집합이 유리·크롭 안, 제외 구역 비접촉, 면적 상대 차이 ≤ 1e-6, 최대 감쇠 차이 ≤ 1e-7, 지지집합 픽셀 수 일치, 원본·256·384 크롭의 픽셀 변화가 지지집합 안(76차 E8), 최대 감쇠 0.08−1e-4~0.08+1e-6(76차 E9)",
            exhaustive_check="대표 장면(적격 이동이 있는 장면 중 i 오름차순 3장·없는 장면 중 i 오름차순 3장)에서 FFT 를 쓰지 않는 독립 전수 탐색과 적격 이동 집합이 정확히 같아야 한다 — 다르면 관문 실패로 판독하지 않고 handoff",
            eligibility="전 위치 탐색 장면의 적격 = C 있음∧직접 검사 통과∧B 지지집합이 유리 안(E4)∧획 접촉 8px 이상(E5)∧B 가 주변 요소와 겹치지 않음(E6)∧재현·획·원본 동치(E1·E2). cspace76 의 40장은 기하 후보 수일 뿐이고 사전 검증을 통과한 실제 n 만 보고한다"),
        branch=dict(rule="n = 76차 적격 22 + 전 위치 탐색으로 새로 적격이 된 장면. n<60 이면 판독 없이 탐색 근거만 handoff 하고 종료. n≥60 이면 판독한다",
                    n_lt_60="판독·학습·수치 결론 없음 — 대조 조건·표본을 추가로 바꾸지 않는다",
                    n_ge_60="76차 와 같은 스모크(A 입력 비트 동치·A 판독문 저장 행 동치), 72차 B20K 256×160·74차 R20K 384×240 으로 A/B/C 를 한 번만 판독"),
        readers=pre76["readers"], outcomes=pre76["outcomes"],
        analysis=dict(primary=pre76["analysis"]["primary"], judgment=pre76["analysis"]["judgment"], secondary=pre76["analysis"]["secondary"], strata=pre76["analysis"]["strata"],
                      auxiliary_tables="76차 기존 22장과 전 위치 탐색으로 추가된 적격을 보조 표에 따로(같은 짝 계수). 75차 사전 판정 조건(J1∧J2)을 유지한다",
                      not_claimed=pre76["analysis"]["not_claimed"]),
        panels=dict(rule="자동 생성 최대 6장, GLM 은 열지 않는다. n≥60: 75차 와 같은 ①B 특이 상실 ②C 특이 상실 ③B 새 오답 확신·빈 출력 순, 그 다음 ④전 위치 탐색으로 새로 생긴 C 중 이동 거리(제곱거리)가 큰 순. n<60: ④새 C 3장(거리 큰 순) + 적격 이동이 없는 대표 장면 2장 + 76차 유지 1장. 한 판 = 75차 꼴(A|B|C 256 3배·384 2배, 획 빨강·지지집합 청록) + C 이동 (dx, dy)",
                    checks="PNG 왕복·붙임 픽셀 = 입력 텐서·타일 동일 크기·표시 픽셀 수 자동 검사만"),
        inputs={k: dict(path=str(p.relative_to(HERE)).replace("\\", "/"), sha256=sha_file(p)) for k, p in inputs.items()})
    ROOT77.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("sealed", out.name, sha_file(out)[:16], "| settings", rec["settings"]["K_DEPTH"], rec["settings"]["W_FRAC"], "| inputs", len(rec["inputs"]))


if __name__ == "__main__":
    main()
