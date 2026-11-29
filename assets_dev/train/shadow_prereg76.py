"""76차 사전 봉인 — 설정·규칙·판정 조건·입력 해시를 prereg76_settings.json 으로 한 번만 적는다(덮어쓰지 않는다).
판독을 하나도 보기 전에 봉인한다. 75차(prereg75_settings.json + 수정록 1)의 규칙을 그대로 가져오고 바꾸는 것은 그림자 프로파일(최대 감쇠 8%·폭 36%)과
카드 문구로 명시된 E7b(C 의 전체 효과가 크롭·LCD 안)·n<60 분기·75차 적격군과의 교집합 표·판 선정(194 실제 입력 대 합성)뿐이다.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_prereg76.py
카드 "실촬에 가까운 넓고 옅은 그림자의 판독 영향을 확인한다"(검토자 2026-11-29 03:06:57 발급).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import shadow_profile76 as s76

ROOT76 = HERE / "_diag" / "shadow_profile76_20261129"
ROOT75 = HERE / "_diag" / "shadow_effect75_20261129"


def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out = ROOT76 / "prereg76_settings.json"
    if out.exists():
        raise SystemExit(f"{out} 이 이미 있다 — 덮어쓰지 않는다.")
    settings = s76.bind()
    pre75 = json.loads((ROOT75 / "prereg75_settings.json").read_text(encoding="utf-8"))
    am75 = json.loads((ROOT75 / "prereg75_amend1.json").read_text(encoding="utf-8"))
    real75 = json.loads((ROOT75 / "real194_211" / "real_cases75.json").read_text(encoding="utf-8"))
    r194 = next(r for r in real75["rows"] if r["gt"] == "194")
    inputs = {k: HERE / v["path"] for k, v in pre75["inputs"].items()}     # 75차 와 같은 입력(해시 그대로) + 75차 정본
    inputs.update(dict(
        pairs75_json=ROOT75 / "pairs75.json", pairs75_npz=ROOT75 / "pairs75.npz", eval75_json=ROOT75 / "eval75.json",
        real_cases75_json=ROOT75 / "real194_211" / "real_cases75.json", prereg75_settings=ROOT75 / "prereg75_settings.json", prereg75_amend1=ROOT75 / "prereg75_amend1.json",
        **{f"real194_{k}": ROOT75 / "real194_211" / r194["reader_inputs"][k]["png"] for k in ("256", "384")}))
    inp_rec = {k: dict(path=str(p.relative_to(HERE)).replace("\\", "/"), sha256=sha_file(p)) for k, p in inputs.items()}
    rec = dict(
        scope="76차 사전 봉인 — 넓고 옅은 합성 그림자(최대 감쇠 8%·폭 밴드 너비 36%, 한 프로파일)가 숫자 획을 지날 때(B) 와 대조 위치에 있을 때(C) 의 끝단 판독 짝 비교, 무학습",
        card="실촬에 가까운 넓고 옅은 그림자의 판독 영향을 확인한다",
        created=time.strftime("%Y-%m-%d %H:%M:%S"), worker="GLM-5.3", readings_seen_before_seal="없음 — shadow_eval76.py 는 아직 한 번도 돌지 않았다",
        settings=settings,
        settings_text=dict(
            changed_vs_75="K_DEPTH 0.15→0.08(최대 휘도 감쇠 8%)·W_FRAC 0.18→0.36(폭 밴드 너비 36%) — 함께 바꾸는 한 프로파일, 각 수치 효과를 따로 결론 내리지 않는다",
            fixed_vs_75="길이(0.8×밴드 높이−커널)·경계 함수/커널(밴드 너비 12%, 8~50px 클립·홀수, GaussianBlur σ=0)·숫자 줄에 수직·B 대상 위치(가운데~끝자리 글리프 중심의 중점)·C 정수 픽셀 평행 이동·C 탐색 순서(아래→위→오른쪽→왼쪽)·C 탐색 조건(유리 안·제외 구역 비접촉·핵이 크롭 안) — 75차 수정록 1 까지 포함해 그대로",
            engine="shadow_pairs75.py(75차 기록 해시와 같아야 한다)의 rect_soft·지지집합 검증을 그대로 쓰고 shadow_profile76.bind() 로 엔진 전역 K_DEPTH·W_FRAC 만 바꾼다. synth_lcd.py·synth_panel.py 기본 구현·설정 변경 0",
            why_8_36="75차 고정 배경 프로파일에서 실촬 194 저장 입력의 배경(열별 95백분위수)이 밴드 안쪽 0.421~0.786 구간에서 중앙값 대비 −7.7%(384 −8.0%) — 폭은 밴드 안쪽 126px 중 46px(36.5%)"),
        eligibility=dict(
            rule="75차 E1~E9 와 같고 E7b 를 카드 문구 그대로 명시한다. 적격 n<60 이면 판독·학습·수치 결론 없이 제외 사유와 근거 판 최대 6장만 handoff. n≥60 이면 판독한다",
            E1="재렌더 회색 SHA = 72차 저장, 밴드 상자 = 스케일 풀 gt_box_orig, 넓은 범위 = 72차 저장 range, 라벨 = 저장 값",
            E2="획 온전성 — 재렌더 혈당 획 픽셀 집합 = 스케일 풀 저장 획 좌표, 72차 label_valid·last_digit_ok 참",
            E3="B 기하 정의 가능", E4="B 지지집합이 전부 유리 안",
            E5="B 핵(soft ≥ 0.04) 안에 가운데·끝자리 글리프 중 하나의 획 픽셀 8px 이상(both/one 층)",
            E6="B 지지집합이 밴드 외 요소 사각형과 겹치지 않음",
            E7="C 위치 있음(75차 수정록 1 탐색 그대로: 유리 안·제외 구역 비접촉·핵이 크롭 안)",
            E7b="카드 문구 'C 는 전체 효과가 같은 넓은 크롭과 LCD 안에 남고' — C 지지집합(soft>0) 전체가 크롭 범위·유리 안. 탐색·순서는 바꾸지 않고 적격 조건으로만 둔다(75차 규칙으로도 따로 센다: eligible_75_rule)",
            E8="면적·강도 동치(|ΔΣ|/Σ ≤ 1e-6, |Δmax| ≤ 1e-7), 원본·256·384 크롭의 픽셀 변화가 지지집합 안",
            E9="최대 감쇠 0.08−1e-4 ≤ max ≤ 0.08+1e-6"),
        readers=dict(pre75["readers"], a_equivalence=pre75["readers"]["a_equivalence"]),
        outcomes=pre75["outcomes"],
        analysis=dict(
            unit="적격 장면마다 (A,B,C) 짝. 체크포인트(B20K 256·R20K 384)마다 따로",
            branch_n_lt_60="판독·학습·수치 결론 없이 제외 사유와 근거 판 ≤6 장만 handoff",
            primary=pre75["analysis"]["primary"], judgment=pre75["analysis"]["judgment"], secondary=pre75["analysis"]["secondary"],
            strata=pre75["analysis"]["strata"],
            intersection_with_75="이번 적격군과 75차 적격군의 교집합은 별도 표에만 남긴다(교집합 장면의 75차·76차 결과를 나란히) — 합성 결과를 실촬 194 의 인과 증거로 쓰지 않는다",
            no_post_selection="비교는 고정된 실제 획 접촉 수나 결과 뒤 선별을 바꾸지 않는다",
            not_claimed=pre75["analysis"]["not_claimed"] + ["8% 와 36% 는 함께 바꾼 한 프로파일이다 — 각 수치의 효과를 따로 결론 내리지 않는다",
                                                            "손실이 관찰돼도 실촬 재현 승인을 스스로 하지 않는다·75차 와 같은 결론이나 낮은 표본은 이 밤에 프로파일을 더 튜닝할 이유로 쓰지 않는다"]),
        panels=dict(rule="자동 선정 최대 6장, GLM 은 열지 않는다. 한 판 = 실촬 194 저장 입력 뷰(75차 real194_211/*_input256.png·*_input384.png 그대로) + 대표 합성 장면의 A|B|C(256 3배·384 2배, 획 빨강·그림자 지지집합 청록). "
                         "대표 장면: n≥60 이면 75차 와 같은 ①B 특이 상실 ②C 특이 상실 ③B 새 오답 확신·빈 출력 순, 그다음 ④유사도. n<60 이면 ④만. "
                         "④유사도 = 적격 장면 중 194 와 극성(밝은 배경)·자릿수(3)가 같은 것 가운데 A 입력 밴드 행의 95백분위수가 194 의 147 에 가장 가까운 순(같으면 i 오름차순)",
                    checks="PNG 왕복·붙임 픽셀 = 입력 텐서·194 타일 = 75차 저장 뷰(비트)·타일 동일 크기·표시 픽셀 수 자동 검사만"),
        real_194_211="75차 봉인 입력·저장 행만 참고(real194_211/). 실촬 픽셀 변형·새 추론·학습·검출기 재실행 0",
        inputs=inp_rec, inputs_same_as_75=all(inp_rec[k]["sha256"] == v["sha256"] for k, v in pre75["inputs"].items()))
    ROOT76.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("sealed", out.name, sha_file(out)[:16], "| settings", settings["K_DEPTH"], settings["W_FRAC"], "| inputs", len(rec["inputs"]), "| same_as_75", rec["inputs_same_as_75"])


if __name__ == "__main__":
    main()
