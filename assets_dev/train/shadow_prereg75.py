"""75차 사전 봉인 — 설정·규칙·판정 조건·입력 해시를 prereg75_settings.json 으로 한 번만 적는다(덮어쓰지 않는다).
B/C 판독을 하나도 보기 전에 봉인한다. 코드 해시는 스모크 뒤 정본 실행 직전 shadow_build75.py·shadow_eval75.py 의 관문이 따로 묶는다.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_prereg75.py
카드 "혈당 숫자를 가로지르는 약한 그림자의 판독 영향을 분리한다"(검토자 2026-11-29 01:46 발급).
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import shadow_pairs75 as sp

ROOT75 = HERE / "_diag" / "shadow_effect75_20261129"
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
D74 = HERE / "_diag" / "wide_lcd_resolution74_20261128"
SCALE = HERE / "_diag" / "scale_pool_20261123"


def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out = ROOT75 / "prereg75_settings.json"
    if out.exists():
        raise SystemExit(f"{out} 이 이미 있다 — 덮어쓰지 않는다.")
    sv = json.loads((ROOT75 / "survey_v3" / "survey75.json").read_text(encoding="utf-8"))["summary"]
    inputs = dict(
        wide_pool_json_72=D72 / "pool" / "wide_pool.json", wide_inputs_npz_72=D72 / "pool" / "wide_inputs.npz",
        wide_inputs74_npz=D74 / "pool" / "wide_inputs74.npz", pool74_json=D74 / "pool" / "pool74.json",
        curve_rows72_jsonl=D72 / "eval" / "curve_rows72.jsonl", curve_rows74_jsonl=D74 / "eval" / "curve_rows74.jsonl",
        human_rows72_jsonl=D72 / "eval" / "human_rows72.jsonl", human_rows74_jsonl=D74 / "eval" / "human_rows74.jsonl",
        reader74_json=D74 / "eval" / "reader74.json", reader72_json=D72 / "eval" / "reader72.json",
        RDR_B_20000=D72 / "ckpt" / "RDR_B_20000.pt", RDR_R_20000=D74 / "ckpt74" / "RDR_R_20000.pt",
        train72_json=D72 / "train72.json", train74_json=D74 / "train74.json",
        scale_pool_json=SCALE / "pool.json", scale_pool_inputs_npz=SCALE / "pool_inputs.npz", scale_pool_grays_npz=SCALE / "pool_grays.npz",
        synth_lcd_py=HERE / "synth_lcd.py", synth_panel_py=HERE / "synth_panel.py", certify_glyph_masks_py=HERE / "certify_glyph_masks.py",
        candidate_paths_smoke_py=HERE / "candidate_paths_smoke.py", train_wide_glyph_72_py=HERE / "train_wide_glyph_72.py",
        survey_v3_json=ROOT75 / "survey_v3" / "survey75.json", survey_v1_json=ROOT75 / "survey_v1_asis_streak90" / "survey75.json")
    rec = dict(
        scope="75차 사전 봉인 — 합성 그림자가 혈당 숫자 획을 지날 때(B) 와 대조 위치에 있을 때(C) 의 끝단 판독 짝 비교, 무학습",
        card="혈당 숫자를 가로지르는 약한 그림자의 판독 영향을 분리한다",
        created=time.strftime("%Y-%m-%d %H:%M:%S"), worker="GLM-5.3",
        settings=dict(
            K_DEPTH=sp.K_DEPTH, W_FRAC=sp.W_FRAC, T_FRAC=sp.T_FRAC, T_MIN=sp.T_MIN, T_MAX=sp.T_MAX, L_FRAC=sp.L_FRAC, MARGIN=sp.MARGIN,
            STEP=sp.STEP, CONTACT_MIN=sp.CONTACT_MIN, CORE_FRAC=sp.CORE_FRAC, C_ORDER=list(sp.C_ORDER), AREA_REL_TOL=sp.AREA_REL_TOL,
            MAX_ABS_TOL=sp.MAX_ABS_TOL, K_TOL=sp.K_TOL, K_HI_TOL=sp.K_HI_TOL),
        settings_text=dict(
            strength="k=0.15 곱셈 감쇠 — 최대 휘도 감쇠 15%(soft = blur(mask)×0.15, out = clip(im×(1−soft))). 잉크 극성 무관 감쇠(반전 91장도 같은 규칙) — 카드의 '휘도 감쇠' 문구 그대로",
            path="synth_lcd.add_shadow_streak 과 같은 알파 합성 경로: 회전 사각형 마스크(fillConvexPoly) → cv2.GaussianBlur(ksz=max(3,t)|1, σ=0) → 곱셈. 모서리 식만 c±u±v 로 바로잡았다",
            path_finding="기존 add_shadow_streak 의 모서리식 (cx±ux∓vy, cy±uy∓vx) 은 폭 방향이 u 의 x축 반사라 평행사변형(면적 L·w·|sin2θ|)이고 0°·90° 에서는 면적 0 — 실측 ang=90° 최대 감쇠 0.0158(1px 선 블러), 45° 0.15. 카드가 허용한 '동일한 알파 합성 경로'를 쓴다. 합성기 코드는 손대지 않는다(survey_v1_asis_streak90·streak_asis_evidence 참조)",
            width="스트릭 폭 = 워프 후 밴드 쿼드 가로변 길이(上·下변 평균) × 0.18",
            edge="경계 부드러움 한 설정: t = odd(round(0.12×밴드 너비)) 를 8~50px 로 클립",
            length="L = 0.8×밴드 세로변 길이 − t → 블러까지 합친 지지집합의 줄-수직 폭 = 밴드 높이의 0.8배(혈당 줄 안에만 있다)",
            angle="숫자 줄(밴드 쿼드)에 수직 — 길이 방향 = 밴드 법선 n, 폭 방향 = 줄 방향 e",
            center="가운데·끝자리(오른쪽 둘) 글리프 획 상자 중심 (xc, yc) 의 중점 — 숫자 줄 중심선 위, 두 숫자 사이",
            A="기존 원본(25차 스케일 풀 저장 회색 프레임 — 재렌더 SHA 동치 확인) 을 72차 저장 픽셀 범위로 256×160, 74차 와 같은 범위로 384×240 리사이즈(회색/255−0.5). 기존 저장 입력과 비트 동치",
            B="같은 원본에 봉인 기하의 그림자 → 같은 crop·리사이즈. 새 반사·블러·해상도·상자 이동 없음",
            C="B 의 soft 필드를 정수 (dx, dy) 만큼 평행 이동(마스크 픽셀 단위 동치) → 같은 합성식·같은 crop·리사이즈",
            c_search="탐색 순서 오른쪽→왼쪽(줄 방향 e 의 양·음), 아래→위(법선 n 의 양·음). 각 방향 2px 씩 늘려 지지집합(soft>0)이 유리 다각형 안에만 있고 제외 구역에 닿지 않는 첫 위치. 제외 구역 = 혈당 숫자 획 ∪ 밴드 외 요소 사각형(워프 전→프레임) 을 1px 확장"),
        eligibility=dict(
            rule="아래 E1~E9 가 전부 참인 장면만 적격. 판독값은 쓰지 않는다(기하·픽셀만). 적격 80장 미만이어도 강도·표본을 바꾸지 않고 근거만 handoff 한다",
            E1="재렌더 회색 SHA = 72차 저장, 밴드 상자 = 스케일 풀 gt_box_orig, 넓은 범위 = 72차 저장 range, 라벨 = 저장 값(72차·스케일 풀)",
            E2="획 온전성 — 재렌더 혈당 획 픽셀 집합 = 스케일 풀 저장 획 좌표, 72차 label_valid·last_digit_ok 참",
            E3="B 기하 정의 가능(글리프 2개 이상·오른쪽 둘 중심 구분)",
            E4="B 지지집합이 전부 유리(LCD) 다각형 안",
            E5="B 핵(soft ≥ 0.075) 안에 가운데·끝자리 글리프 중 하나의 획 픽셀 8px 이상(획 교차 확인). 둘 다 8px 이상이면 'both', 하나만이면 'one' 층",
            E6="B 지지집합이 밴드 외 요소 사각형과 겹치지 않음(B–C 차이가 혈당 획 접촉뿐이도록)",
            E7="C 위치 있음(유리 안·제외 구역 비접촉)",
            E8="면적·강도 동치 — |Σsoft_C−Σsoft_B|/Σsoft_B ≤ 1e-6, |max_C−max_B| ≤ 1e-7. B·C 원본 픽셀 변화가 각 지지집합 안, 256·384 크롭 변화가 리사이즈한 지지집합(1px 확장) 안",
            E9="최대 감쇠 — 0.15−1e-4 ≤ max(soft_B)=max(soft_C) ≤ 0.15+1e-6"),
        readers=dict(
            B20K_256=dict(ckpt="72차 RDR_B_20000.pt", input="256×160", read="한 장씩 직렬 forward·greedy·ctc_conf(candidate_paths_smoke.set_deterministic) — eval_wide_res74.read 와 같은 경로"),
            R20K_384=dict(ckpt="74차 RDR_R_20000.pt", input="384×240", read="같은 경로"),
            a_equivalence="정본 전 스모크와 정본 관문에서 A 의 256 입력 = 72차 저장 크롭(비트), 384 입력 = 74차 저장 크롭(비트), A 판독문 = 저장 행(curve_rows72 B/20000/val280·curve_rows74 R_20000/val280) 과 동치, conf 차이 ≤ 1e-6. 어긋나면 평가를 시작하지 않고 handoff"),
        outcomes=dict(
            exact="판독문 = 값", wrong_same="오답·자릿수 같음", wrong_short="오답·짧음(첫/끝자리 누락 포함)", wrong_long="오답·김",
            blank="빈 판독", wrong_confident="오답 확신 — 빈 판독이 아니고 값과 다르며 candidate_paths_smoke.classify_v2(점수·면적은 통과로 고정) 로 confirmed(숫자·10~600·conf ≥ 0.85)"),
        analysis=dict(
            unit="적격 장면마다 (A,B,C) 짝. 체크포인트마다 따로 집계한다",
            primary="A 가 정답인 장면만 — B 로 깨진 수(A exact→B not exact) 대 C 로 깨진 수. 같은 사진 짝: d_BC=#(B 오답·C 정답), d_CB=#(C 오답·B 정답), 정확 McNemar(이항 검정, two-sided, p=min(1, 2·Σ_{k≤min} C(n,k)·0.5^n))",
            judgment=dict(J1="깨진 수 B > C", J2="d_BC > d_CB 이고 McNemar p < 0.05",
                          supported="J1∧J2 — B 특이 정답 순감이 같은 사진 짝 차이로 지지됨", direction_only="J1∧¬J2 — 방향만, 짝 차이 미유의",
                          not_supported="¬J1 — 지지되지 않음", insensitive="max(판독문 바뀐 장면 수 B, C)=0 — 두 위치 모두 판독 불변"),
            secondary="전체 적격 장면의 A→B·A→C 전이(정답 유지·상실·획득, 같은/짧은/긴 자릿수 오독 신규, 빈 출력 신규, 오답 확신 신규)·B 대 C 짝·판독문 변경 수·|Δconf|",
            strata="접촉 both/one·C 위치 right/left/below/above·반전·자릿수 2/3 — 기술 통계(같은 짝 계수와 p)",
            not_claimed=["실촬 194 의 오독 원인을 입증하지 않는다 — 합성 그림자의 민감도 측정이다",
                         "합성 그림자의 재현 한계: 모양·위치·강도가 봉인 규칙 하나(세로 스트릭·숫자 사이·15%·18%)이고 실촬의 그림자와 같지 않다",
                         "보호 합성 280 은 학습에 쓰이지 않은 같은 합성기의 장면이다 — 실촬 분포가 아니다",
                         "단일 시드 체크포인트 두 개(72차 B20K·74차 R20K)의 고정 리더다"]),
        panels=dict(rule="정량 선정 최대 6장, GLM 은 열지 않는다. ①B 특이 상실(A 정답·B 오답·C 정답, 어느 체크포인트) ②C 특이 상실(A 정답·C 오답·B 정답) ③B 새 오답 확신·빈 출력 ④없으면 획 접촉 픽셀이 큰 순. 같은 층 안은 i 오름차순. 한 판에 두 체크포인트의 A/B/C 같은 크기·획/그림자 겹침 표시",
                    checks="PNG 왕복·붙임 픽셀 = 입력 텐서·A/B/C 타일 동일 크기·표시 픽셀 수·테두리 자동 검사만"),
        real_194_211="실촬 194·211 은 기존 저장 행(사람 넓은 크롭·C 크롭)과 원본 사진 복사(비트 동치)만 별도 폴더에 남긴다 — 픽셀 변경 0, 합성 짝 집계와 섞지 않는다",
        survey_basis=dict(note="봉인 전 기하 조사(survey_v3, 추론 0): 후보 기하격자별 적격 수. 길이 0.8 은 B 가 주변 요소에 닿는 장면이 1장뿐인 가장 긴 값",
                          per_config={k: dict(l_frac=v["l_frac"], t_frac=v["t_frac"], b_in_glass=v["b_in_glass"], contact_both=v["b_contact_both"], contact_any=v["b_contact_any"],
                                              b_overlap_rect_scenes=v["b_overlap_rect_scenes"], c_found=v["c_found"], eligible_both=v["eligible"]) for k, v in sv["per_config"].items()},
                          inverted=sv["inverted"], digit_n=sv["digit_n"], streak_asis_evidence=sv["streak_asis_evidence"]),
        inputs={k: dict(path=str(p.relative_to(HERE)).replace("\\", "/"), sha256=sha_file(p)) for k, p in inputs.items()},
        environment=dict(python=platform.python_version(), cv2=cv2.__version__, numpy=np.__version__))
    ROOT75.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("sealed", out.name, sha_file(out)[:16], "| eligible_both(L08) =", sv["per_config"]["L08"]["eligible"], "| inputs", len(rec["inputs"]))


if __name__ == "__main__":
    main()
