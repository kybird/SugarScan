"""78차 사전 봉인 — 효과·적격 규칙·판정 조건·입력·생성자 해시를 prereg78_settings.json 으로 한 번만 적는다(덮어쓰지 않는다).
짝 생성(판독 없음) 전에 봉인한다. 76·77차(그림자)와 섞지 않는다.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u aux_rows78_prereg.py
카드 "작은 날짜와 시간 글자가 넓은 LCD 판독을 방해하는지 분리한다"(검토자 2026-11-29 03:53:26 발급).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import aux_rows78 as ax
import aux_rows78_build as b78
import confuse_axis_38 as c38

ROOT78 = HERE / "_diag" / "wide_aux_rows78_20261129"
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"


def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out = ROOT78 / "prereg78_settings.json"
    if out.exists():
        raise SystemExit(f"{out} 이 이미 있다 — 덮어쓰지 않는다.")
    pre75 = json.loads((HERE / "_diag" / "shadow_effect75_20261129" / "prereg75_settings.json").read_text(encoding="utf-8"))
    inputs = {k: HERE / v["path"] for k, v in pre75["inputs"].items()
              if k in ("wide_pool_json_72", "wide_inputs_npz_72", "curve_rows72_jsonl", "RDR_B_20000", "train72_json", "synth_panel_py", "synth_lcd_py", "certify_glyph_masks_py", "candidate_paths_smoke_py", "train_wide_glyph_72_py")}
    inputs["confuse_axis_38_py"] = HERE / "confuse_axis_38.py"
    inputs["device_scene_py"] = HERE / "device_scene.py"
    gen = {k: sha_file(HERE / k) for k in ("synth_panel.py", "synth_lcd.py", "confuse_axis_38.py", "device_scene.py", "certify_glyph_masks.py")}
    pool72 = json.loads((D72 / "pool" / "wide_pool.json").read_text(encoding="utf-8"))
    assert gen["synth_panel.py"] == pool72["hash_bindings"]["synth_panel_sha256"], "생성자 synth_panel.py 가 72차 와 다르다"
    assert gen["certify_glyph_masks.py"] == pool72["hash_bindings"]["certify_glyph_masks_sha256"], "certify_glyph_masks.py 가 72차 와 다르다"
    rec = dict(
        scope="78차 사전 봉인 — 넓은 LCD 리더(72차 B20K 256×160, 무학습 고정)의 오독 중 작은 날짜·시간 숫자 글자 형태의 몫: A(원래 숫자) 대 B(같은 잉크 상자의 빗금) 짝 비교",
        card="작은 날짜와 시간 글자가 넓은 LCD 판독을 방해하는지 분리한다",
        created=time.strftime("%Y-%m-%d %H:%M:%S"), worker="GLM-5.3", readings_seen_before_seal="없음 — 판독은 짝 생성·봉인 뒤 n≥60 일 때만 한 번",
        live_settings=dict(SPREAD_LCD=b78.SPREAD_LCD, SPREAD_FRAME=b78.SPREAD_FRAME, SPREAD_CROP=b78.SPREAD_CROP, VIS_MIN_FRAC=b78.VIS_MIN_FRAC, VIS_MIN_PX=b78.VIS_MIN_PX, OVERLAP_MARGIN=b78.OVERLAP_MARGIN,
                           row_keys=list(ax.ROW_KEYS), row_text_patterns=[p.pattern for p in ax.ROW_TEXT_RES]),
        generator_hashes=gen, generator_note="기본 생성자·synth_lcd·confuse_axis_38·device_scene·certify_glyph_masks 변경 0 — 실험 코드(aux_rows78.py)에서 synth_panel._lcd_text·device_scene.compose 두 함수만 감싼다(생성기의 confuse 옵션은 쓰지 않는다: 켜면 반사 기준색이 몸체색으로 바뀌어 줄 바깥 픽셀이 달라진다)",
        effect=dict(
            A="원래 렌더(72차 저장 회색 프레임·저장 256×160 입력과 비트 동치)", B="같은 시드·옵션으로 다시 그리되 시간·날짜 보조 줄만 38차 confuse_axis_38.row_pattern(45° 빗금, 같은 잉크값·같은 잉크 상자, 잉크 면적 ±5%) 으로 교체. 계측은 aux_probe. 난수 소비 불변",
            row_rule="이름에 time/date(38차 ROW_KEYS) 이거나 텍스트가 시각(hh:mm, hh mm)·날짜(m-d, m.d) 패턴인 보조 글자. AM/PM 글자만 있는 줄·단위·MEM·CODE·혈당 표시는 건드리지 않는다",
            untouched="CODE·단위·MEM·혈당 표시·글루코스 표시·다른 보조 글자 변경 0",
            affected_region="LCD 캔버스: 줄 잉크 상자 +3px(광학 블러 5×5 반경 2 + 반올림 1) → 몸체 합성(ox,oy)·긴변 896 리사이즈(INTER_AREA) 뒤 유리 단사변환으로 프레임 다각형 +3px(INTER_AREA 반올림 + 선형 워프 2회) → 256 입력 리사이즈 +1px. 각 단계에서 A/B 차이 픽셀이 그 안에만 있는지 직접 검증",
            ink_report="원문 숫자 잉크 픽셀 수(aux_probe) 대 빗금 잉크 픽셀 수(row_pattern drawn_px), 프레임 영역 안 원문/빗금의 평균·최소·최대 명암"),
        eligibility=dict(
            rule="아래를 전부 만족하는 장면만 적격. 판독값은 쓰지 않는다",
            E1="A 회색 SHA = 72차 저장·A 256 입력 = 저장 크롭(비트) — 전 장면 관문", E2="A/B 불변 — 밴드 쿼드·값·획 평면·요소 사각형·유리 쿼드·캔버스 크기 같음(전 장면 관문)",
            E0="시간·날짜 줄이 1개 이상 있음", E3="LCD 캔버스에서 A/B 차이가 잉크 상자+3px 안(반사 기준 픽셀이 줄 위에 놓여 반사 패치 톤이 달라지는 장면은 여기서 빠진다)",
            E4="프레임에서 차이가 영향 범위(다각형+3px) 안", E5="256 입력에서 차이가 영역 리사이즈+1px 안",
            E6="줄이 실제 리더 입력에 보인다 — 영향 영역의 50% 이상이 크롭 안이고 입력에서 20px 이상 바뀜",
            E7="영향 영역(+2px)이 혈당 획 픽셀·밴드 쿼드·다른 요소 사각형·다른 보조 글자(단위·MEM·AM/PM 등)와 겹치지 않음"),
        branch=dict(rule="n<60 또는 입력/획 동치 관문 미충족 → 진단·근거 판만 handoff. n≥60 → 72차 B20K 하나로 A/B 를 한 번만 판독"),
        reading=dict(model="72차 RDR_B_20000.pt(256×160), 한 장씩 직렬 forward·greedy·ctc_conf — eval_wide_glyph_72.read_wide 와 같은 경로", a_equivalence="A 판독문·확신 = 저장 행(curve_rows72 B/20000/val280) 과 동치(conf 차이 ≤ 1e-6). 어긋나면 집계하지 않는다"),
        outcomes=dict(exact="판독문 = 값", wrong="비어 있지 않고 값과 다름(자릿수 같음/짧음/김)", blank="빈 판독",
                      wrong_confident="높은 확신 오독 — 값과 다른 비어 있지 않은 판독이 classify_v2 로 confirmed(숫자·10~600·conf ≥ 0.85)"),
        analysis=dict(
            primary="gains = A 오답→B 정답, losses = A 정답→B 오답(빈 출력 포함). 판정: gains > losses 이고 gains/losses 의 McNemar exact(이항 검정 two-sided, p=min(1, 2·Σ_{k≤min} C(n,k)·0.5^n)) p<0.05 인 경우에만 '이 합성 조건에서 글자 형태 혼동 지지'. 아니면 '지지되지 않음'(gains>losses 이지만 p≥0.05 면 '방향만')",
            transitions="A오답→B정답·A정답→B오답·양쪽 오답(판독문 변경 수)·빈 출력(A·B·신규·해소)·높은 확신 오독(A·B·신규·해소)·자릿수 유형·|Δconf|",
            auxiliary_match="보조 지표: 오독문이 그 장면의 날짜·시간 줄 실제 숫자(모든 줄의 숫자를 이어 붙인 문자열)와 연속 2자리 이상 부분 문자열을 공유하는 비율 — A 오독 중 비율과 B 오독 중 비율을 나란히(B 에는 줄 숫자가 없으므로 B 의 일치는 우연). 우연 일치를 차단할 수 없는 보조 지표임을 명시",
            position_height="날짜·시간 줄 위치(밴드 중심 기준, 혈당 글자 높이·밴드 너비 단위; 위/아래·좌/우)와 글자 높이 비율(줄 글자 높이/혈당 글자 높이, 256 입력 기준) 분포",
            strata="줄 종류(시각만/날짜만/둘 다)·위치(위/아래)·반전·자릿수·프로파일",
            not_claimed=["빗금 교체라 획 면적·국소 대비가 달라질 수 있다 — 실촬 인과나 제품 채택으로 확대하지 않는다", "합성 보호 장면(합성기)이며 단일 고정 리더(B20K)다", "보조 숫자 일치 지표는 우연 일치를 차단할 수 없다", "76·77차 그림자 효과는 미결로 닫혔고 여기에 섞이지 않는다"]),
        panels=dict(rule="자동 선정 최대 6장, GLM 은 열지 않는다: 정답 획득(A 오답→B 정답) 2장·정답 상실(A 정답→B 오답) 2장·양쪽 오답(판독문 변경) 1장·관문 제외 1장(제외 사유 순서 E3→E7→E6, i 오름차순). 각 범주는 i 오름차순. n<60 이면 관문 제외 3장+적격 3장",
                    layout="머리글(A/B B20K 판독문·확신도·값·줄 텍스트) → 256 입력 A|B 3배(빨강 테두리 = 혈당 획, 청록 테두리 = 영향 영역) → 원본 프레임의 줄 영역 A|B 3배"),
        inputs={k: dict(path=str(p.relative_to(HERE)).replace("\\", "/"), sha256=sha_file(p)) for k, p in inputs.items()})
    ROOT78.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("sealed", out.name, sha_file(out)[:16], "| inputs", len(rec["inputs"]), "| generator", {k: v[:8] for k, v in gen.items()})


if __name__ == "__main__":
    main()
