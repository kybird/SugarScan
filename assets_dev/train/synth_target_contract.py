"""합성 장면 타깃 규약 — 양성·거절·불명의 판정 규칙 (2026-11-22).

카드 "합성 장면의 타깃과 숫자 획 근거를 정의한다". 규약의 정본 문서는
docs/reports/synth-target-contract-20261122.md. 이 모듈은 그 규칙을 검사한다:

R1 numeric  — glucose 장면·사람 봉인 전사(또는 인증 렌더)가 원값과 일치·
              읽기 가능·완전 숫자 라벨. 크롭/텐서 해시 사슬 존재.
R2 blank    — 숫자열이 없다는 눈검 근거 + 비양성 장면(content_kind 가
              glucose 가 아님)에서만. CODE/특수표시/불명 크롭은 blank 금지.
R3 ignore   — 부분 잘림으로 원값 불명·게이트 미도달·근접 중복·보류.
              unknown 은 blank 가 아니다(라벨 null).
R4 content_kind 가 glucose 가 아니면(code·special·off_lcd·no_device·
              unknown) numeric 금지. CODE 의 검출 음성은 전체 프레임 문맥
              근거로만 단다.
R5 특수표시(HI/LO/888/Er/000/12H)는 content_kind=special — numeric 금지.
R6 단위 스코프 — numeric 라벨은 정수 숫자 문자열이고 mg/dL 범위(10..600).
              소수(mmol)·비ASCII 표기는 numeric 이 될 수 없다.
R7 타깃의 근거는 사람 봉인 전사 또는 인증 렌더만 — 모델 전사로 타깃을
              확정하지 않는다.
R8 scene_group_id 는 train/val 을 넘지 않는다(export_gen9_reader_targets).

기존 검증(synth_integrity._target_checks·certified_reader_inputs.
load_bound_reader_set)이 이미 강제하는 것 위에, 이 모듈은 R2의 glucose
금지·R6 범위·R7 근거 허용목록·R8 을 추가로 검사한다.
"""
import re

from synth_integrity import _target_checks

HUMAN_METHODS = {
    "sealed_individual_gen9_crop_review_v1",
    "sealed_layer_transcription_v2",
}
RENDER_METHODS = {
    "certified_render_source",          # 렌더 원값 직결(전사 불요) — far/controlled 계열
    "sealed_far_pair_transcription_v1",
    "same_plan_full_frame_context_review",  # dcontext — 같은 플랜 전체 프레임 사람 눈검
}
ALLOWED_METHODS = HUMAN_METHODS | RENDER_METHODS
GLUCOSE_RANGE = (10, 600)


def contract_errors(row):
    """한 행에 대한 규약 위반 목록. 빈 리스트면 통과."""
    errors = []
    _target_checks(row, errors)
    if errors or row.get("target_schema_version") != 2:
        return errors
    kind = row["reader_target_kind"]
    content = row["content_kind"]
    ev = row["target_evidence"]

    if kind == "blank" and content == "glucose":
        errors.append(f"{row['id']}: blank requires non-glucose content "
                      "(glucose 불명은 ignore)")
    if kind == "numeric":
        if content != "glucose":
            errors.append(f"{row['id']}: numeric requires content_kind=glucose")
        label = row["reader_label"]
        if label.isdigit() and not (GLUCOSE_RANGE[0] <= int(label) <= GLUCOSE_RANGE[1]):
            errors.append(f"{row['id']}: numeric label outside mg/dL scope 10..600")
        for link in ("crop_sha256", "tensor_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", str(ev.get(link, ""))):
                errors.append(f"{row['id']}: numeric target missing {link} chain")
    if ev.get("method") not in ALLOWED_METHODS:
        errors.append(f"{row['id']}: target evidence method not allowed "
                      "(모델 전사로 타깃 확정 금지)")
    if row.get("legibility") == "unknown" and kind == "numeric":
        errors.append(f"{row['id']}: unknown legibility cannot be numeric")
    return errors


def validate_rows(rows):
    """행 목록 전체 검사 — 개별 오류에 R8 분할 교차를 더해 돌려준다."""
    errors = []
    for row in rows:
        errors.extend(contract_errors(row))
    seen = {}
    for row in rows:
        group, split = row.get("scene_group_id"), row.get("split")
        if group is None:
            continue
        if seen.setdefault(group, split) != split:
            errors.append(f"{row['id']}: scene group {group} crosses splits")
    return errors
