# 합성 장면 타깃 규약 — 양성·거절·불명 (2026-11-22)

카드 "합성 장면의 타깃과 숫자 획 근거를 정의한다"(마일스톤: 합성 학습으로
실촬 혈당값 판독을 재설계한다)의 산출물이다. **장면 문맥과 실제 크롭이
지지하는 타깃을 연결하는 규약**이다. 구현 검증자는
`assets_dev/train/synth_target_contract.py`(단위 테스트
`test_synth_target_contract.py`, 13건 전부 통과)이고, 저장·로더 검사는
기존 `certified_reader_inputs.load_bound_reader_set`·
`export_gen9_reader_targets` 의 불변식을 그대로 밟는다.

타깃 스키마는 이미 동결된 v2(`bound_targets_v2.jsonl`)다: `id`·
`scene_group_id`·`split`·`content_kind`·`detector_target`(positive·negative·
ignore)·`reader_target_kind`(numeric·blank·ignore)·`reader_label`·
`legibility`·`actual_pred_box`·`target_evidence`(해시 사슬). 이 문서는 그
필드들이 **무엇을 지지해야 하는지**의 규칙(R1~R8)을 못박는다.

## 규칙

- **R1 numeric(양성 값 타깃)** — glucose 장면에서만. 사람 봉인 전사가
  원값과 일치하거나 인증 렌더 원값이 직결돼야 하고, legibility=readable,
  라벨은 완전 숫자 문자열. 크롭 SHA-256·텐서 SHA-256 사슬 필수.
  실제 예: GEN9 승인 숫자 36+빈 11(blind 검수), V2 45/56(승인층∩픽셀 인증),
  원경 도달 2장(전사 일치).
- **R2 blank(빈 크롭 타깃)** — 최종 크롭에 숫자열이 없다는 **눈검 근거**
  (`no_target_sequence_in_final_crop`)+비양성 장면에서만.
  **숫자가 보이는 CODE 크롭을 blank 로 쓰지 않는다.** CODE·special·
  unknown 크롭의 blank 금지는 `_target_checks` 가 강제한다.
- **R3 ignore(불명 보류)** — 부분 잘림으로 원값이 불명·검출 게이트 미도달·
  보호 집합 근접 중복·검수 보류. 라벨은 null. **unknown 은 blank 가
  아니다.** 원경 미도달 8장이 전부 이 처리다([원경 짝실험](far-reader-pair-audit-20261122.md)).
- **R4 문맥 음성** — content_kind 가 glucose 가 아니면 numeric 금지.
  CODE 의 검출 음성은 **전체 프레임 문맥 근거로만** 단다(dcontext 12쌍 —
  같은 플랜의 정상/CODE, 검출 음성 12·리더 24행 전부 ignore).
- **R5 특수표시** — HI/LO/888/Er/000/12H 등은 content_kind=special.
  numeric·blank 금지. 실물 근거: DC238 무라벨 맥락 감사(888·Er2·000·12H
  확인 — [무라벨 맥락](dc238-skipped-context-audit-20261121.md)). HI/LO 는
  아직 코퍼스·합성 어디에도 없다 — 렌더 시 이 규칙이 적용된다.
- **R6 단위·값 스코프** — numeric 라벨은 정수 숫자 문자열이고 **mg/dL
  10..600**([채점 계약](dc238-scoring-contract-20261122.md)과 동일). mmol
  소수(8.6)·비ASCII 표기는 numeric 이 될 수 없다(실물 근거: 무라벨 mmol 13장).
- **R7 근거의 출처** — 타깃 확정은 사람 봉인 전사 또는 인증 렌더 원값만.
  **모델 전사로 타깃을 확정하지 않는다.** 허용 method:
  `sealed_individual_gen9_crop_review_v1`·`sealed_layer_transcription_v2`·
  `certified_render_source`·`sealed_far_pair_transcription_v1`·
  `same_plan_full_frame_context_review`.
- **R8 분할 무결성** — scene_group_id 는 train/val 을 넘지 않는다.

동일 프레임 바인딩: 한 장면의 위치·값·단위·상태는 원본 PNG SHA·선택 상자
`actual_pred_box`·크롭 SHA·텐서 SHA 로 묶인다(v2 evidence 사슬). 상자가
게이트를 통과하지 못했으면 GT 상자 크롭으로 대체하지 않는다(V2·원경 규약).

## 검사 통과 (2026-11-22 실측)

- 동결 산출 전수 통과: GEN9 certified train 48행(36·11·1)·val 14행(10·4),
  dcontext bound 24행(code 12 → ignore 12). 로더
  `load_bound_reader_set` 가 봉인 해시까지 재검증해 47항(+ignore 1) 적재.
  원경 summary: 리뷰 2 = 도달 2(미도달 8은 타깃 없음).
- 반례 9건 전부 기각: 잘림→numeric 불가(무라벨 제외 실물 근거
  2431·2489·1826), CODE→blank·CODE→numeric·특수표시→numeric·소수 라벨·
  glucose unknown→blank·모델 전사 근거·분할 교차·범위 밖(5).

```powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
Push-Location assets_dev/train
& $py -m unittest test_synth_target_contract -v   # 13/13 통과
Pop-Location
```

## 미검증 범위

- HI/LO·다중 디스플레이 장면의 실물 렌더는 아직 없다(규칙만 정의).
- 규약 검증자는 동결 산출에 대해 돌았다 — 새 코퍼스 굽기 파이프라인에
  상시 검사로 붙는 것은 다음 카드(실촬 특성 재현 합성 장면)의 생성 단계에서.
