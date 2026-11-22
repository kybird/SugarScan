# 실사진 평가 사진 목록·촬영·기기 그룹 동결 — 2026-11-22

카드 "평가 사진의 출처와 촬영 그룹을 고정한다"(마일스톤: 합성 학습으로
실촬 혈당값 판독을 재설계한다)의 산출물이다. **결론: 독립 최종 평가 사진은
현재 0건이다.** 채점 계약([dc238-scoring-contract-20261122](dc238-scoring-contract-20261122.md))이
정의한 최종 99% 선언용 독립 집합은 아직 마련되지 않았고, 대체 목록을
이름만 바꿔 만들지 않았다(카드 Notes 지시). 최종 집합의 출처는 **새 실촬
촬영·봉인 경로**로 확정됐다(2026-11-22 Codex 판정 — 아래 '남은 결정').

영구 자: `assets_dev/train/freeze_real_photo_groups.py`·
`make_same_shoot_review_pack.py`. 규칙 재사용 — dhash(9×8·EXIF 표시 좌표)와
reading 런 규칙은 `audit_split_leakage.py`, 기기 정체성 brand+model+variant 는
`build_device_split.py` device_key, DC238 원본 해시 대조는
`frozen_dc238_20261121/photo-lock.json`.

## 재현

```powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
& $py -B assets_dev/train/freeze_real_photo_groups.py --out assets_dev/train/_diag/real_photo_groups_freeze_20261122_v2/groups_freeze.json
& $py -B assets_dev/train/make_same_shoot_review_pack.py --freeze assets_dev/train/_diag/real_photo_groups_freeze_20261122_v2/groups_freeze.json --out assets_dev/train/_diag/real_photo_groups_freeze_20261122_v2/review
```

동결 목록 `groups_freeze.json` — 사진별 행 2,750(sha256·bytes·크기·EXIF 시각·
session_key·device_key·gt·역할). 초판 실행(세션 키·클러스터 명칭 보강 전)은
`_diag/real_photo_groups_freeze_20261122/`에 보존한다.

## 코퍼스 총괄 — 전량 '개발' 역할로 동결

| 코퍼스 | n | 값 정답 | 정답 불명·제외 | 기기 | 촬영 세션(EXIF date-hour) |
|---|---:|---|---|---|---|
| DC238(CC0) | 238 | 207(human) | 31(skipped·혼합 맥락) | **전장 unknown — 고유 기기로 세지 않는다** | 238장 EXIF 있음·119 시간그룹·최대 10장 |
| Datumo(공개본) | 2,512 | 2,507(human, 보정 1건 반영) | 5(사람 제외 선언·사유 기록됨) | 2,511 식별·**54 기기 키**(최대 CareSens N 240)·상태 unknown 1 | 1,593장 EXIF·107 시간그룹(최대 87)·**919장 EXIF 없음=세션 불명** |
| roboflow 2종 | 1,276+233 | **값 라벨 없음** | — | SPEC §3 로 학습·검증·측정 전 구간 배제(2026-09-17 사람 결정) | 목록에 넣지 않음(존재만 기록) |

- **개발 사용 이력(독립 부재의 근거)**: DC238 238장 전량이 동결 개발 평가의
  분모다(canonical 진단·계약 재채점). Datumo 2,512장은 e2e 평가(2,504/2,505)·
  K=5 폴드·기종 라벨링·밴드 라벨 감사 등에 반복 사용됐다. 남은 실사진은
  roboflow 2종뿐이고 값 라벨이 없다.
- **분리 검증**: 코퍼스 교차 원본 SHA 중복 0, dhash 해밍 ≤4 교차쌍 0 —
  DC238 과 Datumo 는 픽셀 수준에서도 갈라져 있다.
- **정확 중복 5그룹**: 전부 DC238 의 `... (1)` 재다운로드 쌍(원본 SHA 동일).
  목록에 중복으로 남긴다(삭제하지 않는다).

## 근접쌍(dhash) — 해석 경계

전체 2,750장 쌍 해밍 히스토그램(≤8): 0→76, 1→267, 2→736, 3→1,199, 4→1,789,
5→2,339, 6→3,013, 7→3,894, 8→5,164 쌍. **해밍 ≤8 연쇄 성분(최대 732장)은
'시각 유사 사슬'이지 중복 선언이 아니다** — 같은 기기·같은 조명의 스튜디오
구도가 사슬로 이어진 것이다. 동일 촬영 판단은 사람 눈검에 맡긴다.

- **시각 검수 큐(Codex 대기)**: 층 A=해밍 0 비정확쌍 71(전부 Datumo, 같은
  기기·다른 값 사례 포함 — q001: Performa Nano, 156 vs 90), 층 B=DC238
  해밍 1~2 쌍 1. 접촉시트 `review/contact_sheet.png`·공개 manifest(익명
  ID·PNG·SHA) `review/manifest_public.json`(봉인 sidecar
  `manifest_sealed.json` sha256 `928db8c66e1c5188bb636470e71f21043841cb0b6b87df5dc4ebf352ed3e2cae`).
  Datumo 해밍 1~2쌍 1,002는 목록만(`queue_le2_datumo.json`).
- **세션 프록시 타당성**: reading 런(연속 번호+같은 값)은 사실상 발화하지
  않는다(2,488/2,500 런이 1장) — 납품 순서가 촬영 순서가 아니다. 세션 키는
  EXIF date-hour 를 정본으로 하고, EXIF 없는 919장은 세션 불명으로 남긴다.
  DC238 은 파일명 날짜와 EXIF 날짜가 10장 어긋난다(ID 목록 summary에 있음) —
  EXIF 쪽을 정본으로 한다.

## 정답 불명·제외 명시

- DC238 skipped 31장: 혼합 맥락(mmol/L 13·단위 보류 2·설정 7·CODE 3·오류 1·
  888 1·000 1·온도계 1·보류 2) — [무라벨 맥락 감사](dc238-skipped-context-audit-20261121.md).
- Datumo 제외 5장(frame-cuts-digit-field 3·no-upright-normalization 2, 사람
  판정 2026-09-14)·`glucose_batch1/2431` reading 라벨 없음.
- `gt_corrections.jsonl` 1건(586: 원본 라벨 113 유지, 업체 JSON 131 오기
  확인) 반영 — 이 파일은 병행 세션의 미커밋 변경이므로 해시로 묶었다.

## 해시 바인딩

| 입력 | SHA-256 |
|---|---|
| `freeze_real_photo_groups.py` | `95382760dfe3b39650407f414a6e8932902bc983b7d55b7a2e5e64f0b025c5fb` |
| `dc238_labels.jsonl` | `2c68c9ee5d93b43e0df0bff92e5b436f330ea62e146d9db40ea432da7e55b942` |
| `photo-lock.json` | `49c7a203869f64b8a35a96ac86a4e3c76841e7eb016d81ac966cd4b97fee5cff` |
| `device_labels.jsonl`·`labels.jsonl`·제외·밴드라벨·보정 | `groups_freeze.json` `hash_bindings` 참조 |

DC238 238장 원본 SHA 는 photo-lock 대조 전장 일치(불일치 시 실행이 중단된다).

## 남은 결정 — 해소됨 (2026-11-22 Codex 판정)

- **최종 99% 기준은 유지한다.** 기존 2,750장은 개발 전용이고, roboflow 계열
  배제(SPEC §3)도 그대로다.
- **독립 최종 자료는 새 실촬 촬영 경로로 마련한다** — 모델 선택이 끝나기
  전에 촬영 기기·세션 단위로 수집하고 **봉인**한다(아래 조건). 이 카드는
  보유 자료 감사와 목록 동결으로 마감한다. 독립 사진이 0장이면 마지막
  카드(독립 검증)는 **검증 불가로 판정**하며, 그 결과를 정제하거나 99%
  달성으로 표시하지 않는다.
- **봉인 조건(다음 수집 때 적용)**: 기기·세션 단위로 수집 기록을 남기고,
  목록·원본 SHA·수집 시점을 확정 시점에 동결하며, 개발 의사결정에 그
  사진이 쓰이는 순간 최종 검증 자격을 잃는다.

## 시각 검수 결과 (Codex 직접 눈검, 2026-11-22)

`review/codex_visual_review.json`(72쌍 전수, 표시·내용 비교만 — GT 재작성·
세션/기기 확정 아님):

- **69쌍은 주 숫자가 달라 같은 사진으로 합치지 않는다** — 해밍 0 비정확쌍의
  대부분은 같은 기기·다른 값의 스튜디오 재촬영이지 원본 중복이 아니다.
- **q045·q050**: 주 숫자와 보조 표시까지 일치하나 톤·배경이 달라 같은
  촬영인지 미상.
- **q072**: 구성까지 시각적으로 겹치는 **중복 후보** — 보호 분할에서 함께
  둔다(갈라 놓지 않는다).
- 기존 보수적 근접 그룹 링크(dhash 성분)는 그대로 둔다. 원값·라벨·개별
  기기·세션 확정은 이 검수의 범위 밖이다.

