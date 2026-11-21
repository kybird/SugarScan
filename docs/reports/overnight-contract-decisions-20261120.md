# 무인 연구 루프의 타깃 계약과 review 판정

2026-11-20, review-contracts 서브에이전트 판단.
사용자가 같은 날 취침 전 kanban-plan/work-loop 수행과 handoff 카드의 서브에이전트
자율 판단을 명시적으로 위임했다. 아래 결정은 합성 연구용 계약과 실험 시작 조건이다.
배포 승인, 실기기 측정, 임상적 안전성 판정을 대신하지 않는다.

## 확인한 근거

- `synth-integrity-audit-20261120.md`: far의 확대 복귀, 잘림 타깃 유지, 현행 검사 사각지대.
- `synth-improvement-plan-20261120.md`: 검출 타깃과 판독 타깃의 분리 및 legacy 보존 요구.
- `gen6-trapscreen-design.md`: 문맥 판단은 전체 프레임 층의 몫이며, 숫자 크롭만 받는
  리더는 같은 숫자를 표시한 혈당 화면과 코드 화면을 구분할 수 없다는 기존 사람 판단.
- `SPEC.md`: 밴드 정답은 축정렬 box이며, 미정은 확정으로 쓰지 않는다.
- `reader-weight-lab-20261119.md`: 최근 음성 손실 계수 0.5 실험은 오답·함정 증가로 미채택.
- supplement의 `transfer_meta/README.md`: GEN9/10B/10C에는 code/far가 없고,
  GEN7/8의 코드 회귀 뒤 제거한 결정이었다. 현 결함을 과거 B/D 실패의 단독 원인으로 쓰지 않는다.

문서의 측정값을 새로 재집계하지 않았다. 수치의 재현 명령은 각 원 보고서와
`assets_dev/train/inspect_synth_transfer.py`, `summarize_reader_weight_lab.py`를 따른다.

## 실제 소비 경로

| 소비자 | 현재 소비 | 의미 충돌 |
|---|---|---|
| `train_band.CocoBand.__init__` | COCO 상자가 있으면 양성, 없으면 manifest.has_band=0일 때만 음성 | has_band를 물리적 숫자 존재나 판독 가능성으로 나누지 못함 |
| `reader_crnn.BandCrops.__init__` | manifest.label이 null이면 빈 문자열, pred가 있는 행을 선택 | 전체 프레임 음성인 CODE도 크롭 내용과 무관하게 blank 타깃이 됨 |
| `reader_crnn.run_epoch` | 길이 0/양수 타깃으로 음성/양성 손실을 각각 평균 | ignore 상태를 표현하지 않으면 모르는 행도 음성 손실에 들어감 |
| `generate_scene_groups` | pos는 숫자 label, off/no_device/code/far는 has_band=0 및 label=null | 거리·프레임 문맥·가독성이라는 다른 사건이 한 타깃으로 합쳐짐 |

읽어 확인한 명령:

```powershell
Get-Content assets_dev/train/train_band.py | Select-Object -Skip 60 -First 37
Get-Content assets_dev/train/reader_crnn.py | Select-Object -Skip 138 -First 55
Get-Content assets_dev/train/reader_crnn.py | Select-Object -Skip 348 -First 42
Get-Content assets_dev/train/synth_panel.py | Select-Object -Skip 4140 -First 84
```

## 결정: 새 연구 데이터 계약

새 데이터/sidecar는 `target_schema_version=2`로 구분한다. 기존 필드를 덮어쓰지 않고,
새 소비 경로가 명시적으로 v2를 읽어야 한다. 다음 필드의 의미를 고정한다.

| 필드 | 값과 의미 |
|---|---|
| `content_kind` | glucose / code / off_lcd / no_device / special / unknown. 최종 보이는 내용의 종류 |
| `digit_band_present` | true / false / null. 숫자줄의 물리적 존재. CODE 숫자줄도 true일 수 있음 |
| `detector_target` | positive / negative / ignore. 전체 프레임에서 유효한 혈당 숫자줄 검출 학습의 타깃 |
| `reader_target_kind` | numeric / blank / ignore. 실제 최종 리더 입력 크롭에 대한 판독 타깃 |
| `reader_label` | numeric일 때 완전한 숫자 문자열, blank일 때 빈 문자열, ignore일 때 null |
| `legibility` | readable / unreadable / unknown. 지정된 최종 크롭에서 전체 숫자열이 식별되는지 |
| `target_evidence` | 판정 주체·방법·이미지/크롭 해시·사유·렌더 계획의 참조. 모델 예측은 정답 근거가 아님 |

`digit_band_present=true`와 `detector_target=negative`는 모순이 아니다. 예를 들어
CODE는 숫자줄이 물리적으로 있지만 전체 프레임에 코드 화면이라는 명시적 문맥이 있다.
반대로 `legibility=unreadable`이 검출기 음성을 뜻하지 않는다.
기존 `has_band`는 위 필드 중 어느 하나의 이름만 바꾼 필드가 아니다.

## 사례별 타깃

| 최종 관측 | detector_target | reader_target_kind | 이유 |
|---|---|---|---|
| 정상 혈당 화면이며 모든 숫자가 식별됨 | positive | numeric | 최종 크롭의 완전한 값만 타깃 |
| 멀지만 혈당 화면과 숫자가 식별됨 | positive | numeric | 거리 자체는 음성이 아님 |
| 혈당 숫자줄은 식별되나 값은 식별 불가 | positive | ignore | 위치 학습과 없는 값 복원을 분리 |
| 너무 멀어 숫자줄 존재/위치도 불명 | ignore | ignore | 알 수 없는 것을 음성이라고 확정하지 않음 |
| 일부 잘렸지만 남은 획으로 전체 값이 독립 검수됨 | positive | numeric | clip_shot 플래그만으로 제외하지 않음 |
| 잘림으로 전체 값이 결정되지 않음, 남은 밴드 위치는 분명 | positive | ignore | 부분 밴드 box는 보이는 부분의 규약을 유지 |
| CODE 문맥이 전체 프레임에서 명확함 | negative | ignore | 문맥을 잃은 리더 크롭에 blank를 강요하지 않음 |
| CODE가 가려져 정상 혈당 화면과 구별 불가 | ignore | ignore | 생성 계획만 알고 최종 픽셀에 없는 구분을 가르치지 않음 |
| 주 숫자가 꺼졌고 선택된 크롭에도 대상 숫자열이 없음 | negative | blank | 최종 크롭의 무문자 근거가 있을 때만 blank |
| no_device인데 시계/계산기 숫자열이 크롭을 채움 | negative 또는 ignore | ignore | 프레임에서 비혈당계 문맥이 분명할 때만 detector negative |
| HI/LO 또는 미지원 문자 화면 | negative 또는 ignore | ignore | charset 확장 없이 숫자 정답을 발명하지 않음 |

off_lcd에도 보조 시각·날짜 숫자는 남을 수 있다. no_device에도 7세그 방해물이 있다.
그러므로 종류 이름만 보고 모든 제안 크롭을 blank로 바꾸는 것은 금지한다.
blank는 최종 입력에 대상 숫자열이 없다는 근거가 있는 행만 허용한다.
문맥 분리 가능성이 확인되지 않은 경우 detector_target도 ignore다.
CODE 크롭을 숫자 전사 학습에 사용할 수는 있지만, 이는 별도 타깃 실험으로 사전 등록할
후속 선택지다. 이번 기본 계약은 해당 크롭을 ignore로 두어 상반 타깃을 막는다.

가독성 임계값을 임의의 높이·대비·glyph_plane_check 하나로 확정하지 않는다.
최종 크롭에서의 근거를 기록하며, 자동 판정기가 독립 검수로 검증되기 전에는 unknown을
보존한다. 생성 계획의 원래 값은 관측 가능한 값 정답과 다르므로 별도 원천값으로만 남긴다.

## legacy 및 출력 규약

- 전송된 manifest·COCO·PNG·크롭 파일은 바이트 그대로 보존한다.
- 재현 모드는 기존 has_band/label의 해석을 유지하되 `legacy_unreviewed`라고 표시한다.
- 개선 학습 모드는 v2 sidecar를 요구한다. 행이 없거나 해시가 다르면 자동으로
  기존 label을 신뢰하지 않고 unknown/ignore 처리하거나 명시적 검증 오류로 중단한다.
- sidecar는 원본 ID와 최종 crop hash를 포함한다. bbox가 바뀌면 가독성 판정도 재사용하지 않는다.
- detector ignore 행은 COCO annotation=0으로 바꿔 음성 학습시키지 않는다.
  학습 대상에서 제외하되 평가 원본과 감사 분모에는 남긴다.
- reader ignore는 손실에서 제외한다. blank와 길이 0으로 합치지 않는다.
- 읽을 수 없는 입력의 ignore는 평가 제외를 뜻하지 않는다. 해당 입력에서 숫자를 확정하면
  별도 품질/거절층의 오확정으로 센다. 검출기·리더만으로 해결되지 않을 수 있음을 명시한다.
- 무조건적인 far 음성 추가를 이 계약의 구현 완료로 인정하지 않는다.

## 연구 비교 판정 기준

이 결정으로 연구는 재개할 수 있다. 모델 교체·출시는 별도다.

사용자의 후속 방향은 **합성 학습만으로 실촬 정답 확정률 99%를 목표로 한다**는 것이다.
이는 보장이나 현재 달성 보고가 아니다. 지원 범위를 먼저 고정한 전체 양성 실촬을
분모로 삼고 검출 실패·빈 출력·미확정을 모두 포함한 정답 확정률을 뜻한다.
확정한 입력만 분모로 삼은 정확도와 구분한다. 실촬은 검수·평가에만 사용하며 학습,
외부 사전학습 가중치 또는 실사진 배경의 학습 반입으로 목표를 우회하지 않는다.
99%를 만족하는 배포 합격선·허용 오답률·라이브 규모를 이 문서가 임의 승인하지 않는다.

실험 축의 원인 근거는 실제 시각 대조를 우선한다. 원본 실촬, 실제 리더 입력 크롭,
동일 값·기기·조건을 맞춘 합성 출력을 함께 보존하고 대응하는 이미지/크롭 해시와
관측된 획·잘림·반사 차이를 남긴다. 분포 요약 하나로 이러한 대응 증거를 대신하지 않는다.

1. 비교 전에 데이터·평가 정답·전처리·검출/판독 게이트·초기화·배치 노출·스텝·스케줄을 고정한다.
   같은 시드만으로 짝지음을 주장하지 말고 입력과 초기 상태 해시를 남긴다.
2. 사전 등록된 세 시드를 모두 보고한다. 한 시드의 정답 확정이 늘었다고 이후 시드를 생략하거나
   좋은 시드만 골라 후보를 만들지 않는다. 시드가 사진의 독립 표본 수를 늘리지는 않는다.
3. 유망 연구 후보의 필요조건은 정답 확정 평균 증가, 세 시드 중 적어도 두 시드 증가,
   오답 확정 평균 비증가, 함정 확정 평균 비증가다. 이것은 기존 가중치 실험의 보수적
   비교 규칙을 계승한 연구 선별 조건이며 법적·제품 안전 기준이 아니다.
4. 평균 조건을 만족해도 시드별 신규 오답·기존 정답 소실·함정 악화를 ID와 함께 공개한다.
   의미 있는 특정 기기/유형의 후퇴를 평균으로 덮지 않는다. 이를 숨기면 후보 판정은 무효다.
5. 독립 합성 회귀층에서도 정상 가독 양성의 회수와 유형별 오확정을 함께 보고한다.
   `unknown`을 정답 불일치 분모에서 제외할 때에도 전체 입력 수와 해당 거절층을 별도로 남긴다.
6. 판정 실패는 그 후보 미채택으로 끝낸다. 문턱·음성 비중·허용 회귀폭을 결과를 본 뒤 바꿔
   같은 후보를 승자로 만들지 않는다. 새 축은 새 사전 등록이 필요하다.

음성 CTC 손실 계수는 이번 새 비교의 기준선에서 1.0을 유지한다. 0.5 재시도는
새로운 독립 가설 없이 반복하지 않는다. 단순 미확정 감소는 개선으로 충분하지 않다.

## review 카드 판정

### 원경 거부 음성 추가

기존 AC의 줌 범위만으로 too_far 음성을 만드는 정책은 채택하지 않는다.
내용을 지우지 않고 CLI note로 이 결정을 남긴다. 카드의 의도는 후속 카드
「원경 코드 가림 렌더를 타깃 계약에 맞춘다」가 이미 포함하므로 중복 구현을 피하기 위해
그 후속 카드로 supersede한다. 변경된 계약은 본 문서이며 원경을 버리는 결정이 아니다.

### v2 목표축 판정 기준 확정

연구 선별 기준은 위와 같이 결정했지만 이 카드의 기존 AC는 라이브 기준·실기기 규모까지
요구한다. 실제 측정이나 제품 결정 없이 완료로 표시하지 않는다. review를 유지하고
라이브/배포 조건만 남긴다. 정지 이미지 연구 사전 등록이 이 제품 판정 카드에 묶여
불필요하게 멈추지 않도록 연구 카드의 직접 의존성에서 분리한다.

### 숫자줄 존재와 판독 타깃의 계약을 분리한다

소비 경로와 반례, 기존 사람 결정, 호환 규약을 위 표와 근거 파일로 고정했으므로
문서 계약 카드의 AC를 완료할 수 있다. 구현·수선·실험 성공까지 완료한 것은 아니다.

## 구현자가 사용할 최소 예시

아래는 새 데이터 스키마의 예시이며 실제 코퍼스 행이나 측정 결과가 아니다.

```json
{
  "target_schema_version": 2,
  "id": "example_readable_far",
  "content_kind": "glucose",
  "digit_band_present": true,
  "detector_target": "positive",
  "reader_target_kind": "numeric",
  "reader_label": "123",
  "legibility": "readable",
  "target_evidence": {"method": "reviewed_final_crop", "image_sha256": "...", "crop_sha256": "...", "reason": "all_digits_observable"}
}
```

CODE의 명확한 전체 프레임은 `content_kind=code, digit_band_present=true,
detector_target=negative, reader_target_kind=ignore, reader_label=null`이다.
부분 가림으로 전체 값이 불명인 양성은 `content_kind=glucose,
detector_target=positive, reader_target_kind=ignore, reader_label=null,
legibility=unreadable`이다. 모델이 맞힌 숫자가 검수 근거를 대신하지 않는다.

### 최종 리더 크롭 미선택 상태 보완 — 2026-11-21 root 판단

생성기 단계에서 실제 검출 상자를 아직 선택하지 않은 v2 행은 reader ignore이며,
target_evidence에 `crop_state=not_selected, crop_sha256=null`을 기록한다.
전체 이미지 해시를 크롭 해시로 대입하지 않는다. image_sha256은 항상 실제 PNG에
바인딩한다. numeric/blank 타깃은 실제 선택된 최종 크롭 해시가 필수이며 이 예외를
허용하지 않는다. 검증기의 미선택 허용 및 numeric/blank 거부 테스트로 계약을 고정한다.
