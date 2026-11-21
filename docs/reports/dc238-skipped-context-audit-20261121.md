# DC238 skipped 31장의 의미와 원사진 맥락 검수

2026-11-21. 범위는 `dc238_labels.jsonl`에서 `value=null, source=skipped`인 **31장 전부**다. 원래 정답표와 원사진은 바꾸지 않았다. 검출기·리더를 실행하지 않았으며 모델 박스나 예측을 사용해 사진을 자르거나 전사하지 않았다.

`skipped`는 검출 대상 부재, 숫자 부재, 리더 blank를 보증하는 라벨이 아니다. 이번 눈검에는 읽히는 mmol/L 혈당 표시도 포함된다. 기존 mg/dL 정수 경로에서 이들을 함정으로 취급하는 정책과, 사진에 실제 혈당 숫자가 존재한다는 시각적 사실을 구분해야 한다. 기존 평가 자는 이미 이 구분의 일부를 명시하고 있어, 이번 검수만으로 기존 점수나 GT를 바꿀 근거는 없다.

## 문서·UI·저장·채점 계약

- [라벨 UI](../../assets_dev/train/dc238_label.html)의 주석 13–15행은 “화면에 보이는 mg/dL 숫자 그대로”, K는 “사람도 못 읽음” 층이라고 설명한다. 그러나 실제 도움말 105–107행은 가림, 화면 꺼짐, 혈당계가 아닌 경우까지 K 하나에 넣는다. 세부 사유 필드는 없다.
- 같은 UI의 `save()`는 `^\d{1,3}$`만 받는다. 소수점을 포함한 8.6 같은 표시는 이 입력으로 그대로 저장할 수 없다. K는 `value:null, source:'skipped'`로 저장한다(335–348행). 소수점을 지워 정수로 만드는 것은 지시된 작업이 아니다.
- [저장 API](../../assets_dev/train/webtool.py)의 `/api/dc238`는 `human`에만 quad를 요구한다. `skipped`에는 세부 의미나 GT 숫자를 별도로 보존하지 않는다(2699행 이후). 따라서 해당 행만으로 가림·단위·코드·비기기를 역추론할 수 없다.
- [2026-11-16 raw 기록](../raw/2026-11-16.md)의 Case 4에는 정답표 삭제 후 브라우저 메모리에서 212행을 복구했고, K 28장의 오분류를 “값 있으면 human+쿼드, 없으면 skipped”로 바로잡았다고 적혀 있다. 이는 당시 저장 복구 규칙이다. 현재 31장 각각의 원래 K 선택 사유나 복구 여부를 증명하는 기록은 아니다.
- [기존 평가 자](../../assets_dev/train/eval_real_judge.py)는 mg/dL 10..600 **정수** 확정 경로를 재현하며, human+값 이외를 trap으로 센다(7–8, 81–109행). 보고서 이름도 명시적으로 “함정 사진(코드/시각/꺼짐·mmol/L·불명)”이다(121행). 즉 **함정=숫자 자체가 없음**은 기존 자의 계약도 아니다.
- 위키 검색 `llm-wiki search "dc238 skipped"`는 위 raw와 최근 평가 기록을 반환했다. 디코드 위키 `mixed-image-decode-conventions`의 지침에 따라 사진은 PIL `ImageOps.exif_transpose`로 표시 방향을 맞췄다. EXIF 회전 태그를 실제 촬영 기울기의 증거로 오해하지 않았다.

## 직접 본 결과

전체 사진을 EXIF 적용 RGB 접촉시트로 보고, 각 사진에서 사람이 선택한 LCD 주변 원픽셀 detail 31개도 확인했다. detail은 모델 입력이나 오라클 GT crop이 아니라 **시각 검수용 확대 자료**다. 원사진 경로·원파일 SHA256·수동 좌표·개별 근거는 [ID별 sidecar](dc238-skipped-visual-review-20261121.json)에 있다. 모든 행의 `gt_change_approved=false`다.

아래 수치는 저장된 사람 판정을 `audit_dc238_skipped.py --verify`로 집계한 결과다. n=31이며 서로 배타적인 주 분류다.

| 원사진의 주 맥락 | n | 해석 |
|---|---:|---|
| 읽히는 소수 혈당 표시 + mmol/L 표기 확인 | 13 | 일반 혈당 표시가 존재한다. mg/dL 정수 GT나 detector negative로 바꾸지 않는다. |
| 소수 숫자는 읽히나 단위 글자는 불확실 | 2 | 숫자 14.0, 10.9는 보이지만 흐림·과노출로 단위는 보류한다. |
| 12H/24H 형식 설정 표시 | 7 | H는 4가 아니다. 일반 혈당 결과로 보지 않는다. |
| CODE 표기가 붙은 숫자 | 3 | 전체 화면의 CODE 문맥이 근거다. 숫자만 있는 crop에서는 같은 판단이 보장되지 않는다. |
| 오류 형태 표시 | 1 | `Er2`로 보인다. 오류 코드의 세부 의미까지 확인한 것은 아니다. |
| 888 형태 상태 표시 | 1 | 전체 세그먼트 점등처럼 보이나 정확한 동작 모드는 사진만으로 확정하지 않는다. |
| 000, 동작 모드 불명 | 1 | 측정값·CODE 어느 쪽으로도 강제 해석하지 않는다. |
| 혈당계가 아닌 온도계 | 1 | Body, °C, 33.0 표시가 보인다. |
| 일반 혈당 표시 후보이나 강한 glare/blur | 2 | 전체 값을 승인하지 않고 보류한다. |

일반 mg/dL 혈당값으로 새로 **승인한 GT는 0개**다. 이는 두 어려운 사진에 올바른 값이 없다는 뜻이 아니다. 단일 검수로 원래 보류를 해제하지 않았다는 뜻이다. off 사진은 이번 31장 검수에서 별도 주 분류로 확인하지 않았다. 기울기·어두움·반사·작은 피사체 등은 개별 `visual_flags`에 함께 남겼으며 독립적인 난이도 점수로 측정하지 않았다.

| 검수 index | 화면에서 직접 본 텍스트 | 판정 또는 보류 이유 |
|---:|---|---|
| 00 | 12H | 마지막 문자가 H |
| 01 | 944 + CODE | 코드 문맥 |
| 02 | 24H | H 접미사 |
| 03 | 24H | H 접미사 |
| 04 | 007 + CODE | 코드 문맥 |
| 05 | 12H | H 접미사 |
| 06 | 33.0 °C, Body | 온도계 |
| 07 | 12H | H 접미사 |
| 08 | 12H | 반사가 있으나 H 확인 |
| 09 | 888, mg/dL | 전체 점등 형태; 정확한 모드 보류 |
| 10 | 832 + Code | 코드 문맥 |
| 11 | 12H | 흐림이 있으나 H 확인 |
| 12 | Er2 | 어둡고 역광; 오류 형태 |
| 13 | 8.6 mmol/L | 일반 혈당 표시, Mem |
| 14 | 6.2 mmol/L | 흐리지만 숫자·단위 확인 |
| 15 | 9.7 mmol/L | 반사 |
| 16 | 9.7 mmol/L | 15와 매우 비슷한 구도; 별도 독립 장면이라는 보장 없음 |
| 17 | 6.9 mmol/L | 어두움·기울기 |
| 18 | 6.8 mmol/L | 어두운 단위 글자 확인 |
| 19 | 14.0, 단위 보류 | 작은 단위 글자가 흐림 |
| 20 | 6.8 mmol/L | 케이스 안의 작은 피사체 |
| 21 | 10.9, 단위 보류 | 과노출로 단위 글자 소실 |
| 22 | 000 | 모드·단위 불명 |
| 23 | 전체 값 보류, 우측 4 | mg/dL 문구는 보이나 반사가 왼쪽·중앙 숫자를 가림 |
| 24 | 6.2 mmol/L | Mem, 반사 |
| 25 | 6.0 mmol/L | 반사가 마지막 자리 통과; 가운데 획 없는 닫힌 0 윤곽 확인 |
| 26 | 14.0 mmol/L | Mem, 반사 |
| 27 | 6.8 mmol/L | 어두움 |
| 28 | 9.7 mmol/L | 어두운 단위 글자 확인 |
| 29 | 전체 값·단위 보류 | OneTouch; 앞 12와 6처럼 보이는 마지막 자리지만 강한 blur로 미승인 |
| 30 | 10.9 mmol/L | 어두움·기울기 |

이 검수는 완전 블라인드가 아니다. 라벨과 UI 계약을 먼저 알았으며, 광범위 문서 검색 중 과거 평가 보고서의 예측값 구간이 노출됐다. 그 값을 전사나 분류 근거로 쓰지 않았고 새 추론도 수행하지 않았다. 엄격한 blind GT 재심을 대신하지 않는다. 불확실한 두 일반 혈당 후보와 단위 보류 두 장은 그대로 보류했다.

## 재현과 무결성

저장된 증거는 `assets_dev/train/_diag/dc238_skipped_context_20261121/`의 `cases.json`, `full_sheet_*.png`, `manual_detail_*.{json,png}`, `visual_review.json`, `verification.json`이다. 원래 라벨 파일 SHA256은 `2c68c9ee5d93b43e0df0bff92e5b436f330ea62e146d9db40ea432da7e55b942`다. 각 사진 해시는 sidecar에 있다.

기존 증거의 검증 및 집계:

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/audit_dc238_skipped.py --out assets_dev/train/_diag/dc238_skipped_context_20261121 --verify
```

다른 **존재하지 않는** 출력 경로로 사진 시트와 동일한 수동 선택 detail을 다시 만드는 방법:

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/audit_dc238_skipped.py --out assets_dev/train/_diag/dc238_skipped_context_replay
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/audit_dc238_skipped.py --out assets_dev/train/_diag/dc238_skipped_context_replay --details-from docs/reports/dc238-skipped-visual-review-20261121.json
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/audit_dc238_skipped.py --out assets_dev/train/_diag/dc238_skipped_context_replay --verify
```

`--verify`는 원라벨·원사진 SHA256, 31행의 ID/해시 대응, 새 GT 승인 0, 저장 detail이 수동 좌표로 자른 **원래 RGB 픽셀과 동일**한지를 확인한다. 사람 판정의 의미가 옳은지까지 자동 증명하지 않는다. 출력 경로가 이미 있으면 prepare는 거부하므로 원자료/다른 검수 증거를 덮어쓰지 않는다.

위 fresh replay 세 명령도 실제 실행해 n=31, 원라벨·원사진 해시 보존, detail 원픽셀 동일, 승인 0으로 통과했다.

## 모델 개선에 사용할 때의 경계

확인된 것은 **평가 라벨의 의미가 서로 다른 맥락을 합쳐 놓았다**는 점이다. 이 31장을 통째로 detector negative 또는 reader blank로 옮기면, 실제 혈당 숫자가 있는 mmol/L 화면까지 잘못 감독하게 된다. CODE·형식 설정도 전체 화면에서 확인한 맥락이며 reader crop이 그 문맥을 보존하는지 별도로 확인해야 한다. 모드 불명·단위 불명·불가독은 unknown/ignore 후보로 남긴다.

현재 mg/dL 정수 경로의 abstention 평가로 쓰는 기존 trap 집계와, 범용 숫자 판독의 정답 여부는 다른 질문이다. 이번 보고서는 GT 수정, 점수 재계산, 모델 개선 효과, 학습 타깃 승인을 수행하지 않는다. 실촬은 계속 측정 전용이다. 실제 인식 영향이나 개선 효과는 이 시각 분류만으로 주장하지 않는다.
