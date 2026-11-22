# 모델 입력 경로 원장 — 경로별 입력·정규화·크롭 해시 (2026-11-22)

카드 "실제 모델 입력과 평가 입력의 동등성을 검증한다"(마일스톤: 합성 학습으로
실촬 혈당값 판독을 재설계한다)의 산출물이다. **같은 사진·같은 모델에서 입력
경로만 바꿔 정답 확정이 116 → 112 → 2 장으로 갈라진다.** 점수를 비교하려면
먼저 어느 경로의 입력인지를 못박아야 한다.

영구 자: `assets_dev/train/audit_input_path_ledger.py`(동결 자료만 읽고 모델은
재실행하지 않는다). 경로 정의의 정본은 [입력 동등성 감사](input-parity-audit-20261120.md)의
'확인한 실제 경로' 표이고, 전량 비교는 [DC238 사진 경로 전량 비교](dc238-photo-input-parity-20261122.md)다.

## 실동작 경로 3종

| 경로 | 변환 사슬 | 정규화(관찰 조건) |
|---|---|---|
| python-eval | PIL `exif_transpose`→`convert('L')` → letterbox 640 → `/255` → AABB 정수 절삭 크롭 → 144×96 INTER_LINEAR → `/255−0.5` | 채널 1 |
| dart-original | image 패키지 디코드 → `0.299R+0.587G+0.114B` 반올림 → letterbox 640 → `/255` → 크롭/리더 동일 규칙 | 채널 1 |
| dart-slot | `preprocessPhotoForEngine`(오츠·기울기 보정·글자 재배치·퍼센타일 스트레치) → 211×96 슬롯 프레임 → BandNet 640 letterbox 전체사진 검출 | 채널 1 |

**모델 입력이 아닌 것**: 카메라 가이드 ROI(정렬 프레임이 이미 밴드 크롭이라
검출기를 거치지 않는다), 사람 밴드 상자 크롭(측정용 좌표). 640·144×96·
회색조·게이트 값(0.25·2%·0.85·10..600)은 **관찰 조건이지 새 설계의 상수가
아니다.**

## 경로별 성적(DC238 238장, 값 라벨 207 양성, 동일 B640+B best)

| 경로 | 정답 확정 | 오답 확정 | 미확정 | 무라벨 확정 |
|---|---:|---:|---:|---:|
| python-eval | 116 | 4 | 87 | 9 |
| dart-original | 112 | 4 | 91 | 9 |
| dart-slot | 2 | 4 | 201 | 0 |

원본 Dart 대 슬롯 재구성의 640 검출 텐서 평균 절대 차이(0~1)는
**0.149~0.395**(236장, 슬롯 실패 2장 제외) — 슬롯 경로는 원본과 다른 영상을
모델에 보여준다. dart-original 의 112는 python-eval 116 과 디코드·리사이즈
차이만으로 4장 갈린 것이다(두 경로의 텐서 차이는 원본 대비 0.00075~0.00298).

## 예제 재현(규칙 기반 선정: 정렬 순 첫 사례)

`ledger.json` `examples`에 좌표·전처리 결과·게이트 통과값·입력 해시까지
경로별로 있다. 요약:

| 예제 | python-eval | dart-original | dart-slot |
|---|---|---|---|
| raw-correct-slot-lost | confirmed | confirmed | reader_blank |
| both-unconfirmed | detector_gate | detector_gate | reader_blank |
| both-correct | confirmed | confirmed | confirmed |

각 예제의 실제 입력 크롭은 검수 큐(아래)에 무표시 PNG 로, 좌표 표시본은
별도 파일로 분리했다.

## 시각 검수 — Codex 완료 (2026-11-22)

9개 PNG 해시 대조 후 직접 열람(공개 manifest SHA256
`a64c90b4f90d628e585ce1926b45561bf2b3595f4ef044b155c5a89d2a4419a9`):

- raw-correct-slot-lost: 원본 예측 크롭과 python 판독 크롭은 **183 획이
  전체** 보인다. 슬롯은 표시가 어둡고 작으며 옆으로 치우쳐 있다.
- both-unconfirmed: 예측 상자는 **어두운 세로 방향 획 일부만** 포함한다.
- both-correct: 원본/python 128 온전. 슬롯은 검은 여백 오른쪽 끝에 표시.

**원장 정정 2건(Codex 지시)**:

1. `diagnose_transferred_stacks.py` 의 NPZ 는 게이트와 무관하게 **비어 있지
   않은 예측 크롭을 전부 저장**한다. 그러므로 both-unconfirmed 예제의
   리더 입력 PNG 는 **게이트를 강제 통과시킨 경우의 진단용 픽셀**이지
   실제 배포 입력이 아니다.
2. `origband` 크롭은 **Dart raw 예측 상자 기준**이며 표시본은 별도 파일이다.
   전체 프레임에서의 상자 위치 증거가 아니다.

## 동결 결정 (2026-11-22 Codex 판정)

**새 후보끼리 비교하는 개발 오프라인 입구는 '원본 파일 → PIL EXIF
transpose → L' 이후 각 후보의 명세된 전처리로 동결한다.** 기존 640·
144×96·게이트·정규화는 **기준선 기록**으로 남는다(신설계 상수 아님).
앱 Dart 원본·Android Y 평면·iOS BGRA·실기기 앱 카메라는 **별도의
동등성 게이트**로 다룬다. **슬롯 재구성 프레임과 사람 ROI 를 원본 점수에
혼합하지 않는다.** 라이브 입력은 여전히 미검증이다.

## 재현

```powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
& $py -B assets_dev/train/audit_input_path_ledger.py --rows assets_dev/train/_diag/dc238_photo_input_20261122_aot/rows.json --canonical assets_dev/train/_diag/stack_diagnosis_20261120_canonical --photo-lock assets_dev/train/_diag/frozen_dc238_20261121/photo-lock.json --parity assets_dev/train/_diag/input_parity_20261120/result.json --out assets_dev/train/_diag/input_path_ledger_20261122/ledger.json --queue assets_dev/train/_diag/input_path_ledger_20261122/review
```

입력 해시: rows.json `ccb21d57d3a00dd9…`(동결본과 일치 확인 후 사용),
photo-lock `49c7a203…`, canonical 예측 `edc88753…`, input-parity result
`9a1d732d…`, 스크립트 sha는 ledger.json `hash_bindings` 참조.

## 미검증 범위

- 라이브 카메라 입력의 점수(실기기 Y 평면·색공간·range·자동노출) — 측정 0건.
- Dart 두 경로의 리더 크롭 픽셀은 보존되지 않았다(입력 해시만 남음).
- 슬롯 재구성 실패 2장의 원본 폴백 분기 재현(계측 복사본으로 원인 추적은
  기존 감사의 `fallback_diagnostics.json` 참조).
