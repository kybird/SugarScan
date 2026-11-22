# 합성 판독기의 검수된 입력과 고정 학습 배치

기존 GEN9에서 B 검출기가 이미 선택한 상자를 사용했다. 캐시 상자는
0.1픽셀 정밀도로 보존된다. 상자부터 실제 회색조 프레임을 잘라 144×96으로 만든
입력과 학습에 소비할 float32 텐서를 각각 해시로 묶었다. 검수자는 익명 크롭만
본다. 숫자 전사는 기존 합성 원값과 일치할 때만 채택한다. 빈 크롭은 숫자열이 없다는
눈검 근거와 비양성 원장면을 모두 요구한다. 학습과 검증은 준비 시점부터 장면 그룹을
고정했고, 보호된 검증 집합과의 근접 중복은 차단했다.
[준비 방법과 분리 검사](gen9-blind-reader-preparation-20261121.md)

기존 별도 기준 입력의 숫자 5개로 리더의 실제 최적화 경로를 점검했다.
`reader_crnn.py overfit`으로 저장한 `overfit50.pt`를 같은 5개에서 재평가해
5개 모두 일치했다. 불확실해 학습에서 제외된 59개는 그대로 남았다.
이 측정의 분모는 훈련에 직접 쓴 두 자리 입력 5개다.
같은 리더를 고정 B640 크롭으로 DC238에 적용하면 값 라벨 207장 중
정답 0장, 오답 확정 2장, 미확정 205장이었다. 값 라벨 없는 31장 중
1장을 확정했다. 기준 B 리더는 같은 입력에서 정답 116장, 오답 확정 4장,
미확정 87장이었다. 비교 도구가 기존 B의 단계·확신도·문자열을 ID별로 재현했다.

```powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
$d = 'assets_dev/train/_diag'
& $py -B assets_dev/train/reader_crnn.py overfit --set "$d/controlled_reference_adjudication_20261121_final" --out "$d/certified_reader_smoke_20261121"
& $py -B assets_dev/train/reader_crnn.py eval --set "$d/controlled_reference_adjudication_20261121_final" --ckpt "$d/certified_reader_smoke_20261121/overfit50.pt"
& $py -B assets_dev/train/compare_frozen_reader.py --cache "$d/stack_diagnosis_20261120_canonical" --out "$d/certified_smoke_real_dev_20261122" "$d/certified_reader_smoke_20261121/overfit50.pt"
```

## GEN9 검수와 학습 계획

독립 블라인드 검수에서 숫자 46개, 빈 크롭 15개, 보류 3개를 기록했다.
전사/원래 값 및 픽셀 해시 대조 후 훈련에는 숫자 36개와 빈 크롭 11개가
들어갔다. 개별 검증에는 숫자 10개와 빈 크롭 4개가 들어갔다. 3개는 ignore로
보존했다. GEN9는 이전 실험의 합성 학습 소스다. 이번 장면 분할 내에서 사용
범위를 동결하고, 평가에는 고정된 실촬 개발 집합을 썼다.

```powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
$d = 'assets_dev/train/_diag'
$q = "$d/gen9_blind_reader_20261121_v3"
$b = "$d/gen9_certified_reader_20261122"
& $py -B assets_dev/train/prepare_gen9_blind_reader.py adjudicate --out $q --reviews docs/reports/gen9-blind-transcriptions-20261122.json --result "$q/adjudication_20261122.json"
& $py -B assets_dev/train/export_gen9_reader_targets.py --adjudication "$q/adjudication_20261122.json" --out $b
foreach ($seed in @(2026112001,2026112002,2026112003)) {
    & $py -B -u assets_dev/train/train_certified_reader.py --set "$b/train" --validation-set "$b/val" --seed $seed --out "$d/reader_gen9_scratch_20261122_$seed"
}
```

비교 도구는 DC238 238장 전체의 최종 단계를 기록한다. 검출 게이트 통과로
실제 판독한 203장만 새 리더 문자열과 확신도를 채운다. 나머지 35장의
원 모델 판독값은 새 모델 행에 복사하지 않는다. 합성 검증은 숫자 10장과
빈 크롭 4장의 정확 일치를 따로 센다.

```powershell
$checkpoints = @(2026112001,2026112002,2026112003) | ForEach-Object { "$d/reader_gen9_scratch_20261122_$_/last.pt" }
& $py -B assets_dev/train/compare_frozen_reader.py --cache "$d/stack_diagnosis_20261120_canonical" --validation-set "$b/val" --out "$d/reader_gen9_scratch_comparison_20261122" @checkpoints
```

## 세 시드 결과

| 리더 | 실촬 정답 / 오답 / 미확정, 207장 | 무라벨 31장의 확정 | 합성 숫자 10장 | 합성 빈 크롭 4장 |
|---|---:|---:|---:|---:|
| 기존 B best | 116 / 4 / 87 | 9 | — | — |
| 2026112001 | 0 / 62 / 145 | 9 | 0 | 4 |
| 2026112002 | 0 / 29 / 178 | 2 | 0 | 4 |
| 2026112003 | 0 / 41 / 166 | 7 | 0 | 4 |

세 시드에서 승인된 숫자 크롭 36개와 빈 크롭 11개를 각 3,800회 반복
노출한 기준 리더는 기각했다. 판정 범위는 이 고유 입력 47개와 고정 학습
설정이다. 기존 B와의 실촬 비교는 검출기가 같고 리더 훈련 데이터·규모가 다른
개발 진단이다. 47개 입력의 판독기는 제품 후보 선별용 기준에서 제외했다.
이 판독기의 실패는 아래 숫자 입력 확대 실험의 대조 결과로 보존했다.

## 생성된 숫자 입력 확대 실험

기존 36개 숫자 타깃에 V2의 새 숫자 입력 41개를 추가했다. 빈 입력
11개와 검증 14개는 동일하다. 이 비교에서는 기존 체크포인트와 같은
초기 가중치를 사용하여 처음부터 학습한다. 숫자 슬롯 96개의 모집단만
달라진다. 총 128슬롯, 실제 업데이트 3,800회, 세 시드, 빈 입력 순서와
학습률 일정은 대조한다. 41개는 하나의 검증된 정면 조리법에서 나왔다.
[합성 입력 확장 및 보호 집합 대조](controlled-reference-v2-20261122.md)

```powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
$d = 'assets_dev/train/_diag'
$b = "$d/gen9_certified_reader_20261122"
$v = "$d/controlled_reference_v2_expand_20261122"
foreach ($s in @(2026112001,2026112002,2026112003)) {
    & $py -B -u assets_dev/train/train_certified_reader.py --set "$b/train" --validation-set "$b/val" --additional-set $v --seed $s --out "$d/reader_v2_extended_20261122_$s"
}
$c = @(2026112001,2026112002,2026112003) | ForEach-Object { "$d/reader_v2_extended_20261122_$_/last.pt" }
& $py -B assets_dev/train/compare_frozen_reader.py --cache "$d/stack_diagnosis_20261120_canonical" --validation-set "$b/val" --out "$d/reader_v2_extended_comparison_20261122" @c
& $py -B assets_dev/train/report_reader_extension.py --diag $d --out "$d/reader_v2_extension_pairs_20261122.json"
```

세 번째 확장군 프로세스는 2,250회까지 로그를 남기고 최종 체크포인트
없이 중단됐다. 기존 폴더를 보존하고 같은 시드에서 초기화부터 다시
실행했다. 이 경우 최종 3,800회 체크포인트는 `_retry` 폴더에 있고,
짝검사 `report_reader_extension.py`에는 `--retried-seed 2026112003`을
지정한다.

| 시드 | 실촬 정답 대조 → 확대, 207장 | 실촬 오답 대조 → 확대 | 확대군 합성 숫자, 10장 | 확대군 합성 빈 크롭, 4장 |
|---|---:|---:|---:|---:|
| 2026112001 | 0 → 0 | 62 → 26 | 0 | 4 |
| 2026112002 | 0 → 0 | 29 → 19 | 1 | 4 |
| 2026112003 | 0 → 0 | 41 → 26 | 0 | 4 |

세 쌍 모두 초기 가중치, 빈 슬롯 121,600개의 순서, 실제 Adam 3,800회와
학습률 배열이 일치했다. 실촬 평가의 ID, 원래 검출 점수, 상자 면적 및
리더 입력 해시도 같았다. 확대군 첫 번째 시드는 이미 본 GEN9 훈련 입력
47개와 V2 훈련 입력 41개를 모두 맞혔다. 같은 모델의 합성 숫자 검증은
0/10이었다. 훈련 데이터 재평가는 기존 `reader_crnn.py eval --set ...
--ckpt ...` 경로에서 확인했다.

확대군을 기각했다. 오답 총수가 감소한 가운데도 대조군이 틀리게
확정하지 않았던 ID에서 새 오답이 시드별 19·18·21건 생겼다. 세 결과와
ID 전이는 `reader_v2_extension_pairs_20261122.json`에 보존했다.
동일 조리법에서 승인된 값만 추가한 효과의 범위이며, 실제 기기 외관·
촬영 기하와 광학의 다양성을 학습한 비교로 해석하지 않는다.

### 기존 합성 전용 모델에서 시작한 소규모 탐색

같은 B best 체크포인트에서 두 팔을 시작했다. 시드 2026112001의
고정 배치 앞 96개에 대해 Adam 학습률 0.0001로 맞췄다.
공통 빈 크롭 순서를 유지했다. 두 팔 모두 96회 업데이트를 기록했다.
CUDA CTC 역전파의 결정론을 강제한 최초 실행은 오류로 끝났다.
새 경로에서 두 팔 모두 Torch의 `warn_only=True` 조건으로 실행했다.
개별 업데이트의 비트 단위 재현성은 확인하지 않았다.

| 팔 | 값 라벨 있는 207장 정답 / 오답 / 미확정 | 무라벨 31장 확정 |
|---|---:|---:|
| 원래 B best | 116 / 4 / 87 | 9 |
| 기존 GEN9만 추가 학습 | 112 / 9 / 86 | 11 |
| GEN9와 새 숫자 41개 추가 학습 | 119 / 7 / 81 | 16 |

새 숫자를 추가한 단일 시드는 원래 B보다 정답 3건과 오답 확정 3건이
늘었다. 숫자 119건과 오답 7건을 함께 고려해 채택하지 않았다. 두 팔의
합성 검증은 숫자 10/10과 빈 크롭 4/4였다. 기존 B는 GEN9 관련
자료를 이미 학습한 이력이 있으므로 이 합성 검증은 배포 성능의 근거로
사용하지 않는다.

```powershell
$o = "$d/certified_reader_warmstart_20261122_v2"
& $py -B -u assets_dev/train/probe_certified_reader_warmstart.py --diag $d --out $o
& $py -B assets_dev/train/compare_frozen_reader.py --cache "$d/stack_diagnosis_20261120_canonical" --validation-set "$b/val" --out "$d/certified_reader_warmstart_scores_20261122" "$o/gen9/last.pt" "$o/v2/last.pt"
```
