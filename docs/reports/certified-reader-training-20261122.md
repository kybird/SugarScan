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
& $py -B assets_dev/train/prepare_gen9_blind_reader.py adjudicate --out $q --reviews "$q/review_a.json" --result "$q/adjudication_20261122.json"
& $py -B assets_dev/train/export_gen9_reader_targets.py --adjudication "$q/adjudication_20261122.json" --out $b
foreach ($seed in @(2026112001,2026112002,2026112003)) {
    & $py -B -u assets_dev/train/train_certified_reader.py --set "$b/train" --validation-set "$b/val" --seed $seed --out "$d/reader_gen9_scratch_20261122_$seed"
}
```
