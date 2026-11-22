# 실촬 하위 휘도 범위를 반영한 GEN10B 짝실험

DC238 양성 207장의 밴드 휘도 범위 `p95−p5` 분포에서 하위 10분위
44.2를 관측했다. 이 값을 양자화된 회색조에서 44로 설정해 GEN10B
양성 8개 장면에 같은 자로 재볼 수 있는 변형을 만들었다.
[DC238과 GEN10B의 밴드 휘도 범위 비교](dc238-gen10b-band-tone-20261122.md)

원본 밴드가 프레임 면적의 4~8%이며 휘도 범위가 목표의 두 배 이상인
합성 장면을 ID 해시로 정렬했다. 프레임 경계를 넘지 않는 장면에서
프로파일당 하나씩 골랐다. 대조군은 원본 회색조 PNG와 동일한 픽셀이다.
처치군은 밴드 회색조 중앙값을 고정점으로 두고 원래 밝기 범위에 대한
목표값의 비율만큼 모든 픽셀의 명암을 수축했다. 반올림을 적용한 순서
보존 조회표를 같은 프레임 좌표에 적용했다. 두 팔은 같은 밴드 상자와
래스터 크기를 유지했고 각 출력 PNG를 다시 읽어 예상 픽셀과 대조했다.

| 측정 | 대조군 8장 | 휘도 범위 수축 8장 |
|---|---:|---:|
| 밴드 휘도 범위 최솟값 | 91 | 44 |
| 밴드 휘도 범위 중앙값 | 101 | 44 |
| 밴드 휘도 범위 최댓값 | 128 | 44 |

휘도 범위 44는 두 팔에 동일하게 적용한 기존 `p95−p5` 자로 재측정한
값이다. 변형은 전체 프레임에 적용돼 배경과 기기의 밝기 범위도 바뀐다.
실측 광학 특성 중 한 가지 수치를 재현했으며 이 실험에서는 국소 반사,
LCD 내부의 개별 획 대비, 가독성, 실제 검출기 크롭을 측정하지 않았다.
모든 학습 타깃은 `ignore`로 보존했다. 실제 사진은 휘도 분포를
정할 때 썼고 출력 프레임은 합성 PNG에서만 만들었다.

## 재현

기존 sugartrain 환경에서 실시했다. 출력 이름은 새 경로를 쓴다.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$p = 'C:/Users/admin/miniconda3/envs/sugartrain/python.exe'
$d = 'assets_dev/train/_diag'
& $p -B assets_dev/train/probe_band_tone_pairs.py --tone-audit "$d/dc238_gen10b_band_tone_20261122.json" --corpus assets_dev/train/synth_coco/GEN10B_TRAIN --out "$d/gen10b_low_tone_pairs_20261122"
```

출력의 `result.json`에 원본과 생성 PNG의 해시, 크롭 좌표, 장면 ID,
프로파일, 변환 계수 및 같은 자의 재측정 결과가 있다.

## 고정 B640+Bbest 추론

두 팔 16장을 동결된 체크포인트와 같은 게이트로 CPU에서 추론했다. 8쌍
모두 검출 게이트를 통과했고 예측 상자 좌표와 최종 리더 크롭 해시는
모든 쌍에서 달라졌다. 기존 리더 전처리의 크롭과 리사이즈를 사용했다.

| 대조군 단계 → 수축군 단계 | 쌍 수 |
|---|---:|
| 확정 → 같은 숫자열 확정 | 4 |
| 확정 → 리더 빈 문자열 | 2 |
| 확정 → 확신도 미달 | 1 |
| 확신도 미달 → 확정 | 1 |

확정 수는 7장에서 5장으로 줄었다. 원 문자열이 바뀐 2건은 각각
`437`, `221`에서 빈 문자열로 바뀌었다. 전체 프레임에서 밝기 범위를
수축하는 조건에서 검출 상자와 숫자 판독이 함께 반응한 사례다. 계획에
적힌 숫자는 사람이 확인하지 않았으므로 이 결과는 문자열 및 단계
전이만 기록한다.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$p = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
$d = 'assets_dev/train/_diag'
& $p -B assets_dev/train/eval_band_tone_pairs.py --pairs "$d/gen10b_low_tone_pairs_20261122/result.json" --baseline-lock "$d/stack_diagnosis_20261120_canonical/baseline-lock.json" --out "$d/gen10b_low_tone_pairs_20261122/inference.json"
```

`inference.json`에 상자, 검출 점수와 면적, 실제 크롭 해시, 원
문자열, 확신도, 확정값과 단계가 쌍별로 남아 있다.
