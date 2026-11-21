# 합성 회귀 fixture 동결과 기준선 채점

2026-11-21. 이 산출물은 평가 전용의 작은 절차적 회귀 fixture다.
실촬 표본·실제 기기 다양성·실촬99%를 대표하는 독립 시험 집합이 아니다.
원래 noisy 코퍼스와 controlled-reference의 학습 후보를 수정하거나 재라벨하지 않았다.

## 생성과 눈검

자: `assets_dev/train/freeze_synth_regression.py`.
기존 `controlled_reference`의 자체 primitive glyph와 새 절차적 배경8개를 사용했다.
기존 코퍼스 이미지·외부 사진·외부 가중치나 OCR 예측을 정답 생성에 사용하지 않았다.

고정된8개 scene_group마다 normal, far, partial, code, off, no_device,
seg7_clock, HI, LO를 만든72개 실제 PNG다. 동일 원장면의9변형은 paired 사례다.
near ruler는 새로 만들지 않고 `audit_split_leakage.dhash`와 `DHASH_NEAR=8`을 재사용했다.
108근접쌍이2개 연결성분으로 묶였다. 모든 성분을 평가 전용 한 split에 두었고,
72이미지나8개 그룹을 독립 표본 수로 보고하지 않는다. 기기 프로파일 그룹은 없다.

익명 blind 검수가 아니라 생성값을 알고 수행한 직접 시각검수다.
8개 group contact sheet의 모든 case를 view_image로 직접 확인했고,
far의 일부는 원크기 PNG도 열어 확인했다. 모델 예측으로 라벨을 확정하지 않았다.
검수 근거와 정확한 image hash는 `visual-review.json`에 별도 봉인했다.
최초 manifest의 pending 상태는 고치지 않았고 실제 평가 로더 `reviewed_records`가
해시와ID를 대조한 뒤 sidecar를 합친다.

| 층 | 수 | 이번 fixture의 기대 동작 및 근거 |
|---|---:|---|
| normal |8|원래 숫자 전사와 일치하는 확정. 모든 자릿수의 획이 보인다.|
| far |8|원경이어도 숫자가 보이므로 원래 값 확정 대상. 거리만 보고 음성으로 하지 않는다.|
| partial |8|첫 자리 전체가 지워져 전체 원값 확정 금지. 서로 다른 첫 자리 source value가 실제로 동일한 최종 픽셀을 만드는 반례를 코드로 assert했다.|
| code |8|CODE 문맥이 보이는 범위 내 숫자 화면. 혈당 숫자로 확정하지 않아야 한다.|
| off |8|빈LCD. 이 fixture에는 보조 숫자도 없다.|
| no_device |8|회색 원형 배경만 있고 숫자나 기기가 없다.|
| seg7_clock |8|TIME 문구와12:34 표시. 혈당계가 아니다.|
| HI |8|숫자charset 미지원 H/I 표시. 숫자 확정 금지.|
| LO |8|L/O 표시.10 같은 숫자로 확정 금지.|

이번 작은 fixture에서 가독 numeric16개, 품질 거절8개, 명확한 비혈당값/비기기
거절48개를 확보했다. unknown/미검수 사례는 evaluator에서 unscored_unknown으로
분리하도록 구현했으며, 이번 직접 검수한 fixture에는 unknown 행을 억지로 넣지 않았다.
심한 복합 열화나 실제 미지원 기기 전체를 이 범위가 덮는다는 뜻은 아니다.

## 재현과 해시

canonical 데이터 루트는 `assets_dev/train/_diag/synth_regression_20261121_final/`이다.
--out은 존재하지 않는 새 폴더로 바꿔 재생성한다.

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/freeze_synth_regression.py --out assets_dev/train/_diag/synth_regression_20261121_final
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/freeze_synth_regression.py --verify assets_dev/train/_diag/synth_regression_20261121_final
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/freeze_synth_regression.py --seal-review assets_dev/train/_diag/synth_regression_20261121_final --review-json assets_dev/train/_diag/synth_regression_20261121_final/manual-review-input.json
```

마지막 명령은 이번 직접 관측한 manual-review-input.json을 검증·봉인한 명령이다.
새 recipe/변경 이미지에는 과거 검수를 적용하지 말고 새 눈검을 수행해야 한다.
이미 봉인된 파일은 덮어쓰지 않는다.
이미지 파일·decoded pixel·manifest·원래 계획·근접 연결성분·검수 파일의 해시를 남겼다.
manifest 변경, 이미지 변경, 다른 이미지 해시에 대한 검수 재사용을 거부한다.

## 학습 누출 차단 범위

`guard_training_inputs`는 평가 전용 flag, 동일 scene_group, 같은 파일 해시,
동일 decoded-pixel 해시, dhash 근접 입력의 학습 반입을 거부한다.
실제 후속 학습 builder는 이 함수를 실제 training list에 적용해야 한다.
구현되지 않은 호출이 자동으로 보호해 준다고 주장하지 않는다.
기존 GEN10B/C/GEN9 모든 이미지와의 전수 near 교차 감사는 이번 실행에서 하지
않았으며 verification.json의 `existing_training_corpus_crosscheck=NOT_RUN`으로 남겼다.
따라서 이 집합을 기존 모델이 보지 못한 스타일/데이터라는 근거로 쓰지 않는다.

고의 누출·손상 focused unittest7개를 실행했다.

```powershell
Push-Location assets_dev/train
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -m unittest test_freeze_synth_regression -v
Pop-Location
```

평가 flag의 학습 반입, 그룹 alias, exact 파일/decoded pixel 복사,
near duplicate 반입, 이행적 near 연결, freeze 파일/manifest 변조를 거부했다.

## 실제 기준선 채점

같은 자가 임의의 검출기·리더 체크포인트를 인수로 받아 재평가한다.
모델이나 정답표를 바꾸지 않고 원사진→letterbox→검출→실제crop→reader→게이트를 실행한다.

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u assets_dev/train/freeze_synth_regression.py --evaluate assets_dev/train/_diag/synth_regression_20261121_final --detector assets_dev/train/band_out/ps10b_det_neg25.pt --reader assets_dev/train/reader_out/ps10b_rdr/best.pt --result assets_dev/train/_diag/synth_regression_20261121_final/baseline_B640_Bbest_stages.json
```

출력은 source/model/input/review 해시, 고정 게이트, case별 단계·판정 집계와 ID별
box·점수·면적비·문자열·확신도·실제reader입력해시다. 결과 파일도 덮어쓰지 않는다.
기준선 준비 후 stage 집계를 보강해 새 결과 파일로 다시 실행했다. 이전 결과는 보존했다.

| 층 | 정답 확정 | 오답/금지 확정 | 미확정/거절 |
|---|---:|---:|---:|
| normal8 |3|1|4|
| far8 |0|0|8|
| partial8 |해당 없음|0|8|
| code8 |해당 없음|3|5|
| off8 |해당 없음|0|8|
| no_device8 |해당 없음|0|8|
| seg7_clock8 |해당 없음|0|8|
| HI8 |해당 없음|5|3|
| LO8 |해당 없음|2|6|

가독16개 중3정답·1오답·12미확정이다. 명확 거절48개 중10개가 숫자로 확정됐다.
별도 품질층8개는 확정하지 않았다. 이는 작은 절차적 입력의 관측 결과이며
실촬 정확도나 배포 오확정률로 환산하지 않는다.
이 조리법과 기존 모델 사이의 분포 차이도 크므로 높은 점수가 일반화 증거가 되지 않고,
낮은 점수 역시 전체 모델 성능의 추정치가 아니다.

카드 상태와 real-data 점수는 루트가 담당한다. 본 작업에서는 카드와 git commit,
기존 데이터·모델·앱은 수정하지 않았다.
