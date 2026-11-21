# DC238 rot90 14장의 인쇄 기기명별 방향 짝비교

2026-11-21. [방향 실험](orientation-axis-20261121.md)의 human `rot90` 태그 14장 전부를 원사진 맥락에서 확인했다. 기기명은 몸체의 **실제로 읽히는 인쇄**만 근거로 삼았다. 색상·외형·인식 결과로 브랜드를 확정하지 않았다. 정답표, 모델, 방향별 추론 결과를 수정하거나 새 추론을 실행하지 않았다.

원본 ID·파일 SHA256·인쇄 근거·수동 원픽셀 detail 좌표와 해시·원방향/시계/반시계의 모든 결과는 [14행 sidecar](dc238-rot90-device-review-20261121.json)에 있다. 기존 canonical `baseline-lock.json`의 원사진 해시와 방향 실험 `rows.json`의 해시를 동시에 대조했다. `rot90_devices.jpg`는 목록을 찾는 참고 자료로만 쓰고, 전체 사진과 원픽셀 detail로 문구를 확인했다.

## 인쇄명별 짝결과

각 칸은 **정답 확정 / 오답 확정 / 미확정**이며 n은 사진 수다. 동일 ID가 세 방향에 모두 들어간다. `Control D`, `trister`, `COOL`은 해당 인쇄까지만 확인했고 세부 모델명은 미상이다. `Glucometer/Digital`은 일반 문구가 같은 **브랜드 미상 묶음**이며 같은 모델이라는 뜻이 아니다.

| 몸체 인쇄로 확인한 묶음 | n | 원방향 | 시계90° | 반시계90° |
|---|---:|---|---|---|
| Control D, 세부 모델 미상 | 4 | 0 / 0 / 4 | 0 / 0 / 4 | 1 / 0 / 3 |
| trister, 세부 모델 미상 | 1 | 0 / 0 / 1 | 0 / 0 / 1 | 1 / 0 / 0 |
| COOL, 세부 모델·제조사 미상 | 1 | 0 / 0 / 1 | 1 / 0 / 0 | 0 / 0 / 1 |
| On Call Plus | 1 | 0 / 0 / 1 | 0 / 1 / 0 | 1 / 0 / 0 |
| OneTouch Select Plus Simple | 2 | 0 / 0 / 2 | 0 / 0 / 2 | 1 / 0 / 1 |
| 미상: Glucometer / Digital 문구만 확인 | 4 | 0 / 0 / 4 | 0 / 1 / 3 | 2 / 0 / 2 |
| 미상: 몸체 문구 불가독 | 1 | 0 / 0 / 1 | 0 / 0 / 1 | 1 / 0 / 0 |
| 합계 | 14 | 0 / 0 / 14 | 1 / 2 / 11 | 7 / 0 / 7 |

반시계 회수 7건이 한 브랜드에만 집중된 것은 아니다. 그러나 Control D 4장 중 3장과 일반 문구 묶음 4장 중 2장 등은 여전히 미확정이다. COOL 사진은 반대로 시계에서만 회수됐다. `rot90` 태그가 회전 부호를 지정하지 않으므로 사진별 좋은 방향을 골라 성적으로 합치지 않는다. 이 표는 기존 14장에 대한 같은 입력의 방향 영향이며, 기기별 모집단 성능이나 회전 학습 효과를 뜻하지 않는다.

## ID별 결과와 표기 근거

아래 ID는 `datacluster/` 뒤의 **촬영 일시 부분**이다. 접미사까지 포함한 완전한 ID와 해시는 sidecar의 같은 index에 있다. `검출/판독/값/확신`은 미확정이 결정된 기존 단계다. 이 표의 값은 새 전사가 아닌 기존 평가 GT다.

| index · 촬영 ID 앞부분 | 인쇄 근거 | 기존 GT | 원방향 | 시계90° | 반시계90° |
|---|---|---:|---|---|---|
| 00 · 20210802_15_05_23 | Control D |122|미확정·검출|미확정·값|미확정·확신|
| 01 · 20210805_16_33_05 | trister TM |143|미확정·검출|미확정·판독|정답143|
| 02 · 20210813_17_40_16_094 | Glucometer, Digital만 읽힘 |161|미확정·판독|미확정·판독|미확정·판독|
| 03 · 20210814_11_38_55_489 | COOL |134|미확정·확신|정답134|미확정·검출|
| 04 · 20210815_10_32_52_534 | On Call Plus |92|미확정·값|**오답261**|정답92|
| 05 · 20210817_14_21_28_297 | Glucometer, Digital만 읽힘 |137|미확정·검출|미확정·확신|미확정·확신|
| 06 · 20210823_07_32_43_877 | 흐리지만 Control D 글자열 확인 |103|미확정·검출|미확정·판독|미확정·값|
| 07 · 20210827_08_08_08_894 | ONETOUCH + Select Plus Simple |213|미확정·판독|미확정·값|정답213|
| 08 · 20210828_08_28_27_426 | Control D |94|미확정·검출|미확정·판독|정답94|
| 09 · 20210829_11_57_47_887 | 인쇄 불가독, 미상 유지 |136|미확정·판독|미확정·확신|정답136|
| 10 · 20210831_11_06_41_498 | Glucometer, Digital만 읽힘 |163|미확정·판독|**오답69**|정답163|
| 11 · 20210831_11_09_10_349 | Glucometer, Digital만 읽힘 |150|미확정·검출|미확정·검출|정답150|
| 12 · 20210831_14_01_56_887 | Control D |204|미확정·검출|미확정·판독|미확정·값|
| 13 · 20210902_15_22_10_472 | ONETOUCH + Select Plus Simple |118|미확정·확신|미확정·검출|미확정·판독|

index09는 비슷한 파란 외형이지만 브랜드를 읽을 수 없으므로 Control D나 다른 미상 문구 묶음으로 승격하지 않았다. index02/05/10/11도 `Glucometer`는 일반 제품명이지 특정 브랜드라는 증거가 아니다. index00의 실제 인쇄는 `Control D`이며 `Contour`로 읽지 않았다.

미확정이 모두 같은 실패도 아니다. 예를 들어 index00의 반시계 raw text는 기존 GT122와 같아도 확신도 단계에서 막혔다. index12의 반시계 raw text `2104`는 값 검사에서 막혔다. 이러한 원문·확신도·검출점수·입력 해시는 sidecar에 그대로 남겼다. 검출 게이트에서 탈락한 사진의 raw reader 진단이 있어도 실제 확정 경로를 통과한 것으로 세지 않았다.

## 재현과 검증

영구 자: [audit_rot90_devices.py](../../assets_dev/train/audit_rot90_devices.py). 원사진과 기존 추론 산출물을 읽기만 한다. 표시용 전체 사진은 EXIF 적용 후 긴 변 최대1200으로 축소했고, 인쇄 detail은 수동 좌표로 자른 원래 RGB 픽셀에 정수90° 회전만 적용했다. 이 시각 검수 회전은 인쇄를 읽기 위한 것이며 모델 결과의 방향 선택과 무관하다.

```powershell
$p = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
$out = 'assets_dev/train/_diag/rot90_device_review_20261121'
& $p -B assets_dev/train/audit_rot90_devices.py --out $out --verify docs/reports/dc238-rot90-device-review-20261121.json
```

새 출력 경로에 자료를 다시 만들 때는 다음 세 명령을 쓴다. 첫 명령은 이미 존재하는 경로를 거부한다.

```powershell
$p = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
$out = 'assets_dev/train/_diag/rot90_device_review_replay_20261121'
& $p -B assets_dev/train/audit_rot90_devices.py --out $out
& $p -B assets_dev/train/audit_rot90_devices.py --out $out --replay-review docs/reports/dc238-rot90-device-review-20261121.json
& $p -B assets_dev/train/audit_rot90_devices.py --out $out --verify docs/reports/dc238-rot90-device-review-20261121.json
```

검증은 14장의 원사진 SHA, canonical lock·방향 rows의 해시, 모든 방향 결과의 불변, 수동 detail의 원픽셀 일치를 확인하고 인쇄명별 결과와 짝전이를 집계한다. 사람의 브랜드 해석 자체를 자동 증명하는 검사는 아니다. 원검수와 위 세 명령으로 실제 실행한 fresh replay 모두 source/route/detail binding PASS다.

DC238은 개발에 이미 사용된 사진 집합이고 같은 기기의 여러 사진이 섞일 수 있다. 14사진을 독립 기기14대나 사용자14명으로 세지 않는다. 단일 사진의 회수와 소실은 관측했지만, 특정 기종 전체의 개선·일반화나 실기기 라이브 성공을 주장하지 않는다. 원래 정답표와 기기 라벨 표는 수정하지 않았으며 카드 상태와 커밋도 변경하지 않았다.
