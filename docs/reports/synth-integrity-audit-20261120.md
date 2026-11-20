# 합성기 무결성 감사 — 2026-11-20

## 판정

**현재 합성기에는 학습을 더 돌리기 전에 다뤄야 할 구멍이 있다.** 가장 중요한 것은
원경 음성의 의미가 렌더 결과와 맞지 않는 문제다. 잘린 양성의 전체 값 타깃,
깨진 정답 상자를 통과시키는 검사, 병렬 실행에서 사라지는 옵션도 확인했다.
아래는 합성기·데이터 계약의 감사이며, 이 문제가 특정 기존 모델의 성능 하락을
얼마나 설명하는지 측정한 보고서는 아니다. 새 학습·모델·앱 변경은 하지 않았다.

대상 HEAD: `c88e9c6bed455fa46de8ff857f653c9a5b6fcced`.
감사 시작 전부터 존재한 다른 작업의 변경은 보존했다.
주요 소스의 SHA-256과 환경 버전은 결과 JSON에 기록했다.

## 재현과 증거

저장소 루트, 기존 sugartrain 환경 사용. 설치나 학습은 필요 없다.
`--out`은 존재하지 않는 새 폴더여야 한다.

```powershell
& C:/Users/admin/miniconda3/envs/sugartrain/python.exe -B -u assets_dev/train/audit_synth_integrity.py --count 256 --out assets_dev/train/_diag/synth_integrity_20261120_b
& C:/Users/admin/miniconda3/envs/sugartrain/python.exe -B -u assets_dev/train/audit_synth_integrity.py --code-only --count 128 --out assets_dev/train/_diag/synth_integrity_20261120_code
```

- 자: `assets_dev/train/audit_synth_integrity.py`.
- 집계: `assets_dev/train/_diag/synth_integrity_20261120_b/result.json`.
- 눈검: 같은 폴더 `far_sheet.png`, `clip_sheet.png`.
- 검사 원문: 같은 폴더 `verify.log`, `checker.log`, `device_scene_tests.log`.
- 코드 화면 관측: `assets_dev/train/_diag/synth_integrity_20261120_code/code_result.json`.
- `_diag` 산출물은 로컬 증거이며 저장소에 포함되는 영구 자는 Python 스크립트다.
  다른 환경에서는 위 명령으로 재생성한다.

## F1. 우선 해결 — 원경 음성이 실제로 원경이 되지 않는다

경로: `synth_panel.generate_scene_groups`의 `far_p` → `CAM_ZOOM_RANGE=(0.20,0.35)`
→ `_render_once`의 최소 밴드 비중 보정.

`far`는 숫자가 수 픽셀이라 못 읽는 장면이라는 이유로 `has_band=0`,
`label=null`, `neg_reason=too_far`를 받는다. 하지만 렌더러는 뒤에서
`_brel < MIN_BAND_FRAC`이면 다시 확대한다. 또한 `BAND_CLIP_P` 경로는 줌을
더 키워 숫자줄을 프레임 가장자리까지 밀어내므로 원경 변형에도 클로즈업이 섞인다.
원경 여부를 최종 픽셀이나 최종 크롭으로 판정하는 검사는 없다.

동일한 장면 시드 256개에서 정상 줌 `(0.40,1.0)`과 원경 줌 `(0.20,0.35)`를
비교했다. 원경의 숫자 필드 AABB 높이는 최소 41.8px, 중앙 97.1px,
최대 365.8px였다. 71/256은 정상과 밴드 좌표가 허용오차 0.05px 내에서 같았다.
**픽셀이 완전히 같은 샘플은 0/256**이므로 동일 영상의 상반 라벨이라고 주장하지 않는다.
AABB 높이는 회전도 포함하므로 숫자 자체의 획 높이나 OCR 성공률로 해석하지 않는다.

실제 `far_sheet.png`를 확인했다. 시드 0·1·3·4 등의 크롭에서 값이 뚜렷하게
보인다. 이들을 무조건 거절 타깃으로 넣으면 읽을 수 있는 혈당계도 거절하도록
학습시키는 압력이 생긴다. 이는 효과 크기를 학습 실험으로 확인하기 전에도
확정할 수 있는 라벨 의미의 충돌이다.

조치 방향: 원경 전용 렌더가 확대 보정을 타지 않도록 분리한 뒤 최종 출력으로
읽기 가능성 정책을 정해야 한다. 단순히 줌 범위만 더 낮추는 것은 현재 보정에
다시 상쇄된다. 거리를 이유로 전부 음성화할지, 검출 양성/리더 미확정으로
나눌지는 사람이 정할 의미 정책이다.

연결: [[declaration-not-read-by-the-consumer]], [[coupled-budget-loop-defeats-per-element-tuning]],
[[degradation-past-legibility]].

## F2. 우선 해결 — 잘린 숫자에 전체 값 라벨이 그대로 붙는다

경로: `_render_once`의 `clip_shot` → 밴드 가시 면적만 검사 → quad 좌표 클램프
→ `generate`/`generate_scene_groups`의 포함 검사 예외 → `BandCrops`의 원래 label 사용.

밴드 면적이 남는다는 것과 각 자릿수의 식별 획이 남는다는 것은 다르다.
현재는 `clip_shot`이면 digit containment 실패를 허용하면서 값 라벨은 바꾸지 않는다.
`BandCrops`도 `digit_box`나 잘림 여부로 판독 타깃을 검수하지 않는다.

정상 변형 탐침 256개에서 `clip_shot`은 6개였고 그중 5개는 숫자 필드 AABB가
프레임 밖이었다. 여섯 장 모두 `band_clip=0`이었다. 이 플래그는 **카메라 변환 전**
라벨 상자가 숫자 필드를 자르는지만 세므로 최종 프레임 잘림을 나타내지 않는다.
예: 시드43, 라벨289, digit_box.x0=-99.69. 시드217, 라벨396, x0=-61.93.
눈검에서도 앞자리 일부가 프레임 밖으로 사라진다.

5개 전부 사람이 못 읽는다는 판정이나 실제 오독률로 확대하지 않는다.
확인한 문제는 정보가 사라진 양성도 **전체 값을 복원하라는 타깃**으로 하류에
전달되고, 그 상태가 정상 무결성 검사에서 면제된다는 것이다.

추가 문제: 장면 그룹의 양성 manifest에는 `clip_shot`, `seg_axis`, `seg_info`,
`band_shadow`, `band_reflect`, 적용 `degrade`가 빠진다. 일반 `generate`에는
일부가 있지만 새 거절 학습 경로에서는 문제 표본을 사후 분리하기 더 어렵다.

조치 방향: 검출기의 부분 밴드 위치 라벨과 리더의 전체 값 타깃을 별개 계약으로
둔다. 잘린 표본을 전부 빈 타깃으로 바꾸는 것도 정답은 아니다. 남은 획으로
읽히는지에 대한 정책과 개별 자릿수 가시성 근거가 먼저 필요하다.

연결: [[model-invents-what-it-cannot-see]], [[label-without-visual-ground-truth]].

## F3. 우선 해결 — 잘못된 COCO 상자를 검증기가 통과시킨다

경로: `build_synth_coco.verify`.

실제 빌더로 2그룹을 만들고 정상 검사가 통과하는 것을 확인한 다음,
첫 양성 COCO bbox만 `[0,0,1,1]`, area=1로 바꿨다. 이미지와 manifest 정답은
유지했다. 변경 전·후 모두 종료 코드0, `VERIFY PASS`였다.

현재 검사는 상자 수와 이미지 내부 여부를 확인하지만 COCO bbox와 manifest.box의
일치를 확인하지 않는다. 단순 경계 검사는 위치 정답의 증명이 아니다.
빌더의 MIN_SIDE 검사도 디스크에서 다시 읽는 verify에는 적용되지 않는다.
이는 검증 장치에 구멍이 있다는 증거이며 기존 코퍼스의 상자가 실제로 전부
틀렸다는 증거는 아니다.

조치 방향: 저장된 이미지 크기·manifest·COCO를 ID로 결합해 양성 상자를
교차검사하고, 상자 이동·누락·중복·잘못된 scene_kind를 고의로 넣은 실패 검사를 둔다.

연결: [[bounds-check-as-correctness-proof]], [[metric-path-not-under-test]].

## F4. 재현 확인 — 병렬 실행이 생성 조건과 장수를 바꾼다

경로: `build_synth_coco.main`의 `jobs > 1`.

실제 자식 명령 생성 경로를 관측했다. 프로세스 실행만 실패 대역으로 바꿔
기존 코퍼스에는 접근하지 않았으며 병합도 실행하지 않았다.

- 부모 `--degrade blur=3`이 자식 명령에 없다. 직렬은 열화하고 병렬은 기본 off가 된다.
- 부모 `--plan-only`도 자식에 없다. 병렬 분기가 계획 전용 요청을 실제 생성으로 보낸다.
- `P:1:20261120 --jobs 4`는 1그룹 대신 3개의 1그룹 명령을 보낸다.
  `chunk=max(1,c//jobs)`와 마지막 작업의 음수 잔여량 때문이다.
- jobs 수에 따라 그룹 시드가 `s*100+j`로 바뀌므로 같은 부모 시드가 같은
  코퍼스를 뜻하지 않는다. 이는 병렬화 자체의 정책이지만 jobs를 출처로 저장해야 한다.

병렬 재실행에서는 기존 final/train2017이 있으면 새 images를 그 경로로
교체하지 않는 분기도 있다. 이번 감사에서는 기존 산출물을 덮어쓰는 실험은
하지 않았다. 재실행 원자성과 파일 교체를 별도로 검증해야 한다.

조치 방향: 공통 생성 설정을 직렬·병렬이 함께 쓰고, 총 장수와 출력 해시의
계약을 정한다. 위 명령 관측은 옵션 전달과 장수 계산 증거이며 병렬 완제품
전체의 실행 검증으로 보고하지 않는다.

연결: [[uncontrolled-budget-in-ab-comparison]], [[same-seed-is-not-paired]].

## F5. 확인된 범위 공백 — 실제로 위험한 범위 내 코드 화면을 생성하지 않는다

현재 코드 음성은 601~999 또는 001~009만 만든다. 혈당 양성의 30~599와
숫자값 분포가 겹치지 않는다. `gen6-trapscreen-design.md`는 범위 내 코드가
주요 위험이라고 적고 10~600을 명시했지만 현재 구현은 반대 정책이다.
설계 문서가 최신 사람 결정을 반영하지 못했을 수도 있으므로 문서만으로
구현을 되돌리지는 않는다. 어느 쪽이 정본인지 확인해야 한다.

문제의 핵심은 CODE 문맥을 보지 않고 값·앞자리·leading zero로도 양성/음성을
구분할 수 있다는 것이다. 범위 밖 값 검증이 방어선이라는 이유만으로 범위 내
코드의 오확정까지 검증한 것으로 볼 수 없다.

CODE 소실도 의심해 `_lcd_text` 실제 호출을 관측했다. 128개 코드 렌더에서
CODE 호출 누락은 0개였다. 따라서 **현재 CODE가 항상 사라진다는 결함은
확인되지 않았다.** 호출 존재는 최종 워프 뒤 판독 가능성을 보장하지는 않는다.

추가 범위 공백: 숫자 전용 생성 경로의 sample_value는 30~599이며 HI/LO를
만들지 않는다. 설계에서 요구한 HI/LO 별도 거절 평가층이 이 생성기·기본 verify에
연결돼 있지는 않다. mmol/L까지 이번 숫자 생성기의 기능이어야 한다고 확장하지 않는다.

연결: [[model-invents-what-it-cannot-see]], [[synthetic-target-differs-from-label-definition]].

## F6. 재현 확인 — 검증기가 현행 데이터 형식을 따라오지 못한다

실제 `generate(1,20261120,...,scene="device")`의 manifest를 기존 `synth_check.py`에
넣으면 다음 원문으로 종료한다.

```text
KeyError: 'quad'
```

검사기는 `quad_panel` 또는 `quad`를 요구하지만 현재 manifest 정답은 `box`다.
단순히 box를 대신 넣으면 rects는 워프 전·box는 워프 후라 좌표계까지 틀어진다.
현행 장면 그룹에는 rects도 없어 같은 검사기를 억지로 붙일 수 없다.

`validate_synth_panel.py` 역시 기본 panel 렌더를 직접 호출한다. device 그룹,
far/code 음성, 병렬 실행, 최종 추가 degrade가 제대로 됐다는 증거로 쓸 수 없다.
glyph_plane_check도 추가 degrade와 LOWC_GRAIN 전에 계산되며, 최종 이미지의
판독 가능성이나 정답 정확도를 보장하는 지표가 아니다.

기존 검사 실행:

```powershell
Push-Location assets_dev/train
& C:/Users/admin/miniconda3/envs/sugartrain/python.exe -B -m unittest test_device_scene -v
& C:/Users/admin/miniconda3/envs/sugartrain/python.exe -B test_lcd_layout.py
& C:/Users/admin/miniconda3/envs/sugartrain/python.exe -B test_report_drops.py
Pop-Location
```

기기 장면 unittest는 4개 중 2개 실패했다. 하나는 로컬 옛 TB 코퍼스와
현재 렌더의 크기/픽셀 불일치, 하나는 숫자 완전 포함 단언 실패다.
옛 코퍼스와 달라진 것 자체는 현재 합성 오류의 증명이 아니다. 잘림 정책이
들어온 지금도 옛 계약을 검사하므로 실패를 해석할 수 있는 기준 정비가 필요하다.
레이아웃 검사와 dropped 보고기 자체 검사는 통과했다.

저장소 공통 검사 `flutter analyze`는 이슈 없이 끝났고 `flutter test`는
517개 전체 통과했다. Dart 검사 통과가 위 Python 합성기 실패를 해소하지는 않는다.

연결: [[metric-path-not-under-test]], [[unnamed-coordinate-frame]].

## F7. 재현 확인 — 직접 재실행은 중복과 예전 변형을 되살린다

`generate_scene_groups`를 같은 폴더·시드에 code_p=far_p=1로 호출한 후,
code_p=far_p=0으로 다시 호출했다. 최초 5행이 총10행, 고유 ID는5개였다.
둘째 호출도 디스크에 남은 code/far PNG의 존재를 보고 그 음성 행을 다시 썼다.
현재 요청으로 만든 variants만 사용하는 것이 아니라 과거 파일도 정답에 들어온다.

이것은 직접 API 재실행 경로의 결함이다. 직렬 `build_scene_group_set`은 기존
폴더를 삭제하고 재생성하므로 동일 중복 문제로 일반화하지 않는다. 대신 이
빌더는 `fresh` 인자를 받아도 확인 없이 기존 세트 폴더를 삭제하므로,
이어받기를 기대하면 기존 증거가 사라지는 별도 계약 문제가 있다.

조치 방향: 새 출력과 검증이 끝난 뒤 교체하고, 중복 ID를 거부하며, 각 행의
출처에 생성 설정·소스·폰트/override 해시를 포함한다. 현 시드 기록만으로는
노브와 프로파일이 달라진 뒤의 픽셀을 재현할 수 없다.

## 확인한 안전장치와 남은 한계

- 렌더는 밀도 목표를 맞출 때까지 반복하지 않고 한 번 실행한다. 과거 밀도
  채움 루프가 현재도 남았다고 판단하지 않았다.
- 기기 없는 음성은 COCO images에 존재하고 annotation은 0개다. 판독기는
  실제 제안 상자가 있는 음성만 빈 타깃으로 읽는 경로가 있다.
- `_diag`의 현재 소규모 감사 결과를 기존 GEN 코퍼스 전체의 오류율로 인용하지 않는다.
- 256개는 지정 시드의 탐침이다. 기기별 모든 값·모든 배치·모든 열화 조합을
  전수 검증하지 않았다. 기존 대규모 코퍼스 전수, 학습 영향 A/B,
  실사진/실기기 검증은 이번 결과에 포함하지 않는다.
- HI/LO, 일부 획 완전 소실, 손·입체 가림·복수 혈당계·반사와 그림자의 결합은
  별도의 지원/거절 기준과 독립 평가층이 필요하다. 현재 장면의 다양성만으로
  이 축들이 해결됐다고 말할 수 없다.

우선순위는 F1의 원경 라벨 의미와 F2의 판독 타깃 계약을 먼저 정하고,
F3/F6의 검증을 실제 생성 경로에 붙인 뒤 F4/F7의 생성 재현성을 고정하는 것이다.
F5는 위험한 코드값과 혈당값이 겹치는 독립 대조가 필요하다.
이 순서 없이 음성 비중이나 학습 에폭만 늘리면 잘못된 타깃을 더 세게 학습할 수 있다.
