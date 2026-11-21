# 원경·코드·가림 렌더의 명시적 연구 타깃 모드

2026-11-21. 기존 코퍼스와 모델을 고치지 않고 `synth_panel.py`의 새 연구 모드를 추가했다.
현재 가독성 unknown인 합성 전체를 numeric으로 승격하지 않는다.

## 변경

### Legacy 재현과 새 연구 모드 분리

`render_panel(..., render_options=None)` 및
`generate_scene_groups(..., target_mode='legacy')`가 기존 기본 렌더를 유지한다.
새 옵션 `target_mode='experimental_v2'`에서만 아래 정책을 사용한다.

- 정상과 CODE는 같은 값을 사용한다. CODE의 별도601~999/001~009 추첨과 zero-pad
  지름길을 이 모드에서는 쓰지 않는다.
- CODE도 정상과 같은 `sample_value` 호출을 소비한 후 profile을 뽑는다.
  같은 seed라는 주장만 하지 않고 실제 profile·shape·숫자줄·유리 좌표·카메라 진단을 비교했다.
- CODE의 pose_scale0.4를 새 모드에서는1.0으로 맞춘다.
- 새 모드의 광학 보조 RNG는 내용 배치 RNG와 분리한다. LCD 내용 변경에 따라
  그림자 함수의 파라미터가 밀리는 것을 막는다. 반사 광원 기준도 내용 픽셀 대신 몸체 기준이다.
- CODE의 몸체와 배경은 정상 렌더의 동일 픽셀을 재사용한다. LCD 내부만 바꾸는 대조다.
  이 재사용은 공통 외부 degrade 이전이며, JPEG/blur 이후의 전체 경계 픽셀까지
  완전 동일하다는 주장은 하지 않는다.

기존 noisy 모드를 모두 clean으로 간주하거나, 이 설정만으로 CODE 문맥이 사람이
읽힌다고 승인하지 않는다. 이 모드 역시 반사·그림자·약한 획·저대비를 가질 수 있다.

### 원경의 확대 복귀 차단

새 far 렌더는 `render_options`에 다음을 명시한다.

```python
dict(zoom_range=(0.20, 0.35), allow_clip_shot=False, min_band_frac=0.0,
     shared_numeric_layout=True, pose_scale=1.0, isolated_optics=True)
```

카메라 클로즈업 분기와 최소 밴드 크기 확대를 타지 않게 한다. 임의의
가독성 픽셀 임계값을 만들지는 않았다. raw requested_zoom과 구성 옵션은 진단에
남기며, requested_zoom을 최종 유효 확대 배율이라고 부르지 않는다.
legacy far의 옛 보정 동작은 기존 실험 재현을 위해 남아 있다. 새 원경 연구는
명시 모드를 선택해야 하며, 기존 코퍼스에 수정 효과가 소급되지는 않는다.

### CODE의 실제 크기와 최종 문맥 검수 근거

모든 모드에서 음성 manifest의 w/h는 해당 변형의 최종 이미지 shape에서 가져온다.
옛 code 렌더가 다른 profile·shape를 뽑았는데 pos의 크기를 복사하던 결함을 고쳤다.
기존 저장 파일은 변경하지 않았다.

CODE 텍스트의 실제 draw 호출에서 텍스트 사각형을 관측하고, 몸체 이동·리사이즈·
카메라 변환을 적용한 최종 이미지 좌표 및 기하 가시 면적을 diagnostics에 남긴다.
이 진단은 최종 PNG SHA-256에 묶인다. 필드는 `code_context`이며,
`legibility='unknown'`과 픽셀 검수가 필요하다는 근거를 명시한다.
기하 가시 면적은 사람 판독 가능성이나 CODE 정확도 지표가 아니다.

### 타깃 sidecar의 보수적 처리

새 모드는 `targets_v2.jsonl`을 별도로 쓴다. legacy `has_band`/`label`은 재해석하지 않는다.

- pos/far/code: 선택된 최종 리더 크롭의 가독성 증거가 없으므로 reader ignore,
  reader_label=null, legibility=unknown이다. CODE 숫자를 blank로 가르치지 않는다.
- far는 자체 최종 box를 남긴다. 거리가 작다는 것만으로 detector negative라고
  하지 않는다. 위치 가시성도 미확인이므로 detector ignore다.
- pos/code 역시 이 단계에서 최종 가시성 승인을 발명하지 않고 detector ignore다.
- off/no_device는 주 혈당 밴드를 그리지 않은 계획 근거로 detector negative지만,
  임의의 리더 크롭에 보조 숫자가 없다고 확정하지 않으므로 reader ignore다.
- 모든 행은 실제 최종 PNG의 hash·w/h에 묶인다. 아직 리더 크롭을 선택하지 않아
  `crop_sha256=null`, `crop_state='not_selected'`다. 전체 사진 hash를 crop hash로 위장하지 않는다.

**이 sidecar가 생겼다는 것만으로 기존 CocoBand/BandCrops가 새 타깃을 소비하지는 않는다.**
향후 명시적인 v2 소비 경로가 ID·PNG·크롭 증거를 결합해야 한다. 현재 noisy 행의
reader ignore를 해제하려면 최종 크롭의 독립 검수나 별도로 검증된 construction certificate가
필요하다. 이번 구현은 새 학습 성능이나 오류 감소를 입증한 것이 아니다.

### 직접 API의 재실행 보호

`generate_scene_groups`는 출력 디렉터리가 비어 있지 않으면 전역 설정을 바꾸기 전에
FileExistsError로 거부한다. 이전 code/far 파일을 되살리거나 manifest를 중복 append하지 않는다.
계획 기반 `generate`의 기존 resume 경로는 변경하지 않았다.

## 검증과 재현

저장소 루트, 기존 melotts 환경 사용. 환경 설치·업데이트는 하지 않는다.

```powershell
Push-Location assets_dev/train
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -m unittest test_render_target_contract -v
Pop-Location
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/audit_diagnostic_export.py --out assets_dev/train/_diag/render_contract_legacy_parity_20261121
```

영구 자: `test_render_target_contract.py`, `audit_diagnostic_export.py`.
이번 산출물: `_diag/render_target_contract_tests_20261121.log`,
`_diag/render_contract_legacy_parity_20261121/result.json` 및 각 old/new 이미지·manifest·diagnostics.
재실행은 기존 결과를 보존하고 새 out 경로를 사용한다.

focused Python6개 통과:

1. panel/device/mixed의 기본 렌더를 각각3시드에서 git90a197d와 비교해 픽셀·기하·RNG 상태가 일치.
2. 두자리·세자리의 CODE 대조에서 같은 값·profile·shape·quad·유리·카메라 진단이 일치.
3. BAND_CLIP_P=1.0, MIN_BAND_FRAC=0.2를 강제해도 새 far는 clip_shot0이며,
   실제 투영 다각형 면적이 동일 포즈의 가까운 입력보다 작음을 확인.
4. 실제3그룹15변형을 생성해 각 shape·manifest·PNG hash·v2 unknown/ignore·몸체/배경 픽셀 대조를 검사.
5. 비어 있지 않은 출력 거부가 기존 파일 및 전역 줌 설정을 보존함을 검사.
6. legacy code3개도 실제 w/h와 manifest가 일치함을 검사.

별도 legacy 파리티 자의 결과:

- 기본 렌더9쌍의 픽셀·기하 일치.
- 일반 코퍼스3장의 manifest와 PNG bytes가 옛 버전과 완전 일치.
- 그룹15장의 PNG bytes는 완전 일치. manifest 차이는 code3행의 실제 w/h 교정뿐이다.
  비교자가 이 두 필드의 실제 이미지 크기 교정만 허용하고 다른 변경은 실패시킨다.
- 두 소규모 코퍼스의 독립 구조 검사 통과. 이 결과를 모든 프로파일/모든 열화의
  전수 검증으로 확대하지 않는다.

Flutter 전체와 analyze는 루트의 최종 검증 범위다. 이 카드에서 앱 소스를 고치거나
기존 noisy 코퍼스를 재학습·배포하지 않았다.
