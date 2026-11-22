# 같은 숫자를 표시한 정상 화면과 CODE 화면의 검수

2026-11-22. `synth_panel.generate_scene_groups`의 `experimental_v2` 모드에서
새 고정 시드 `20261122041`로 12개 장면 그룹을 구웠다. 정상과 CODE 페어를
모두 실제 파일로 저장했다. 실험 재현에서는 `plain_p=1.0`, 외부 열화 없음,
`code_p=1.0`으로 고정했다. 두 변형의 요청 줌은 그룹 안에서 일치했고,
그룹 사이에서는 달라졌다.

## 본 것과 확인한 것

- 12쌍 모두 같은 프로필과 카메라 설정을 썼다. 최종 이미지 크기, LCD 쿼드,
  숫자 필드, 밴드 상자가 일치했다. 반올림하지 않은 LCD 쿼드로 마스크를
  만들고 저장한 PNG를 디코드했다. LCD 밖에서 변경된 몸체·배경 픽셀은 0개다.
- 정상 이미지의 최종 밴드 상자 안에서 12개 숫자열을 모두 읽었다. 코드 이미지의
  원본 전체 프레임을 열어 같은 숫자열과 별도의 `CODE` 표기를 각각 확인했다.
  특히 5번은 표기가 작고 대비가 약했지만 원본 전체 화면에서 읽혔다.
  정상·CODE 동시 전사와 개별 시각 근거는 검수 JSON에 남겼다.
  [장면별 검수 기록](dcontext-pool-visual-review-20261122.json)
- 12쌍의 공통 source band 상자를 잘라 144×96으로 변환하면 7쌍의 전체
  픽셀은 정확히 일치한다. 나머지 5쌍은 같은 숫자여도 그 영역에 4~666개의
  변경 픽셀이 있었다. 이 상자는 대조 기하의 source box다. 특정 검출기가 실제로
  낼 상자와 잘라낼 문맥은 추론으로 별도 검증한다. 전체 프레임의 CODE를 근거로
  detector negative를 승인했고 리더는 24행 모두 `ignore`를 유지했다.

## 독립 입력과 학습 연결

정상과 CODE PNG 및 각 source band 크롭 48개를 Dref train 80개, Dref val
32개, 승인된 GEN9 reader val 28개, 회귀·DC238 보호 입력 620개와 대조했다.
장면 ID·파일·픽셀 일치와 dHash 거리 8 이하 근접쌍은 0건이다. 정상/CODE 쌍은
같은 장면 그룹으로 유지했다. 기존 학습 전체나 향후 생성분에 이 결과를 적용하지
않는다. 원생성 sidecar는 `ignore`로 보존했다.

별도 승인 v2 sidecar를 현재 `CocoBand`에 넣어 감독 선택을 확인했다.
정상 양성 12장과 CODE 음성 12장을 선택했고, 모든 row가 원본 PNG 해시 및 실제
크기에 묶여 있다. 이 샘플에서 불명으로 격리한 쌍은 없었다. 표기 판독이나 밴드
포함에 실패하면 쌍을 함께 `ignore`로 남기도록 구현했다.

이 후보에서 문맥만 비교하려면 같은 정상 프레임을 대조군과 처치군 양쪽의 양성 풀에
넣고, 음성 슬롯만 바꿔야 한다. 이미 학습을 시작한 Dref 훈련 풀에 이 정상 장면이
없으므로 그 체크포인트는 동일 양성 비교의 대조가 될 수 없다. 이 기록의 범위는
새 데이터 생성, 검수, 누출 검사와 로더 검증이다.

## 재현

저장소 루트, 기존 melotts 환경. 출력은 새 경로를 사용한다. 입력 경로와
무관하게 프레임 SHA256, 장면 ID, 기하 및 카메라 설정이 동일해야 검수 파일을
결합한다. 비교 인벤토리의 해시를 재확인한다.

```powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
$d = 'assets_dev/train/_diag'
& $py -B assets_dev/train/audit_dcontext_pool.py prepare --out "$d/dcontext_pool_20261122_final_review"
& $py -B assets_dev/train/audit_dcontext_pool.py export --plan "$d/dcontext_pool_20261122_final_review/plan.json" --review docs/reports/dcontext-pool-visual-review-20261122.json --out "$d/dcontext_pool_20261122_bound"
```

최종 `verification.json`에는 검수 결합, source box 픽셀 차이 및 실제 로더
선택 결과가 있다. 렌더 결과의 `plan.json`에는 원본 해시, 소스, 카메라 설정,
밴드, 보호 집합 바인딩이 있다.
