# 합성 오검출 크롭의 블라인드 검수 후보

2026-11-22. GEN9_READER에 대해 보존한 B 검출 결과에서 실제 상자가 있는
`no_device`와 `off_lcd`를 후보로 삼았다. 과거 캐시 생성기의 검출 게이트는
점수 0.25 이상과 면적비 0.02 이상이다. 좌표는 그 캐시가 남긴 소수 한 자리
상자를 썼다. 원본 PNG를 확인하고 정수 절삭·경계 제한·선형 리사이즈의 기존
경로로 144×96 픽셀과 실제 정규화 텐서를 다시 만들었다.

두 층 각각에서 가로·세로 인접 픽셀의 평균 절대 차이가 큰 크롭부터 검수
후보를 채웠다. 기존 기준 blank 후보는 같은 값이 작은 순서에서 뽑았다.
높은 값은 경계가 많은 크롭을 눈으로 볼 순서를 정할 뿐 완전한 숫자열의
부재를 승인하지 않는다. 강한 숫자 모양과 가독 가능한 완전값이 나타날 수 있다.

## 분리와 현재 상태

- 선택한 20개 후보는 비기기 10개와 꺼진 LCD 10개다. 한 장면은 한 번 사용한다.
- 선택 중 보호 평가와 가까운 후보 1건을 제외했다. 최종 후보는 기존 GEN9
  기준 후보 64개의 train과 val, Dref val, 회귀·DC238 보호 입력, 후보 내부에서
  장면 ID·파일·픽셀·dHash 근접 검사를 통과했다.
- 원본 PNG, 검출 캐시 및 모델, 공개 PNG, 번호 키, 최종 텐서의 provenance를
  봉인 폴더에 기록했다. 재실행한 픽셀 검증은 20개 전부 통과했다.
- 20개 모두 `ignore`다. 검수에는 공개 폴더만 전달한다. 명확히 대상
  숫자열이 없는 것을 확인하고 관측 근거를 남긴 개별 크롭만 빈 타깃 후보가 된다.
  다른 값이 읽히거나 획이 찢겨 확신하기 어렵다면 `ignore`다.

이 결과는 기존 B 검출기 캐시를 쓴 후보 채집 경로다. 등록된 Rhard 대조에
쓰려면 해당 시드의 새 Dref가 선택한 크롭을 확보하고 그 픽셀과 독립 검수를
결합해야 한다. 현재 출력에는 학습 타깃 승격, 모델 성적, 추가 학습이 없다.

## 재현

```powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
$d = 'assets_dev/train/_diag'
& $py -B assets_dev/train/prepare_gen9_blind_reader.py prepare --hard-reference "$d/gen9_blind_reader_20261121_v3" --dref "$d/dref_pool_20261122" --out "$d/gen9_hard_crop_probe_20261122"
& $py -B assets_dev/train/prepare_gen9_blind_reader.py verify --out "$d/gen9_hard_crop_probe_20261122"
```

기존 합성 코퍼스와 기준 후보의 봉인 키는 유지했다. 기본 준비·검수 단위
테스트 6개와 기존 v3 후보 64개의 검증도 통과했다.

## 실제 익명 검수

20개 크롭의 해시를 다시 검증하고 직접 눈으로 살폈다. 16개는 바코드,
격자, 반사, 그림자, 표면 등에서 완전한 숫자열이 보이지 않아 빈 타깃으로
판정했다. 시각·숫자가 보이는 3개 및 일부 획만 보이는 1개는 ignore로
남겼다. 같은 픽셀을 읽는 경우에만 이 판정을 사용한다.

```powershell
& $py -B assets_dev/train/prepare_gen9_blind_reader.py adjudicate --out "$d/gen9_hard_crop_probe_20261122" --reviews docs/reports/rhard-b-crop-transcriptions-20261122.json --result "$d/gen9_hard_crop_probe_20261122/adjudication_20261122.json"
```
