# 숫자 슬롯 기하를 바꾼 합성 검증

V1의 고정 몸체, 바탕, 버튼, 순수 흑백 두 극성, 14픽셀 획, 카메라를
유지했다. V1의 슬롯 88×196, y=222, 자간 16을 V2의 슬롯 80×150,
y=235, 자간 25로 바꿨다. 우측 끝은 x=406을 유지했다. 광학 열화는
두 팔에서 끈 상태다. 기하 조작 전체의 비교이며, 각 수치의 개별 효과는
이 비교에서 분리하지 않았다.

두 자리/세 자리, 반복/비반복, 두 극성을 조합한 8층 각 7계획을 사전 고정했다.
같은 56계획의 V1과 V2를 같은 CPU B640 검출기와 기존 0.25/0.02 게이트로
평가했다. 두 팔 모두 56장 전부 수치 판독 크롭에 도달했다. 실제 예측 상자가
자릿수 전체를 포함하고 144×96 최종 픽셀에 독립 세그먼트 증거가 남은 사례는
V1 35개, V2 51개다. V2의 나머지 5개는 전체 슬롯을 포함하지 못했다.
게이트 불통과나 잘림을 GT 상자 크롭으로 대체하지 않는다.

독립 블라인드 전사 56건을 실제 PNG의 해시와 함께 봉인했다. 55건이
원값과 일치했다. 8층 중
7층의 전사가 원값과 모두 일치했다. 밝은 숫자의 세 자리 반복 층은 격리했다.
이 층의 551은 55로 전사됐고 구조 인증도 실패했다. 전사는 일치하나
구조 인증에 실패한 나머지 4개도 제외했다.
승인층과 개별 픽셀 인증의 교집합인 45개만 숫자 타깃이며, 나머지 11개는
ignore다. 이 결과는 정면의 제한된 합성 조리법에 적용한다.

## 재현

PowerShell, 저장소 루트의 기존 melotts 환경을 사용한다. 출력 경로는 새로 만든다.
봉인 파일과 원래 입력의 키는 검수자에게 공개하지 않는다.

~~~powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
$cohort = 'assets_dev/train/_diag/controlled_reference_v2_20261122'
& $py -B -u assets_dev/train/controlled_reference_v2.py prepare --out $cohort
& $py -B assets_dev/train/controlled_reference_v2.py verify --out $cohort
& $py -B assets_dev/train/adjudicate_controlled_reference_v2.py --cohort $cohort --review "$cohort/review_a.json" --review-sha256 7c3938cd3eac5b1a820d98758845bdf3f06003e4ffba1f1025c41bc1810c76c9 --out "$cohort/sealed/adjudication.json"
Push-Location assets_dev/train
& $py -B -m unittest test_controlled_reference_v2 test_controlled_reference -v
Pop-Location
~~~

구성 검증은 V1/V2 16개 테스트를 통과했다. V2에서는 글리프 교체, 범위 밖
슬롯, 프레임 지지영역 상실, 크롭 대체를 거부하고 반복 자릿수의 개별 증거를
확인했다. 검증 명령은 V2 원본 PNG, B640 상자, 크롭, 공개 manifest,
최종 float32 텐서 및 소스·체크포인트 해시를 대조한다. 층 및 행별 결과는
summary.json과 sealed/adjudication.json에 있다.

## 새 값의 확대 검증

승인된 V2층에서 기존 블라인드 코호트 및 GEN9 검증의 값과 겹치지 않는
120계획을 결정적인 순서로 만들었다. 두 자리 반복층 두 개는 현 범위
30–99의 가능한 반복 값 7개를 이미 모두 코호트에 사용했으므로 새 계획이
없었다. 밝은 세 자리 반복층은 격리를 유지했다.

120계획 모두 B640 검출에는 도달했다. 16개는 실제 선택 상자에서 전체 슬롯
인증에 실패했고, 63개는 보호 집합과 dHash 근접으로 제외됐다. 남은 숫자
41개는 모두 서로 다른 값이다. 승인된 최종 텐서는 두 자리 5개, 세 자리
36개이며 기존 bound reader loader로 실제 41개를 읽었다.

근접 대조에는 고정된 DC238 원본과 크롭, 합성 평가의 원본과 크롭, GEN9 검증
및 Dref 검증에서 복원한 원본·크롭 등 680개의 피처를 포함했다. 기존 GEN9
검증 분할을 그대로 보호했다. 새 출력은 훈련 집합으로만 지정하며, 이 작은
고정 외관으로 새 기기나 조명에서의 일반화는 측정하지 않았다. 새 훈련은
이 작업에서 실행하지 않았다.

~~~powershell
$expanded = 'assets_dev/train/_diag/controlled_reference_v2_expand_20261122'
& $py -B -u assets_dev/train/expand_controlled_reference_v2.py --approval "$cohort/sealed/adjudication.json" --out $expanded --per-layer 24
& $py -B assets_dev/train/reader_crnn.py measure --set $expanded
~~~

확장 출력의 plans.json과 attempts.json은 탈락을 포함해 전체 분모를
보존한다. adjudication.json에 보호 데이터와 조리법, B640 체크포인트,
봉인 판정, 훈련 manifest 해시를 기록했다.
