# 숫자 픽셀을 고정한 배경 교체 대조

V2의 각 층에서 계획 두 개를 결정적으로 선택했다. 16개 장면 각각에서
밝은 배경 그라데이션과 완만한 직물 무늬를 그렸다. 516×896 프레임과
몸체 영역 전체의 원픽셀을 공유하므로 LCD, 숫자 획, 극성, 카메라
좌표가 그대로 유지된다. 두 배경은 숫자, 기기 문맥 또는 광학 열화를
추가하지 않는다.

각 프레임에서 기존 CPU B640을 실제로 재실행한다. B640이 택한
상자로 표준 절삭 및 144×96 리사이즈를 한다. V2 독립 checker가
동일 상자에서 자릿수와 획을 확인한 뒤, 몸체로만 보간된 영역의 픽셀이
배경을 바꾼 실제 크롭에서도 일치하는지 검사한다. 실제 크롭과 float32
텐서의 해시를 따로 기록한다. 게이트 실패나 구조 실패는 유지한다.

DC238과 합성 평가, GEN9 검증과 Dref 검증의 보호 원본·크롭과
장면 ID, exact, dHash 근접을 대조한다. 구조 인증과 보호 비교를
통과한 실제 크롭만 별도 익명 큐에 넣는다. 큐의 모든 입력은 독립
전사 판정 전까지 ignore다.

## 실제 결과

| 배경 | 계획 | B640 도달 | 구조 인증 | 보호 비교 통과 | 익명 검수 후보 |
|---|---:|---:|---:|---:|---:|
| 밝은 그라데이션 | 16 | 16 | 14 | 5 | 4 |
| 직물 무늬 | 16 | 16 | 12 | 14 | 11 |

보호 피처는 680개다. 구조 인증에서 실패한 6건의 이유는 모두 실제
예측 상자가 전체 숫자 슬롯을 담지 못한 경우였다. 원본 몸체 픽셀을
고정한 상황에서도 이 차이가 나타났다. 직물 무늬에서는 보호 집합의
근접 제약을 통과한 건수가 많았고, 구조 인증은 밝은 배경에서 더
많았다. 익명 후보 15개는 두 조건에서 걸러 남은 교집합이다.

독립 검수자가 익명 크롭 15개를 전사했고, 15개 모두 봉인한 원값과
일치했다. 서로 다른 배경에서 한 쌍의 최종 크롭 픽셀이 완전히 같았다.
이 중복을 한 건으로 세면 고유 숫자 크롭은 14개이고, 원래 장면 그룹은
11개다. 대조 단계에서 원본 프레임, 공개·봉인 크롭, B640 상자와
최종 텐서 해시를 다시 확인했다. 판정의 적용 범위는 전사된 정확한
크롭이다. 배경 조리법 전체나 실촬 판독률을 평가한 수치는 아니다.

## 재현

PowerShell에서 아래 명령을 실행한다. 출력 폴더는 새 경로를 준다.

~~~powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
$out = 'assets_dev/train/_diag/controlled_v2_background_20261122'
& $py -B -u assets_dev/train/probe_controlled_v2_background.py --out $out
& $py -B -u assets_dev/train/adjudicate_controlled_v2_background.py --cohort $out --review "$out/review_a.json" --review-sha256 b94fddbf654ff45d4e855edc2dac4e9ce11c52aba4bf3de58faa39aff103574f --out "$out/sealed/adjudication.json"
Push-Location assets_dev/train
& $py -B -m unittest test_probe_controlled_v2_background -v
Pop-Location
~~~

두 focused test에서 몸체 픽셀의 실제 보존과 LCD 또는 크롭 변조의 거부를
확인했다. summary.json에 실행 소스, 체크포인트, 보호 입력 및 결과 해시를
기록한다. 검수자는 public/manifest.json과 해당 익명 이미지만 본다.
대조 명령에는 위 SHA-256과 일치하는 독립 전사 원본이 필요하다.
