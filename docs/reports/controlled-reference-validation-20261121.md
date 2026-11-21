# 관측 가능한 controlled reference 구현과 검증

2026-11-21. 기존 noisy 합성기·코퍼스·앱·모델은 바꾸지 않았다.
새로운 제한된 reference 조리법을 만들었으며 실제 실촬 광학 분포나
사람 가독성·실촬99% 달성을 보증하는 구현이 아니다.

## 구현

- `controlled_reference.py`: 자체 직사각형 primitive 7-segment와 기기 몸체·LCD·버튼을
  그린다. noise, blur, ghost, kill, 가림, 그림자, 반사, 원근을 포함하지 않는다.
- `controlled_reference_check.py`: renderer를 import하지 않고 독립 ABCDEFG 비트 규약과
  NumPy raster로 같은 조리법을 재구성한다. 원본 renderer는 별도 세그먼트 이름 목록과
  OpenCV 사각형 렌더를 사용한다. 잘못된 glyph를 둘이 함께 믿는 단순 label 비교가 아니다.
- `test_controlled_reference.py`: 실제 renderer 오류를 주입하는 focused CPU 검사.

고정 출력 팔레트·글리프 크기·구도·굵기는 이 조리법의 설계값이다.
그 값을 일반 사진의 사람 가독성 분류 threshold로 쓰지 않는다.
checker의 segment core 침식은 anti-alias 경계 한 픽셀에 의존하지 않는 보수적
정보 보존 검사이며, 인간이 읽을 수 있다는 측정 임계값이나 성능 보증이 아니다.

## 계획과 실제 입력

첫 cohort는 극성2 × 굵기2 × 두/세자리2의8층에 각8계획, 총64개다.
계획은 추론 전에 plan.json에 저장되며0~9의 글리프가 포함된다.
블라인드 전사를 통해 모든 가능한 값의 개별 전사가 끝났다고 확대하지 않는다.

자체 학습한 기존 `ps10b_det_neg25.pt`를 동결해640 추론했다.
검출 점수0.25와 면적비0.02 게이트를 적용하고 **실제 예측 상자**를 원사진 좌표로
되돌려 잘라144×96으로 리사이즈했다. 숫자를 알기 위해 OCR 리더를 돌리지 않았다.
GT 상자로 인증한 뒤 다른 상자로 학습시키는 경로는 없다.

전수 certificate는 다음을 검사한다.

- 실제 원이미지가 조리법의 독립 재구성 raster와 정확히 같은가
- 모든 자릿수의 선언된 전체 필드 지원영역이 실제 detector crop 안에 있는가
- 숫자 슬롯끼리 겹치지 않고 최종144×96이 선택한 상자의 실제 resize와 같은가
- 각 자리의7개 on/off segment core에 명시된 잉크/바탕 클래스가 남는가
- 각 자리를 다른9개 숫자로 바꾼 counterfactual 최종 raster가 실제 입력과 다른가
- 원이미지·crop·정규화 tensor의 해시와 정확한 상자·source value가 binding되는가

certificate에는 자릿수별 실제 비트, 다른 숫자9개의 raster 해시와 다른 픽셀 수,
recipe plan·소스·glyph family·검출기 가중치의 출처를 남긴다.
광학 차이를 반영하는 font나 외부 이미지·가중치는 새로 가져오지 않았다.

## 명령과 출력

저장소 루트, 기존 환경만 사용한다. --out은 존재하지 않는 새 폴더여야 한다.

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u assets_dev/train/controlled_reference.py --out assets_dev/train/_diag/controlled_reference_20261121
Push-Location assets_dev/train
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -m unittest test_controlled_reference -v
Pop-Location
```

canonical 산출물은 `_diag/controlled_reference_20261121/`다.
계획64개 중 construction42개 통과,22개는 actual detector crop의 digit-field
support 잘림으로 거부됐다. 거부한 계획과 사유를 유지하고 재추출하지 않았다.
64개 모두 현재 reader_target_kind=ignore, reader_label=null, legibility=unknown,
cohort_status=pending이다. 소수 검수나 자동 검사만으로 numeric 승격하지 않았다.

독립 검수자는 blind_manifest.json과 익명 crop만 읽어야 한다.
blind_key.json·plan.json·manifest.jsonl·certificate는 봉인 대조 담당자가 읽는다.
검수에 실패/ambiguous가 나오면 해당 층을 quarantine한다. 새 recipe를 만들면
새 버전과 새 검수를 수행하며 실패한 출력은 삭제하지 않는다.

초기 구현 중 `_v1`, `_v1_final` 출력도 보존했다. 최종 checker에 counterfactual
raster 증거를 보강한 뒤 canonical 경로로 다시 생성했다. 동일한 고정64계획이며
직전 `_v1_final`과 canonical의 익명 token 및 image SHA-256이 전부 같음을 대조했다.
중복 실행을128개의 독립 표본으로 세지 않는다. 먼저 시작한 blind 검수는 token과
image hash로 동일 입력임을 확인한 경우에만 canonical 증거에 연결할 수 있다.

## 검증 결과와 남은 조건

focused unittest11개가 통과했다. 잘못된 숫자 glyph, stroke 누락, 슬롯 overlap,
잘린 actual crop, 최종 pixels 교체, tensor hash 불일치, 대안 패턴 alias,
리사이즈로 정보가 붕괴한 입력, 불법 값과 미지원 recipe를 거부한다.
양성 fixture는 certificate가 일치하는 정확한 tensor에만 binding된다.

독립 blind cohort 결과와 층별 허용 판정은 아직 이 보고서에서 확정하지 않는다.
카드의 구현·고의 오염 검사 AC만 근거로 체크하고, cohort 승인 AC는 보류한다.
향후 numeric 학습에는 승인된 cohort 방법과 해당 행의 전수 certificate가 모두
필요하다. 학습 jitter·추가 blur·crop 교체가 일어나면 인증서를 재검증하거나 거부해야 한다.
이번 reference만으로 realistic photometry나 실촬99%를 해결했다고 보고하지 않는다.

## 후속 봉인 대조 — 2026-11-21

위 보류 조건은 독립 B 전사 1회(64개)를 canonical token/실제 crop hash에 연결한
엄격 adjudicator 실행으로 판정했다. 결과와 재현 명령은
`controlled-reference-adjudication-20261121.md`에 기록했다. 54개 전사 일치,
10개 불일치로 8층 중 1층 승인·7층 격리다. 개별 certificate는 42개 유효·22개
전체 slot support 실패를 유지하며, 두 조건의 교집합인 5개만 새 bound sidecar에서
numeric이다. 원래 64개 ignore/pending manifest는 그대로 보존했다. construction
및 대조 오류 주입 29개 테스트를 통과했다. 이 후속 판정이 앞 절의 cohort 보류를
대체하며 noisy 데이터·미검수 변형·실촬 및 배포 승인을 확장하지 않는다.
