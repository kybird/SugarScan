# 합성 모델 개선 실험 프로토콜 — 야간 실행

2026-11-22 목표 재확인. 지원 범위에 속하는 실제 혈당계 사진 전체에서
정답 혈당값을 확정한 비율이 99%에 도달하도록 합성 생성기와 학습을 개선한다.
실촬은 관찰과 평가에만 사용한다. 값 라벨이 있는 DC238 207장의 99%는
205장이다. 이 개발 집합과 별도로 독립된 실제 촬영의 결과도 필요하다.
기존 검출기의 통과 수 178장과 정답 확정 116장을 운영 병목으로 기록했다.
작은 밴드와 잘못 작게 검출한 상자가 모두 있어 두 처치가 필요하다.
[크기·상자 진단](dc238-band-scale-20261122.md)

2026-11-20. 사용자 지시: 실험을 칸반으로 나누고 work-loop 실행, review는
서브에이전트 근거 검토로 자율 판단한다. 학습은 합성만 사용하고 실촬은 검수·평가에만 쓴다.
이 문서는 사전 명세이며 살아 있는 작업 목록은 kanban 카드다. 기존 계획의 상태를 중복 운영하지 않는다.
실제 산출물·결과·판정은 각 카드 Result와 보고서에 남긴다.

## 목표와 해석의 경계

목표는 지원 범위를 미리 정한 실촬 전체 양성에서 정답 값을 확정하는 비율99%다.
검출 실패·미확정을 분모에서 빼지 않는다. 확정된 표본 중 정확도는 별도 지표다.
99%는 목표이며 현재 달성이나 달성 가능성의 확정이 아니다. 오답 확정과 비혈당계
오확정도 함께 줄여야 하며, 평균 상승으로 새로운 오답을 숨기지 않는다.
실촬의 개인별 숫자·기기·원본 이미지는 학습 데이터로 복사하지 않는다.

축 기록은 다음 세 단계로 나눈다.

1. 고정 모델의 같은 입력에서 해당 축을 바꾸면 판독이 달라짐: 영향 확인.
2. 실촬과 합성이 해당 축에서 실제로 다름: 합성 결손의 근거.
3. 그 축만 합성 학습에서 보완하고 독립 입력에서 개선됨: 개선 효과 확인.

1만으로3을 주장하지 않는다. 실패 사례 한 장을 전체 분포의 대표로 삼지 않는다.
일반적인 데이터 증강 목록 대신 축별 개별 ID의 회수·소실·새 오답을 기록한다.

## 기존 증거로 제외하거나 재검증할 것

- GEN10B와GEN9에는 code/too_far가 없다. 추가 패키지 설명은 의도적 제외였다고 기록한다.
  코드 추가를 그대로 다시 시행하지 않고 기존 실패와 달라진 조건부터 명시한다.
- 리더 음성 손실0.5 실험은 정답 증가와 오확정 증가가 함께 있어 미채택됐다.
  그 반복이나 확신도 문턱 완화를 이번 주 전략으로 삼지 않는다.
- GEN10C가 추가됐지만 B/C의 시드 명칭만으로 픽셀 짝지음이나 줌 단독 인과를 보장하지 않는다.
- 과거 리더에는 optimizer/scheduler도 있다. epoch/acc만 있다는 설명은 바로잡는다.
- 검출기D의 실제 학습 코퍼스가B/C 중 무엇인지 checkpoint만으로 확정되지 않는다.
  관측된 스택 차이와 학습 데이터의 인과를 구분한다.

근거: `reader-weight-lab-20261119.md`, `gen10d-input-audit-review-20261119.md`,
supplement의 `transfer_meta/README.md`. 기존 결과는 재집계와 독립 추론 재현을 구분한다.

## E0 — 회색조와 최종 모델 입력의 동등성

현재 코드에서 검출기와 리더는1채널이다. 합성은OpenCV grayscale, 실촬 평가는
PIL L 또는OpenCV grayscale, 앱 사진은RGB 가중합, 카메라는Y평면을 쓴다.
검출기 정규화는/255, 리더는/255−0.5다. 컬러 사진을RGB3채널로 직접 넣는 구조는 아니다.

같은 EXIF 지향 사진에서 각 디코더의 회색조와 detector letterbox 및 reader144×96
입력을 저장해 비교한다. codec·반올림·YCbCr 처리 때문에 픽셀 완전 일치를 가정하지 않는다.
픽셀 차이와 실제 판정 차이를 구분한다. 카메라Y평면의 범위는 실제 프레임 없이
JPEG RGB 변환과 완전히 같다고 보증하지 않는다.

앱 사진 가져오기는 preprocessPhotoForEngine이 성공하면 슬롯 정렬 영상을 쓰고,
실패하면 원사진으로 넘어간다. 원사진 전체를 쓰는 데스크톱 평가와의 기하 차이를
색상 문제와 분리한다. 앱 동작은 이 검사만으로 변경하지 않는다.

## E1 — 새 학습 없는 스택 분리

주 행렬: B@640,C@640,D@640 × B/C/D 리더 각각 best/last =18조합.
보조 행렬: B@416,C@416 × 같은6리더 =12조합. 총30조합을 모두 남긴다.
각 검출 결과마다 같은 crop bytes를 모든 리더에 공유하고 입력 해시와 logits를 보존한다.
같은 사진에서30번 평가했다고 독립 표본 수를30배로 늘리지 않는다.

고정 게이트는 기존 평가 규약인 검출점수0.25, 면적비0.02, 판독확신0.85,
정수값10..600이다. 경계값 부동소수 흔들림도 그대로 보고하고 과거 앵커에
맞는 실행만 선택하지 않는다. 정지 이미지 대리평가와 실제 앱 안정화 통과는 구별한다.

새 출력에 baseline-lock, 원본/정답/소스/환경/모델 해시, ID별 단계·raw text·
confidence·검출상자·면적비·오답 전이를 남긴다. GEN9 학습 크롭은 학습 입력 진단이며
독립 시험이 아니다. 실사진 정답은 공용 보정 경로를 적용하고 모델 예측으로 만들지 않는다.

## E2 — 인식 영향 축의 고정 입력 실험

B@640+Bbest의 실제 입력 크롭을 출발점으로 고정 리더에서 다음 축을 따로 바꾼다.
밝기 오프셋, 대비, 초점 흐림, 유효 해상도, 작은 회전, 가장자리/프레이밍 민감도.
정확한 강도 목록은 probe 코드와 출력 설정에 고정한다. 여러 축을 동시에 바꾸지 않는다.
감지 단계에서 이미 탈락한 사진과 reader에 도달한 사진의 분모를 구별한다.

프레이밍으로 식별 획을 지운 조건은 판독 가능한 불변 양성이라고 가정하지 않는다.
전체 원값 타깃을 사용한 변화량은 민감도 진단이지 새 학습 정답의 정당화가 아니다.
실촬 실패와 대응 합성을 동일한 값·글리프·자간·빈 앞칸·기울기·대비·국소 가림으로
시각 대조하고, 실제 차이가 있는 축만 다음 학습 후보로 올린다.

축별 기록: 모집단과ID, 원본/입력 해시, 변경식·강도, baseline/변형 문자열·확신도·단계,
회수정답·잃은정답·새오답·사라진오답·음성오확정, 기기/방향/극성 층별 결과와 대표 이미지.
이 결과로 합성 결손을 자동 확정하지 않고 E3의 학습 후보를 좁힌다.

## E3 — 합성 축별 같은 예산의 학습 비교

시작 조건: 계약 review 완료, 실제 생성 경로의 독립 검사 통과, 그룹 분리와
실제 픽셀 검수, source/config 고정, E0/E1/E2 증거 및 후보 축의 선택 이유 기록.
후보 구조나 새 외부 데이터·가중치를 들이지 않는다. 앱 임계값도 고정한다.

예산·슬롯·시드는 아래 2026-11-21 사전등록 보완으로 고정한다. 기본 구성은 검출기
416학습/640추론, width1.5,stride16,2250업데이트, 양성128+음성32와 리더144×96,
3800업데이트, numeric96+검수blank32다. 이는 연구 운영 설계값이며 음성 비율의
최적성이나 과거 학습의 완전 재현을 주장하지 않는다. 워커·GPU·시간 비용도 기록한다.

첫 비교는 공통Dref/Rref를 두고, 검수 근거가 있는 후보만 선택한다.

| 후보 | 하나만 바꾸는 것 | 고정할 것 |
|---|---|---|
| Rvisibility | 추가 검수된 읽을 수 있는 가림/원경 양성의 노출 | Dref, 손실계수, 양·음성 슬롯 수, 초기화·스케줄 |
| Rhard | 최종 크롭이 reader blank로 검수된 합성 오검출의 구성 | Dref, 음성 수·손실가중치, 동일 양성·예산 |
| Dcontext | 동일값 혈당/코드 프레임의 문맥 대조 | Rref, 검출 음성 슬롯 수, 정상 양성·예산 |

Dcontext는 legacy 코드 추가의 반복이 아니다. 문맥 식별가능성 계약을 만족하고
리더의 문맥 없는 숫자 크롭에blank 타깃을 강요하지 않는 조건이어야 한다.
CODE 비가시·미확인 영상은 자동 음성이 아니며 계약에 따라ignore한다.
원경은 최종 크기 보정 결함과타깃 의미를 고친 뒤에만 후보화한다.
새 Rref도 schema v2 계약을 만족해야 한다. 불가독/unknown 전체값을 계속 가르치는
새 대조군은 만들지 않는다. 그 legacy 영향 진단은 E1에 남긴다.
no_device/off라는 이름이라도 최종 크롭에 시계 등 완전한 숫자열이 있으면
Rhard의 blank로 자동 등록하지 않고ignore한다. 검출 음성과리더 blank는 별개다.
Dcontext는 기존 code 전용 pose_scale과 RNG 소비 차이까지 통제해 계획을 공유한다.
같은 seed만으로 같은 몸체·기하·광학이라고 하지 않는다.

모든 후보를 무조건 학습하지 않는다. E2와 검수로 선택된축에 한정하며 그 선택은
실촬 최종 결과를 반복 열람해 유리한 시드·에폭을 고르는 과정과 분리한다.
초기 모델 해시·샘플/배치 순서·양성 및음성 노출·스텝·스케줄을 조건 간 비교한다.
타깃 수정으로 학습 대상이 달라지면 의도된 차이를명시하고 유효 노출량을 맞춘다.
입력 구성이 다른 후보의 전체 batch hash가 같을 수는 없다. 공통 양성의 순서와
초기화·슬롯 수·총 노출을 맞추고 처치로 바뀐 ID와 내용 해시를 따로 기록한다.

처음 한 시드는 도구·합성 입력 검증용이며 실촬 결과로 시드를 선택하지 않는다.
후보를 동결한 뒤 추가 두 시드로 같은예산 재검증한다. 마지막 고정스텝을 주모델로 쓰고
best는 독립 합성검증 규칙으로만 선택한다. warm start는 별도 탐색이며 인과 비교로 섞지 않는다.

## E3 사전등록 보완 — 2026-11-21 위임 판정

사용자의 handoff 자율 리뷰 위임에 따라 review-contracts가 실제 타깃과 소비 코드를
검토해 연구 실행 조건을 정했다. 이 절은 앞의 예산 제안을 구체화한다. 학습 실행과
카드 상태 변경은 루트 담당이며 이 검토에서는 수행하지 않았다.

### 현재 승인된 입력과 실행 가능한 범위

근거는 `controlled-reference-adjudication-20261121.md`와 그 명령이 출력한
`_diag/controlled_reference_adjudication_20261121_final/adjudication.json` 및
`bound_targets_v2.jsonl`이다. 독립 B 전사1인 n=64에서 1층 승인·7층 격리이고,
전수 certificate42유효·22전체 slot support 실패의 교집합은 numeric5개다.
그 다섯 값은 **41,52,63,74,85**이며 전부 `dark_on_light_t14_digits2`다.
3자리 numeric0, 승인 reader blank0이다. 원래 pending manifest는 변경하지 않는다.

현재 exact tensor의 해시 검사·로더 연결·유한 loss/gradient 확인을 위한 **별도
스모크 실행은 가능**하다. 반복 노출로 수가 늘어도 고유 supervised 입력은5개다.
스모크는 본 Rref나 세 시드 학습 효과 비교로 부르지 않으며 실촬 결과로 시드·스텝을
고르지 않는다. 실촬을 보더라도 입력 경로 진단으로만 기록한다.

**Dref/Rref 본 비교는 현재 입력만으로 활성화하지 않는다.** 이는 임의 최소 장수나
새 가독성 문턱을 만든 판정이 아니다. 다음처럼 선언된 입력 슬롯과 감독이 없다.

- Rref의 numeric 타깃에는 문자 `0`·`9`가 단 한 번도 없고 길이3 타깃도 없다.
  현재 CRNN의 0..9+CTC blank 클래스에서 이 두 숫자와 3자리 전체값을 지도하는
  양성 입력이 없으므로, 지원 범위인 2·3자리 판독의 공통 기준선으로 해석할 수 없다.
- blank32 슬롯에 넣을 **선택된 최종 crop의 부재 근거**가 있는 행이 없다. ignore59를
  blank로 바꾸거나, label 없음·검출 실패·장면 이름을 blank 정답으로 치환할 수 없다.
- 현재64행의 detector_target은 positive이며 reader 인증 실패22개도 detector 음성으로
  변하지 않는다. 이64개만으로 Dref의 음성32 슬롯은 채워지지 않는다. 다른 코퍼스의
  명시적 v2 detector negative는 별도로 검증·선택할 수 있지만 reader blank는 아니다.
- 고정된 학습/합성검증 입력의 장면 성분 분리, v2 detector 소비, 실제 혼합 배치 및
  인증 tensor 소비 경로까지 통합 실행 증거가 필요하다. 문서·sidecar 존재로 대체하지 않는다.

위 결손은 Rref 본 비교의 활성화 조건이지 Dref 개발 전체를 금지하는 조건이 아니다.
검출기용 입력/음성·장면 분리·v2 소비가 준비되면 Dref 학습은 리더 가독 승인과 별개로
진행할 수 있다. 그때에도 Rref/Rhard까지 준비됐다고 표시하지 않는다.

### 실제 loader 검토와 입력 계약

읽어 확인한 소비자: `reader_crnn.py:BandCrops.__init__/__getitem__/run_epoch`,
`run_reader_weight_lab.py:tensor_crops/train`, `train_band.py:CocoBand/NegRatioBatchSampler/run`.

- `BandCrops`는 legacy `manifest.label`을 읽고 `label or ""`로 null을 CTC 길이0에
  넣는다. v2 reader_target_kind, ignore, 증거 해시, bound tensor를 읽지 않는다.
  새 sidecar를 이 경로의 legacy manifest로 투영해 개선 학습을 시작하지 않는다.
- `BandCrops.__getitem__`의 우·하단은 `int(round(x1/y1))`지만 controlled certificate의
  `pixel_crop_box`는 `int(x1/y1)` 절삭이다. 같은 float box라고 exact tensor가 같다고
  가정할 수 없다. 현재 인증은 저장된 정확한 `.npy`에 묶이며 재크롭을 거치지 않는다.
- `run_reader_weight_lab`의 배치는 전체 pool permutation을128개씩 자르므로
  양·blank 수가 고정 슬롯이 아니고 마지막 배치도 작아질 수 있다. 과거 손실가중치
  실험의 재현자로 남기며 새96+32 사전등록 실행기로 그대로 사용하지 않는다.
- 기존 `CocoBand` legacy 분기는 COCO box가 있으면 양성이고, 없을 때 has_band=0만
  음성으로 받았다. 후속 `detector_v2_inputs.py` 통합은 실제 targets_v2.jsonl을
  ID·PNG hash·실제크기에 묶고 positive는 sidecar box만 사용한다. negative는 명시
  타깃일 때만 포함하고 ignore는 제외한다. versioned manifest의 sidecar 부재도
  legacy로 우회하지 않는다. 실제 생성 코퍼스6장에서 positive1/negative2/ignore3과
  mixed batch·assignment까지 확인했다(`detector-v2-consumer-integration-20261121.md`).
  이 통합은 장면분리/검수 pool이나 Dref 학습의 완료가 아니다.

루트의 `certified_reader_inputs.py`와 `BandCrops`의 새 bound-target 분기를 독립적으로
읽고 `python -B -m unittest test_certified_reader_inputs`를 실행해4tests OK를 확인했다.
승인 numeric/명시blank 선택, ignore 제외, image/crop/tensor/npy 해시와 shape/dtype,
crop와 normalized tensor 동일성, 변형·다른 box 거부가 연결됐다. raw targets_v2 및
versioned manifest의 legacy fallback도 거부한다. 이 새 경로는 위 legacy 위험을
피하지만 **고정96+32 혼합 sampler와3800update 본 비교 실행 완료를 뜻하지 않는다**.
numeric5/blank0 상태에서는 loss용 blank를 발명하지 않고 본 비교 batch 구성 요청을
명시적으로 거부해야 한다.
온라인 jitter/blur/rotation/contrast/재resize는 끈다. 그런 변형은 새 최종 입력으로
재인증하거나 ignore해야 하며 기존 certificate를 그대로 붙이지 않는다.

### 고정 슬롯·예산·초기화

세 시드는 **2026112001,2026112002,2026112003**이다. 순서대로 모두 실행하며 첫 시드
결과로 교체하지 않는다. 사전등록 이후 타깃·조리법·슬롯이 바뀌면 새 실험 ID/config를
만들고 첫 시드부터 다시 비교한다. 검사만을 위한 작은 smoke는 이 세 시드 결과에 섞지 않는다.

| 항목 | Dref 및 Dcontext | Rref 및 Rvisibility/Rhard |
|---|---|---|
| 구조 | 현 BandNet width1.5,stride16 | 현 CRNN,0..9+blank10 |
| 입력 | grayscale416,/255; 추론640 | 인증 float32[1,96,144],uint8/255−0.5 |
| 업데이트 | 2250 | 3800 |
| 매 업데이트 | detector positive128 + negative32 | numeric96 + 검수blank32 |
| 계획 노출 | positive288000,negative72000 | numeric364800,blank121600 |
| optimizer | AdamW,lr0.008,weight_decay0.0005 | Adam,lr0.001,weight_decay0 |
| 일정 | train_band의100step warmup+cosine,lr하한은최대의0.01 | 매update cosine,3800에서lr0,warmup없음 |
| 손실 | 현BCE objectness,pos_w50,box_w2,radius1.5,under_w1 | numeric CTC평균+1.0×blank CTC평균,blank10,zero_infinity=True |
| 라벨 여유 | grow0.06을 모든조건 동일 적용 | 추가 crop/기하변형 없음 |
| 온라인 증강 | off; frame승인이 필요한CODE가 변형으로 사라지지 않게 함 | jitter0,aug=False,paddle_aug=False |
| 주 checkpoint | 마지막2250update | 마지막3800update |

이 표의 노출량은 **계획 산술값**이며 측정된 학습 성적이 아니다. detector의 grow와
학습 letterbox는 공통 라벨 정책으로 config에 남기고 평가 게이트·상자를 바꾸지 않는다.
새 생성/크롭 축만 비교하므로 온라인 증강을 끄는 새 통제 계보다. 과거 GEN10 학습의
augmentation까지 재현하는 계보와 섞지 않는다. 구조/손실 구현과 환경은 소스 해시로 고정한다.

시드별 모델은 외부 가중치 없이 새로 초기화한다. 같은 구조의 대조/후보는 시드별
**동일 초기 state_dict bytes**를 공유하고 hash로 확인한다. D와R 서로의 hash가
같아야 한다는 뜻은 아니다. warm start·resume를 새 초기화 비교에 섞지 않는다.

배치는 numeric/blank 또는 detector positive/negative의 별도 결정적 스트림에서
고정 슬롯 수를 뽑는다. 작은 pool의 반복/복원 추출은 허용하되 고유 ID 수와 반복 횟수를
공개한다. tail batch를 줄이지 않고, 없는 pool을 다른 타깃으로 채우거나 총 배치를
줄여 예산을 맞춘 것으로 처리하지 않는다. 공통 슬롯의 ID/순서/tensor hash, 대체 슬롯의
ID/내용 hash, 두 pool의 노출 수 및 초기화/optimizer/scheduler 상태를 보존한다.

시드별 Dref_s를 Rref_s/Rvisibility_s/Rhard_s 평가에 공통으로 사용한다. Dcontext_s는
같은 시드의 Rref_s를 고정한다. reader 학습용 양성은 승인된 정확한 tensor pool로
고정할 수 있고, 그 출처 detector hash를 기록한다. 새 Dref_s box로 재크롭했다면
새 tensor이므로 이전 인증을 재사용하지 않는다. Rhard의 오검출 mining은 같은
Dref_s와 동일 detector gate로 하며, 대응 Rref_s의 baseline blank pool도 먼저 고정한다.

### 후보별 처치와 활성화 조건

| 후보 | 바뀌는 슬롯 | 활성화에 필요한 실제 증거 | 현재 판정 |
|---|---|---|---|
| Rvisibility | numeric96 중32를 검수된 가림/원경 numeric으로 교체; 나머지64와blank32 공통 | 최종crop 완전값 승인·PNG/crop/tensor binding 및 단독축 계획·독립검증 | 현5개는 가림/원경 후보가 아니며 미활성 |
| Rhard | blank32 중16을 Dref_s 오검출에서 승인된hard blank로 교체; 나머지blank16/numeric96 공통 | 최종crop에 대상숫자열이 없다는 검수·바인딩, 손실계수1.0 고정, baseline/hard pool 중복 기록 | 승인hard blank0이므로 미활성 |
| Dcontext | detector negative32 중16을 동일값CODE frame negative로 교체; positive128/나머지negative16 공통 | 공유 plan/RNG/geometry, 최종frame CODE문맥의 실제식별 승인과hash, ignore제외하는detector view | 문맥 기하진단만 있고 승인된CODE구성은 아직 없어 미활성 |

32/16 교체량은 효과나 최적 비율의 관측치가 아닌 **사전 연구 설계값**이다.
고정 슬롯에 복원 추출은 허용하므로 임의 최소 코퍼스 장수를 합격선으로 추가하지 않는다.
단, 필요한 의미의 타깃 pool이0이면 해당 처치는 구성할 수 없다. 실험 전 train/합성val의
scene-group와 공유 구성요소 연결을 분리하고 ID·이미지/크롭 해시 중복을 확인한다.
복제된5개 tensor를 독립 검증 표본으로 세지 않는다.

Dcontext의 새 experimental_v2 renderer는 같은값·pose·몸체/배경 대조를 지원한다
(`render-target-contract-fix-20261121.md`). 그러나 CODE의 최종 legibility는 unknown이고
현재 v2 code 타깃은 detector/reader ignore다. 렌더 기능 존재를 음성 승인으로 바꾸지 않는다.
off/no_device의 계획 기반 detector negative가 있어도 임의 최종 reader crop의 blank를
뜻하지 않는다. 보조시각·계산기·모자이크의 완전한 숫자열에는 자동 blank를 강요하지 않는다.

### 감독 확장의 실용적인 다음 입력

우선 기존 합성 코퍼스의 **실제 detector crop을 최종144×96 tensor로 고정**해
익명 검수하는 방법을 쓸 수 있다. 값·생성 원천정보·모델 예측을 가린 채 완전값을
전사하고, 봉인 후 원천값/전체 field 포함 여부를 대조한다. 이 경로로 현재 빠진0·9,
3자리·반전극성·blank를 포함한 numeric/blank pool을 만들 수 있으나, 아직 승인된
pool이 존재한다는 뜻은 아니다. 기존 real 사진을 학습 입력이나 배경으로 복사하지 않는다.

수작업을 줄이는 다른 방법은 승인된 `dark_on_light_t14_digits2` 조리법에서 새 값을
합성하고, **새 actual crop마다 전수 certificate**를 받는 것이다. 같은 승인층 안의
값 확장은 개별 인간전사 완료와 다르다. 현재 adjudicator는 고정64 cohort 전용이므로
새 행의 plan/image/crop/tensor와 승인층을 연결하는 별도 export 검증이 필요하다.
0·9를 포함한 새 값에서 certificate가 통과할지는 실제 생성 전에는 모른다.

격리된3자리/반전/두께 층은 단순 재전사나 계획값 복사로 해제하지 않는다. glyph/배치/
crop 보존을 고친 새 recipe 버전과 독립 blind 검수를 거친 뒤 개별 인증한다.
기존22개 full-slot support 실패 행을 사람이 읽었다는 이유로 자동 승격하지 않는다.
blank 역시 대상 숫자열 없는 최종crop에 대한 별도 검수/구성 증명이 필요하다.
코퍼스 이름, 렌더 옵션, 빈 GT, 모델의 빈 출력은 그 증명을 대신하지 않는다.

### 본 비교 직전 동결 기록

실행 config에는 승인 sidecar와 plan/조리법/장면 분리·검수 증거·평가 GT·원본 모델·
전처리·소스·환경 hash, 선택된 양성/음성 pool의 ID와 tensor/file hash를 기록한다.
세 시드별 초기 state hash와 **정확히 고정된 매 step 슬롯 index 배열/hash**를
학습 전에 저장한다. 검수/타깃 누락·hash drift·pool 부재·ignore의 손실 유입이 있으면
그 실행은 본 비교로 시작하지 않는다. 이는 현재 빠진 입력 계약의 확인이며 새99% 게이트가 아니다.

후보별 활성화 증거가 모인 시점에 config와 이 절을 대조해 동결한다. 연구 선별의
필요조건은 `overnight-contract-decisions-20261120.md`대로 **세 시드 평균 정답 확정 증가,
2/3시드 이상 증가, 평균 오답 확정 비증가, 평균 함정 확정 비증가**다. 모든 시드의
새 오답·기존 정답 소실·함정 악화 ID를 공개한다. 하나의 tiny smoke 성공을 이 판정으로
바꾸거나 승인 안 된 감독을 넣어 예산만 채우지 않는다. 제품/실기기 및99%목표 판정은
아래 별도 절을 유지한다.

## 연구 판정과 배포 판정

합성 독립 검증 및 실제 사진 개발 집합을 분리하고 최종 표에는 모든시드를 남긴다.
연구 후보는 평균 정답 증가와 오답/함정 비증가를 함께 요구하는 보수적 규칙을
review 에이전트가 사전 확정한다. 새 오답ID와 최악 기기 성적도 함께 공개한다.
임계값완화나 모델별 서로 다른게이트로 후보를 구제하지 않는다.

DC238과기존Datumo는 개발에 사용된 집합이다. 이결과로 새로운 실환경99%를
달성했다고 말하지 않는다. 작은함정 표본의0건도 실제 발생률0의 증거가아니다.
실기기·라이브·지연 기준은 실제 측정 없이 완료로 표시하지 않는다. 야간 자율판단은
연구 비교를 진행하는 권한이며 앱 배포나 외부공개를 승인한 것으로 해석하지 않는다.

카드Result에는 채택/미채택/효과불명, 반례와미검증범위를 명시한다.
적절한후보가없으면 축을억지로채택하지않고 기존모델을보존한다.
