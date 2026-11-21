# Procedural clean tier의 합성 타깃 활용 규약 제안

status: draft — 루트 검토용 제안이며 기존 계약·소스·라벨을 변경하지 않는다.

## 필요한 구분

현재 무작위 렌더 전체를 생성 계획의 값만 보고 numeric으로 승인해서는 안 된다.
반대로 합성의 모든 행에 독립 사람이 전사를 해야만 숫자 라벨을 사용할 수 있다는
규약도 필수는 아니다. **값을 관측 가능하게 만드는 제한된 렌더 구성과 이를 확인하는
전수 자동 증거**를 하나의 검증된 데이터 생성 방법으로 삼을 수 있다.

두 증거를 구분한다.

- construction certificate: 선언한 숫자 정보가 최종 학습 픽셀에 남았음을 표본마다 검사.
- blind cohort QA: 그 생성 방법이 사람이 읽는 숫자와 어긋나는 렌더 오류를 내는지
  프로파일·글리프·기하 층별로 독립 검수. 개별 미검수 행의 사람 전사를 대신했다고 쓰지 않는다.

이 제안은 기존 unknown 행의 상태를 바꾸지 않는다. 새 clean recipe로 생성하고
정확한 최종 crop에 인증서를 발행한 행에만 별도 근거를 부여한다.

## 현재 코드에서 곧바로 clean이라고 부를 수 없는 이유

근거는 `assets_dev/train/synth_panel.py`의 다음 경로다.

- `_render_once`의 c_deg는 `trait`로 주입할 수 있지만 기본값은 저대비를 포함한다.
- `ghost`와 세그먼트 kill/subtle/offghost/slotghost는 별도 확률로 나온다.
  `_draw_digit_uniform` 주석은 **약화된 획도 glyph plane에는 온전한 기하로 남긴다**고 명시한다.
  그러므로 glyph_mask 면적이 온전하다는 사실은 실제 획이 보인다는 증명이 아니다.
- `BAND_SHADOW_P`, `BAND_REFLECT_P`, `SHADOW_STREAK_P`, `BAND_CLIP_P` 이외에도
  unconditional Gaussian noise, 확률적 blur, gain/offset, vignette, local shadow,
  general glare가 있다. 상수 몇 개를 0으로 만드는 것만으로 이를 끌 수 없다.
- 최종 카메라 워프 뒤 LOWC_GRAIN, 외부 `degrade`, 리더의 실제 검출 상자 크롭,
  144×96 리사이즈가 더해진다. 패널 시점 증거만으로 최종 학습 입력을 보증할 수 없다.
- `BandCrops`의 jitter/aug/paddle_aug는 이미 승인한 crop을 다시 바꿀 수 있다.

따라서 clean recipe는 암묵적 전역 상태나 '이번에는 운 좋게 괜찮은 시드'가 아니라
모든 관련 사건의 켜짐/꺼짐과 변환 순서가 적힌 명시적 계획이어야 한다.

## 실행 가능한 최소 clean recipe

첫 단계는 어려운 장면을 모두 재현하는 것이 아니라 올바른 숫자 감독 신호의
출발점을 만든다. legacy 재현 모드는 그대로 둔다.

1. `screen_mode=glucose`, 주 숫자 렌더 켬. 값·글리프 variant·7 형태·자릿수·극성을 기록한다.
2. 원래 활성 세그먼트의 부분 약화·소거, off 세그 추가, 빈 슬롯 잔상은 끈다.
3. 숫자에 닿는 가림·국소 그림자·반사·glare는 끈다. 초기는 숫자 영역에서 noise/blur와
   가변 광학 열화를 끈다. 배경·몸체·요소 배치는 유지할 수 있으나 주 숫자와 겹치면 안 된다.
4. 주 숫자와 바탕은 profile의 명시된 palette를 사용한다. 밝기 정규화/모노톤 변환을
   허용하려면 최종 두 클래스가 분리되고 clipping으로 숫자 정보가 합쳐지지 않았는지 검사한다.
   이는 '대비가 임의의 X보다 크면 읽힌다'라는 분류기가 아니다.
5. 초기 카메라 조건은 정면·비잘림으로 제한한다. 배경/몸체 크기와 위치는 다양화하되,
   최종 실제 reader crop의 숫자 지원영역 포함 조건을 만족해야 한다.
6. 실제 학습에 쓸 검출 상자에서 자르고 정상 배포 resize/정규화를 적용한다.
   GT 상자로만 인증한 뒤 검출기 상자로 학습하는 교체는 금지한다.
7. 최초 비교의 reader jitter/aug/paddle_aug는 끈다. 향후 on-the-fly 변형을 켜려면
   변형 후 입력에서 인증서를 다시 검사하거나, 사전 검증한 변형 입력을 고정해 사용한다.

단순히 `c_deg=1`이라거나 가로/세로 크기가 어느 값 이상이라는 이유로 인증하지 않는다.
현재 함수가 이러한 recipe를 표현하지 못하므로 명시적 계획·진단을 추가하는 구현이
필요하다. 기존 `trait`가 모든 항목을 이미 지원한다고 간주해서는 안 된다.

## 전수 자동 검사에서 보증할 수 있는 것

각 행은 source value와 별개로 최종 RGB/gray 이미지 및 실제 reader crop의 해시,
recipe 버전·소스/폰트/profile/override 해시, 실제 crop 좌표와 변환 계획을 묶는다.
인증서의 핵심은 주 숫자 전체의 union box 하나가 아니라 **자릿수별 획 정보**다.

- 기하: 모든 주 자릿수의 필요한 실제 raster 지원영역이 최종 이미지와 최종 reader crop에
  포함되는지 검사한다. padding의 일부 잘림과 정보 획의 잘림을 구분한다.
- 배치: 주 숫자끼리 또는 보조 숫자·아이콘·문맥과 겹쳐 다른 숫자로 합쳐지지 않는지 검사한다.
- 렌더: 계획한 각 자릿수가 실제로 렌더됐고 폰트 fallback/빈 마스크가 없는지 확인한다.
- 정보 보존: 최종 raster에서 각 자릿수의 on/off 세그먼트의 구분 증거가 남는지 검사한다.
  값 범위와 variant에 따른 독립 7-segment 규약을 대조한다. generator가 내준 문자열을
  다시 비교하는 자기일관성 검사만으로 끝내지 않는다.
- 대안 구분: 동일 조건에서 다른 숫자로 바꾼 counterfactual raster와 구별할 증거가 남는지
  확인한다. 작은 글리프·과축소·리샘플링으로 서로 다른 숫자가 같은 출력으로 붕괴하면 실패다.
- 광학: recipe에서 금지한 사건이 실제로 적용되지 않았고, 최종 pixel이 선언한 클래스와
  변환 계획에 맞는지 검사한다. kill 전 기하 mask가 살아 있다는 검사는 불충분하다.
- 하류: 인증한 crop hash와 dataset이 실제 반환한 uint8 및 정규화 tensor의 출처를 결합한다.

이 자동 검사는 설계된 숫자 정보의 존재·구별 가능성과 데이터 정합을 보증한다.
사람 가독성·실사진 유사성·현재 OCR의 정답 여부를 모두 보증하는 것은 아니다.
픽셀 한 개의 차이만 남는 이론적 구분도 현실적인 가독성 보증으로는 약하므로,
그런 경계 사례는 위험층으로 분리해 blind QA를 통과하기 전까지 학습 승인하지 않는다.

측정·인증 코드는 생성기와 독립 경로에서 고의 오류를 검출해야 한다.
예: 획 하나 지움, 자리 하나 잘림, on/off 혼합, zero-size glyph, 이웃 숫자 합침,
resize로 두 글리프가 같아지는 경우, 승인 후 crop 변경과 hash 불일치.
독립 OCR 모델의 예측이 생성 라벨과 같다는 것을 인증 기준으로 사용하지 않는다.

## blind QA는 생성 방법의 검증이며 개별 전사를 대체했다고 하지 않는다

검수 단위는 renderer recipe × profile/글리프계열 × 극성 × 자릿수 × 기하 층이다.
전량에서 고정된 난수로 층화 추출하고, 별도로 자동 검사 경계 사례를 모은다.
확률 표본과 의도적으로 어려운 표본을 합쳐 오류율을 계산하지 않는다.

익명화된 최종 reader crop만 보고 원값 없이 전사한다. B/D처럼 같은 원장면의
크롭 쌍은 한 장면 군집이며 두 독립 이미지라고 세지 않는다.
모호함·읽기 실패·틀린 전사는 모두 해당 층의 QA 이슈로 남긴다.
일치한 소수 예시가 미검수 전체의 개별 승인이 되지는 않는다.

recipe 검수의 샘플 크기와 허용 실패 규칙은 결과를 보기 전에 정한다.
처음 관찰된 실패는 해당 층을 quarantine하고 원인을 고친 뒤 새 해시의 recipe를
재검수한다. 일부 실패 행만 버리고 같은 방법 전체가 검증됐다고 쓰지 않는다.
승인된 층의 신규 행은 전수 construction certificate가 있고 정확한 최종 입력에
묶였을 때 numeric에 들어간다. 출력에는 근거를 `procedural_clean_certificate`와
cohort QA 버전으로 명시하고 `reviewed_final_crop`라고 거짓 표기하지 않는다.

가독성 상태에 별도 `construction_verified` 구분을 도입할지, `readable`의 증거 방법을
확장할지는 루트가 계약 및 validator와 함께 결정해야 한다. 현재 validator를 우회하기
위해 임의의 상태 문자열을 먼저 넣지 않는다.

## 확장 tier와 ignore 기준

clean tier 다음에는 한 번에 한 축만 열어 mild tier를 만든다. 작은 회전·원근·
밝기/대비·약한 blur·리사이즈는 각각 독립된 recipe와 최종 입력 인증 및 blind QA를
필요로 한다. 기존 frozen-reader sensitivity 결과는 이러한 QA의 시험 축 후보이며
어느 강도가 label-preserving이라고 증명한 것은 아니다.

다음은 별도 최종 crop 독립 검수나 충분한 다른 근거가 없으면 reader ignore다.

- 특정 active segment kill/subtle 또는 offghost/slotghost가 숫자 정체성을 모호하게 만드는 경우
- 실제 crop에 필요한 획이 사라진 부분 가림·부분 크롭·고회전 경계
- 가림/그림자/glare/노이즈/저대비/강한 blur가 겹쳐 counterfactual 구분 증거가 붕괴한 경우
- far에서 축소 후 획이 합쳐진 경우. 거리 설정만으로 blank/negative로 바꾸지 않는다.
- CODE나 다른 기기의 숫자 크롭처럼 문맥이 제거돼 혈당 숫자와 구별되지 않는 경우
- off_lcd/no_device라도 제안 크롭에 보조 시간·세그 방해물 숫자가 들어온 경우

정보 없는 행을 ignore하는 것은 평가에서 숨기는 것이 아니다. 별도 거절/품질층에서
모델의 오확정 여부를 계속 센다. detector_target은 독립된 프레임 문맥/위치 계약을 따른다.

## 연구가 진행되기 위한 데이터 운영

기존 legacy 12k를 일괄 numeric으로 승격시키지 않는다. 새 clean recipe는 처음부터
명확한 라벨을 가진 감독 신호를 만들고, 기존 강열화는 평가/검수 큐로 보존한다.
clean을 12k 만들더라도 detector용 원장면 수, reader 인증 합격 수, ignore 수를
각각 기록한다. reader positive quota를 채우려면 미리 선언된 clean 계획에서 추가
장면을 생성하고 ID·거절 이유·층별 수락률을 남긴다. 몰래 재추출해 분포를 바꾸지 않는다.

clean-only는 실촬 일반화에 필요한 열화·문맥 범위를 다 덮지 않는다.
이는 라벨 노이즈를 피한 기준선을 확보하는 방법이며 실촬99% 해결책으로 주장하지 않는다.
mild tier를 한 축씩 추가한 같은 예산의 학습 비교와 독립 실사진 평가가 다음 단계다.

## 루트 검토를 위한 허용·금지 판정안

### 조건부 허용할 수 있는 것

- 원래 noisy 렌더와 분리된 `controlled_reference`를 새 artifact로 만드는 것.
  canonical 7-segment의 자리·활성 획·비활성 획과 실제 최종 tensor의 관계를
  추적할 수 있고, 기존 이미지를 clean이라고 재명명하지 않는다면 연구 기준선으로 적절하다.
- 검정/흰색의 고정 출력값, 비잘림 구도, noise off 같은 선언형 조리법을 설계하는 것.
  이런 수치는 **생성 출력 파라미터**이며 사람이 읽을 수 있는지를 분류하는 임계값이 아니다.
  고정 이진 palette의 reference가 자연스러운 실촬 조명 분포를 대표한다고 주장하지 않는다.
- 선언된 canonical 구조정보의 완전 보존, 실제 최종 tensor construction certificate,
  독립 blind cohort QA를 모두 갖춘 층에 한정해 procedural evidence를 reader numeric의
  승인 근거로 쓰자는 계약 확장. 이것이 관측 가능성을 뒷받침하는 필요한 증거 묶음이며,
  realistic photometry의 충분조건이나 실촬99% 보증은 아니다.
- 인증에 실패한 행을 그 사유와 함께 ignore로 남기고, 별도 평가층에서 오확정을 계속
  세는 것. 승인된 층에서 새 행을 늘려 감독 신호의 규모를 확보하는 것 자체는 가능하다.

### 현재 근거로 허용할 수 없는 것

- 기존 Gaussian noise·국소 가림·광학 변화가 남은 렌더를 설정 상수 일부만 보고
  clean 또는 readable로 승격하는 것. 현재 glyph plane은 꺼뜨린 획도 보존한다.
- 고정 밝기·높이·contrast·GPC 한 값 이상을 사람이 읽는다는 판정식으로 정하는 것.
- 8개 paired 원장면의 소수 blind 결과로 legacy 전체 또는 새12k의 개별 전사 검증이
  끝났다고 표기하는 것. 소수 일치는 recipe QA와 전수 construction 증거를 대신하지 않는다.
- source value를 알고 만든 helper가 자기 label을 그대로 반환하는 것을 독립 검증으로
  부르는 것. checker는 잘못된 렌더에 대한 고의 오염 실패를 반드시 보여야 한다.
- 인증 당시의 GT crop을 학습에서 예측 crop으로 바꾸거나, 이후 jitter·blur·crop을
  적용하면서 과거 인증서를 그대로 재사용하는 것.
- cohort 실패를 관측한 뒤 허용 기준을 느슨하게 바꾸거나, 실패 예시를 제거하고
  원래 recipe가 검증됐다고 쓰는 것. 새 recipe/새 검수로 구분해야 한다.

이 항목들은 실현 가능한 연구 진행 경계를 제안한 것이다. 최종 계약 문서와
validator에 procedural evidence 방법이 정식 반영되기 전에는 기존 unknown을 유지한다.
