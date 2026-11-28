# GEN10D 감사 적대적 검토 — 모델 개선을 위한 판정

검토일: 2026-11-19. 대상: `4e96cfe`, `a33432e`.
`main`을 `git pull --ff-only`로 `a33432ea6ed9518507e1bb2cfd5ad87ba445844a`까지 갱신했다.
새 학습·생성기·앱·ONNX 수정·기존 결과 수정·커밋·푸시는 하지 않았다.
새 산출물은 이 보고서 하나다. 아래 측정 코드는 파일 제한에 따라 보고서 안에 보존한다.

## 핵심 판정과 모델 개선 방향

**업스케일 설명을 철회한 방향은 맞다. 그러나 리더를 단독 원인으로 확정하고
640 검출기 학습이라는 축 전체를 영구 기각한 것은 증거를 넘어선다.**
당장 생성기를 고치기보다 같은 크롭에서 리더 판독·확신도·체크포인트 선택을
분리하는 것이 다음 실험이다. 교차 후보를 지금 배포하지 않고 기존 후보를
유지하는 운영 판단은 합리적이지만, 통계적으로 열등성이 확정됐다는 뜻은 아니다.

중요한 제한: 이 기기는 원 작성 기기와 다르다. 문서의 환경 경로는
`C:\Users\kybir\.conda\envs\melotts`, 검토 환경은
`C:\Users\admin\miniconda3\envs\melotts`다. 다음 핵심 산출물이 모두 없다(M1).

- `synth_coco/GEN10B_TRAIN/annotations/instances_train2017.json`
- `band_out/ps10b_det_neg25.pt`, `band_out/ps10d_det640.pt`
- `band_out/ps10b_det_neg25_crops.jsonl`, `band_out/ps10d_det640_crops.jsonl`
- `reader_out/ps10b_rdr/best.pt`, `reader_out/ps10d_rdr/best.pt`

해당 이름은 `band_out`, `reader_out`, `synth_coco`의 무시 파일 포함 경로 검색에서도
나오지 않았다. 따라서 체크포인트·합성 입력·크롭의 독립 재실행을 확인한 것으로
보고하지 않는다. 실제 실사진과 정답표는 있어 그 부분은 직접 검증했다.

## 1. 결론 (1)~(5) 판정표

| 결론 | 판정 | 모델 개선에 필요한 해석 |
|---|---|---|
| (1) 앵커 재현 | 수정 필요 | 저장된 집계는 주장과 일치하며 분모도 맞다. 검토자의 재실행은 산출물 누락으로 실패했다. 독립 재현 확인과 기록 검산을 구분해야 한다. 복사 체인의 버킷 로직은 경계 사례 비교를 통과했다(M2). |
| (2) 옛 원인 설명 반박 | 핵심 유지, 범위 수정 | 최대변이 실제로 896이라는 조건에서 업스케일은 산술적으로 불가능하다. 같은 상대 크기가 다른 픽셀 크기에서 같은 학습 난이도를 뜻하지는 않는다. A1은 실제 증강 전체를 재현하지 않으므로 실제 분포까지 정확히 반박한 것은 아니다. |
| (3) 리더 책임·크롭 동일 | 수정 필요 | 새 리더가 정답 확정을 많이 잃는 기록은 강하다. 하지만 크롭 동일성은 미입증이고, 검출기×리더 상호작용도 크다. C부의 통과율은 앱 게이트 통과율이 아니다. |
| (4) 함정축 기각·승자 유지 | 잠정 정책으로 유지 | 해당 후보의 관측 함정 통과가 높아 교체를 보류할 근거는 된다. 작은 동일 표본의 집계만으로 통계적 열등성·보편적 최악을 확정할 수 없다. |
| (5) 정본 정정 | 수정 필요 | 옛 업스케일 설명 정정은 필요했다. 하지만 리더 단독 원인·학습 축 영구 기각이라는 새 과장이 들어갔다. 정정 근거 파일명도 실제 파일명과 다르다. |

## 2. 앵커 재현 결과 전체 대조

실행 cwd: `D:\Project\sugarScan\assets_dev\train`.
사용한 명령(의존성 설치 없이 기존 환경 Python 직접 사용, 바이트코드 생성 방지):

```powershell
& C:\Users\admin\miniconda3\envs\melotts\python.exe -B audit_gen10d_input.py
& C:\Users\admin\miniconda3\envs\melotts\python.exe -B audit_gen10d_trap.py
& C:\Users\admin\miniconda3\envs\melotts\python.exe -B _audit_reader_args.py
```

첫 명령은 `instances_train2017.json`, 둘째는 `ps10b_det_neg25.pt`, 셋째는
`reader_out/ps10b_rdr/best.pt`에 대한 `FileNotFoundError`로 종료했다.
각각 쓰기 지점 이전에 실패했으며 기존 결과는 수정되지 않았다.
파일이 복구된 환경에서는 그대로 실행하면 결과 JSON을 덮어쓰고 임시 체크포인트도
만든다(`audit_gen10d_input.py:213-214,336`, `audit_gen10d_trap.py:41-42,79`).
따라서 기존 결과 보존 조건 아래에서는 출력 경로 분리 또는 메모리 쓰기 대체가 먼저다.

| 앵커·버킷 | 의뢰의 기록값 | 저장 JSON 검산값 | 이번 추론 재실행 |
|---|---:|---:|---|
| GEN10B@416 정답/오답 | 116/6 | 116/6 | 재현 실패: 합성 주석 누락으로 중단 |
| GEN10B@640 정답/오답 | 116/4 | 116/4 | 위와 같음 |
| GEN10D 정답/오답 | 81/4 | 81/4 | 위와 같음 |
| GEN10D 검출게이트 실패 | 18 | 18 | 위와 같음 |
| GEN10D 확신도차단 판독정답 | 59 | 59 | 위와 같음 |
| 기존 후보 함정 통과/차단/거절 | 9/6/16 | 9/6/16 | 검출 체크포인트 누락으로 중단 |
| GEN10D 함정 통과/차단/거절 | 11/12/8 | 11/12/8 | 위와 같음 |
| 교차 후보 값 정답/오답 | 117/3 | 117/3 | 미확인 |
| 교차 후보 함정 통과/차단/거절 | 16/7/8 | 16/7/8 | 미확인 |

위 저장값은 M3 명령으로 읽는다. 값 교차의 각 조합 버킷 합은 모두 207,
함정 각 조합 합은 모두 31로 검산했다(M3). 이는 JSON 내부 일관성 확인이며
원 영상으로부터 추론을 재현했다는 뜻은 아니다.

## 3. 발견한 결함과 영향

치명 = 현재 모델 선택을 신뢰할 수 없을 정도의 확인된 결과 위조·채점 붕괴,
중 = 다음 실험/원인 판정을 바꾸는 결함, 경미 = 핵심 방향에 영향이 작은 결함.
확인된 치명 결함은 없다. 다만 산출물 부재 때문에 추론 결과 자체의 독립 검증은 미완이다.

### [중] F1 — 앱 게이트를 빼고 검출 리콜처럼 인용

위치: `assets_dev/train/audit_gen10d_input.py:301-309`,
`docs/reports/gen10d-input-audit-20261119.md:133-136`.

C부는 `score >= CONF_GATE`만 검사한다. D부와 정본은 점수와 `MIN_FRAC`를 함께
검사한다. 따라서 C부의 87.4/95.2/98.1%는 objectness 문턱 통과율이며
밴드를 정확히 찾은 비율도, 앱 검출게이트 통과율도 아니다.
저장 집계상 점수 통과는 181/197/203, 전체 게이트 통과는 177/178/189다(M3).
원인 분리에는 후자를 써야 하며, IoU·숫자 포함 여부를 추가해야 실제 검출 품질을 말할 수 있다.
IoU를 통과 표본에서만 계산한 중앙값도 서로 다른 생존 표본끼리의 비교다.

재현: `rg -n "CONF_GATE|MIN_FRAC|npass" assets_dev/train/audit_gen10d_input.py`.
다음 실험 영향: 점수만 높인 검출기를 좋은 검출기로 오인하지 말 것.

### [중] F2 — 주변 분포 요약으로 크롭/학습 입력 동일성을 배제

위치: `assets_dev/train/audit_gen10d_input.py:164-184`,
`docs/reports/gen10d-input-audit-20261119.md:95-107`.

B부는 양성 폭·높이의 주변 분위수만 비교한다. 같은 파일의 좌표 차이,
상자 IoU·이동·자릿수 포함·리사이즈 종횡비, 누락 표본, 음성 오검출 크롭 내용과
라벨 구성은 비교하지 않는다. 비슷한 폭·높이라도 다른 위치를 자를 수 있다.
실제 리더 입력은 `reader_crnn.py:155-175`의 매니페스트 라벨과 non-null pred로
정해지며 B부의 `kind` 집계만으로 학습 표본 수를 확정할 수 없다.
특히 pred가 없는 행을 B부에서 음성으로 세지만 리더는 그런 행을 사용하지 않는다.
저장 B부의 음성 수를 학습에 들어간 음성 수로 읽으면 안 된다.

재현: B부 전체와 `BandCrops`의 src/items 구성 코드를 나란히 읽는다.
요청된 crops.jsonl 좌표 직접 비교는 파일 누락으로 못 했다. 동일하다는 주장도,
실제로 다르다는 반대 주장도 확정하지 않는다.
다음 실험 영향: 입력 분포 가설을 닫지 말고 파일명별 짝비교를 먼저 한다.

### [중] F3 — 검출기×리더 상호작용을 단독 책임으로 환원

위치: `docs/reports/gen10d-input-audit-20261119.md:125-136`,
`docs/MODEL_HISTORY.md:146-152,166`.

같은 640 조건의 저장값에서 검출기 교체 효과는 기존 리더에서 +1,
새 리더에서 -13이다. 리더 교체 효과도 기존 검출기에서 -22,
새 검출기에서 -36이다(M3). 상호작용 차이는 -14이며, 이는 표본 집계상 차이다.
리더가 중요한 소재라는 결론은 지지되나, 검출기는 해를 끼치지 않았다는
독립적인 일반 결론은 성립하지 않는다. 검출기 크롭 변화와 리더의 민감도가 함께 작용할 수 있다.

다음 실험 영향: 검출기 640 학습 전체를 재시도 금지로 봉인하지 말고,
현재 두 조합의 실패 사진을 교차 비교해 보존할 장점을 분리한다.

### [중] F4 — 체크포인트 정보가 없다는 근거가 필터 출력뿐

위치: `assets_dev/train/_audit_reader_args.py:8`,
`docs/reports/gen10d-input-audit-20261119.md:140-143`.

보조 스크립트는 처음부터 키를 epoch/acc로 제한해서 출력한다. 다른 정보가 없음을
증명할 수 없다. 현 `reader_crnn.py:535-545`는 model/epoch/acc/opt/sched를 저장한다.
실제 대상 체크포인트도 이 형식이라는 뜻은 아니나, 적어도 key 전체와 opt.param_groups,
sched의 T_max/last_epoch를 직접 봐야 한다. batch·증강·데이터 해시까지 복구된다는
보장도 없다. 파일 누락으로 이번 torch.load 시도는 실패했다.

재현: 보조 스크립트와 저장 코드를 대조한다. 대상 파일 복구 시 M4의 읽기 명령을 쓴다.
다음 실험 영향: 기존 모델에서 회수할 수 있는 예산·스케줄 정보를 버리지 말 것.

### [중] F5 — A1은 실제 학습 증강 분포 감사가 아니다

위치: `assets_dev/train/audit_gen10d_input.py:31,58-62,139-158`,
`assets_dev/train/train_band.py:173-191,212-214`.

NumPy의 이미지 ID별 재추첨은 명목상 U(0.55,1.25)를 흉내 낸 짝측정이다.
실제 학습은 Python RNG를 사용하고 정수 nw/nh로부터 sx/sy를 계산하며, 배치 방문마다
다시 추첨한다. 목표를 캔버스에 넣을 수 없으면 원래 기하로 되돌리는 분기도 있다.
학습 표적에는 grow도 들어간다. A4는 앞 표본의 증강 없는 letterbox 산수만 검사한다.
그러므로 "실학습의 전체 스케일 최대 0.8928"은 재추첨 근사 표본의 값이다.
다만 명시된 896 긴 변·증강 상한 조건에서 순 기하 배율이 1 미만이라는 상한 증명은 유지된다.
같은 상대 점유율이어도 절대 픽셀·stride상 칸 수·고정 크기 필터의 작용은 달라진다.
따라서 기하 산수만으로 640의 학습 난이도 변화까지 부정할 수 없다.

다음 실험 영향: 고해상도 렌더 필요성을 미리 가정하지 않되 해상도 효과 자체를 닫지도 말 것.

### [중] F6 — 함정 비교는 잠정 선택이지 통계적 종결이 아니다

위치: `docs/reports/gen10d-input-audit-20261119.md:147-151`,
`assets_dev/train/audit_gen10d_trap.py:47-74`.

M3의 Wilson 95% 구간은 9/31에서 [0.1610,0.4659], 16/31에서
[0.3484,0.6803]이다. 구간 중첩만으로 유의성 유무를 결정하면 안 된다.
같은 사진이므로 통과 집합의 중복과 짝지은 불일치 개수가 필요하다.
그 정보가 저장되지 않아 가능한 정확 양측 McNemar p는 0.015625~0.229523로
달라진다(M3, 교집합 0~9의 모든 경우). 유의/비유의 모두 가능한 집계다.
관측 후보 중 통과 수가 가장 크다는 서술은 맞지만 모집단에서도 최악이라는 뜻은 아니다.

더 큰 함정 통과를 관측한 후보를 교체 보류하는 것은 통계 유의성 없이도 가능한
보수적 정책이다. 대신 그 판단으로 해당 구조·훈련 축 전체를 영구 폐기하지 말아야 한다.
다음 실험에서는 사진 ID별 통과 여부·문자열·확신도를 보존한다.

### [경미] F7 — 점유율 검사에서 sc를 두 번 곱함

위치: `assets_dev/train/audit_gen10d_input.py:61-62,84-85`.

rows의 bh는 이미 원 bbox 높이×sc다. f416/f640는 여기에 sc를 또 곱한다.
두 해상도의 불변성 자체는 sc가 양쪽에 똑같이 들어가 유지되지만,
이 검사값은 실제 점유율이 아니다. 예시 bbox_h=100, sc=0.8, 최대변896에서
정상 분수는 0.0892857, 검사 분수는 0.0714286이다(M1).
주 표의 fraction 계산과 A3가 모두 이중 곱을 하는 것은 아니다.
이 버그만으로 업스케일 반박 전체가 무너지지는 않는다.

### [경미] F8 — B부의 음성 점수라고 이름 붙인 통계에 양성이 섞임

위치: `assets_dev/train/audit_gen10d_input.py:179-183`.
scores에 모든 행을 넣어 `neg_score`로 출력한다. 음성 hard-negative 강도에 관한
다음 실험의 근거로 이 숫자를 사용하면 안 된다. 실제 음성 non-null pred만 분리해야 한다.

### [경미] F9 — 정정 근거 링크 오기 및 원인 확정 문구

위치: `docs/MODEL_HISTORY.md:147`,
`docs/reports/status-2026-11-19.md:42,54`,
`docs/reports/dc238-judge-2026-11-16.md:865-871`.

근거로 적은 `gen10d-input-audit-2026-11-19.md`는 없고 실제는
`gen10d-input-audit-20261119.md`다(`Test-Path`로 확인).
옛 평가 기록에 원문+정정 노트를 남기고 최신 연대기에 현재 설명을 적는 형식 자체는
합리적이다. 다만 SPEC의 취소선+신규 근거 규칙을 다른 문서에도 엄격 적용한다면
변경 이력을 더 분명히 연결해야 한다. 더 중요한 문제는 F3의 과한 원인 확정이다.

## 4. 독립 재계산 및 공격 지점 a~j 완료 범위

| 지점 | 독립 확인 결과 |
|---|---|
| a 기하 | train_band.py의 r=min(size/h,size/w)를 확인. 긴 변896 조건에서 r416=0.4642857143, r640=0.7142857143, sc 상한1.25를 곱해도 각각 0.5803571429,0.8928571429다(M1). 실제 합성 주석 전수는 누락으로 검산 불가. |
| b sc | 명목 균등분포 구간은 코드와 맞지만 정수화·기하 복귀·grow·실제 추첨/방문 빈도를 생략했다(F5). |
| c 실사진 쿼드 | 값 사진 207개 전부 축정렬 사각형이다. AABB 근사로 인한 기울기 손실은 해당 표본에서 없었다. ow/oh가 있는 56개는 실제 EXIF 지향 크기와 모두 일치했다. 실사진 높이 중앙은 416에서61.4209794px,640에서94.4938144px로 A2와 일치한다(M1). |
| d 채점 동등성 | 정본과 두 감사에서 실제 AST 문장을 추출해 점수·면적·값·확신도 경계 1,600개를 비교, 버킷 차이0(M2). 양성 버킷 이름 정닥/정답만 정규화했다. 모델 호출·실영상 재현을 검증한 것은 아니다. |
| e 좌표 역변환 | box/r - offset/r는 (box-offset)/r와 동일하다. BandNet.decode는 레터박스 좌표를 반환하므로 이 역변환은 옳다. M1의 독립 숫자 예시도 같다. |
| f 통계 | Wilson 구간과 가능한 짝검정 범위를 M3로 계산했다. 사진별 불일치 집계가 없어 유의성 확정 불가(F6). |
| g 체크포인트 | 직접 읽기 시도는 파일 부재로 실패. 보조 코드가 전체 키를 확인하지 않는 것은 확정(F4). |
| h 크롭 | 원 파일이 없어 직접 좌표 비교 불가. B부의 주변 분위수만으로 동일성을 선언할 수 없다는 것은 코드로 확인(F2). |
| i 표현 | 검출기 무죄·전적 리더 책임은 과장. 기존 후보 유지와 고해상도 렌더 전제 논거 철회는 제한된 정책/가설 정정으로만 유지한다. |
| j 정정 방식 | 원문 보존+정정과 최신 문서 갱신의 역할 차이는 허용 가능하다. 파일명 오기 및 상호작용을 지운 새 서술은 고쳐야 한다(F9). |

추가 평가셋 주의: 값 사진 207장 중 EXIF 지향 회색조 화소가 완전히 같은
중복 그룹이 4쌍 발견됐다(M1). 전체 파일 ID를 독립 촬영 표본으로 간주하면 안 된다.
이 사실로 평가 결과를 무효화하지는 않지만, 향후 신뢰구간·짝검정은 중복/기기 그룹을
고려해야 한다. 이번 보고서의 Wilson 구간은 요청에 따른 행 단위 계산이다.

## 5. 모델 개선에 바로 연결할 다음 측정

새 학습 없이 먼저 할 일:

1. 원 기기에서 두 체크포인트·두 크롭 파일·실제 학습 manifest/argv/hash를 확보한다.
   모든 키, optimizer lr/weight_decay, scheduler 상태, 실제 non-null pred 양성/음성
   학습 표본 수를 확인한다. B부의 kind 통계와 실제 데이터 로더 입력을 일치시킨다.
2. 고정된 동일 크롭을 두 리더에 한 번씩 주고 ID별 문자열·자리별 확신도·탈락 단계를
   보존한다. 검출기 크롭별 새/기존 리더 불일치 사진을 먼저 본다.
   같은 640 조건에서 문턱 전 정답은 기존 검출기 크롭에서137 대135,
   새 검출기 크롭에서146 대140이다(M3, 확정+확신도차단 판독정답).
   확정 차이22/36에 비해 판독문자열 정답 차이는2/6이므로 확신도 변화가 큰 소재다.
   확신도가 낮은 이유는 아직 미확정이며, 단순 문턱 완화 제안이 아니다.
3. 기존 후반 ep 체크포인트가 있다면 현재 best와 같은 크롭에서 비교한다.
   현 코드는 학습셋 acc가 엄격히 증가할 때만 best를 저장하므로 최초 완전일치 모델이
   best로 남을 수 있다(`reader_crnn.py:529-542`). 이후 확신도·일반화가 나아졌는지
   기존 모델만으로 확인할 수 있다. 대상 학습이 실제 이 코드였는지는 먼저 확인한다.
   DC238 최고점을 반복 선택하지 말고 합성 독립 검증의 선택 규칙을 미리 고정한다.
4. 함정 31장의 두 후보 통과 집합을 보존해 새로 통과한 사진을 본다.
   원인이 코드/시각 문맥인지, 잘못된 숫자줄/크롭인지 구분한다. 검출기 확대가 준
   양성 이득을 살리면서 함정을 막을 구체적인 축은 그 사진으로 결정한다.

이후 학습이 필요하다면 동일 크롭·라벨·배치 순서·예산·선택 규칙을 고정하고,
별도 실험에서만 크롭 출처 또는 음성 손실 가중치를 바꾼다. 이번 범위에서는 학습하지 않았다.

## 6. 재실행 가능한 독립 측정 명령

M1~M3의 코드는 새 스크립트 파일을 만들지 않고 이 보고서의 코드 블록에서 그대로
PowerShell로 실행한다. 출력만 만들고 기존 파일을 쓰지 않는다. cwd는 저장소 루트다.
모델 파일이 생긴 뒤 원 감사 전체를 재실행할 때에는 기존 결과 쓰기를 분리해야 한다.

### M1 — 산출물 존재·실사진 좌표·독립 기하 계산

```powershell
@'
import json, statistics, hashlib
from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps
root=Path.cwd(); t=root/'assets_dev/train'
paths=['synth_coco/GEN10B_TRAIN/annotations/instances_train2017.json','band_out/ps10b_det_neg25.pt','band_out/ps10d_det640.pt','band_out/ps10b_det_neg25_crops.jsonl','band_out/ps10d_det640_crops.jsonl','reader_out/ps10b_rdr/best.pt','reader_out/ps10d_rdr/best.pt']
print('INVENTORY',{p:(t/p).exists() for p in paths})
rows=[json.loads(s) for s in (t/'dc238_labels.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
v=[r for r in rows if r.get('source')=='human' and r.get('value') is not None]
hs=[]; bad=[]; mismatches=[]; wh=0; dup=Counter()
for r in v:
 q=r['quad']; stem=r['id'].split('/',1)[1]
 if len({p[0] for p in q})!=2 or len({p[1] for p in q})!=2: bad.append(stem)
 with Image.open(root/'assets_dev/upstream/datacluster-glucometer-ocr/glucometer_images'/f'{stem}.jpg') as im:
  o=ImageOps.exif_transpose(im); w,h=o.size
  dup[hashlib.sha256(o.convert('L').tobytes()).hexdigest()]+=1
  if 'ow' in r and 'oh' in r:
   wh+=1
   if (r['ow'],r['oh'])!=(w,h):mismatches.append(stem)
  hs.append((max(p[1] for p in q)-min(p[1] for p in q))/max(w,h))
print('REAL',len(rows),len(v),'nonaxis',len(bad),'owoh',wh,'mismatch',mismatches,'duplicate_groups',[x for x in dup.values() if x>1])
print('HEIGHT_MEDIAN',{s:statistics.median(hs)*s for s in (416,640)})
print('GEOMETRY',{s:{'r':s/896,'upper':1.25*s/896} for s in (416,640)},'ratio',640/416)
print('FRACTION_EXAMPLE',100*.8/896,100*.8*.8/896)
b=[30,40,50,80]; offsets=[10,20,10,20]; r=.2
print('INVERSE',[x/r-d/r for x,d in zip(b,offsets)],[(x-d)/r for x,d in zip(b,offsets)])
'@ | & C:\Users\admin\miniconda3\envs\melotts\python.exe -B -
```

### M2 — 복사 체인과 정본의 경계 버킷 차등 실행

```powershell
@'
import ast
from pathlib import Path
from collections import Counter
import numpy as np
t=Path.cwd()/'assets_dev/train'
def block(file,fn):
 tree=ast.parse((t/file).read_text(encoding='utf-8'))
 scope=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name==fn) if fn else tree
 loop=next(x for x in ast.walk(scope) if isinstance(x,ast.For) and ast.unparse(x.target)=='(stem, gt)')
 i=next(i for i,x in enumerate(loop.body) if isinstance(x,ast.Assign) and ast.unparse(x.targets[0])=='(b, score, (r, dx, dy))')
 out=[]
 for x in loop.body[i:]:
  if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call) and ast.unparse(x.value.func)=='detail.append':break
  out.append(x)
 return compile(ast.fix_missing_locations(ast.Module(body=out,type_ignores=[])),file,'exec')
ref=block('eval_real_judge.py','main'); val=block('audit_gen10d_input.py','part_d_cross'); trap=block('audit_gen10d_trap.py',None)
n=bad=0
for human in (True,False):
 for score in (.249999,.25,.250001,.99):
  for frac in (.019999,.02,.020001,.2):
   for text in ('','9','10','127','129','600','601','00127','LO','7.6'):
    for conf in (0,.849999,.85,.850001,1):
     e=dict(np=np,CONF_GATE=.25,MIN_FRAC=.02,READ_CONF=.85,VLO=10,VHI=600,img=np.zeros((10,10),np.uint8),gt=dict(source='human' if human else 'skipped',value=127 if human else None),pos_n=0,trap_n=0,det_run=lambda img,s=score,f=frac:(np.array([0.,0.,10.,10.*f]),s,(1.,0,0)),read=lambda img,t=text,c=conf:(t,c))
     a=e.copy();b=e.copy();a.update(pos=Counter(),trap=Counter());b.update(pos=Counter(),c=Counter())
     exec(ref,a);exec(val if human else trap,b)
     aa=a['pos'] if human else a['trap'];bb=b['pos'] if human else b['c']
     bb=Counter({('정답 확정' if k=='정닥 확정' else k):v for k,v in bb.items()})
     n+=1;bad+=aa!=bb
print('CHAIN_DIFFERENTIAL',n,bad)
'@ | & C:\Users\admin\miniconda3\envs\melotts\python.exe -B -
```

### M3 — 저장 결과 검산·상호작용·Wilson 및 짝검정 가능 범위

```powershell
@'
import json, math
from pathlib import Path
t=Path.cwd()/'assets_dev/train'
j=json.loads((t/'audit_gen10d_input_out.json').read_text()); d=j['D_cross']; traps=json.loads((t/'audit_gen10d_trap_out.json').read_text())
print('D_CROSS',json.dumps(d,ensure_ascii=False));print('TRAPS',json.dumps(traps,ensure_ascii=False))
print('SUM_VALUES',[(k,sum(v for kk,v in row.items() if kk!='n')) for k,row in d.items()])
print('SUM_TRAPS',[(k,sum(row.values())) for k,row in traps.items() if isinstance(row,dict)])
for det in ('ps10b@640','ps10d@640'):
 print('PRECONF',det,[(rd,d[det+'+'+rd]['정닥 확정']+d[det+'+'+rd]['확신도차단(판독정답)']) for rd in ('rdr10b','rdr10d')])
for rd in ('rdr10b','rdr10d'):
 print('DETECTOR_CHANGE',rd,d['ps10d@640+'+rd]['정닥 확정']-d['ps10b@640+'+rd]['정닥 확정'])
for det in ('ps10b@640','ps10d@640'):
 print('READER_CHANGE',det,d[det+'+rdr10d']['정닥 확정']-d[det+'+rdr10b']['정닥 확정'])
print('SCORE_PASS',[(k,v['gate_pass']) for k,v in j['C_detector'].items()])
print('APP_GATE_PASS',[(k,v['n']-v['미확정(검출게이트)']) for k,v in d.items()])
def wilson(k,n):
 z=1.959963984540054;p=k/n;den=1+z*z/n;mid=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return mid-half,mid+half
print('WILSON',[(k,wilson(k,31)) for k in (9,16)])
p=[]
for a in range(10):
 b=9-a;c=16-a;n=b+c
 p.append((a,min(1.,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)))
print('PAIRED_POSSIBLE_P',p)
'@ | & C:\Users\admin\miniconda3\envs\melotts\python.exe -B -
```

### M4 — 산출물 복구 후 필요한 키 확인 명령(전체 키 조회는 이번에 못 함)

```powershell
@'
import torch
from pathlib import Path
for name in ('ps10b_rdr','ps10d_rdr'):
 p=Path('assets_dev/train/reader_out')/name/'best.pt'
 if not p.exists():print(name,'MISSING');continue
 ck=torch.load(p,map_location='cpu',weights_only=False)
 print(name,'keys',list(ck),'epoch',ck.get('epoch'),'acc',ck.get('acc'))
 opt=ck.get('opt',{});print('opt_groups',[{k:v for k,v in g.items() if k!='params'} for g in opt.get('param_groups',[])])
 print('sched',ck.get('sched'))
'@ | & C:\Users\admin\miniconda3\envs\melotts\python.exe -B -
```

## 7. 총평

이 감사는 잘못된 업스케일 이야기를 버리고 리더·검출기 교차를 시도했다는 점에서
유용하다. 그러나 **원인 조사를 끝낸 보고서로는 신뢰할 수 없다.**
주요 이유는 실제 게이트와 다른 검출 지표, 크롭 동일성 미입증, 불완전한 인자 확인,
교차 상호작용의 단순화다. 원본 산출물이 없는 현재 검토도 그 빈칸을 대신 채우지 못한다.

모델 개선의 우선순위는 새 합성기 제작이나 640 학습 재개가 아니라,
**기존 모델·같은 크롭·기존 후반 체크포인트로 판독과 확신도를 분리하는 측정**이다.
그 결과가 있어야 음성 손실 가중치, 크롭 분포, 체크포인트 선택 중 무엇을 바꿀지
한 가지 축으로 좁힐 수 있다. 원인 미확정이라는 상태를 솔직하게 유지하는 것이
근거 없는 원인 설명으로 다음 학습을 낭비하는 것보다 모델 개선에 직접 도움이 된다.
