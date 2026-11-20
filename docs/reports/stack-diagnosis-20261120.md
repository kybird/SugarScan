# 전송 스택의 동일 입력 짝진단 — 2026-11-20

## 결론

실제 DC238 원사진으로 검출 조건5개와 리더6개, 총30조합을 재실행했다.
기준 B@640+B best는 정답116/207, 오답4/207, 함정확정9/31로 기존 앵커와 같다.
이 행렬 안에서 기준보다 정답을 더 확보한 조합들은 오답 또는 함정 통과가 늘었다.
**새 모델 채택이나 합성 개선 효과의 증명은 아니다.**

동일 크롭에서 D 리더의 정답 확정 손실이 확인되지만, 검출기별 크롭 변화도
함정 통과와 판독을 바꾼다. 따라서 리더 단독 책임 또는 640 학습 축 전체 기각으로
환원하지 않는다. B/C의 정확한 원래 생성 설정과 D의 학습 코퍼스 byte provenance는
불완전하므로 기존 학습의 줌 단독 인과 효과도 확정하지 않는다.

## 자와 재현

저장소 루트, 기존 melotts 환경을 설치·갱신 없이 사용했다. 모든 --out은 새 폴더여야 한다.

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u assets_dev/train/diagnose_transferred_stacks.py --out assets_dev/train/_diag/stack_diagnosis_20261120_canonical --batch 1
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/summarize_stack_diagnosis.py --run assets_dev/train/_diag/stack_diagnosis_20261120_canonical
Push-Location assets_dev/train
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -m unittest test_stack_diagnosis -v
Pop-Location
```

입력은 기존 eval_real_judge.load_oriented의 EXIF 적용 회색조 원사진과 dc238_labels.jsonl이다.
실사진 학습은 하지 않았다. 독립된 봉인 시험이 아니라 이미 개발에 사용한 재판 집합이다.
총238장 중 사람 숫자값 정답207장, 함정31장을 각 조합에서 똑같이 사용했다.
30조합을238×30개의 독립 표본으로 세지 않는다.

검출은 train_band.letterbox와 band_net.decode, 리더는 CRNN/decode_greedy,
확신도는 eval_reject_stages.conf_of를 재사용했다. 게이트는 점수0.25·면적비0.02·
판독확신도0.85·정수10~600으로 고정했다. 출력 반올림 전에 판정한다.
앱의 사진 슬롯 정렬 전처리와 라이브 안정화까지 실행한 평가는 아니다.

## 출력 계약

기본 출력 루트: `assets_dev/train/_diag/stack_diagnosis_20261120_canonical/`.

- baseline-lock.json: 소스·정답표·원사진·회색조 픽셀·체크포인트 해시,
  모델 내부 metadata/optimizer/scheduler, 환경과 복구 불가능 인자.
- summary.json: 실제 재실행30조합의 집계. 각 양성 분모207·음성 분모31.
- B640_reader_inputs.npz 등: pixels uint8[N,96,144], valid bool[N], ids 문자열 배열.
  각 검출 조건에서 한 번만 조립하고 모든 리더가 이 **동일 bytes**를 공유한다.
- B640__B_best.json 등: JSON 배열. ID별 box·score·fraction·crop_ok·
  reader_input_sha256·text·confidence·gt·stage·value·positive·outcome·raw_correct.
- 각 조합의 _logits.npz: logits[N,36,11]와 valid·ids. 임계값 스윕을 위해
  결과를 고른 것이 아니라 판단 원자료를 보존한 것이다.
- synthetic-input-diagnostics.json: 실제 GEN9 학습 크롭의 양성·음성 pred/null 및
  세 검출기의 파일명별 짝기하. 일반화 판독 성적으로 쓰지 않는다.
- review/matrix.md: 전체30조합 표.
- review/paired-transitions.json: 기준 B640+B best 대비 각 조합의 ID별
  문자열·단계·확신도·크롭 해시 전이. 새 정답과 새 오답을 총개수에 숨기지 않는다.
- review/visual-review-queue.json: 기준 실패/차단 및 함정확정의 시각검수 입력100행.
  원실촬 source_image, 실제 crop_path, 모델 단계와 값이 있다.
  review_status=unreviewed, suspected_axes=[]로 두었다. 모델 실패를 보고
  반사·잘림 같은 원인을 자동으로 정답화하지 않았다.

## 핵심 비교

모든 수치는 위 실행기·집계기의 summary.json 및 review/matrix.md에서 재현한다.

| 검출기 | 리더 | 정답확정 /207 | 오답확정 /207 | 함정확정 /31 | 판독정답이나 확신도로 차단 |
|---|---|---:|---:|---:|---:|
| B640 | B best |116|4|9|21|
| B640 | B last |115|6|12|24|
| B640 | C best |125|9|14|12|
| B640 | C last |125|8|13|13|
| B640 | D best |94|5|10|41|
| B640 | D last |96|4|11|39|
| C640 | B best |118|14|14|20|
| D640 | B best |117|3|16|29|
| C640 | C best |131|7|17|15|
| D640 | D best |81|4|10|59|
| D640 | D last |90|8|10|50|

B best를 고정해도 D 검출 크롭에서 함정확정이9→16으로 변한다.
B640 크롭을 고정하면 D best는 B best보다 정답 확정이 적고 정답 차단이 많다.
D best를 last로 바꾸면 D640의 정답은 늘지만 오답도 늘어 종료 시점 선택만으로
해결되지는 않는다. C reader의 회수도 오답·함정 증가와 함께 나타난다.

관찰은 합성기의 어느 축을 고쳐야 하는지의 단독 인과 증거가 아니다.
다음 입력은 시각검수 큐의 원사진과 실제 크롭이다. 같은 값의 합성 예제를 병치하고,
획·부분 가림·반사·밴드 주변 문맥 등 통제 가능한 축을 개별로 변화시킨 전이표와
결합해야 한다. 임계값이나 음성 손실 계수를 낮추는 것을 주 개선 전략으로 삼지 않는다.

## 수치 재현성 및 제한

최초 `stack_diagnosis_20261120/`는 reader batch32였고 CuBLAS 결정성 설정 경고가
나왔다. 이 실행을 지우지 않고, CUBLAS_WORKSPACE_CONFIG=:4096:8을 torch import 전에
지정하고 원평가와 같은 batch1로 canonical 폴더에 전량 재실행했다.
모든 판정 원자료를 양쪽에 보존했다. 최초 실행과 canonical의 표를 확인했으나,
두 실행의 모든 logits가 byte 동일하다고 검증한 것은 아니다.

canonical의 D640+D best 함정확정은10/31이다. 전송된 과거 보고의11/31과 다르다.
B416+B best도 이번115/6/11이며 과거 표의116/6/12와 차이가 있다.
과거 실행의 환경·입력·정밀도·실행 설정이 전부 고정되지 않아 원인을 확정할 수 없다.
옛 수치와 같아질 때까지 반복해 실행을 선택하지 않았다. 이번 원자료와 해시를
정본으로 보존하고 이후 비교의 입력 및 평가 환경을 고정해야 한다.

stage classifier의 점수·면적·확신도 경계, 범위 밖·빈 문자열·빈 크롭,
함정의 미확정 처리 focused unittest3개는 통과했다.
집계기는 모든 조합의 양성·음성 분모와 결과 합, 이미지별 크롭 해시를 assert한다.
실기기·앱 최종확정·새 학습 성능·실촬99% 달성을 이 결과로 주장하지 않는다.
