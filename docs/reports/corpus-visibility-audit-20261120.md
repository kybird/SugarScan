# 기존 합성 코퍼스의 가시성·타깃 검수

2026-11-20. 대상은 전송받은 GEN10B_TRAIN과 GEN9_READER의 기존 PNG다.
현재 생성기로 다시 그린 그림이나 모델 판독을 정답으로 사용하지 않았다.
원본 이미지·manifest·COCO·기존 크롭 목록은 변경하지 않았다.

## 확인 범위와 결론

숫자 필드 AABB가 프레임을 벗어나는 기존 양성294개 전량을 검수 큐로 연결했다.
GEN10B는222/12,000, GEN9는72/4,000 양성이다. 여기에 내부 양성의 층화 표본12개를
더해 큐는306개다. 각 행은 원본 PNG 해시, 원스케일 manifest-box 크롭, 실제 B/D
리더용 예측 크롭(존재하는 경우), 출처 해시 및 미확인 상태를 가진다.

**이탈294개를 전부 잘못된 라벨이나 판독 불가로 확정하지 않았다.** 24개를 실제
접촉시트로 보고, 그중 경계/저대비/노이즈가 애매한8개는 원스케일 크롭도 확인했다.
이번 시각 triage는 readable15, unreadable6, unknown3이다. 나머지282개는 미검수다.
expected 라벨이 접촉시트에 표시된 비블라인드 검수이므로,15개도 독립 전사로 확정한
학습 정답이라고 하지 않는다. 승인된 새 학습 라벨은0개이며 모든 행의
`eligible_for_training=false`를 유지한다. 후보 타깃은 승인 타깃과 분리했다.

확인된 반복 형태는 **앞/뒤 자릿수가 프레임 밖으로 사라져 완전 값을 결정할 수 없는
잘림**이다. 반대로 AABB 이탈이 있어도94,416,67 등이 식별되는 반례도 있었다.
그러므로 모든 이탈을 자동 blank/ignore로 바꾸는 처방은 근거가 없다.
매우 어두운68·111 사례는 원스케일에서 희미한 획이 보여, 불가독으로 확정하지 않고
unknown으로 남겼다. 미확인을 숫자 전체 복원 학습의 정답이라고 자동 확정하지 않는다.

## 영구 자와 재현

```powershell
# 저장소 루트. 새 출력 폴더를 사용한다.
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/audit_corpus_visibility.py --out assets_dev/train/_diag/corpus_visibility_20261120
# 시각 검수자는 큐의 원본 및 크롭을 보고 별도 annotation JSONL에 이유와 해시를 적는다.
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/audit_corpus_visibility.py --out assets_dev/train/_diag/corpus_visibility_20261120 --annotations assets_dev/train/_diag/corpus_visibility_20261120/manual_triage.jsonl
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/audit_corpus_visibility.py --out assets_dev/train/_diag/corpus_visibility_20261120 --verify
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/audit_corpus_visibility.py --out assets_dev/train/_diag/corpus_visibility_20261120 --blind
```

자: `assets_dev/train/audit_corpus_visibility.py`.
이번 증거 폴더: `assets_dev/train/_diag/corpus_visibility_20261120/`.

- `review_queue.jsonl`: 이탈294개와 내부12개의306개 큐. 초기 가독성은 전부unknown.
- `inventory.json`: 원본 manifest/크롭 목록 해시, 층별 전체 분모, 추출 인덱스.
- `detail/`: 원스케일 manifest box 및 실제 B/D 예측 box 크롭. 리더 예측값은 정답 근거가 아니다.
- `sheet_0.png`~`sheet_2.png`: 24개 접촉시트. 각 칸은 전체사진과 manifest-box 확대다.
- `manual_triage.jsonl`: 시각 판정 이유·관찰 문자열·이미지/크롭 해시.
- `reviewed_sidecar.jsonl`: 원본을 건드리지 않는 보수적 후보 sidecar.
- `review_summary.json`, `verify.log`: 큐/검수 분모와 무결성 검증 결과.

생성·검수·블라인드 출력은 기존 폴더/파일을 덮어쓰지 않는다. 재실행은 새 폴더를
쓰거나 기존 증거에 대한 read-only `--verify`만 사용한다.
306개 이미지와 manifest/크롭 목록의 SHA-256, 크롭 SHA-256, 큐 ID 유일성,
양쪽 실제 크롭 매핑 연결, 미검수/후보의 미승인 상태 검증이 통과했다.

## 층화 추출 규약

코퍼스별12개씩이며 큐294개 전체에서 판독률을 추정하기 위한 표본이 아니다.

- 이탈6개: AABB 침범 픽셀 총량이 큰3개와 ID SHA-256 순서로 뽑은 나머지3개.
- 내부6개: 정상/반전 각각 glyph_plane_check 최저1개, 세로/가로 프레임 각각
  glare_cover 최고1개, 나머지 ID 해시 순서2개. 중복은 건너뛴다.
- profile·프레임 가로/세로·극성별 전체 양성 분모도 inventory에 보존했다.
  프레임 방향은 기기 설계 방향과 동일하다고 주장하지 않는다.
- glyph_plane_check와 glare_cover는 표본을 찾는 자일 뿐 가독성 정답이 아니다.
  그림자 메타데이터가 없는 옛 행은 시각 관찰로만 그림자 여부를 기술했다.

원스케일로 별도 확인한 인덱스는0,4,5,6,12,13,18,23이다. 특히 저대비6·18은
축소 접촉시트만 보고 불가독으로 확정하지 않도록 원스케일을 확인했다.

## 시각 triage 기록

아래 숫자는 독립 검증 GT가 아니라 원본 label과 대조한 비블라인드 관찰이다.
readable 행의 숫자는 가시적 획과 일치하는 관찰 문자열이며 자동 학습 승인이 아니다.

| 번호 | 코퍼스 | ID | 판정 | 관찰/사유 |
|---|---|---|---|---|
|0|GEN10B|sg_2026117003_212_pos|unknown|상단·측면 획이 경계에 걸려 완전값 독립 확정 보류|
|1|GEN10B|sg_2026117006_92_pos|unreadable|앞자리 영역이 프레임 밖, 접미 숫자만으로 전체값 미결정|
|2|GEN10B|sg_2026117006_152_pos|unreadable|좌우 숫자 잘림, 전체 문자열 정보 소실|
|3|GEN10B|sg_2026117008_567_pos|unreadable|마지막 숫자가 프레임 밖으로 잘림|
|4|GEN10B|sg_2026117009_377_pos|readable|416, 회전됐으나 식별 획이 남음|
|5|GEN10B|sg_2026117014_704_pos|readable|94, 숫자 전체 획이 보임|
|6|GEN10B|sg_2026117002_393_pos|unknown|매우 어둡고 노이즈가 강함, 원스케일의 희미한 획만으로 확정 보류|
|7|GEN10B|sg_2026117003_252_pos|readable|405, 어두운 반전 화면이나 윤곽이 보임|
|8|GEN10B|sg_2026117009_522_pos|readable|447, 반사 속에서도 식별 윤곽이 남음|
|9|GEN10B|sg_2026117002_135_pos|readable|338, 회전·반사에도 전체 윤곽이 보임|
|10|GEN10B|sg_2026117003_1_pos|readable|578, GLU 보조 텍스트와 주 숫자를 구분 가능|
|11|GEN10B|sg_2026117003_327_pos|readable|388, 그림자가 가로지르지만 각 숫자가 보임|
|12|GEN9|sg_2026117100_238_pos|unreadable|앞자리 일부가 프레임 밖, 크롭은 주로 뒷자리만 보임|
|13|GEN9|sg_2026117102_77_pos|readable|67, 원스케일에서 기운 두 숫자 전체가 보임|
|14|GEN9|sg_2026117104_12_pos|readable|499, 필드 이탈이 식별 획을 전부 지우지는 않음|
|15|GEN9|sg_2026117107_231_pos|readable|330, 반전 숫자 윤곽이 보임|
|16|GEN9|sg_2026117109_22_pos|unreadable|어둡고 프레임 잘림도 심해 전체값 미결정|
|17|GEN9|sg_2026117114_3_pos|unreadable|왼쪽 첫 숫자의 상당 부분 소실, 보이는 접미사로 전체값 미결정|
|18|GEN9|sg_2026117101_198_pos|unknown|매우 어둡고 노이즈가 강함, 수직 흔적은 있으나 전체 숫자 확정 보류|
|19|GEN9|sg_2026117105_39_pos|readable|359, 어두운 반전 숫자 윤곽이 보임|
|20|GEN9|sg_2026117110_10_pos|readable|313, 그림자에 가려져도 식별 획이 남음|
|21|GEN9|sg_2026117104_216_pos|readable|220, 저대비·반사에도 전체 윤곽이 보임|
|22|GEN9|sg_2026117103_191_pos|readable|64, 반사점이 주 숫자의 식별 획을 지우지 않음|
|23|GEN9|sg_2026117109_75_pos|readable|569, 원스케일에서 노이즈 속 전체 윤곽이 보임|

## 블라인드 2차 검수 패키지

GEN9의 readable 후보8개에서 B/D가 실제 제안한 크롭을 각각144×96으로
리사이즈한16개 PNG를 준비했다. 랜덤 학습 지터/증강 전 입력이며, 원래 학습의
미기록 증강 인자까지 복구한 텐서라고 주장하지 않는다.
GEN10B는 검출기 학습 코퍼스라 실제 리더 크롭 목록이 없어 그7개 후보를
임의의 '실제 리더 입력'이라고 만들어 넣지 않았다.

- reviewer에게 공개할 파일: `blind_manifest.json`과 `blind_reader_crops/`.
  manifest에는 익명 token·PNG 경로·해시만 있다. 예상 숫자·원본ID는 숨겼다.
- reviewer에게 공개하지 않을 대조키: `blind_key.json`.
- 별도 reviewer가 GT 없이 전사하고 ambiguous/unknown을 남긴 다음 키와 대조한다.
  이번 카드에서 그 독립 검수가 이미 끝났다고 하지 않는다.

## 해석의 한계와 후속 조치

확인된 것은 일부 기존 합성 양성에서 값의 일부가 실제로 사라지고도 전체값 타깃이
남는다는 구조적 사례다. 그 사례의 학습 포함이 특정 실촬 오류를 얼마나 만들었는지는
별도의 고정 예산 비교가 필요하다. 이번 시각 triage를 모델 개선 효과라고 말하지 않는다.

반사·그림자·grain이 있다는 이유만으로 타깃을 지우지 않는다. 읽히는 반례와 unknown을
함께 남겨 과도한 정제의 회귀도 막아야 한다. 7 글리프 형태의 문제는 이24개에서 별도
확정하지 않았으며 새로운 원인으로 추가하지 않았다.
새 계약에 맞는 reader ignore 후보와 numeric 후보는 원본과 분리된 sidecar로만 남긴다.
독립 reviewer 확인과 실제 학습 소비 경로 연결 전까지 새 정답표로 사용하지 않는다.

## 2026-11-21 블라인드 2차 결과

별도 reviewer가 blind_manifest와 익명 PNG만 보고16개를 직접 전사했다.
정답키·원manifest·기존triage는 읽지 않았으며 모델 추론을 사용하지 않았다.
영구 대조 자와 명령은 다음과 같다.

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/adjudicate_blind_visibility.py assets_dev/train/_diag/corpus_visibility_20261120 --out assets_dev/train/_diag/corpus_visibility_20261120/blind_adjudication.json
```

16개크롭은8개 원샘플의B/D쌍이다. 12개는 readable 전사가 기존라벨과 일치했고,
4개는 사선그림자나희미한마지막자리 때문에 ambiguous였다. 입력해시도 대조했다.
일치12개는 **해당144×96 크롭에 한해서만** numeric 근거가 된다.
원이미지 전체, 새 검출상자, random jitter 이후 입력이나 코퍼스 전체의 승인이 아니다.
기존 큐의 eligible_for_training=false는 그대로 두고 별도 blind_adjudication에
eligible_for_exact_reviewed_crop_only를 기록했다. 아직 학습 소비 경로에 자동 연결하지 않았다.
