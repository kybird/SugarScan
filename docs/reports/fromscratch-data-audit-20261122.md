# 처음부터 학습할 합성 데이터 분할·감사·게이팅 (2026-11-22)

카드 "처음부터 학습할 합성 데이터와 검증 데이터를 검수한다"(마일스톤: 합성
학습으로 실촬 혈당값 판독을 재설계한다)의 산출물이다. **47/88개 반복
과적합(승인 47입력 × 3,800회 노출 → 합성 검증 10/10·실촬 정답 0)의 재발을
막는다** — 학습량(반복)과 고유 입력 수를 분리해 기록하고, 장면 그룹·근접
중복 분리와 승인 타깃 게이팅을 실패 주입으로 검증했다.

영구 자: `prepare_fromscratch_splits.py`(감사·분할·게이팅)·
`make_fromscratch_review_pack.py`(사전 승인 큐).

## 풀과 분리 (AC#1)

풀 = GEN10B 36,000 + GEN10C 36,000 + GEN9 12,000 = **84,000행, 고유 장면
그룹 16,000**(GEN10B·C 는 같은 그룹의 렌더 변형 — 같은 분할 쪽으로 함께
움직인다). 시드 20261122, 검증 10%.

| 항목 | 결과 |
|---|---|
| 그룹 분할 | train 14,605 / val 1,395 |
| 분할 교차 근접짝(dhash≤8) | **5,063짝 발견 → val 쪽 그룹을 train 으로 강등**(강등 후 교차 0) |
| DC238 실촬 원본 근접 | **0건**(보호 평가 집합과 픽셀 수준 분리) |
| GEN9 인증 검증 16그룹 | train 에서 **제외**(누출 방지, 48행) |
| 최종 타깃 | train 76,638 / val 7,314 (계약 위반 0 — 83,952행 전수) |

타깃 증거 방식: `certified_render_source`(매니페스트 렌더 원값 직결) +
전 positive 행에 원본 PNG SHA·박스 크롭 SHA·144×96 텐서 SHA 사슬. 음성
(no_device·off_lcd)은 장면 수준 음성이며 리더 타깃은 **ignore** — 문맥 없는
크롭을 blank 로 쓰지 않는다(타깃 규약 R2/R4).

**실패 주입 5/5 기각**: 소수 라벨(8.6)·모델 전사 근거·분할 교차 쌍둥이·
glucose blank·음성 numeric — 전부 규약이 거부함.

**실제 로더 검증**: 검증 그룹 60개를 COCO+매니페스트로 물리화해
`BandCrops`(GT-상자 경로) 를 실독 — 데이터셋 60, **라벨 다중집합이
매니페스트와 완전 일치**. 승인되지 않은 행이 로더에 들어가는 경로는
계약 검증에서 차단된다.

## 노출 감사 (AC#2) — 고유 장면 수와 반복을 분리

| 축 | train | val |
|---|---|---|
| 고유 장면 그룹 | 14,605 | 1,395 |
| 고유 값(숫자 조합) | 570 | 516 |
| 값당 평균 노출 행 | 44.85(3변형×그룹 — 반복이지 고유 입력 아님) | — |
| 문맥(no_device/off_lcd × 방해물 4계열) | 51,092행 | 5,092행 |
| 양성:음성 | 25,546 : 51,092 (**관측 기록 — 경험값 아님**) | |

기기 프로파일·극성·클립·글레어·마진 조건별 고유 그룹 수는
`fromscratch_audit.json` `audit.profiles/conditions` 에 전수 수록.
대비 사례: 이전 인증 리더 학습은 **고유 47** × 3,800회 반복이었다 — 이번
풀은 고유 14,605장면이며 반복(변형 3종)은 노출로 명시된다.

## 계측(본 실행 규모 판단용)

단계별: 매니페스트 0.8s·dhash 28k장 66s·해시사슬 84k행 104s·계약 검증
0.7s·로더(물리화 60그룹) 2.6s — **총 235.5s**(CPU). CUDA 사용 가능(RTX 4070
Laptop). 학습 자체의 GPU 메모리·스텝 시간은 다음 카드(구조 시험) 예산
측정 대상이다.

## 사전 승인 큐 (Codex 대기)

`_diag/fromscratch_data_20261122/review/` — 24행 익명(숫자 크롭 12·
off_lcd/no_device 프레임 12, 무작위 순서). 공개 `manifest_public.json`,
봉인 `manifest_sealed.json` sha256
`dd4ca6222f7b513ea1d5bde31857adf502c813ba6123bab631d592e5c829e09c`.

## 재현

```powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
& $py -B assets_dev/train/prepare_fromscratch_splits.py --out assets_dev/train/_diag/fromscratch_data_20261122
& $py -B assets_dev/train/make_fromscratch_review_pack.py --audit assets_dev/train/_diag/fromscratch_data_20261122/fromscratch_audit.json --out assets_dev/train/_diag/fromscratch_data_20261122/review
```

해시: 스크립트 `b1045491…`·세 코퍼스 매니페스트(`fromscratch_audit.json`
`hash_bindings`)·동결 원본은 수정하지 않았다.

## 미검증 범위

- 큐 24행의 글자·빈 문맥 증거 눈검(Codex 대기) — 승인 전 대량 노출 학습 없음.
- 학습 실행·GPU 예산(다음 카드)·라이브/독립 실촬 성적.
- 교차 강등은 1패스 — 강등으로 새로 붙는 교차는 재검사 대상(다음 굽기에서
  상시 검사로 이행).
