---
title: 꺼진 LCD 합성 짝의 추가 학습 효과를 평가한다
status: review
ordinal: 85000
created: 2026-11-27
milestone: 무소속
---

## Goal
<!-- kanban:goal:begin -->
완료된 동일 예산 ON/OFF 두 모델을 고정된 실촬·합성 평가로 비교해 꺼진 화면을 추가 학습한 효과를 확인한다.
<!-- kanban:goal:end -->

## Acceptance Criteria
<!-- kanban:ac:begin -->
- [ ] #1 A64와 B64의 4,000 update 체크포인트가 64차 봉인·학습 기록과 연결되고 기존 학습 산출을 재사용한다.
- [ ] #2 Datumo 2,507장·DC238 238장·위치 라벨 553장·보호 합성 양성 280장 및 음성 288장을 동일한 좌표·전처리·게이트·리더로 평가한다.
- [ ] #3 A64/B64와 REF 및 63차 B 저장행의 정확 판독·오확정·거절·위치·음성 함정 결과를 분리하고 저장 행에서 독립 재집계한다.
- [ ] #4 판정 조건, 해시, 재현 명령, 정본 경로와 자동 선정 검수판 최대 6장을 새 카드로 handoff한다.
<!-- kanban:ac:end -->

## Plan

## Notes
- 2026-11-27T19:55+09:00 — GLM-5.3 작업 카드. 원래 카드의 19:51 인계에서 완료한 A64/B64 학습 결과를 이 카드로 이어받는다. 정본 assets_dev/train/_diag/offpair_add64_20261127, prereg64.json ddfaf8c277bbad1d…, train/train64.json 995c0c1048b189e0…. 두 팔의 학습은 끝났으므로 평가 실행 또는 저장 행이 이미 있으면 그대로 재사용하고 누락된 단계만 마친다. 완료 보고와 막힌 질문은 이 카드에서 handoff로 올린다. 기존 카드의 후속 실행과 병행하지 않는다.

63차와 같은 평가 자·코호트·동일 416 입력·좌표·게이트·r5k로 A64/B64를 평가하고 REF 및 63차 B는 인증된 저장 행을 재사용한다. Datumo·DC238 exact/오확정/거절, 553 IoU≥0.50 위치 관문, val280 exact/오확정, 보호 음성 종류별 관문과 최종 오확정, 짝 전이를 포함한다. 평가 전 모델·자료·평가 자 해시를 잠근다. A64와 B64는 같은 35,200 노출·4,000 update이며 원래 양성 32,000개를 공유한다. REF는 운영 비교선, 63차 B는 양성 10% 교체 이력으로 표기한다. 후보 조건은 63차 기존 c1~c5 전체와 B64가 A64 대비 Datumo exact·위치 관문 모두 개선 및 양성 오확정·보호 음성 최종 오확정 증가 없음이다. 조건별 판정과 A64 대비/REF 대비 수치를 따로 쓴다. 결과 행 독립 재집계, 호출 가능한 Python 절대경로와 실행 인자, 해시와 n을 보고한다.

평가 기준·데이터·라벨·체크포인트·리더·앱을 건드리지 않는다. 실촬 학습, 재렌더, 앱 변경, 커밋·푸시는 하지 않는다. GLM은 이미지와 검수판을 열거나 비전으로 판단하지 않고 최대 6장을 자동 생성해 경로를 제공한다. 후속 실험은 별도 카드가 있을 때만 착수한다.
- 2026-11-27T20:24+09:00 — 64차 리뷰 완료. recount_64 저장 행/봉인 재집계 불일치 0, 판 6장 확인. 동예산 A64→B64 Datumo 정답 27→34·위치 관문 9→14와 함께 오답 확정 40→53. REF 대비 채택 조건 모두 미달로 B64 기각. 판에 숫자 줄 정렬 개선이 보였고, 같은 기종에서 모델별 버튼 오인과 숫자 줄 복귀가 양방향으로 보였다. 제안한 C 팔은 원본 양성 3,200개 노출을 통째로 다른 장면에 교체하면 장면 분포도 바뀐다. 같은 멀티셋을 재배치하는 통제 비교를 별도 카드 「같은 배치의 합성 장면 중복 노출 효과를 평가한다」로 발급했다.

## Handoff
- 2026-11-27T20:24+09:00 — QUESTION: 64차 평가 결과 (GLM-5.3, 20:23) — 채택 후보 조건 미충족(3통과·6미달; 조건은 학습 전 봉인 prereg64.json 그대로, 스스로 완화하지 않았다). 한 일: 발급받은 카드대로 63차 와 같은 평가 자(lcd_eval_62 score_val·score_neg·score_real)·코호트·좌표·실경로·같은 r5k 로 A64·B64 를 채점했다(순전파 장면당 1회 — 팔마다 실촬 2,745·val280 280·음성 288장면). REF(43차 저장 행)·63차 B(63차 저장 행)는 재추론 0. 채점 전에 eval/eval_prereg.json 에 모델·리더·자료·저장 행·평가 자 해시와 판정 문구를 잠갔다. 저장 행 독립 재집계 recount_64.py 는 102그룹 불일치 0(평가 자 코드를 부르지 않고 네 줄의 실촬·위치·val280·음성·전이·판정 9조건·지표표를 다시 셈). 보고서 §64차 docs/reports/budget-comparison-20261123.md 6514~6660행(절 검사자로 표 행·판정·해시 대조). 네 줄(REF·63차 B·A64·B64 순) — Datumo 정답 확정 59·71·27·34(2,507장), Datumo 오답 확정 23·37·40·53, DC238 양성 정답 2·2·2·4·오답 1·1·1·3, 위치 553 top1 IoU>=.50 게이트 통과 16·21·9·14, val280 정답 확정 118·113·90·107·오답 9·15·10·20, 음성 확정 합 6·2·7·7(no_meter 관문 통과 2·3·3·9). B64 대 REF(c1~c5): c1_position_top1_iou50_gated_increases 미달; c2_value_correct 미달; c3_positive_wrong_not_increases 미달; c4_negatives_not_increases 미달; c5_protected_correct_not_decreases 미달. B64 대 A64(d1~d4): d1_same_budget_datumo_correct_increases 통과; d2_same_budget_position_increases 통과; d3_same_budget_datumo_wrong_not_increases 미달; d4_same_budget_negative_confirmed_not_increases 통과. 미달: c1_position_top1_iou50_gated_increases, c2_value_correct, c3_positive_wrong_not_increases, c4_negatives_not_increases, c5_protected_correct_not_decreases, d3_same_budget_datumo_wrong_not_increases. 짝 전이 Datumo(저장 행): B64_vs_REF 회복 22·이탈 47·새 오확정 49·오답 해소 19 | B64_vs_A64 회복 27·이탈 20·새 오확정 44·오답 해소 31 | A64_vs_REF 회복 17·이탈 49·새 오확정 36·오답 해소 19. 틀리기 쉬운 곳: (1) 같은 예산(35,200) 비교는 B64 대 A64 뿐이다 — REF 는 32,000 노출이라 B64·A64 대 REF 차이에는 '추가 3,200 노출' 효과가 섞인다. (2) 63차 B 는 양성 3,200개를 빼고 오프 짝을 넣은 역사 비교선(노출 32,000)이다. (3) Datumo·DC238 은 실촬, val280·음성은 합성 보호집합 — 섞어 읽지 않는다. (4) 학습 자 sha 가 봉인 inputs.script_sha256 에 묶여 있어 학습 뒤에는 못 고친다. 정본 assets_dev/train/_diag/offpair_add64_20261127/ — prereg64.json ddfaf8c277bbad1d…·train/train64.json 995c0c1048b189e0…·eval/eval_prereg.json f943a5f90b65c472…·eval/eval64.json b50694add4556e78…·저장 행 eval/rows_{datumo,dc238}_{A64,B64}.jsonl. 정본이 아닌 것: seal_smoke/·train_smoke/·eval_smoke/·seal_smoke_failed1/·seal_smoke_failed2/. 판 6장(이득 3·손실 3, 기준 짝 {"B64_vs_A64": 6}) — eval/panels/, 매니페스트 manifest_public.json 0e19a9f18f370b13…, 정량 자동 선정·열지 않음. 재현: cd assets_dev/train; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u offpair_eval_64.py --pairs _diag/offpair63_20261127 --add64 _diag/offpair_add64_20261127 --out <새 폴더>; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_64.py _diag/offpair_add64_20261127 _diag/offpair63_20261127 _diag/zoom_43_eval_20261126. 학습 재현 명령은 §64.9. 다음 축 제안(실행 안 함 — 카드가 있어야 착수): 두 팔 모두(추가 슬롯이 양성이든 음성이든) REF 대비 Datumo 정답 확정이 59→27·34 로 크게 줄었으므로, ON/OFF 내용을 더 파기 전에 '매 step 배치에 3,200항목을 더 넣고 같은 장면을 한 배치 안에서 두 번 노출하는 것' 자체의 효과를 먼저 가르는 축을 제안한다 — 같은 35,200 노출·같은 배치 크기 분포이지만 추가 슬롯을 그 step 의 기본 8슬롯과 겹치지 않는 다른 train 장면(결정적 해시로 학습 전 봉인)의 양성 ON 프레임으로 채운 제어 팔 C64 를 학습해 REF·A64 와 같은 자로 비교(학습 1팔 약 3분·평가 약 13분, 판정 조건은 학습 전 봉인). C64 가 REF 수준을 유지하면 손실은 같은 장면의 중복 노출(또는 오프 쌍둥이)에서 오고, 유지하지 못하면 노출 수·배치 크기·LR 일정 자체가 원인이다. 짧은 병행 후보(학습 없음): 보조 손실(aux) 창 끝값이 A64 0.12163·B64 0.07832 로 REF 0.00307 보다 커서, aux 항이 양성 항목 수로 평균되는 지금 손실식에서 배치에 든 양성 수가 바뀌면 aux 기울기 크기가 어떻게 달라지는지를 저장 손실 로그로만 확인 실촬 학습·라벨 수정·재렌더·앱·커밋·푸시 없음. 질문: 64차 판정을 확인하고 다음 카드를 발급해 주시겠습니까?

## Result
