---
title: ONNX v2.1 재내보내기
status: todo
ordinal: 27000
created: 2026-09-26
milestone: 단말 판독 파이프라인 완성
---

## Goal
<!-- kanban:goal:begin -->
리더 v2.1(97%) 체크포인트로 ONNX 재내보내기·파리티 확인. v2 기준으로 내보냈던 best.onnx 갱신. GPU 불필요(변환만).
<!-- kanban:goal:end -->

## Acceptance Criteria
<!-- kanban:ac:begin -->
- [ ] #1 - [ ] #1 reader_crnn_v2_1/best.pt → ONNX(opset 13) 내보내기
- [ ] #2 onnxruntime 추론 파리티 10/10 확인
<!-- kanban:ac:end -->

## Plan

## Notes
- 2026-09-28T01:43-07:00 — RESUMED: 잘못 집음 반납 — 검출기 확정(재학습 평가) 후 수행
- 2026-11-23T00:30+09:00 — UNPICKED: 다른 마일스톤(단말 판독 파이프라인 완성) 카드 — GLM-5.3 재설계 마일스톤 외 금지 규약. 무조건 pick 이 ordinal 최저를 집은 오픽.
- 2026-11-23T11:31+09:00 — UNPICKED: 다른 마일스톤(단말 판독 파이프라인 완성) — 무조건 pick 오픽. 반납.
- 2026-11-23T18:22+09:00 — UNPICKED: 다른 마일스톤 — 무조건 pick 오픽 반납

## Handoff
- 2026-09-28T01:43-07:00 — QUESTION: 잘못 집힘(2026-09-28 00:40 pick --claim 함정 — claim 자리에 카드 제목을 넣어 ordinal 최저 카드가 집혔다). 재학습 묶음 완료 전에는 수행 불가. 반납한다.

## Result
