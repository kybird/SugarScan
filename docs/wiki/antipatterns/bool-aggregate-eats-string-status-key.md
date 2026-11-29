---
status: active
version_context: "73~74차 학습 관문 (2026-11-28~29)"
tags: [training, gates, anti-pattern]
aliases: ["gate 집계 버그", "거짓 음성 gate", "control_status 문자열 집계", "passed false 전부 참", "bool 집계에 문자열 상태 키"]
created: 2026-11-29
confidence: 5
---
# bool 집계식이 문자열 상태 키를 삼켜 거짓 음성 gate 를 만든다

관문 결과를 dict 로 모아 `all(v is True ...)` 로 집계할 때 **비-bool 키(상태 문자열)가 같이 들어 있으면** 하위 조건이 전부 참이어도 `passed` 가 항상 false 로 계산된다.

## Failure mode
- 73차 `train_wide_weighted_73.py:430` — `all(... if k != "control_tensor_identity")` 이 문자열 `control_status="identical"` 을 흡수:
  `passed` 가 항상 false. 하류 관문·재집계 자가 하위 조건 직접 검사로 재검증해서 진행했고, 재실행 없이 기록에 문서화했다.
- 74차 `train_wide_res74.py` — 같은 집계 패턴을 **새 자를 짜며 재도입**(그 위에 gt 노출 카운터 누락까지 겹쳐 `exposures_eq_72B: false`). "이전 회차 버그를 알고 있었다"는 것과 "같은 패턴을 다시 쓰지 않는다"는 것은 다른 능력이다.

## First principles
`all(v is True for v in dict.values())` 는 "모든 값이 참"이라는 문장인데, 상태를 표현하는 문자열 키(`"identical"`)는 bool 이 아니므로 집계에서 상수 거짓으로 작동한다. 이 버그는 조용하다 — 실행이 성공하고, 수치가 정상이고, 유일한 이상 신호는 gate JSON 의 `passed: false` 하나다.

## Prevention checklist
1. gate dict 는 **bool 키만** 넣는다 — 문자열 상태(`control_status`)는 dict 밖에서 별도 검사.
2. 집계식에 **키 목록을 명시**한다 — `all(gate[k] is True for k in (...))`, `dict.values()` 통째 집계 금지.
3. gate 가 false 면 하위 조건부터 대조한다("내 관문이 거짓이면 해석값과 먼저 대조").
4. 하류 관문은 상류 gate 의 최상위 passed 를 신뢰하지 않고 **하위 조건을 직접 검사**한다.
5. 새 자를 짤 때 이전 회차 자의 gate 집계식을 **복제하지 말고 다시 쓴다** — 버그도 복제된다.

## Related
- Grounding: docs/raw/2026-11-29.md Case 2 (73·74차 두 인스턴스, verbatim 코드·로그)
- Concepts: [[metric-provenance]]
- Anti-Patterns: [[verification-record-without-subject]]
