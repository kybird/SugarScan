---
status: active
version_context: "torch 2.3.1+cu121 · RTX 4070 Laptop 8GB"
tags: [inference, determinism, anti-pattern]
aliases: ["배치화 동치 가정", "cuDNN 알고리즘 선택", "conf 4째 자리 흔들림", "eval BN 배치 무관 가정"]
created: 2026-11-29
confidence: 5
---
# 형태 대조 없이 등가를 가정한다

"eval 모드 BatchNorm 은 배치 크기와 무관" 같은 **이론적으로 맞는 등가 주장**은, 형태를 실제로 바꿔 실행해 행 단위 대조하기 전까지는 등가가 아니다. 배치 모양에 따라 cuDNN 이 다른 conv 알고리즘을 골라 반올림 궤적이 달라진다.

## Failure mode
74차 평가 자의 추론을 배치 64 로 바꾸자: 판독문(text)은 전부 동일, **확신도(conf)만 4째 자리가 흔들렸다** — 사람 행 32 중 14행:
```
conf 0.6427096128463745 -> 0.6432520151138306
conf 0.9871030449867249 -> 0.9871412515640259
conf 0.3314034044742584 -> 0.33123478293418884
```
BN 자체는 배치 무관이 맞다. 무너지는 지점은 cuDNN conv 알고리즘 선택이다. 확신도 문턱(0.85) 근처에서 계층(unconfirmed/confirmed)이 뒤집힐 수 있어 회차 간 비교 동일성이 깨진다.

## First principles
동치를 깨는 곳은 흔히 이론이 맞는 층(BN)이 아니라 **구현이 모양의 함수인 층(cuDNN 알고리즘 선택)** 이다. 로짓은 배치 모양의 함수다. `torch.use_deterministic_algorithms` 는 같은 모양 안에서의 결정성이지 모양 간 동일성이 아니다.

## Prevention checklist
1. 등가 가정(배치·dtype·장치·스레드 수·라이브러리 버전 변경)은 **형태를 바꿔 실측 대조**로 검증한다 — smoke 행 단위 비교.
2. 회차 간 판독·확신도 비교는 **한 장씩 직렬 경로 고정**이 전제다.
3. 배치화·AMP·다른 GPU 재추론은 conf 가 흔들린다 — 같은 체크포인트 재추론이라도 경로가 다르면 수치가 다르다.

## Related
- Grounding: docs/raw/2026-11-29.md Case 4 (verbatim conf 대조)
- Concepts: [[metric-provenance]]
- Patterns: [[verify-logs-progress-not-process-existence]]
