---
status: active
version_context: "numpy 1.26 · 20차·74차"
tags: [numpy, io, anti-pattern]
aliases: ["npz 멤버 루프 접근", "npz 전체 해제", "NpzFile 인덱싱", "308MiB", "npz 루프 스톨"]
created: 2026-11-29
confidence: 5
---
# 루프 안 npz 멤버 접근은 매번 전체 배열을 해제한다

`np.load()` 의 NpzFile 멤버 접근(`z["crops"][i]`)은 **접근마다 압축 npz 전체를 푼다**. 루프 안에서 멤버를 인덱싱하면 장수 × 전체 배열 해제가 되어 수 시간 스톨한다.

## Failure mode
- 2026-11-24(20차): `Unable to allocate 308. MiB for an array with shape (322749440,) and data type uint8` — 행마다 npz 멤버를 읽었다.
- 2026-11-29(74차): 평가의 사람·실경로 384 크롭 빌더가 `rz["crops"][k]` 를 2,745회 접근 — 약 209GB 해제량, 수 시간 스톨. **첫 수정에서 4곳 중 1곳만 고쳤다** — 같은 패턴이 4곳(`z72·hz·rz·nz72`)에 있었다. 프로세스가 살아 있어(메모리만 증가) "잘 돌아가는가"를 두 번 오판했다.

## First principles
NpzFile 은 압축 멤버를 캐시하지 않는다 — 멤버 접근은 전체 멤버의 zlib 해제를 의미한다. 인덱스 하나만 필요해도 전체를 푼다. 루프 안 접근은 장수 × 전체 해제다.

## Prevention checklist
1. **모든 npz 멤버를 루프 밖에서 1회** 꺼내 변수에 담은 뒤 인덱싱한다.
2. 새 자를 짤 때 4곳 이상 같은 패턴이 반복되면 grep 으로 `["crops"]`·`z["...]` 인덱스 접근을 전수 점검한다.
3. 스톨 징후(GPU 1%·RAM 만 증가·로그 정체)가 보이면 **단계 스탬프 로그**로 위치를 확정한다.
4. 크롭 빌더 같은 장 단위 순수 함수는 mp.Pool 로 병렬화해도 결과 비트 동일이다(smoke npz SHA 대조로 증명).
5. **추론은 배치화하지 않는다** — 배치 모양에 따라 cuDNN 알고리즘이 달라져 conf 가 흔들린다([[assumed-equivalence-without-shape-contrast]]).

## Related
- Grounding: docs/raw/2026-11-24.md Case 10(원발)·docs/raw/2026-11-29.md Case 3(재발)
- Concepts: [[metric-provenance]]
- Patterns: [[verify-logs-progress-not-process-existence]]
- Anti-Patterns: [[assumed-equivalence-without-shape-contrast]]
