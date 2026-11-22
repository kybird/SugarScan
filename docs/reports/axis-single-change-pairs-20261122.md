# 단일 변화 축 짝 — 방향·광학·반사·획 그림자 (2026-11-22)

카드 "실촬 특성을 한 축씩 재현하는 합성 장면을 만든다"(마일스톤: 합성 학습으로
실촬 혈당값 판독을 재설계한다)의 산출물이다. **합성기의 제어 축이 저장된
이미지에 실제로 반영되는지**를 같은 장면의 단일 변화 짝으로 확인한다.

기존 자가 이미 검증한 축 짝(이 카드의 실행 기준):

| 축 | 자 | n | 검증 |
|---|---|---:|---|
| 크기(줌) | [실촬 크기 재현](dc238-scale-reproduction-20261122.md) | 24 | 목표 면적비 대비 최대 0.045%p·기하 검사 통과 |
| 명암(범위) | [저휘도 짝](gen10b-low-tone-pairs-20261122.md) | 8 | 범위 검증에 한정(카드 Notes) |
| 문맥(CODE) | [CODE 짝 검수](dcontext-pool-20261122.md) | 12 | 같은 플랜·전체 프레임 근거 |
| 원경(줌) | [원경 짝실험](far-reader-pair-audit-20261122.md) | 10 | 쿼드 중심 오차 0.000021px |

이번에 만든 축(기존 자가 없던 것): **방향(정수 90° 회전 12짝)·광학(블러
0.6/1.2·잡음 σ6, 18짝)·반사(밴드 직격 반사광 6짝)·획 그림자(밴드 직격 그림자
6·캐스트 스트릭 6)** — 6장면 × 8변형 = 48짝. 영구 자:
`prepare_axis_single_change_pairs.py`·`make_axis_pair_review_pack.py`.

## 짝 규칙과 검증

- 한 장면(시드 고정 — 값·기기·배경·자세 동일)에서 **한 항목만** 바꾼다.
  반사·그림자 효과는 고정 rng 로 결정적 적용(저휘도 짝과 같은 방식).
- **변하지 않은 영역은 해시로 확인**: 반사·그림자 짝은 차분 bbox ±6px 밖
  전체 영역이 대조군과 픽셀 동일. 광학 짝은 전체 프레임 변환의 재계산
  결과와 저장 PNG 재독기가 정확 일치. **회전 짝은 시드만 믿지 않는다** —
  저장 파일 재독기가 `rot90(대조)` 와 정확히 같고(12/12), 쿼드 모서리
  4개가 매핑 좌표 ±1px 안에서 패치(회전 적용) 정확 일치(48/48 모서리).
- **무효 사례**: 없다(48/48 유효, 노옵 변형 0). 무효 판정 규칙은
  summary.invalid_pairs 규칙으로 남아 있다.

## PNG 실현값 (같은 자로 잰 밴드 휘도 범위 p95−p5)

| 축 | n | 톤 변화(변형−대조) 중앙 | 범위 |
|---|---:|---:|---|
| 회전 | 12 | 0.0 | 0.0~0.0 (회전은 톤 불변 — 자기검증) |
| 광학 | 18 | −1.0 | −8.0~+6.0 |
| 반사 | 6 | 0.0 | −15.0~0.0 |
| 획 그림자 | 12 | 0.0 | −43.0~+33.0 |

각 짝의 실현값(σ·회전각·효과명·rng 시드·차분 픽셀수·bbox·밴드 톤)은
`pairs.json` 48행에 행별로 있다. **가독성 판정은 전부 unknown** — Codex
눈검 대기이며 모든 학습 타깃은 ignore다(합성 확인 전 학습 금지).

## 시각 검수 큐 (Codex 대기)

`_diag/axis_single_change_pairs_20261122/review/` — 48행(무작위 순서·익명,
좌 대조/우 변형). 공개 `manifest_public.json`, 봉인 `manifest_sealed.json`
sha256 `78c662d683cbd03e613636df8645677c16c1082146a91c06fada8d263c94a9cc`.

## 재현

```powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
& $py -B assets_dev/train/prepare_axis_single_change_pairs.py --out assets_dev/train/_diag/axis_single_change_pairs_20261122
& $py -B assets_dev/train/make_axis_pair_review_pack.py --pairs assets_dev/train/_diag/axis_single_change_pairs_20261122/pairs.json --out assets_dev/train/_diag/axis_single_change_pairs_20261122/review
```

시드 2026112210~2026112215(장면 6)·효과 rng 고정. 스크립트 해시는
`pairs.json` `hash_bindings` 참조.

## 미검증 범위

- 가독성·숫자 획 보존의 눈검(Codex 대기).
- 명암 4종 분리(LCD 국소 대비·국소 반사·비균일 명암·기기 밖 하이라이트)의
  독립 스위칭 렌더 — 이 카드의 반사/그림자 짝은 재료 확인이며 4종 분리
  조리법은 다음 굽기 카드에서 축별로 만든다.
- 학습 효과 — 이 카드는 렌더·검증만 하고 학습하지 않았다.
