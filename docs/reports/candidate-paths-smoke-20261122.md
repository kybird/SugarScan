# 두 판독 구조 후보의 배치 경로 점검 (2026-11-22)

카드 "두 판독 구조의 학습과 평가 연결을 시험한다"(마일스톤: 합성 학습으로
실촬 혈당값 판독을 재설계한다)의 산출물이다. **전체 모델 비용을 쓰기 전에
두 경로가 실제 배치로 도는지** 검증했다. 성적은 경로 연결 기록이다.

영구 자: `candidate_paths_smoke.py`(양 팔 학습·복원·끝단 채점)·
`make_smoke_input_queue.py`(실입력 큐). 구조는 기존 BandNet/CRNN 을
가정하지 않는 **신규 최소 구현**(선등록 명세 준거): A=전체 프레임 직접
CTC+장면 게이트(명시 상자 없음 — 면적 게이트 부적용), B=선택자(히트맵+크기
헤드)+크롭 CTC 리더(하이브리드).

## 프로토콜(선등록 준수)

- 데이터: 검수된 합성만 — 장면 감독 fromscratch_audit v3 train 분할
  (양 200+음 200), reader numeric 은 **승인 11행만**(사용 시점 텐서 SHA
  재검증 통과, 리뷰 sha `3c926ccd…`).
- 양 팔 같은 시드(20261122)·같은 120 update·자체 초기화·AMP 미사용
  — 기록된 update 는 전부 실제 optimizer step.
- 이 단계에서 실촬으로 체크포인트를 고르지 않았다.

## 실측 (AC#2)

| 항목 | A | B |
|---|---:|---:|
| 실제 update | 120 | 120 |
| 학습 시간 | 8.7s | 5.7s |
| checkpoint | `a_last.pt` sha `bdaf1b48…` | `b_last.pt` sha `170738fb…` |
| 복원 후 forward 동일 | ✓ | ✓ |
| 승인 11행 노출 | 120회(행별 5~18) | 120회(**양 팔 동일 rng — 노출 완전 동일**) |
| 승인 11행 디코드 | 0/11 | 0/11 |
| DC238 끝단(238장) | reader 221·value_gate 10·conf_gate 7 / 확정 0 | detector_gate 238 / 확정 0 |
| 피크 GPU | 540MB(공통) | |

- `approved11_decode 0/11` — 120 update·노출 5~18회로는 외우지 못했다
  (과적합 사례는 3,800회 노출). **경로 연결 확인이 목적이고 성적이 아니다.**
- A 의 장면 게이트는 238장 중 221장을 판독 단계로 통과시켰고(장면 감독
  학습 효과), B 의 선택자 히트맵 peak 는 120 update 로 0.25 문턱에
  못 미쳐 전부 게이트 탈락 — 모두 기록 그대로.
- 체크포인트 저장→적재→forward 출력 완전 동일(양 팔).

## 재현

```powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
& $py -B -u assets_dev/train/candidate_paths_smoke.py --audit assets_dev/train/_diag/fromscratch_data_20261122_v3/fromscratch_audit.json --first-batch assets_dev/train/_diag/fromscratch_data_20261122_v3/first_batch_queue --out assets_dev/train/_diag/candidate_paths_smoke_20261122
& $py -B assets_dev/train/make_smoke_input_queue.py --audit assets_dev/train/_diag/fromscratch_data_20261122_v3/fromscratch_audit.json --out assets_dev/train/_diag/candidate_paths_smoke_20261122/input_queue
```

## 실입력 큐 (Codex 대기)

`input_queue/` — 모델이 실제로 소비한 입력 23행(장면 프레임 416 양·음
12 + 승인 11행 144×96)을 역정규화 PNG 익명 무작위로. 공개
`manifest_public.json`, 봉인 sha `84e8855e…`.

> **2026-11-22 Codex 재작업 판정 반영(v2)**: ①**좌표 버그 수정** — 초판
> AuditedScenes 가 정답 상자를 역식 `(v−pad)/r` 로 넣었다(정방향은
> `v·r+pad`, `train_band.CocoBand` 규약). v2 는 정방향 매핑 + 항목별
> 왕복 정합·letterbox 경계 검사로 통과. "B 전량 게이트 탈락=수렴 탓"
> 결론은 철회(버그 오염). ②B 복원 동일성 검사에 selector 도 포함(양
> 모듈 forward 완전 동일). ③무라벨 확정 어휘 `unlabeled_confirmed` 정합.
> ④실배치 재현: **B 히트맵 최고점의 정답 상자 내부율 1/40**(좌표 수정
> 후에도 120 update 로 위치 학습은 안 됨 — 관측 기록, 원인 결론 아님).
> B 끝단: detector_gate 233·reader 4·value_gate 1. 좌표 영향 대표 B 예측
> 크롭 10행(통과 5+탈락 상위 5) 익명 재요청 큐 `b_pred_queue/`(봉인 sha
> `55a41874…`). 같은 120 step 예산·별도 경로(`_v2`) 재실행.
> **숫자 표본 확장: Glyph mask 를 주 인증 경로로 확정**(렌더 활성획→광학→
> 실제 리사이즈로 글자별·켜진 획별 커버리지, 대비/가림/경계절단 불명은
> ignore, 취약층 균등 큐는 검산용, 최종 기준은 합성 보호 분할).

> **2026-11-22 Codex v2 검수·마감 승인**: 대표 B 크롭 10장 전수 SHA 확인
> 후 익명 눈검(`b_pred_queue/codex_visual_review.json` sha
> `e4a4b847…`). **반례 기록(핵심)**: 게이트 통과 5장 중 **p03 만 숫자열
> 포함** — p01/02/04/05 는 배경·케이스 또는 숫자열이 크롭 밖. 반면 게이트
> 탈락 상위 5장 중 **p07/08/09/10 은 숫자열이 프레임 안에 있고**(선택자가
> 잡았어야 할 것), p06 은 마지막 자리가 잘렸다. 즉 **게이트 통과와 숫자열
> 위치가 서로 일치하지 않는다** — 숫자열 포함 판정은 판독 정답 승인이
> 아니고 대표 10장이라 전체 비율 추정도 금지. 좌표 보정·복원·채점 수정 후
> 120 update 경로 연결 시험에만 완료 승인. **구조 성능·채택 판정 금지**
> (두 후보 실촬 정답 0·B 위치 실패 잔존). 다음 비교 전: 보호 합성에서
> glyph-mask 숫자 증거 확장 + 실제 예측 상자의 숫자열 포함/과대 크롭 진단
> ·판독 점검. **실촬 결과를 근거로 문턱 완화 금지**.

## 미검증·다음 단계 조건

- 경로 점검 규모(120 update) 성적은 해석 불가 — 본 비교는 더 넓은 합성
  독립 검증에서 글자를 읽는 조건 충족 후(2026-11-22 데이터 카드 승인 조건).
- **추가 인증 경로 판정 요청**: 기계 검증 통과 레시피의 취약층 균등 샘플
  익명 큐 추가 인증 vs Glyph mask 기반 인증 — 어느 쪽으로 확장할지.
- 라이브 입력·독립 실촬·mmol/L — 범위 밖.
