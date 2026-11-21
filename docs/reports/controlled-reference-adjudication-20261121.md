# Controlled reference 봉인 대조 판정 — 2026-11-21

독립 블라인드 전사 **1인, n=64**를 canonical 입력에 연결했다. 전사와 키의 일치는
54개, 불일치는 10개, ambiguous는 0개다. 기존 규칙대로 불일치가 한 개라도 있는
층 전체를 격리해 8층 중 1층만 승인했다. 그 층에서도 개별 전수 certificate를
통과한 **5개만 numeric, 나머지 59개는 ignore**다. 정확한 입력에 묶인 연구용
판정이며 합성기 전체, 실촬 성능, 배포 승인을 뜻하지 않는다.

## 봉인과 원본 보존

- 검수자 B는 익명 manifest와 PNG만 보고 전사한 뒤 저장했다. 키를 본 뒤 전사를
  고치거나 다시 봉인하지 않았다. 독립 전사 1회를 요구한 과업이며, 미완료 A를
  2차 검수로 세지 않는다.
- B 전사: `_diag/controlled_reference_20261121_v1_final/blind_transcriptions_b.json`
  SHA256 `b9aaf1ab109dd8f69cb362a8456feab493fe8d7318d59a51bfeb369755f811cd`.
- canonical `_diag/controlled_reference_20261121/manifest.jsonl`은 64개 전부
  ignore/pending인 원본을 그대로 보존했다. 전후 SHA256은
  `fd85abfda80dbaa1e9b458c2a9a49b49b414eb296e79095c58565788a9cecb48`이다.
- canonical과 v1_final의 token 집합 및 익명 crop 파일 해시를 64개 전부
  실제 파일로 재검사했다. 복사본을 독립 128개 표본으로 세지 않는다.
- 별도 최종 출력:
  `_diag/controlled_reference_adjudication_20261121_final/bound_targets_v2.jsonl`,
  `adjudication.json`, `tensors/*.npy`.
  sidecar SHA256은 `ebf0c9ab0785099a7802e31e94252bfbaf2b1c0e4ee425242c766dfcc9990cec`.
  초기 `_diag/controlled_reference_adjudication_20261121/` 출력도 보존했다.

## 엄격한 대조 경로

새 자 `assets_dev/train/adjudicate_controlled_reference.py`는 다음을 요구한다.

1. 봉인 전사 파일 해시, token의 누락/중복/집합, 검수 crop 해시가 모두 일치해야 한다.
   canonical과 blind의 실제 PNG 해시 및 경로도 검증한다.
2. 64개 고정 계획의 8층 × 8개 값 전수, ID-token, plan-key-row의 값·층·recipe·
   슬롯·타깃·실제 크기 계약을 검사한다. key 변경만으로 정답을 바꿀 수 없다.
3. 각 층의 익명 전사가 모두 기대값과 일치해야 그 층을 승인한다. mismatch나
   ambiguous가 있으면 그 층의 construction pass 행도 자동 승격하지 않는다.
4. 실제 저장 image/crop과 원래 actual detector box로 독립 checker의 certificate를
   다시 계산한다. **전체 숫자 슬롯 포함** → 최종 resize pixels → 세그먼트
   on/off core → 숫자별 아홉 대안의 최종 raster 구분 → 실제 float32 tensor를
   검사하고, 저장 certificate의 전체 재계산 필드를 비교한다.
5. 개별 certificate의 plan hash, source hashes, frozen detector checkpoint 실제 파일
   hash, box, image/crop 파일 hash, glyph family, pending 상태도 묶는다. detector를
   새로 추론한 것은 아니며 저장된 box에서 실제 tensor를 재구성한 검사다.
6. 층 승인과 개별 certificate의 교집합만 numeric으로 내보낸다. tensor는
   `uint8/255 - 0.5`, float32 `[1,1,96,144]`로 실제 `.npy`에 저장한다. sidecar는
   raw tensor 및 npy 파일 해시, image/crop 경로와 해시, certificate hash, 전사 봉인,
   pending/cohort manifest hash를 포함한다. 기존 출력 디렉터리는 덮어쓰지 않는다.

## 층별 결과

아래 수치는 다음 절의 adjudicator 명령이 만드는 `adjudication.json`의
`layer_summary`다. 각 층의 분모는 8개이며 certificate와 전사는 별개 조건이다.

| 극성 / 두께 / 자릿수 | 전사 일치 | certificate 유효 | 층 판정 | numeric |
|---|---:|---:|---|---:|
| dark_on_light / 14 / 2 | 8/8 | 5/8 | 승인 | 5 |
| light_on_dark / 14 / 2 | 7/8 | 7/8 | 격리 | 0 |
| dark_on_light / 20 / 2 | 7/8 | 4/8 | 격리 | 0 |
| light_on_dark / 20 / 2 | 5/8 | 6/8 | 격리 | 0 |
| dark_on_light / 14 / 3 | 7/8 | 3/8 | 격리 | 0 |
| light_on_dark / 14 / 3 | 6/8 | 6/8 | 격리 | 0 |
| dark_on_light / 20 / 3 | 7/8 | 5/8 | 격리 | 0 |
| light_on_dark / 20 / 3 | 7/8 | 6/8 | 격리 | 0 |

개별 certificate는 원래와 같이 42개 유효, 22개는
`actual detector crop loses digit-field support`로 실패한다. 사람 전사가 맞아도
이 22개는 모두 ignore다. 승인 층의 나머지 3개 역시 이 조건으로 제외했다.
numeric 5개는 `reference_v1_008=41`, `_016=52`, `_024=63`, `_032=74`, `_040=85`다.

불일치 10개의 기대값→전사값은 `_057 99→98`, `_010 41→43`, `_019 52→62`,
`_027 63→62`, `_059 99→98`, `_020 329→229`, `_013 218→210`, `_021 329→229`,
`_022 329→229`, `_023 329→229`다. certificate pass인 `_057`, `_019`, `_027`,
`_059`도 격리했다. 이 결과만으로 각 불일치의 시각적 원인이나 검수자의 무오류를
주장하지 않는다. 기존 계약에 따라 실패 증거를 보존하며 새 recipe 검수로 해결한다.

## 재현 및 고의 오염 검사

PowerShell, 저장소 루트에서 실제 실행했다. 설치·학습·GPU 추론은 하지 않았다.

```powershell
& C:/Users/admin/miniconda3/envs/sugartrain/python.exe -B assets_dev/train/adjudicate_controlled_reference.py --canonical assets_dev/train/_diag/controlled_reference_20261121 --blind assets_dev/train/_diag/controlled_reference_20261121_v1_final --review B=assets_dev/train/_diag/controlled_reference_20261121_v1_final/blind_transcriptions_b.json=b9aaf1ab109dd8f69cb362a8456feab493fe8d7318d59a51bfeb369755f811cd --out assets_dev/train/_diag/controlled_reference_adjudication_20261121_final
```

이미 최종 출력이 있으므로 재현 시 `--out`에 **새 경로**를 준다. 기존 경로는
FileExistsError로 거부한다. tensor 경로가 sidecar에 포함되므로 새 출력 경로의
sidecar 파일 해시 자체는 달라질 수 있다.

`assets_dev/train`에서 다음을 실행해 **29 tests, OK**를 확인했다(새 대조 18개 +
기존 독립 construction 11개).

```powershell
& C:/Users/admin/miniconda3/envs/sugartrain/python.exe -B -m unittest test_adjudicate_controlled_reference test_controlled_reference
```

새 대조 테스트는 실제 봉인 cohort를 임시 복사해 오류를 주입한다. 봉인 변경,
crop hash 교체, token 누락/중복, blind PNG 교체, key 값 변경, 중복 row, 크기 계약
위반, source drift, image/crop binding 위반은 실행을 거부한다. ambiguous/오전사는
층을 격리한다. certificate 누락·tensor hash·대안 witness·plan/image/crop/detector
provenance 변조와 box 변경은 해당 행 승격을 거부한다. support가 잘린 행의 상태를
pass로 위조해도 재계산이 거부한다. 원본 manifest 불변, 모든 실제 npy tensor와
그 해시, 기존 출력 덮어쓰기 거부, export 직전 tensor 변조 거부도 확인했다.
이 대조 테스트는 명시된 frozen cohort/봉인 B 파일이 없는 checkout에서는 이유를
표시하고 skip한다. 구성 검사 11개는 별도 합성 fixture 기반이다.

## 자율 판정과 적용 범위

사용자의 handoff 자율 리뷰 위임 아래 검수 절차를 완료한 것으로 카드 AC3를
충족한다. 전체 recipe를 성공 처리한 것은 아니다. **승인 1층·격리 7층**과
**numeric 5·ignore 59**가 최종 연구 판정이다. 추가 학습은 수행하지 않았다.

이 sidecar의 승인 범위는 관측한 recipe/층과 **검증된 정확한 tensor**다. 미검수
새 행을 인간 전사 완료라고 부를 수 없으며, 새 행에도 전수 certificate가 필요하다.
현재 adjudicator는 봉인된 고정64 cohort만 처리한다. noisy 합성, 다른 glyph/크기/
배경/warp, training jitter·blur·crop 교체에 승인을 전이하지 않는다. 그런 변경은
최종 입력을 다시 인증하거나 ignore로 남긴다. 별도 합성 학습 효과와 실촬 전체
양성 분모의 정답 확정률, 실기기 성능은 후속 실험의 판정 대상이다.

## 후속 소스 재현 보완

detector v2 소비 통합으로 현재 train_band.py가 바뀌었다. 위 과거 cohort 재현에는
생성 당시 정본4파일을 보존한 `--source-root assets_dev/train/_diag/controlled_reference_frozen_sources_20261121`을
명시한다. 현재 source drift는 그대로 거부하며 certificate의 hash를 고치지 않는다.
재현 명령·실제 재실행 결과와 archive/checkpoint 변조 검사는
`detector-v2-consumer-integration-20261121.md`에 기록했다. 원래 manifest/sidecar는 보존한다.
