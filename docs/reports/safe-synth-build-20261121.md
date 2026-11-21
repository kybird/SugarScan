# 직렬·병렬·재실행 생성 계약 수선

2026-11-21. 카드 「직렬 병렬 재실행의 생성 계약을 고정한다」.
원본 코퍼스·체크포인트·의존성은 수정하지 않았고 모델 학습도 하지 않았다.
변경은 생성 운영 경로와 검증·회복 계약이다. 새 seed 정책은 기존 코퍼스의 재생성을
뜻하지 않으며, 성능 개선 효과를 측정한 결과도 아니다.

## 변경

`build_synth_coco.py`의 scene-group 직렬·병렬 경로가 이제 공통
`safe_synth_build.build_scene`을 사용한다. `scene`, `plain_p`, `degrade_spec`,
`roll_max`, `lowc_grain`, `wrinkle_glare_p`, `code_p`, `far_p`, `zoom_min`,
`target_mode`를 하나의 직렬화된 render_options로 모든 worker에 전달한다.
`--gen5/--gen6`은 이 공통 설정으로 해석되고 개별 override도 같은 경로를 따른다.
`--degrade`가 병렬에서 사라지거나 `--plan-only`가 실제 생성을 시작하던 경로를 제거했다.

`--plan-only`는 `.plans`에 설정 및 shard 계획만 남기며 renderer를 호출하지 않는다.
기존 final set, seed catalog, PNG를 바꾸지 않는다. 이 운영 계획 자체가
최종 가독성이나 장면 분포의 검증은 아니다. panel 세트 역시 plan-only에서 렌더하지 않는다.

## 시드 정책

- 기본 `fixed-shards-v1`: 고정 shard 크기 기본200, 각 shard seed는 parent seed와
  shard index의 SHA-256에서 결정한다. jobs는 병렬 스케줄링만 바꾸며 그룹 수·ID·
  PNG·manifest·diagnostic/target sidecar가 같다. count가 jobs보다 작아도 요청한 그룹만 생성한다.
- 명시적 `--seed-policy legacy-jobs-v0`: jobs1이면 parent seed를 그대로 쓰고,
  jobs가 여러 개면 기존 `parent_seed*100+worker_index` 매핑을 유지한다.
  count>=jobs에서 과거 shard 분할을 재현할 수 있다. count<jobs의 과거 초과 생성 버그는
  재현하지 않고 유효 worker 수를 줄인다. 이 정책에서는 jobs를 바꾸면 데이터도 달라진다.
- renderer와 환경의 버전이 달라진 뒤에도 과거 이미지가 같다고 보증하지 않는다.
  기존 전송 파일을 새 정책으로 덮어쓰지 않는다.
- 정책이나 렌더 옵션이 다른 두 실행을 같은 시드라는 이유로 한 축만 다른 짝비교로 읽지 않는다.

## 기존 파일·중단·교체

기존 final set이 있으면 기본 거부한다. `--fresh`는 기존 set을 먼저 지우지 않는다.
새 결과를 숨김 staging에 생성하고 독립 검사 후 기존 final을 `.backups`로 보존한 뒤
같은 볼륨 rename으로 교체한다. 모든 final/staging/payload/backup 경로의 resolve 결과가
명시된 output root 내부인지 검사한다. 기존 세트에 대한 recursive delete는 없다.

Windows directory 교체는 두 rename으로 구성되므로 모든 순간에 final 경로가
존재한다는 단일 시스템 호출의 원자적 교환을 주장하지 않는다. 일반 예외에서는 기존
디렉터리를 복구하고, OS가 rename 사이에 종료돼도 기존 데이터는 backup에 남는다.
publish journal과 staging을 보존하므로 명시적 resume으로 새 결과를 검증·발행할 수 있다.
이 수선은 원본을 잃지 않는 것과 검증된 결과만 발행하는 것을 보장하려는 계약이다.

각 shard는 새 attempt에만 렌더한다. 완료 marker의 존재만 보고 재사용하지 않고
PNG·manifest·diagnostics·targets_v2를 포함한 모든 파일의 목록과 SHA-256을 다시 비교한다.
누락·해시 변경이면 이전 attempt를 보존하고 새 attempt에서 해당 shard를 재생성한다.
중단 후 재실행은 `--resume`과 같은 config·source·환경을 요구한다. 다른 조건이면 거부한다.
완료된 corpus를 resume할 때도 저장 artifact hash와 독립 구조 검사를 다시 확인한다.

worker가 미완성 shard에 append하지 않으므로 예전 code/far 파일이 새 요청에 섞이지 않는다.
직접 generate API의 nonempty 출력 거부는 렌더 수선의 별도 계약이며 본 wrapper도
항상 빈 attempt만 전달한다. panel 경로도 안전 wrapper를 사용하며, 중단된 panel의
resume은 기존 attempt를 보존하고 새 isolated attempt 전체를 다시 생성한다.
panel에 scene-group과 같은 세부 shard 재사용이 있다고 주장하지 않는다.

성공 staging은 `.completed_builds`에 보존한다. 완료 marker가 절대 경로를 가리켜
archive rename 뒤 깨지는 문제를 테스트에서 발견해 attempt 상대경로를 저장하도록 했다.
동일 output의 동시 실행은 PID lock으로 거부한다. Windows에서 PID 확인을 위해
종료 신호를 보내지 않고 query API만 사용한다.

## 출처와 sidecar

gen_meta에 실제 render_options, group/shard 수·seed 정책, execution jobs,
소스·프로파일·override·baseline·DSEG font 해시, Python/OpenCV/NumPy/Pillow 버전,
SYNTH_ 환경 노브, 결과 artifact 해시와 독립 검사 coverage를 남긴다.
생성 중 해당 소스나 렌더 환경이 달라지면 발행을 거부한다.
이는 정상 운용의 변경 감지이며 악의적 파일 교체를 막는 암호학적 실행 격리를 뜻하지 않는다.

manifest와 진단/target sidecar를 shard 순서로 결합하고 중복 ID를 거부한다.
diagnostics는 최종 PNG 해시 바인딩을 검사한다. experimental_v2 target은 primary와
ID로 메모리 결합해 별도 스키마 검사하며 실제 PNG의 target_evidence.image_sha256도 대조한다.
`reader ignore + crop_state=not_selected + crop_sha256=null`은 허용한다.
numeric/blank가 아직 선택하지 않은 크롭을 가지고 있다고 주장하는 것은 거부한다.
전체 PNG 해시를 최종 reader crop 해시로 대입하지 않는다.

primary manifest의 과거 has_band/label 의미를 바꾸지 않았다. sidecar를 만들어 저장했다는
사실이 기존 학습 로더가 v2 ignore를 적용했다는 뜻은 아니다. 향후 개선 학습은
계약에 맞는 명시적 소비 경로를 요구한다.

seed catalog는 기존 내용을 지우지 않고 새 요청의 항목만 병합한다.
기존 catalog 사본도 `.backups`에 보존하고 파일 교체는 임시 파일에서 os.replace로 한다.

## 실행 증거

저장소 루트에서 다음 자를 사용한다. audit 출력 폴더는 존재하지 않는 새 경로여야 한다.

```powershell
Push-Location assets_dev/train
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -m unittest test_safe_synth_build test_synth_integrity -v
Pop-Location
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u assets_dev/train/audit_safe_synth_build.py --out assets_dev/train/_diag/safe_build_audit_20261121_final_source
```

focused tests 35개가 통과했다. pipeline12개와 schema/독립 검사23개다.
원문은 `_diag/independent_integrity_20261120/safe_build_tests_20261121_complete.log`.
영구 실제 생성 증거는 `_diag/safe_build_audit_20261121_final_source/result.json`,
각 실행 log, serial/parallel/ONE/RECOVER 출력과 `.backups/.completed_builds`에 있다.

실제 확인한 범위:

- count1/jobs4 CLI가 정확히1그룹을 만든다.
- 두 그룹을 shard-size1로 나눈 jobs1/jobs4에서 PNG와 manifest/diagnostics/targets_v2 해시가 같다.
- blur/noise/jpeg와 GEN5, code/far, target mode를 실제 worker에 전달했다.
- 기존 set에 fresh+plan-only를 호출해도 final 파일 해시는 유지된다.
- 기본 재실행은 거부하며 fresh 교체는 원본 backup을 보존한다.
- code/far를 끈 fresh 결과는 pos/off/neg만 포함한다. 이전 선택 변형이 혼입되지 않는다.
- 중단 뒤 완료 shard의 새 PNG를 고의 손상시켜 marker 재사용이 거부되는지 확인했다.
  resume은 손상 attempt를 보존하고 새 attempt로 복구한다.
- publish rename 실패 주입에서 이전 final이 복원된다.

작은 실제 생성과 오염 fixture 검증이다. 과거 대규모 코퍼스의 재학습 결과,
가독성 의미 검수, 실촬 성적, 실기기·라이브 안정성을 검증한 것으로 확대하지 않는다.
