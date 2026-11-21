# Detector v2 입력 소비와 과거 인증 재현 — 2026-11-21

`train_band.CocoBand`가 실제 `targets_v2.jsonl`을 ID·PNG SHA256·실제 디코드 크기에
묶어 소비한다. positive는 sidecar의 최종 box만 쓰고, negative는 명시된 행만
포함하며, ignore는 학습에서 제외한다. COCO annotation이나 legacy label이
v2를 덮어쓰지 않는다. reader ignore를 detector negative로 바꾸지 않는다.

## 엄격한 소비와 legacy 보존

새 `detector_v2_inputs.py`는 COCO image 목록과 v2 ID 집합을 정확히 결합한다.
누락·중복·stale ID, PNG 교체, sidecar/COCO/실제 크기 불일치, 잘못된 schema/타깃,
positive box의 NaN/경계초과, 경로 이탈을 거부한다. ignored 행도 파일 바인딩을
검증한다. annotation이 비었거나 오래된 box가 있어도 v2 positive box만 사용한다.

include_neg=False면 음성을 제외하고 True일 때만 포함하는 기존 정책은 유지했다.
versioned manifest만 있고 sidecar가 없으면 legacy로 돌아가지 않고 거부한다.
학습 진입에서 positive pool이 없으면 모델 초기화 전에 중단한다.

정상 legacy 코퍼스는 기존 경로를 사용한다. 생성 당시 원본 train_band.py와
새 loader를 같은 fixture에서 비교해 증강 off/on의 items·tensor·box·has-target과
고정 난수의 변형 결과가 정확히 같음을 확인했다. 기존 원본 코퍼스는 바꾸지 않았다.

## 실제 생성부터 assignment까지

저장소 루트, 기존 sugartrain 환경에서 실행했다. 출력은 새 경로만 허용한다.

```powershell
& C:/Users/admin/miniconda3/envs/sugartrain/python.exe -B assets_dev/train/audit_detector_v2_inputs.py --out assets_dev/train/_diag/detector_v2_input_audit_20261121_final
```

영구 자 `audit_detector_v2_inputs.py`가 새 experimental_v2 1그룹5변형을 생성하고
canonical의 이미 명시된 detector positive1장을 복사해 진단 코퍼스를 구성했다.
source reference의 reader ignore는 유지했다. 이것은 loader 검사 fixture이며
새로운 감독 승인이나 Dref 훈련용 코퍼스가 아니다.

`_diag/detector_v2_input_audit_20261121_final/result.json`의 결과는 입력6장 중
**positive1/negative2/ignore3**이다. reference의 COCO에는 일부러 `[1,1,2,2]`라는
오래된 box를 넣었으나 실제 선택 box는 sidecar의 `[214,222,406,418]`였다.
generated pos/code/far는 ignore로 제외되고 off/no_device만 명시 negative로 남았다.

실제 NegRatioBatchSampler/DataLoader는 반복 positive4+negative2의
`[6,1,416,416]` tensor와 has-target `[1,1,1,1,0,0]`을 반환했다. 실제 assign에서
음성2행의 양성 셀은0개였으며 고정 zero logits의 BCE는 유한했다.
batch.npy와 raw tensor hash
`7c2180820870b6b1f18e89991665e037948acd764581b71074c68d64e70693f1`을 저장했다.
입력 및 실행 소스 hash도 result.json에 있다. 초기 audit 출력도 보존했다.

이는 **입력·assignment 검사**다. 모델 forward/optimizer 업데이트/학습 성능을
검증하지 않았고 GPU 추론·추가 학습·기존 checkpoint 변경은 하지 않았다.

## 과거 인증 소스의 정본

변경 전에 summary의 SHA256과 대조한 원본4파일을
`_diag/controlled_reference_frozen_sources_20261121/`에 보존했다:
controlled_reference.py, controlled_reference_check.py, band_net.py, train_band.py.
source_hashes.json은 목록이며, 검증기는 여전히 **기존 corpus summary/certificate의
해시와 실제4파일**을 대조한다. 현재 train_band 변경으로 현재 source를 사용하는
과거 검사는 `source hash drift`로 실패하는 것이 맞다. 누락/변조를 무시하거나
기존 certificate의 해시를 바꾸지 않았다.

adjudicator에 `--source-root`와 선택적 `--detector-checkpoint`를 추가했다.
과거 정본에서 해시 검증한 **정확한 checker source bytes를 compile/실행**한다.
현재 checker나 pyc를 실행하면서 과거 소스라고 기록하지 않는다. source와
checkpoint를 끝에서도 재확인한다. checkpoint 생략 시 기존
band_out/ps10b_det_neg25.pt를 쓰고, 다른 위치를 지정해도 기존 cohort hash를 요구한다.

실제 재실행은 certificate42유효/22실패, 1층승인/7층격리, numeric5/ignore59를
유지했다. 새 sidecar만 출력했으며 원래 pending manifest와 기존 타깃은 보존했다.

```powershell
& C:/Users/admin/miniconda3/envs/sugartrain/python.exe -B assets_dev/train/adjudicate_controlled_reference.py --canonical assets_dev/train/_diag/controlled_reference_20261121 --blind assets_dev/train/_diag/controlled_reference_20261121_v1_final --review B=assets_dev/train/_diag/controlled_reference_20261121_v1_final/blind_transcriptions_b.json=b9aaf1ab109dd8f69cb362a8456feab493fe8d7318d59a51bfeb369755f811cd --source-root assets_dev/train/_diag/controlled_reference_frozen_sources_20261121 --out assets_dev/train/_diag/controlled_reference_adjudication_20261121_historical_source
```

결과는 해당 출력의 adjudication.json이다. 새 tensor 절대 경로가 sidecar에 포함되므로
이전 sidecar와 파일 전체 hash가 같아야 한다는 재현은 아니다. 원본 pending SHA256은
계속 `fd85abfda80dbaa1e9b458c2a9a49b49b414eb296e79095c58565788a9cecb48`이다.
이관 시 과거 source archive와 원래 checkpoint도 함께 보존해야 한다.

## 회귀와 오류 주입

assets_dev/train에서 실행했다.

```powershell
& C:/Users/admin/miniconda3/envs/sugartrain/python.exe -B -m unittest test_detector_v2_inputs test_band_augmentation test_band_input_scale test_adjudicate_controlled_reference test_controlled_reference test_certified_reader_inputs test_synth_integrity test_safe_synth_build
```

**90tests OK**. detector15개는 실제 dataset/sampler/assignment, 타깃 선택,
hash·크기·ID·box 오염, 무양성 학습 거부, legacy pixel/증강 동등성을 검사한다.
기존 독립 무결성23개와 safe build12개도 유지했다. 과거 대조 테스트는 명시된
canonical/봉인B/source archive가 없는 checkout에서 이유를 표시하고 skip하며,
이번에는 fixture가 있어 전부 실행했다. source drift를 거부하고 archive 변조와
잘못된 checkpoint도 거부하는 테스트를 추가했다.

정확한 checker source bytes 실행 보완 후
`python -B -m unittest test_adjudicate_controlled_reference`로 **20tests OK**를
별도 재확인했다. 위90개 실행 이후 변경은 이 역사적 checker 실행 보완뿐이다.
