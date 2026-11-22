# DC238 전체 사진 입력 경로 감사

DC238 개발 집합의 값 라벨 207장과 무라벨 31장을 대상으로 삼았다. 준비 시
고정된 명단의 ID와 라벨·원본 JPEG SHA-256을 대조한다. 새 경로에서도 앱의
디버그 사진 불러오기가 호출하는 preprocessPhotoForEngine을 원본 크기로 실행한다.
슬롯 재구성에 성공하면 그 프레임을 쓰고, null이면 원본 JPEG가 선택된다.

비교의 기준은 원본 JPEG를 같은 Dart BandNetCrnnEngine에 직접 넣은 입력이다.
실험 경로가 슬롯을 선택한 경우 해당 프레임을 같은 엔진에 다시 넣는다. 가짜 검출기에
도달한 640×640 float32 텐서를 캡처한 뒤 같은 GEN10B 검출기와 B best 리더를
PyTorch CPU에서 실행한다. 리더 리사이즈는 두 팔 모두 기존 감사 자의 OpenCV
INTER_LINEAR를 적용한다. 교체한 조건은 사진 자동 정렬의 선택 경로다.
배포 앱의 기기 센서·ONNX·스캐너 합의에 대한 별도 검증은 범위 밖이다.

GT가 없는 행의 숫자 확정은 unlabeled_confirmed로 집계한다. 값 라벨이 있는
207장에만 정답·오답을 매긴다. 모델 기기는 고정 manifest의 메타데이터를 유지하고,
별도 기기 인쇄명 검수의 해시와 ID가 일치한 rot90 14장에 해당 그룹을 덧붙인다.
그룹별 수치를 독립 사용자나 기기의 표본 수로 사용하지 않는다.

## 재현

저장소 루트의 기존 Flutter SDK와 melotts 환경에서 실행한다. 두 prepare 명령에는
새 출력 폴더를 준다.

~~~powershell
$py = 'C:/Users/admin/miniconda3/envs/melotts/python.exe'
$dart = 'C:/flutter/bin/cache/dart-sdk/bin/dart.exe'
$audit = 'assets_dev/train/audit_dc238_photo_input.py'
$flutterReference = 'assets_dev/train/_diag/dc238_photo_input_20261122'
$out = 'assets_dev/train/_diag/dc238_photo_input_20261122_aot'
& $py -B $audit prepare --out $flutterReference --chunk-size 12
$env:SUGARSCAN_PARITY_SPEC = (Resolve-Path "$flutterReference/chunk_01/spec.json").Path
flutter test --no-pub test/ocr/input_parity_audit_test.dart
Remove-Item Env:SUGARSCAN_PARITY_SPEC
& $py -B $audit prepare --out $out --chunk-size 12
& $dart compile exe assets_dev/train/capture_dc238_photo_input.dart -o "$out/capture_aot.exe"
& $py -B $audit capture --out $out --capture-exe "$out/capture_aot.exe" --workers 4
& $py -B $audit cross-check --out $out --flutter-reference $flutterReference
& $py -B $audit compare --out $out
& $py -B $audit diagnose-fallbacks --out $out --dart $dart
~~~

cross-check는 두 캡처기에 공통으로 완료된 묶음의 메타데이터와 모든 회색조·검출
입력 파일이 동일한지 검사한다. flutter_cross_check.json에 대조된 ID를 기록한다.
rows.json에는 원본 ID, 실제 선택, 게이트 전이와 각 입력 SHA-256을 함께 남기며
summary.json은 집계와 실행 소스 해시를 보존한다.

슬롯 전처리가 null을 반환한 사진은 계측 복사본에서 해당 반환 지점만 추적한다.
이 복사본은 캡처 때의 소스 해시를 확인하고, 각 사진에서 같은 null이
재현될 때만 원인을 채택한다. 앱 소스는 수정할 필요가 없다.

## 전량 결과

20개 묶음에서 DC238의 238개 원본 ID와 해시를 확인했다. 첫 묶음 12장의
Flutter 캡처와 AOT 캡처는 메타데이터, 회색조 파일, 검출 텐서까지 정확히
일치했다. 모델 추론은 동일한 B640/B best를 CPU에서 실행했다. 디버그
사진 전처리는 236장을 211×96 슬롯 프레임으로 재구성했다. 나머지 2장은
검출된 glyph column이 0개여서 원본 JPEG를 선택했다.

| 경로 | 값 라벨 207장 정답 | 오답 | 미확정 | 무라벨 31장 중 확정 |
|---|---:|---:|---:|---:|
| 원본 JPEG를 Dart 엔진에 직접 전달 | 112 | 4 | 91 | 9 |
| 실제 디버그 사진 전처리가 선택한 입력 | 2 | 4 | 201 | 0 |

원본에서 맞힌 112장 중 107장은 미확정, 3장은 오답이 됐으며 2장은 정답을
유지했다. 기존 오답 4장은 모두 미확정이 됐고, 기존 미확정에서 새 오답 1장이
나왔다. 전체 238장의 빈 리더 출력은 10건에서 179건으로 늘었다.

모든 이미지의 원본 Dart와 OpenCV 검출 텐서 평균 절대 차이는 이미지별
0.00075–0.00298 범위였다. 슬롯 재구성이 적용된 236장은 원본 Dart 검출
텐서와 평균 절대 차이가 0.14894–0.39539였다. 이는 디버그 사진 입력에서
실제 재구성 픽셀을 같은 모델에 전달했을 때의 효과다. 이 결과의 기준은
원본 JPEG를 입력받은 Dart 경로이며, 116개를 맞힌 별도의 Python 개발 평가와
각 입력 경로를 구분한다.

결과 디렉터리는 `assets_dev/train/_diag/dc238_photo_input_20261122_aot`다.
`rows.json`은 SHA-256 `ccb21d57d3a00dd9fa0899c18b61f4cda43c2977118d9dffd4218e7bb9dcf59e`로
동결됐다. `summary.json`, `flutter_cross_check.json`, `fallback_diagnostics.json`에
집계, 대조 ID, 원본 복귀 분기를 보존했다.
