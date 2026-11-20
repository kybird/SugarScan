# 회색조와 사진 전처리 입력 동등성 감사

2026-11-20. 실촬 RGB와 합성 회색조의 차이가 모델 입력까지 그대로 남는지,
그리고 실제 인식 결과에 영향을 주는 전처리 축이 무엇인지 확인했다.
앱·생성기·모델 가중치·기존 평가 결과·환경 패키지는 변경하지 않았다.

## 결론

**실촬도 모델에는 1채널 회색조로 들어간다.** RGB 실촬과 회색조 합성을 그대로
서로 다른 채널 수로 모델에 보여주는 문제는 없다. 그러나 회색조 변환은 조명·반사·
대비·질감의 도메인 차이를 없애지 않는다.

이번 실제 사진 5장에서는 OpenCV/PIL/Dart 원사진 회색조 경로의 문자열과 최종
단계가 모두 같았다. 확신도와 픽셀은 달랐다. 따라서 디코더 차이가 어디서나
무해하다고 결론 내릴 수는 없지만, 이 표본의 확정 소실 원인은 아니었다.

반면 **앱 사진 가져오기의 슬롯 재구성 경로는 실제 사진 5장 모두에서 문자열을
바꿨다.** 원사진에서 정답이 확정됐던 183과106이 이 경로에서는 사라졌다.
이는 RGB 여부보다 우선 검증할 실제 인식 영향 축이다. 배포 모델 전체의 오류율,
라이브 카메라 실패율 또는 전 실촬 모집단의 효과 크기로 해석하지 않는다.

## 확인한 실제 경로

| 구간 | 현재 코드 |
|---|---|
| 검출 학습 | `train_band.CocoBand.__getitem__`: `cv2.IMREAD_GRAYSCALE`, letterbox, `/255`, 채널1 |
| 리더 학습 | `reader_crnn.BandCrops`: `IMREAD_GRAYSCALE`, crop, 144×96, `/255−0.5`, 채널1 |
| DC238 평가 | `eval_real_judge.load_oriented`: EXIF 적용 후 Pillow `convert('L')` |
| Datumo 기본 평가 | `eval_e2e_bandnet`: OpenCV `IMREAD_GRAYSCALE` |
| Datumo 확장 평가 | EXIF 적용 후 Pillow `convert('L')` |
| 앱 PNG/JPEG | `BandNetCrnnEngine._decodeToGray`: image 패키지 디코드, `0.299R+0.587G+0.114B` 반올림 |
| 앱 카메라 YUV/NV21 | `CameraFrameConverter`: Y 휘도 평면만 사용, 패딩 제거·회전 |
| 앱 카메라 BGRA | `0.114B+0.587G+0.299R` 반올림 |
| 앱 사진 가져오기 | `scan_screen._importPhoto`: 먼저 `preprocessPhotoForEngine`, 성공하면 슬롯 재구성 프레임, 실패하면 원사진 |

검출기 첫 층은 `BandNet(in_ch=1)`, 리더 첫 층은 `blk(1,32,...)`다.
모델에 RGB 3채널을 직접 넣는 경로가 아니다.

`photo_preprocessor.dart`는 규칙 엔진의 고정4슬롯 가정을 위한 debug 전처리다.
오츠 분할·기울기 보정·글자별 재배치·퍼센타일 대비 스트레치를 수행한다.
성공한 결과는211×96이며, 현 scan_screen은 이를 엔진 종류와 구분하지 않고
scanner에 전달한다. BandNet은 그 결과를 다시640 letterbox로 받아 전체사진
검출을 수행한다. 이는 데스크톱의 전체사진 평가와 다른 입력이다.

## 자와 재현 명령

영구 자:
- `assets_dev/train/audit_input_parity.py`
- `test/ocr/input_parity_audit_test.dart`

저장소 루트에서, 기존 melotts 환경만 사용한다. prepare의 출력은 새 폴더여야 한다.

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/audit_input_parity.py prepare --out assets_dev/train/_diag/input_parity_20261120
$env:SUGARSCAN_PARITY_SPEC = (Resolve-Path assets_dev/train/_diag/input_parity_20261120/spec.json).Path
flutter test test/ocr/input_parity_audit_test.dart test/ocr/deploy_preprocess_test.dart test/ocr/bandnet_crnn_engine_test.dart test/features/camera_frame_converter_test.dart test/features/scan_photo_preprocessor_test.dart
Remove-Item Env:SUGARSCAN_PARITY_SPEC
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B assets_dev/train/audit_input_parity.py compare --out assets_dev/train/_diag/input_parity_20261120
```

이번 산출물은 위 `_diag/input_parity_20261120/`의 spec.json, dart_capture.json,
result.json, flutter_capture.log, gray.bin 및 detector.f32 파일들이다.
원본 이미지·모델·측정 소스의 SHA-256은 spec/result에 기록했다.
후속 재실행은 새 폴더를 사용해 이번 증거를 보존한다.

입력7개는 RGB 색상표 PNG1개, EXIF orientation6 JPEG1개, 실촬5개다.
실촬은 정렬된 DC238 파일 목록의 처음·중간·끝3개와 Datumo labels.jsonl의
처음2행이다. 실패를 본 뒤 골라낸 표본이 아니며 대표성 있는 무작위 표본도 아니다.
Datumo 값은 공용 gt_corrections를 통과시켰다. DC의 skipped1개는 정오 판정에서 제외했다.

## 픽셀과 입력 텐서 결과

실제 앱 엔진에 가짜 모델을 주입해 **private JPEG/PNG decode 후 실제 검출기 입력**을
캡처했다. 그 입력이 명시적으로 계산한 Dart 회색조의 DeployPreprocess 결과와
일치함을 모든7개에서 assert했다. 단순히 별도 함수의 공식을 비교한 것이 아니다.

- RGB PNG fixture에서 Dart와 Pillow L은 픽셀 완전 일치했다. OpenCV gray와의
  차이는 최대1이었다. RGB 색상은 실제로 서로 다른 밝기의 회색조로 변환됐다.
- EXIF6 JPEG fixture와 Datumo 실촬2개에서 Python과 Dart의 지향 크기가 일치했다.
  전수 EXIF 검증이나 모든 메타데이터 관례의 동등성을 입증한 것은 아니다.
- 실촬5개에서 Dart 대 OpenCV의 원본 회색조 최대 차이는3~6, 평균 절대 차이는
  0.385~0.497이었다. Dart 대 Pillow L의 최대 차이는2~3이었다.
- 실촬5개에서 Dart 대 OpenCV의640 검출 입력 최대 절대 차이는0.00784~0.01961이었다.
  이는 JPEG 디코딩·회색조·리사이즈 전체를 지난 입력 차이다. 색상 가중식만의 효과가 아니다.
- 슬롯 재구성 대 원사진의 검출 입력 평균 절대 차이는 실촬에서0.236~0.361이었다.
  이것은 큰 영상 변화의 증거이며 그 자체가 정확도 악화 지표는 아니다.

기존 회색조 배포 golden은 디코드가 끝난 uint8에 대한 letterbox/resize 차이를
검사한다. 해당 검사의1/255 허용오차를 JPEG 디코드부터 전체 경로의 상한이라고
확장하면 안 된다. 이번 focused 테스트39개는 모두 통과했다.

## 같은 모델에서 실제로 바뀐 인식

고정한 스택은 `ps10b_det_neg25.pt`를640에서 추론하고 `ps10b_rdr/best.pt`를
쓰는 CPU eval이다. 가중치를 바꾸거나 새 학습을 하지 않았다. 검출점수0.25,
면적0.02, 판독확신도0.85와 값10~600은 기존 evaluator 상수를 그대로 사용했다.
다음은 real5개만의 결과다. raw3개는 OpenCV/Pillow/Dart 원사진 회색조 경로다.

| 사진 정답 또는 상태 | raw3개 문자열·단계 | 앱 슬롯 입력 문자열·단계 |
|---|---|---|
| DC183 | 183·확정 | 빈 문자열·판독 실패 |
| DC389 | 480·확신도 차단 | 381·확신도 차단 |
| DC skipped | 109·확정 | 빈 문자열·판독 실패 |
| Datumo87 | 87·확신도 차단 | 2·값 범위 차단 |
| Datumo106 | 106·확정 | 9·값 범위 차단 |

DC skipped는 GT가 없으므로109를 오답이나 함정으로 재판정하지 않는다.
Datumo87의 확신도는 OpenCV0.381, Pillow0.496, Dart0.533으로 달랐지만
모두0.85 미만이었다. 즉 이번 표본에서 stage가 같았다는 것이 confidence까지
동일하거나 경계 표본에서도 결과가 같다는 뜻은 아니다.

이 실험은 Dart의 실제 검출 입력까지를 캡처하고 PyTorch CPU로 추론했다.
리더 크롭 리사이즈는 경로마다 cv2.INTER_LINEAR로 공통 고정했다. 따라서
전체 Dart ONNX·scanner 안정화·UI까지 실행한 실기기 재현이라고 보고하지 않는다.

## 영향의 구분과 다음 순서

확인된 영향:
- 학습과 실촬의 채널 수는 회색조1개로 일치한다.
- 앱 사진 슬롯 재구성은 이 고정 스택에서 실제 문자열과 정답 확정을 바꿨다.
- 회색조 디코더 차이도 확신도를 바꿀 수 있으나 이번5개에서는 문자열·단계를 바꾸지 않았다.

남은 가설:
- 슬롯 재구성은 BandNet 전체사진 학습 분포와 맞지 않아 사진 인식을 손상시킬 수 있다.
  이번 작은 표본은 원인 후보를 좁힌 것으로 전 코퍼스 효과 크기는 미확인이다.
- 색을 없앤 뒤에도 조명·대비·반사·소실 획·노이즈의 분포 차이는 남는다.
  그 축별 영향은 같은 픽셀 대조나 고정 예산의 재학습으로 확인해야 한다.

우선 다음 비교는 새 학습 없이 동일한 전체 실촬에서 원사진 경로와 앱 슬롯
경로를 ID별 짝비교하는 것이다. 엔진별 사진 라우팅을 바꿀지는 그 결과와
규칙 엔진 폴백 계약을 함께 검토한다. 이번 작업에서는 앱 동작을 변경하지 않았다.
카메라 Y 평면의 실기기 색공간·full/limited range·자동노출까지 검증하지 않았다.
