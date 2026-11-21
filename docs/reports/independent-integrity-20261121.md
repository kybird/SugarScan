# 생성 결과의 독립 검증과 진단 기록 연결

2026-11-21. 이전 서브에이전트 구현을 루트가 인계해 실행 검증과 생성기 연결을 마쳤다.
검증기가 통과했다는 것과 모든 합성 장면의 값이 사람이 읽힌다는 것은 구분한다.

## 변경

- `synth_integrity.py`: manifest/COCO/실제 이미지 크기/ID/유한값/상자 정합을 독립 확인한다.
  v2의 numeric/blank/ignore와 증거 형식을 검사하지만 가독성을 모델로 대신 판정하지 않는다.
- `synth_check.py`: 현재 manifest에서 quad KeyError로 죽지 않는다. 워프 전 기하가 없는
  검사는 SKIP으로 명시하고 최종 box를 그 자리에 대입하지 않는다.
- `build_synth_coco.verify`: 저장 결과를 독립 검사기로 읽는다. 구조 검증만을 PASS로 명시한다.
- `synth_panel.py`: 이미지를 바꾸지 않고 diagnostics.jsonl을 생성한다. 최종 PNG 해시와ID,
  body offset 및 resize 이후의 명명된 panel_pre_camera 좌표, 최종 잘림과열화 정보를 남긴다.
  quad/warp/quad_panel을 학습 manifest에 복원하지 않는다. 진단은 명시적 CLI 옵션으로만 읽는다.
- glyph_plane_check는 LOWC_GRAIN과 외부degrade 이전의 값임을 stage로 명시했다.
  camera_requested는 요구 줌과설정이지 보정 후 최종 실현 배율이라고 부르지 않는다.

## 재현

```powershell
# 저장소 루트, 새 출력 폴더 사용
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u assets_dev/train/audit_diagnostic_export.py --out assets_dev/train/_diag/diagnostic_export_20261121_b
Push-Location assets_dev/train
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -m unittest test_synth_integrity -v
Pop-Location
```

diagnostic export 자는 git의90a197d 합성기 소스를 읽어 격리 모듈로 로드하며 checkout하지 않는다.
panel/device/mixed의 시드3개씩, 총9쌍에서 pixels/quad/digit_box/glass/glyph가 같았다.
일반 생성3개와 장면그룹15개의 PNG 바이트·기존 manifest도 같았다. 새 진단행은각각3/15개다.
최종 이미지 해시 바인딩 뒤에만 진단 기하를 사용했다. 일반3개와 장면그룹 중 기하가 있는12개는
동일 좌표계 배치 검사를 실행했다. 기기없는3개에 숫자/유리 기하가 있다고 발명하지 않았다.

독립 검사 관련 unittest21개가 통과했다. 틀린 in-bounds bbox, 아주 작은 bbox, 중복ID,
누락 annotation, NaN, 잘못된 이미지 크기, 해시 불일치와 target 계약 오염을 포함한다.

이전 `_diag/independent_integrity_20261120/`에는 기존 B/C/GEN9의 manifest/COCO 전행과
각sorted-prefix128장 디코드 기록이 있다. 전체 이미지 픽셀을 전부 디코드한 것처럼 보고하지 않는다.
과거 [0,0,1,1] 오염상자는 이번 검사에서 실제FAIL이었다.

## 검증기가 새로 드러낸 결함

장면그룹 검사의 구조 결과는 PASS가 아니다. 새로 만든 code 변형3개에서
actual dimensions differ from manifest가 나왔다. 기존 생성기와 새 생성기의 PNG와manifest가
같으므로 진단 추가가 만든 오류가 아니라 기존 정보가 잘못돼 있던 경로다.
코드 렌더는 별도 RNG/프로파일 구도를 가질 수 있는데 음성 행은 정상변형의w/h를 복사하고 있다.
이 문제는 「원경 코드 가림 렌더를 타깃 계약에 맞춘다」에서 수정할 대상이다.
원경·코드의 의미 타깃과 재실행 중복 문제도 이번 메타데이터 연결만으로 해결됐다고 하지 않는다.

## 한계

증거 해시와 형식 검사는 대상 숫자열의 가독성을 보장하지 않는다. sidecar가 없으면
대응 배치 검사는 SKIP이며 legacy readability는미검수다. 새 학습·모델 성능 개선이나
실촬99% 달성을 이 검사 결과로 주장하지 않는다.
