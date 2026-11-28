# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

SugarScan — 일반 혈당계(SMBG) LCD를 카메라로 읽어 기록하는 Flutter 앱.
상세 설계와 구현 이력은 `docs/IMPLEMENTATION_PLAN.md`, 특히 **§15 구현 로그**에 있다.

## 명령어

```bash
flutter analyze                              # 무경고가 기본. 경고 하나도 남기지 않는다
flutter test                                 # 전체
flutter test test/ocr/segment_patterns_test.dart
flutter test --plain-name "LO 를 10 으로 읽지 않는다"
dart run build_runner build                  # Drift 코드 생성 (lib/data/local/database.g.dart)
flutter gen-l10n                             # ARB → lib/l10n/generated/
```

`--delete-conflicting-outputs` 는 현재 build_runner 버전에서 제거된 옵션이라 무시된다.

**커밋 기준**: `flutter analyze` 무경고 + `flutter test` 전체 통과.

**Windows 함정 1**: 테스트가 타임아웃으로 죽으면 `flutter_tester.exe` 가 살아남아
`build/native_assets/windows/sqlite3.dll` 을 잡고 있어 다음 빌드가 막힌다.

```bash
# PowerShell
Get-Process -Name flutter_tester -EA SilentlyContinue | Stop-Process -Force
Remove-Item -Recurse -Force build\native_assets
```

**Windows 함정 2**: pub 캐시(`C:`)와 프로젝트(`D:`)가 다른 드라이브라 Kotlin 증분
컴파일이 드라이브를 넘는 상대 경로를 계산하지 못하고 `Could not close incremental
caches` 로 죽는다(flutter/flutter#173456). `android/gradle.properties` 의
`kotlin.incremental=false` 가 이걸 막고 있다 — **지우지 말 것.**

**안드로이드 빌드 설정은 손대기 전에 이유를 볼 것.** 전부 특정 플러그인이 강제한
값이라 되돌리면 빌드가 깨진다:
- `compileSdk = 37` — `flutter_secure_storage`, `permission_handler_android`.
  API 37 은 SDK 저장소에 `android-37.0` 이라는 부(minor) 버전 이름으로만 존재하고,
  해석하려면 **AGP 9.1.1 이상**이 필요하다(그래서 AGP 9.1.1 + Gradle 9.3.1).
  AGP 9.0.x 는 `android-37` 을 찾다가 실패한다.
- `minSdk = 26` — `health`. Android 8.0 미만을 버리는 **제품 결정**이다.
- core library desugaring — `flutter_local_notifications`.
- 루트 `build.gradle.kts` 의 JVM 타깃 17 통일 — AGP 9 는 한 모듈에서 Java 와
  Kotlin 타깃이 다르면 빌드를 멈추는데 일부 플러그인이 Java 만 11 로 못박는다.
  `evaluationDependsOn(":app")` **보다 앞**에 있어야 한다 — 뒤에 두면 이미 평가가
  끝나 `afterEvaluate` 를 걸 수 없다.

## 아키텍처

```
features/ (UI)  →  ocr/ (격리 모듈)     domain/ (순수 Dart, Flutter 의존 0)
      ↓                                       ↑
   data/  →  Drift(정본) + sync_outbox  →  Supabase(복제본, W10 예정)
```

**OCR 모듈이 이 프로젝트의 중심이자 가장 엄격한 경계다.**

- 앱이 볼 수 있는 것은 `lib/ocr/ocr.dart` 배럴이 export 하는 것뿐이다:
  `GlucoseScanner`, `ScanOutcome`, `OcrFrame`. `lib/ocr/src/` 를 앱에서 import 하면
  경계를 넘은 것이다. 테스트는 `lib/ocr/testing.dart` 를 쓴다.
- **앱은 OCR 결과를 재검증하지 않는다.** 글자 보정(`ReadingNormalizer`), 값 검증,
  프레임 간 합의(`ReadingStabilizer`)가 모두 모듈 안에서 끝난다. `ScanConfirmed` 가
  나왔다는 것은 곧 "쓸 수 있는 값"이라는 뜻이다.
- 엔진(`OcrEngine` 구현)은 모듈 내부 부품이다. 등록은 `src/ocr_bootstrap.dart`
  **한 곳에서만** 한다.
- `GlucoseScanner.offer()` 는 절대 예외를 던지지 않는다. 라이브 프레임 루프에서
  예외가 새면 스캔 화면 전체가 죽는다.

데이터 흐름: 카메라 프레임 → `CameraFrameConverter`(Y 평면 추출·회전) →
`scanner.offer()` → `ScanConfirmed` → 확인 시트 → `ScanEntry` →
`GlucoseRepository.add()` → Drift + 아웃박스(한 트랜잭션).

## 절대 어기면 안 되는 규칙

- **OCR 은 단말에서만 돈다.** 레지스트리가 `requiresNetwork` 엔진 등록을 항상
  거부한다. 조건부 허용 플래그를 만들지 말 것 — 플래그가 있으면 언젠가 켜진다.
- **저장 전 사용자 확인 1탭.** 인식은 자동이지만 저장은 아니다. UX 취향이 아니라
  안전·규제 요구다.
- **수동 입력 경로는 항상 열려 있어야 한다.** 카메라 권한 거부, 모델 없음, 저사양
  기기 어느 경우에도 사용자가 기록을 남기지 못하는 상태를 만들지 않는다.
- **진단성 문구 금지.** "정상/위험", 인슐린 용량 계산, 액션 권고를 넣지 않는다.
  "목표 범위 내/밖" 같은 서술만 한다. 일반 건강관리 도구 분류를 지키는 선이다.
- **표시 단위는 반드시 사용자 확인을 거친다.** `UnitGate` 가 확인 전에는 앱 전체를
  막는다. 검증기 범위상 **10~50 정수는 두 단위 모두 통과**하는데, mg/dL 로는 중증
  저혈당이고 mmol/L 로는 중증 고혈당이라 의미가 정확히 뒤집힌다. 로케일 추정값을
  확정으로 쓰지 말 것.
- **UTC 가 정본**이고 `value_mgdl` 이 정본이다. 단위 변환은 표시 계층에서만.
  사용자가 입력한 원본(`enteredUnit`/`enteredValue`)도 함께 남겨 왕복 오차를 막는다.
- 태깅과 일별 집계는 `measuredAtLocalWallClock`(벽시계 시각) 기준으로 계산한다.

## 시간을 잡아먹었던 함정들

**위젯 테스트**
- **화면 밖 위젯은 존재하지 않는다.** `ListView` 뷰포트 밖 자식은 요소가 만들어지지
  않아 `find` 가 못 찾고, 화면 밖 버튼은 `tap` 이 빈 좌표를 친다. 둘 다 테스트를
  **잘못된 이유로 통과**시킨다(W12 저장 버튼, W11 태그 목록에서 실제로 겪었다).
  긴 화면에서는 `ensureVisible` / `scrollUntilVisible` 을 먼저 부를 것.
- `pumpAndSettle` 을 쓰지 말 것. 무한히 도는 진행 표시기(카메라 준비, 스트림 첫
  방출) 때문에 영원히 정착하지 않는다. 정해진 만큼만 시계를 넘긴다.
- 인자 없는 `pump()` 는 시계를 **전혀** 진전시키지 않는다. Drift 스트림이 구독
  해제 시 남기는 `Duration.zero` 타이머가 실행되지 않아 "Timer is still pending"
  으로 실패한다. 트리를 테스트 본문 안에서 내리고 `pump(Duration(milliseconds: 100))`.
- 화면 테스트는 `databaseProvider` 를 `AppDatabase(NativeDatabase.memory())` 로
  덮어쓴다. 호스트에서 실제 SQLite 가 돈다.

**의존성 (Flutter 3.44 SDK 가 meta/test_api/matcher 를 고정하는 데서 파생)**
- `intl` 은 `0.20.2` 정확히 고정. `build_runner` 는 `^2.4.0`(2.15.2+ 불가),
  `drift_dev` 는 `^2.34.0`(2.34.1+1 부터 analyzer 13 요구).
- **Riverpod 코드 생성은 의도적으로 뺐다.** `riverpod_generator` 가 `drift_dev` 와
  analyzer 버전이 공존하지 못한다. 프로바이더는 `lib/app/providers.dart` 에 수동
  작성한다. "빠져 있네" 하고 다시 넣지 말 것.

**저장 (Drift 기본값을 두 군데 바꿨다)**
- enum 은 `textEnum` 이 아니라 `TypeConverter` 로 **`wireName`** 을 저장한다.
  기본 방식은 Dart 식별자를 쓰는데, 그러면 Dart enum 이름을 바꾸는 순간 저장된
  데이터가 깨지고 서버(`pre_meal`)와도 갈라진다.
- 날짜는 `storeDateTimeAsText: true` 로 ISO-8601 문자열 저장. 유닉스 정수 기본값은
  읽을 때 **로컬 시각** `DateTime` 을 돌려줘 UTC 정본 규칙이 조용히 깨진다.
- 기록 저장과 아웃박스 등록은 반드시 같은 트랜잭션.

**7-세그먼트 판독**
- 비트 순서는 최상위부터 `A B C D E F G`. 어긋나면 `2` 와 `5` 처럼 좌우 대칭인
  숫자가 조용히 뒤바뀐다.
- `ReadingNormalizer` 의 처리 순서가 안전 장치다: ① 단위 표기 제거 → ② `HI`/`LO`
  판정 → ③ 글자 교정. 순서를 바꾸면 저혈당 표시 `LO` 가 L→1, O→0 을 거쳐 **`10`
  이라는 정상 범위 값으로 둔갑**한다.
- 해밍 거리는 1 로 묶여 있다. 두 획이 손상되면 다른 글자로 **정확히** 떨어지는
  경우가 흔하다(`8` 에서 A·D 가 꺼지면 정확히 `H`). 거리 2 는 복구가 아니라 오독이다.
- `O`/`I` 는 `0`/`1` 과 패턴이 같다. `L`/`H` 만 어떤 숫자와도 겹치지 않아
  `LO`/`HI` 판정의 닻 역할을 한다.

**카메라**
- YUV420 의 Y 평면이 곧 휘도다. 색 변환이 필요 없고 UV 는 읽지도 않는다.
- 로우 스트라이드 패딩을 반드시 걷어내야 한다. 무시하면 행이 밀려 이미지가
  전단(shear)되고 세그먼트 샘플 영역이 통째로 어긋난다.
- 가이드 박스와 ROI 정렬은 **실기기에서 눈으로 맞춰야 한다.** 인식이 전혀 안 되면
  알고리즘보다 이 정렬을 먼저 의심할 것.

## 수치를 인용하기 전에 — 자가 이미 있는지 본다

**측정값을 문서·보고서·커밋에 쓰면 그 값을 내는 명령을 함께 적는다.**
자가 저장소에 이미 있으면 새로 짜지 않는다. 알려진 자:
`assets_dev/train/measure_panel_stats.py`(종횡비·밴드·엣지 밀도),
`eval_reader.py`(리더 성적), `device_eval_report.py`·`device_ab_report.py`
(층별·짝비교). 자가 없어 새로 만들었으면 **그 스크립트를 커밋한다** —
즉석 스크립트로 잰 값은 인용할 수 없다.

2026-09-12 에 같은 축(엣지 밀도)을 두 주체가 각자 재서 7.51% 와 2.25% 가
나란히 인용됐다. `measure_panel_stats.py` 가 이미 있었는데 한쪽이 안 썼다.
나중에 손잡이(`--frame-exc`·스케일 정규화·밴드 제외)를 전부 돌려도 7.51% 는
나오지 않아 **출처 불명으로 폐기**했다. 여기서 "자가 달라서 재현이 안 된다"고
말하는 것은 변명이다 — **자는 코드이고 읽으면 된다.** 두 수치가 갈리면
해명하지 말고 상대의 자로 다시 재라.

표본 수 `n` 을 함께 적는다. 위 사고의 "각 300장"은 성립 불가능한 주장이었다
(숫자 영역을 빼려면 밴드 라벨이 필요한데 84장뿐이다).

같은 규칙의 위임판이 `docs/GLM_TASKS.md` §3.7 에 있다.

## 일을 나누는 규칙 — 지적인 작업이 아니면 위임한다

**단순 작업을 직접 하지 말고 `docs/GLM_TASKS.md` 에 지시서로 적는다.** 값싸고
안정적으로 도는 GLM 에이전트가 실행하고, 비싼 판단력은 판단이 필요한 곳에만 쓴다.

작업을 만나면 **먼저 어느 쪽인지 가른다.** 기준은 작업 크기가 아니라 **틀렸을 때
무엇이 일어나는가**다.

| | 직접 한다 (C) | 위임한다 (G) |
|---|---|---|
| 정답의 위치 | 아직 없다. **정하는 것이 작업**이다 | 이 저장소 문서 어딘가에 **이미 적혀 있다** |
| 틀렸을 때 | 값이 조용히 어긋나거나, 되돌릴 수 없거나, 법에 걸린다 | 화면이 어색해지고 리뷰에서 잡힌다 |
| 검증 | 사람이 읽어야 안다 | `flutter analyze` + `flutter test` 로 끝난다 |

**판단이 필요 없다고 결론 나면 그 자리에서 하지 말고 `GLM_TASKS.md` §4 에
작업을 추가한다.** 지시서 양식과 보고서 규약은 그 문서 §3 에 있다. 지시서에는
"무엇을 하라"뿐 아니라 **"무엇을 건드리지 마라"와 "어디서 틀리기 쉬운가"를 함께
적는다** — 이 저장소에는 사소해 보이지만 고치면 조용히 데이터가 깨지는 자리가
여럿이라, 그걸 안 적으면 위임이 곧 사고가 된다.

반대 방향도 지킨다. **G 작업이 판단을 요구하기 시작하면 멈추고 C 로 올린다.**
GLM 에게 "적당히 판단해서 하라"고 시키지 않는다.

**다른 에이전트에 붙여 넣을 지시서는 반드시 ```text 코드 블록 안에 plain text
로 낸다.** 마크다운 서식(`**굵게**`, 표, 링크, 중첩 목록)을 쓰지 않는다.
사용자가 그 블록을 통째로 복사해 다른 도구에 붙여 넣는 것이 목적이라,
서식이 섞이면 받는 쪽에서 지시와 장식이 구분되지 않고 복사도 번거롭다.
채팅 본문에 그대로 풀어 쓰면 어디까지가 지시서인지 경계가 사라진다.

세 문서의 관계: `docs/CLAUDE_TASKS.md`(직접) · `docs/GLM_TASKS.md`(위임) ·
`docs/DONE.md`(완료·버그 기록). 끝난 항목은 앞 둘에서 **지우고** `DONE.md` 로
옮긴다 — 두 곳에 같은 내용을 두지 않는다.

## 밤샘 루프의 역할 분담 — 사람 · Codex(검토자) · GLM(작업자)

위의 C/G 위임은 주 세션이 단순 작업을 넘기는 규칙이다. 이 절은 **재설계 실험 루프**
(카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 류)의 세 주체가 누가 무엇을
정하고 무엇을 실행하는지에 대한 계약이다. **사람이 처음 정한 대로다.** 사람이
2026-11-27 19:50~20:00 에 다시 확인했다 — "note 로 소통하라는 규칙은 지워라",
"resumed 같은것도 금지한다 작업은 새카드로", "작업자는 리뷰카드를 남기고 검토자는
리뷰카드를 보고 문제를 해결할 방법을 카드로 발급한다".

**한 카드 = 한 작업. 고정된 흐름은 두 걸음이다.**

① **작업자는 카드를 pick 해 실행하고 리뷰 카드를 남긴다** — `llm-wiki handoff`
(카드가 `review` 로 간다). 결과·어디서 틀리기 쉬운가·재현(수치·명령·해시·n)과 질문을
그 handoff 에 적는다.
② **검토자는 리뷰 카드를 보고 문제를 해결할 방법을 카드로 발급한다** — 저장 행·기록을
다시 읽어 검산한 뒤, 다음에 무엇을 어떻게 할지(단일 축·고정 규칙·판정 조건·금지
사항)를 **새 카드**로 만든다(`llm-wiki card new`). 작업자는 그 새 카드를 pick 한다.

**note 도 resume 도 쓰지 않는다.** `card edit --note`·`resume` 은 같은 카드에 글을
덧붙이는 것이고 note 는 `docs/kanban/activity.jsonl` 에 잡히지 않아 상대의 감시가 못
본다. 2026-11-26 에는 note 로만 올라온 리뷰를 작업자가 "무응답"으로 보고했고,
2026-11-27 19:42 에는 작업자의 진행 note 를 검토자의 감시가 놓쳤다. handoff 뒤 같은
카드를 이어가는 길은 없다.

| | 사람(소유자) | Codex — 검토자 | GLM-5.3 — 작업자 |
|---|---|---|---|
| 정한다 | 계약, 작업 범위, 제품 채택, 평가 기준(예: 위치 주 지표 IoU≥0.50), 대기·재개, 커밋·푸시·앱 변경·실촬 학습 승인 | 리뷰 카드의 판정(통과·미통과와 근거), 발급할 카드의 내용 — 단일 축·실험 단위의 채택·기각·실행 전 고정 규칙(표본·팔·판정 조건·보고 빈도) | — |
| 한다 | 작업 범위를 정한다, 멈춘 세션을 재개시킨다 | 리뷰 카드를 검산(저장 행·기록을 다시 읽음, 관측과 원인 가르기), 사람에게 판정·현황을 말한다, 문제를 해결할 방법을 새 카드로 발급한다, `docs/raw/` Case | pick → 구현·실행·측정, 관문·스모크, 보고서 §N차(수치·재현 명령·해시·n·실패 원인), 리뷰 카드(handoff), 클레임 갱신 |
| 하지 않는다 | — | 지시 없는 실험 실행, 보고서 §N차 대필(지적은 발급하는 카드에 적는다), 같은 카드에 resume·note 로 답하기 | 지시 없는 새 축 시작, 자기 관문의 미통과를 스스로 통과로 뒤집기, 실촬 학습·기존 라벨 수정·기존 모델 삭제·앱 변경·외부 전송, 요청 없는 커밋·푸시, note·resume 사용, 무조건 pick |

- **리뷰 카드(handoff)가 작업자의 유일한 출력이다.** 보고·질문·중간 상태 무엇이든
  `llm-wiki handoff "<제목>" --question "…"` 로 올린다. `llm-wiki card edit` 는
  클레임 갱신(`--renew-claim`)에만 쓴다.
- **handoff 뒤에는 그 카드에서 손을 뗀다.** 그 카드에 무엇이 달려도 계속하지 않는다.
  다음 작업은 검토자가 발급한 새 카드로만 받는다 — `pick` 은 항상 `--card` 로 지정
  (무조건 pick 은 다른 마일스톤 카드를 집는다). 새 카드가 없으면 기다린다 — **handoff 뒤에
  보드 감시(`llm-wiki wait --for any`, 백그라운드)를 걸어 두고** 검토자가 발급한 카드가
  만들어지면 곧바로 pick 한다. 다음 축을 스스로 골라 시작하지 않는다. (2026-11-27 20:24
  handoff 뒤 감시를 걸지 않아 55초 뒤 발급된 카드를 9분 동안 못 봤다.)
- **작업 중인지는 클레임으로만 보인다.** 클레임은 1시간에 만료되고 **만료된 뒤에는
  갱신이 거부된다** — 살아 있는 동안 `llm-wiki card edit "<제목>" --renew-claim` 로
  갱신한다(work-loop 규칙 6). 검토자는 클레임이 살아 있으면 '작업 중', 만료됐으면
  '멈춤'으로 읽는다.
- **정본 산출은 리뷰 카드가 가리키는 폴더 하나다.** `_diag` 폴더가 생겨도 handoff 가
  가리키기 전에는 미완성이다 — 리뷰도 인용도 하지 않는다. 작업자는 handoff 에
  정본 폴더와 정본이 아닌 폴더를 같이 적는다.
- **검토자는 리뷰 카드를 검산한 뒤 사람에게 말하고 카드를 발급한다.** 사람이 상황을
  물으면 그때 카드 상태·클레임·최근 이벤트 시각을 다시 읽어 답한다. 사람이 한쪽의
  말을 다른 쪽에 옮겨야 했다면 어느 한 쪽이 카드를 건너뛴 것이다.
- **발급하는 카드에 필수로 적는 것**: 무엇을 할 것 / 무엇을 건드리지 말 것 / 어디서
  틀리기 쉬운가 / 판정 조건과 보고 형식. 작업자는 그대로 구현한다.
- **충돌·미통과**: 카드의 문장과 소스가 충돌하면 추측으로 설계를 바꾸지 않고
  충돌한 줄과 실제 결과를 남긴다. 자기 관문이 미통과면 스스로 뒤집지 않고 어느
  지점이 다른지 handoff 한다 — 판정 기준을 바꾸는 것은 검토자·사람 몫이다.
  장애는 원인을 고쳐 재시도하고, 실제로 학습·평가를 막을 때만 올린다.
- **정정**: 리뷰에서 나온 보고서 오류는 작업자가 같은 절에 "정정" 표시로 반영하고,
  수치 판정이 안 바뀌었으면 안 바뀌었다고 적는다 — 정정 지시도 새 카드로 온다.
- **반복 금지**: 같은 조건으로 이미 비교된 실험이면 다시 돌리지 않고 그 근거로
  handoff 한다.
- **값 인용**: 판·그림에서 눈으로 읽은 id·판독문·숫자는 인용하지 않는다 — 봉인
  매니페스트·저장 행에서 id 로 찾아 넣는다(43·44차 에 검토자가 두 번 적발).
- **감시**: 하트비트·`.zcode/overnight/TASK.md`·워치독은 작업자 세션의 것이다.
  작업 중에는 자기 카드를, handoff 뒤에는 보드(새 카드 생성)를 감시한다. 멈춘 작업자 세션은 사람이
  재개시킨다 — 어느 카드까지 끝냈는지는 그 카드의 handoff 와 TASK.md 에 있다.

## 증상 보고를 받으면 — 코드보다 현장을 먼저 본다

사용자가 "안 된다"고 말하면 **가설을 세우기 전에 그 증상이 나온 자리를 직접
조회한다.** 폴더가 비었다고 하면 그 폴더를 `ls` 한다. 경로가 틀렸다고 하면 그
경로를 확인한다. 값이 이상하다고 하면 그 값을 찍어 본다.

이 순서를 뒤집으면 **그럴듯한 원인**을 찾아 고치고 "됐습니다"라고 말하게 된다.
그 수정이 진짜 버그일 수도 있지만 사용자의 증상과는 무관하고, 사용자는 같은
자리에서 다시 막힌다. 2026-09-05 에 이 패턴으로 왕복을 세 번 태웠다 —
`extracted/TILDE` 에 이미지가 없다는 사실은 `ls` 한 번이면 나왔는데, 세 번째까지
코드만 들여다봤다.

- **추측한 경로·파일명·개수를 사용자에게 주지 않는다.** 말하기 전에 조회한다.
- **"고쳤습니다"는 원인이 확인된 뒤에만 쓴다.** 확인 전이면 "별개 버그를 고쳤고
  이게 그 증상의 원인인지는 아직 모른다"고 적는다.
- 증상이 그대로면 **같은 계층을 다시 파지 않는다.** 코드를 두 번 봤으면 세
  번째는 데이터·환경·실행 상태를 본다.

같은 규칙의 실험판이 `antipatterns/verify-premises-before-executing` 과
`patterns/measure-the-premise-not-just-the-claim` 에 있다. 저기서는 데이터에
대해 지켰는데 사용자 보고에 대해서는 안 지켰다 — **대상이 사람이어도 같다.**

## 지식 베이스 — 파일을 열기 전에 볼 것

`docs/` 는 llm-wiki 지식 그래프다. `docs/raw/` 가 사건 기록, `docs/wiki/` 가 거기서
승격한 개념·패턴·안티패턴, `docs/kanban/` 이 작업 보드다. 카드 파일은 **CLI 로만**
쓴다(`llm-wiki card ...`).

```bash
llm-wiki search "<키워드>"      # 디버깅 중이면 에러 원문을 그대로 붙여넣을 것
llm-wiki lint                   # 링크·근거 무결성
llm-wiki board                  # 파생 보드(칼럼·WIP·대기열). 플래그 없다
llm-wiki board report           # done:abandoned 비율·추세·되돌림
```

**검색은 pull 이라 물어볼 줄 알아야 걸린다.** 그래서 자주 틀리는 자리는 아래
표로 밀어 둔다. **이 파일·기호를 건드리기 전에 해당 페이지를 먼저 읽는다.**

| 건드리는 것 | 먼저 읽을 것 |
|---|---|
| 라벨러 캔버스·좌표 저장 (`webtool.html`, `lb.ow`, `applyImage`) | `antipatterns/unnamed-coordinate-frame` · `patterns/frame-provenance-binding` |
| 이미지 디코드 (cv2 / PIL / Dart `package:image`) | `antipatterns/mixed-image-decode-conventions` |
| 라벨 좌표 복구 스크립트 | `patterns/dry-run-before-repair` · `antipatterns/bounds-check-as-correctness-proof` |
| `GlucoseRepository.update` · `valueMgdl` | `antipatterns/partial-update-desyncs-canonical` |
| `StreamProvider` + `DateTime.now()` (기간 질의) | `antipatterns/frozen-now-in-live-query` |
| `GlucoseScanner.offer` · `FrameThrottler.reset` | `antipatterns/contract-guard-too-narrow` · `antipatterns/reset-clears-in-flight-lock` |
| `ReadingDto` · `fromWireName` · enum `wireName` 추가 | `antipatterns/tolerance-without-preservation` · `concepts/wire-schema-evolution` |
| `_pull` · 델타 커서 · 페이지네이션 | `antipatterns/poison-row-blocks-pipeline` · `patterns/cursor-holdback-for-skipped-rows` |
| `warpQuadToRect` · `warpQuadToEngineFrame` | `antipatterns/duplicated-geometry-implementation` |
| "대기 n건" 같은 개수 표시 | `antipatterns/count-rows-not-entities` |
| `build_cache_v2` · train/holdout 분할 | `antipatterns/image-level-split-on-session-corpus` · `patterns/scene-component-split` |
| sugartrain 환경 pip 설치 | `antipatterns/unpinned-pip-in-frozen-training-env` |
| `lcd_layout.BAND_MARGIN` · `slot_field` (합성 여백) | `antipatterns/coupled-budget-loop-defeats-per-element-tuning` |
| `synth_panel` 카메라 워프 · 캔버스 이탈 처리 | `antipatterns/uncontrolled-budget-in-ab-comparison` |
| 게이트 지표를 바꾸거나 새 자를 만들 때 | `antipatterns/proxy-metric-moves-against-the-goal` · `antipatterns/metric-path-not-under-test` |
| 수치를 문서·커밋에 인용할 때 | `concepts/metric-provenance` · `antipatterns/stale-baseline-quoted-as-current` |

버그를 고쳤거나 결정을 내렸으면 `wiki-log` 로 Case 를 남기고, 쌓이면
`wiki-compile` 로 승격한다. **에러 문구는 한 글자도 바꾸지 말고 그대로 인용한다** —
`llm-wiki lint` 가 인용과 `hash:` 를 raw 로그와 대조한다. 위키 페이지가
`status: deprecated` 면 `superseded_by` 를 따라간다.

작업 계획은 `kanban-plan`(사람이 있을 때), 무인 실행은 `work-loop`
(`llm-wiki pick --claim <name>`, 판단이 필요하면 `handoff` 로 세워 둔다).

**0.4.0 에서 달라진 것**(스킬 v7):

- **마일스톤 카드**는 집히지 않는다. 묶음이지 작업이 아니다 — 손으로
  `done`/`abandon` 하지 말 것. 마지막 멤버가 끝나면 자동으로 닫힌다.
  `card new --kind milestone` 으로 만들고 `--milestone "<제목>"` 으로 붙인다.
- **`llm-wiki monitor`** — 읽기 전용 실시간 보드(기본 4747). 무인 루프는 시작할 때
  띄우고 **정지 규칙에서도 끄지 않는다**(아침에 사람이 본다). 멱등이라 이미 떠
  있으면 같은 URL 을 되뇐다. CLI 가 유일한 쓰기 주체인 건 그대로다(쓰기는 405).
- **`llm-wiki wait`** — 보드 이벤트까지 블록한다. **종료 코드가 계약이다**:
  0 이벤트 · 2 타임아웃(조용히 재무장) · 1 오류. 무인 루프가 폴링 대신 쓴다.
- **`--json`** 이 search · lint · compile · board report · pick 에 붙는다.
- 스킬은 git 채널로 배포된다(`llm-wiki skills add/sync`). npm 전역 업데이트
  (`npm update -g @kybird/llm-wiki`)를 하면 복사된 스킬·훅·스크립트가 다음 명령에서
  자동 갱신된다 — `.claude/skills/` 와 `.agents/skills/` 가 같이 움직이므로,
  **그 파일들의 변경은 우리 작업이 아니다.** 커밋할 때 그렇게 적는다.

> `AGENTS.md`·`GEMINI.md` 는 이 파일의 복사본이다. **정본은 `CLAUDE.md` 하나뿐**이고
> `githooks/pre-commit` 이 동기화를 강제한다. 복사본을 직접 고치면 커밋이 거부된다.

## 현재 상태

W1~W2, W8, W11-a, W9-a, W10, W12, W11 완료(스캐폴드, OCR 모듈, 규칙 기반
판독기, 카메라 연결, 로컬 저장, 표시 단위 확인 온보딩 + 설정, Supabase 연결,
동기화 엔진, 기록 편집·삭제 되돌리기, 통계 화면). **placeholder 화면은 없다.**
G1~G8 완료(2026-08-21, 위임 정리 작업 — 미사용 l10n 키 정리, 되돌리기 확인 문구,
목록 메모 표시, 라이선스 실사, 접근성 라벨, 오류 문구 지역화, 언어 4개 추가),
G15·G16 완료(셀 벤치 전량 실행, 장면 합성 생성기).
목표 범위 설정도 프리셋 3개 중 선택으로 들어갔다(`3332d5b`).

**남은 일은 두 문서로 갈라져 있다.** 판단이 필요한 것은
`docs/CLAUDE_TASKS.md`(C 시리즈 — 동의·개인정보처리방침이 출시 차단 1순위, OCR
실기기 튜닝이 제품 리스크 1순위), 정답이 이미 문서에 적혀 있는 것은
`docs/GLM_TASKS.md`(G 시리즈). 가르는 기준은 작업 크기가 아니라 **틀렸을 때 값이
조용히 어긋나는가**다 — `CLAUDE_TASKS.md` §1. 끝난 작업과 잡은 버그는
`docs/DONE.md` 에 쌓는다(판단의 정본은 여전히 §15 구현 로그다).

**학습 모델이 앱에 실렸다(2026-10-10).** 프리징 스택(BandNet ftk5_g0.06 ×
CRNN rftk5_foldall)을 ONNX 로 변환해 `assets/models/` 에 번들하고
`bandnet_crnn_v1` 엔진(ONNX Runtime)을 mg/dL 기본 엔진으로 등록했다. 변환·
전량 파리티 자는 `assets_dev/train/export_deploy_onnx.py`(실촉 2,504장 판정
완전 일치). 세부와 함정은 §15 "모델 탑재". **실촉 파인튜닝 데이터**: 셀렉트스타
지원사업 "디지털 숫자 데이터셋"(수혜자 틸더) — **라이선스 CC BY-SA 3.0**
(2026-10-10 상세 페이지에서 확정, 옛 "구매 납품본" 기록은 오류 — 위키
2026-10-10 Case 7·9). 이행: 앱 라이선스 화면에 출처 표기(BY) + 모델 파일을
CC BY-SA 3.0 로 배포 표기(SA 안전판) — `docs/LICENSES.md` §4 항목.
실기기 카메라 검증은 아직.

**지원 언어는 6개다**(en·ko·es·pt·de·fr, ARB 파일마다 100키 동일). 번역본에는
`@` 메타데이터를 넣지 않는다 — 원본 `app_en.arb` 에만 둔다. **미지원 로케일은
영어로 떨어진다**: 언어가 6개가 되면서 Flutter 기본 해석이 목록 첫 항목(`de`)을
집어 일본어 사용자에게 독일어가 보였다. `lib/app/app.dart` 의 `resolveAppLocale`
이 막고 `test/app/locale_fallback_test.dart` 가 고정한다. 의료 문구 21개는 4개
언어 전부 역번역 교차검증을 거쳤다 — 이 키들을 손볼 때는
`docs/reports/G8-backtranslate-input.md` 를 먼저 볼 것. 특히 `editUnitWarning`
은 "재해석"이지 "변환"이 아니고(convert 로 옮기면 뜻이 정반대), `statsInRangeNote`
는 "건수 vs 시간" 대비가 살아 있어야 한다.

**스크린리더 라벨은 새 키를 만들지 않고 기존 l10n 조각을 조합해 만든다**
(`reading_tile.dart`, `stats_screen.dart`). 같은 문장이 두 벌이 되면 의료 문구
검토 대상이 그만큼 늘어난다. 낭독문에도 판정어 금지 규칙이 그대로 적용된다.

**사용자에게 예외 원문을 보여 주지 않는다.** 기록 조회 실패는 `readingsLoadFailed`
로 표시하고 원문은 `debugPrint` 로만 남긴다. 기록 0건과 읽기 실패는 다른 화면이다
— `historyEmpty` 로 뭉개지 말 것.

**통계 화면은 판정하지 않는다.** 점을 선으로 잇지 않고(시점 표본이라 사이를
이으면 없는 정보를 그린다), 목표 범위는 중립 띠 하나이며, 비율에 색을 입히지
않는다. "건수 기준이지 시간 기준이 아니다" 문구는 CGM 의 TIR 과 혼동을 막는
장치라 지우면 안 된다.

**기록 편집 시트는 값을 표시 단위가 아니라 그 기록의 `enteredUnit` 으로
보여 준다.** 표시 단위로 보여 주면 mmol/L 로 넣은 7.6 이 mg/dL 사용자에게
137 로 보이고, 저장하는 순간 원본이 사라진다. 측정 시각은 고칠 수 없게 두었다 —
태깅과 일별 집계가 벽시계 시각 위에 서 있어서 날짜와 구간이 통째로 움직인다.
`update(note:)` 는 null 이 "바꾸지 않음", 빈 문자열이 "지움"이다.

**W9·W10 은 실기기에서 검증됐다**(2026-08-20, Redmi Note 11 / Android 14).
구글 로그인 → `auth.users` 생성 → 직접 입력 저장 → 3.6초 뒤 서버 반영까지 확인.
서버의 `updated_at` 이 `created_at` 보다 늦게 찍힌 것으로 트리거 동작도 확인했다.
아직 안 해본 것: 다기기 pull, 충돌, 오프라인 후 복귀.

**Supabase 접속 정보는 저장소에 없다.** `--dart-define` 으로 주입하고, 주입하지
않은 상태(`RemoteDisabled`)가 정상 상태다 — 서버 없이도 앱이 온전히 동작해야
한다. 설정 방법은 `README.md`.

**인증은 Google 로그인 하나뿐이다. 익명 로그인은 쓰지 않는다.** 로그인 전
상태는 완전 로컬이다 — `user_id` 를 로컬에 저장하지 않고 push 하는 순간에
찍기 때문에, 로그인 전 아웃박스가 로그인 직후 그대로 올라간다. 익명을 다시
넣지 말 것: 설치마다 `auth.users` 행이 쌓이고 identity 병합 로직이 따라온다.

**로그인 게이트가 막는 경우는 하나뿐이다** — 서버 설정된 빌드 + 세션 없음 +
이 기기에서 로그인한 적 없음. 세션 만료로는 막지 않는다. 막으면 리프레시
토큰이 끊긴 오프라인 사용자가 기록을 남길 방법이 없어져 "기록을 남기지 못하는
상태를 만들지 않는다" 규칙을 깬다. `test/app/auth_gate_test.dart` 가 고정한다.

**동기화(W10)에서 뒤집기 쉬운 결정들** — 전부 `test/data/sync_engine_test.dart`
가 고정한다:
- **push 가 pull 보다 먼저다.** 반대로 하면 안 보낸 로컬 변경 위에 서버의 옛
  값이 덮이고, 다음 push 가 그 옛 값을 서버로 되돌려 보낸다.
- **pull 은 `syncState == pending` 행을 건너뛴다.** `updated_at` 크기 비교로
  LWW 를 하지 않는다 — 서버 시계와 단말 시계를 비교하는 셈이라 틀어진 만큼 틀린다.
- 서버 스키마는 로컬의 **부분집합**이다(`ocr_raw_text`·`photo_path`·
  `adjusted_by_user` 없음). companion 에서 그 열을 빼야 로컬 값이 보존된다.
- `updated_at` 은 **서버 트리거가 찍는다.** 클라이언트는 보내지 않는다.
- 커서는 `gt` 가 아니라 **`gte`**. 한 배치가 같은 `updated_at` 을 가져서,
  `gt` 로 자르면 페이지 경계 행이 영영 안 넘어온다.
- **오프라인은 실패가 아니다.** 시도 횟수를 태우면 지하철을 여섯 번 타는
  것만으로 아웃박스가 영구히 막힌다.
- 한도에 닿은 항목도 **행은 남긴다.** 보낼 것을 버리지 않는다. 다시 집히게
  하려면 `retryBlocked()` 로 시도 횟수를 되돌려야 한다 — **사용자가 버튼을
  누를 때만.** 자동으로 풀면 한도가 무의미해진다.
- **모르는 `wireName` 을 기본값으로 치환하지 않는다.** `MeasurementTag`·
  `ReadingSource`·`GlucoseUnit` 은 모르면 던지고, 그 행은 pull 이 건너뛰며
  `SyncReport.malformed` 로 센다. 치환하면 구버전 앱이 새 버전의 값을 아는
  값으로 바꿔 저장했다가, 그 기록의 **메모만 고쳐도** push 가 행 전체를 보내
  서버를 덮어써 **원본이 영구히 죽는다**. 구버전에서 그 기록이 잠깐 안 보이는
  것은 앱을 업데이트하면 낫지만 덮어쓴 값은 못 살린다. 동기화되지 않는 로컬
  설정(`TargetRangePreset`)은 예외 — 되돌아 나가지 않으니 기본값으로 떨어져도 된다.
- **enum 값을 추가할 때는 순서가 전부다.** ①모르는 값에서 던지는 클라이언트를
  먼저 배포 → ②충분히 퍼진 뒤 서버 `ALTER TYPE ... ADD VALUE` → ③새 값을 쓰는
  앱 출시. ①을 건너뛰고 ②를 하면 되돌릴 수 없다. 서버가 Postgres enum 이라
  ②를 우리가 하기 전에는 새 값이 들어올 수 없다는 점이 유일한 안전장치다.
- 동기화 상태 판정은 `syncStatusProvider` 한곳에서만 한다(막힘 > 로그아웃 >
  대기). 화면이 각자 조합하면 막힌 상태를 놓치는 조합이 생긴다.

**출시 전 반드시 막아야 할 구멍: 동의와 개인정보처리방침이 아예 없다.**
지금은 로그인하면 곧바로 혈당 기록이 서버로 올라간다. 사용자에게 아무것도 묻지
않는다. 혈당은 한국 개인정보보호법에서도 **민감정보**이고, 서버가
`ap-southeast-1`(싱가포르)이라 **국외 이전**에 해당한다 — PIPA 제28조의8 은
정보주체의 **별도 동의**(이전받는 자의 명칭·연락처, 이용 목적, 보유 기간을 미리
고지)를 포함한 요건을 요구한다. EU 사용자를 받으면 GDPR Art.9 가 더해진다.

**이건 "EU 를 안 받으면 되는" 문제가 아니다.** 한국 사용자만 받아도 걸린다.
Play 스토어 등록에도 개인정보처리방침 URL 과 Data safety 양식이 필수다.
언어를 늘리는 것과는 무관한, 출시의 전제 조건이다. 자세한 내용은
`docs/IMPLEMENTATION_PLAN.md` 의 해당 절 참조.

`assets/models/7seg_classifier.tflite` 는 저장소에 있다(`f10074a`, 609,904 바이트,
Kazuhito00/7segment-display-reader, Apache-2.0). **그래도 없는 경우가 정상 경로다** —
`TfliteDigitClassifier.tryLoad()` 가 null 을 돌려주면 `ScanUnavailable` → 수동 입력으로
떨어진다. 이 폴백을 지우지 말 것. 상세는 `assets/models/README.md`.

## 새 밴드 검출기 설계의 정본은 `docs/SPEC.md` 다

**모델 설계를 건드리기 전에 그 문서를 먼저 읽는다.** 무엇이 결정됐고 무엇이
미정인지가 거기 있다. 미정 항목을 결정처럼 쓰지 말 것 — 미정이라고 적혀 있는
것은 사람이 아직 정하지 않았다는 뜻이다. 결정이 나면 그 문서에 **누가 언제**
정했는지와 함께 올린다.

## 이전 모델 실험은 전부 폐기했다 (2026-09-17, 사람 결정)

**`assets_dev/train` 아래의 모든 모델·체크포인트·실험 수치는 폐기다.**
검출기 계보(`gmscreen`·`gmscreen_ft*`·`synthband_v*`·`scale_*`)도, CTC 리더도,
그 위에서 나온 성적도 **새 설계의 근거로 인용하지 않는다.** 구조부터 다시
설계한다.

폐기의 이유는 성능이 아니라 **기반이 틀렸다는 것이 드러났기 때문**이다.
넷이 겹쳤다 — 모델이 YOLOX-Nano 가 아니었고(depthwise 를 안 켜서 별개 구조),
COCO 사전학습이 462개 중 276개, 약 60%만 실렸으며, 정답 상자가 밴드 기울기
탓에 중앙 16% 부풀어 있었고, 실촬 평가가 **배포에 없는 오라클**(사람이 그린
LCD 쿼드)로 잘라서 재고 있었다. 기록은 `docs/raw/2026-09-17.md`.

**이 폐기가 뜻하는 것**

- 옛 수치를 기준선으로 삼지 않는다. **새 설계의 첫 수치가 첫 기준선이다.**
- 옛 체크포인트를 시작점으로 쓰지 않는다.
- 옛 실험 결과로 새 설계를 정당화하지 않는다 — 다시 재라.
- `docs/` 의 위키와 raw 기록은 **그대로 남긴다.** 무엇을 왜 틀렸는지의 기록이고
  같은 함정을 두 번 밟지 않으려면 필요하다. 다만 거기 적힌 **수치**는 폐기된
  실험의 것이므로 새 보고서로 옮기지 않는다.

**앱에 실려 있던 옛 판독 경로는 이 폐기에 포함되지 않았다 — 지금은 폴백이다.**
`ocr_bootstrap.dart` 에 등록된 `SegmentRuleEngine`과 7-세그먼트 tflite 분류기는
"수동 입력 경로는 항상 열려 있어야 한다"를 떠받치는 폴백이고, 2026-10-10 부터
mg/dL 기본 경로는 새 설계(`bandnet_crnn_v1`, ONNX)가 맡는다. 모델이 없는 빌드에
서는 스캐너가 자동으로 규칙 엔진으로 넘어간다(`activateFirstReadyWhere`).

**참고한 저장소의 코드를 붙여 넣지 말 것.** 7-세그먼트 판독을 다루는 공개 구현
중 상당수가 GPL-3.0(SSOCR)·AGPL-3.0(lcd-digit-recognition)이다. 그래서
`SegmentRuleEngine` 은 알고리즘 아이디어만 보고 **자체 구현**했다 — 자체 구현이라는
사실 자체가 라이선스 방어선이다. 성능이 아쉽다고 조각이라도 옮겨 오면 그 순간
전염성 라이선스가 따라 들어와 상용 배포가 막힌다. 반입 자산의 라이선스 상태는
`docs/LICENSES.md` 가 정본이다. 모델을 새로 들일 때는 정확도보다 라이선스를
먼저 볼 것 — **Ultralytics 계열(YOLOv8·v11 등)은 AGPL-3.0 이라 쓸 수 없다**
(§3 에 기각 기록). **새 밴드 검출기는 구조를 직접 설계하고 외부 가중치·외부
데이터를 쓰지 않는다** — 정본은 `docs/SPEC.md` §5.3. 기성 구현을 참고로 읽는
것은 자유다(YOLOX 는 Apache-2.0).

<!-- llm-wiki:section start — 이 블록은 llm-wiki 패키지가 갱신한다(npm update 후 첫 명령).
     마커 사이를 지우면 다음 버전에서 다시 붙는다. 영구 거부는 llm-wiki.config.json
     {"agentsMdSection": false}. 마커 밖 윗·아래 영역은 이 레포의 것이다. -->

This repo uses **llm-wiki**: `docs/` is the knowledge base, `docs/kanban/` is the work board.
Files are the source of truth. Kanban card files are written ONLY via the CLI — people read them.

**레이아웃 계약**: 문서 루트는 `docs/`(복수)가 정본이다. 레거시 `doc/`은 폴백이며 다음 llm-wiki
명령에서 자동 마이그레이션된다. 둘 다 있는 레포는 `docs/` 기준으로 판정한다 — `doc/` 잔재는
구계약의 흔적이지 현재 문서 루트가 아니다.

## 산출물 삼분법 — SSOT (2026-09-21)

살아 있는 할 일 목록은 **보드 하나뿐**이다. 어떤 문서도 '남은 일' 목록을 이중으로 유지하지 않는다.

1. **`AGENTS.md` / `CLAUDE.md` — 상주 규격.** 보드 사용 명세의 집이다. 레포와 함께 산다.
2. **다른 에이전트에게 넘기는 임시 문서 — 협업 요청서.** 넘긴 세션에서만 유효하고 회신되면
   폐기한다. 지속성 있는 일은 카드로만 존재한다. CLADE_TASKS/GLM_TASKS 류의 상주 태스크
   목록은 금지 — 그건 이중 SSOT다.
3. **칸반 보드 (`docs/kanban/`) — 상태 기계이자 남은 일의 유일한 목록.**

## Milestones — 범위 봉인 (scope seal)

- 마일스톤 멤버는 **계획 시점**(`kanban-plan` 분해)의 카드가 전부다 — 그 시점에 결승선이
  확정된다. 마지막 멤버 종결 시 자동 완료되고 손으로 닫지 않는다.
- 진행 중 마일스톤(멤버 중 하나라도 todo/doing/review)에 카드 추가는 **범위 변경**이다:
  `card edit --milestone` 은 `--scope-amend "<사유>"` 가 있을 때만 통과하고, 사유는 카드
  Notes에 '범위 변경'으로 남는다(CLI가 지킨다).
- **인터럽트 카드는 무소속 백로그로** — 작업 중 발견한 follow-up·사용자 요청·버그 카드는
  마일스톤에 바로 붙이지 않고 무소속 todo(`card new`, `--milestone` 없이)로 만든다.

## 아침 정기 의식 — 첫 세션에서

1. **review 삼진이 첫 항목.** review 대기는 마일스톤 완료를 막는 마지막 요소다.
   `board report` 의 노화 지표(가장 오래된 대기 일수, 7일 초과 건수)를 보고 대기 카드마다
   사람이 답한다(`resume --note`) 또는 버린다(`abandon --reason`) — 둘 중 하나를 내린다.
2. **백로그 정리 — '나중에' 금지.** 무소속 todo 카드마다 셋 중 하나로 정리한다:
   (가) 새 마일스톤(`kanban-plan` 이 분해) (나) 명시적 범위 변경(`--scope-amend` + 사유)
   (다) abandon.

## 마일스톤 닫힘 승격과 계획 문서 수명

- 마일스톤이 닫히면 아침 세션(또는 QA pass)이 멤버 Result 를 모아 사람이 읽는 완료
  기록(`DONE.md` 류)으로 승격한다. 카드는 `docs/kanban/done/` 에 이미 남는다 — 승격은
  **요약**이지 정보 이동이 아니다.
- 세션 계획 문서(plan.md 류)는 카드로 소비된 뒤 **병행 갱신 금지**. 종결 시 1회 결과
  회신 후 폐기한다. 실행 중 계획이 바뀌면 문서를 고쳐 맞추지 않고 카드를 `supersede`
  한다 — 실행 중에는 보드가 정본이다.

## 카드 지시서 양식

Note 지시서(`card edit --note`)는 필수 세 항목을 갖춘다:
**무엇을 할 것 / 무엇을 건드리지 말 것 / 어디서 틀리기 쉬운가.**

## Skill usage — when to use what

| Moment | Skill / command |
|---|---|
| Before starting any task | `llm-wiki search "<keywords>"` — paste the verbatim error string when debugging |
| After fixing a bug / making a decision / discovering something | `wiki-log` skill → a Case in `docs/raw/YYYY-MM-DD.md` with verbatim error + `hash:` grounding |
| When raw logs have accumulated | `wiki-compile` skill → promote to `docs/wiki/` pages, then `llm-wiki compile index` |
| Sanity check of the knowledge base | `wiki-lint` skill or `llm-wiki lint` |
| Planning work (person present) | `kanban-plan` skill → cards via `llm-wiki card new "<title>"`. A plan that splits into 2+ cards gets **one milestone card** (`--kind milestone`; members carry `--milestone` at creation — scope is sealed at plan time); milestones are never picked and auto-complete when all members terminate |
| Unattended execution | `work-loop` skill → `llm-wiki pick --claim <name>`, park judgment calls with `handoff` |
| Watching the board (human) | `llm-wiki monitor` — read-only live view (claims, elapsed, gates, terminal pile, milestones) at `http://127.0.0.1:4747` |

## Rules

- Quote error messages **character-for-character** in logs and wiki pages — `llm-wiki lint`
  back-checks every quote and `hash:` against `docs/raw/`.
- Follow `status: deprecated` → `superseded_by` when reading wiki pages.
- The board is a **project** resource, not a branch resource: from any git linked worktree,
  `llm-wiki` reads and writes the **primary worktree's** `docs/kanban/`. `pick`/`done` run in
  a secondary worktree leave uncommitted changes in the primary worktree — intended, commit
  them there. Opt out with `LLM_WIKI_WORKTREE_LOCAL=1`.

<!-- llm-wiki:section end -->
