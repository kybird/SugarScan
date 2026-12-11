# 물리 패널 합성 렌더러 2판 — 「합성을 물리 패널 기준으로 재구성」 (2026-09-12).
#
# 1판(synth_panel.py, 참고본 _diag/panel_rebuild/attempt1_synth_panel.py)은 구조는
# 맞았지만 렌더가 못 쓰는 수준이었다. 결함 아홉의 원인과 이 판의 대응:
#   (1)(2) 글리프가 개별적으로 뒤틀려 첫 자리가 덩어리가 됨
#        -> 글리프는 패널 평면 위에 '균일 x-압축' 하나로만 세우고, 키스톤·회전은
#           조판이 끝난 이미지 전체에 한 번만 걸게 재설계했다(일관 변형).
#           워프 전 글리프 마스크에 같은 변환을 적용해 워프 후 잉크와 대조하는
#           자가검사(glyph_plane_check)를 렌더마다 돌리고 manifest 에 남긴다.
#   (3) 배터리 아이콘이 시간줄에 붙음 -> Placer 가 아이콘·도트줄 사각형까지 검사
#   (4) AVG 7 DAY 가 속 빈 글자 -> 인쇄 글자는 굵기 h/9 이상의 채움 획
#   (5) mg/dL 이 패널 안에서 잘림 -> 실제 폭을 재서 패널 안에 완전히 들어오는
#           자리 후보만 쓰고, 다 빠지면 요소를 뺀다(잘라서라도 그리지 않는다)
#   (6) 패널이 정사각형 -> 종횡비를 실측 히스토그램(2,497장)에서 뽑는다
#   (7) 글레어가 대각선 흰 줄 하나 -> 가장자리에 붙은 연한 타원 반사패치로 바꾸고
#           전폭 강선은 폐지
#   (8) 극성 반전 58%(실물 21~27%) -> 극성은 프로파일 속성이다. 2026-09-13
#           재개정: 재는 것이 아니라 사람이 선언한다(synth_profiles.
#           PROFILE_INVERTED). 자로 되찾으려던 시도는 사람 정답 30장 채점에서
#           최선이 26/30 이었고 오차가 하필 프로파일 기기에 몰렸다
#   (9) 브랜드명을 액정 안에 그림 -> 베젤 인쇄는 패널 바깥 링에만 그린다.
#           액정 문자열은 화이트리스트 토큰으로 assert 고정한다
#
# 렌더 규약(AC#7) — 한 렌더에서 출력 3종:
#   1. 패널 이미지 — 긴 변 896px, 최종 캔버스 w/h 는 GM 박스 실측 분포
#   2. 밴드 쿼드 — 최종 캔버스 픽셀 좌표계 4점(TL,TR,BR,BL). 정의: 사람 라벨과
#      같게 슬롯 필드 전체(slots 칸, 빈 앞칸 포함). n=264 재측정에서 2자리
#      밴드 폭은 3자리와 사실상 같다(세로형 0.866 vs 0.891, 2자리의 84% 가
#      0.75 이상, n=32/185, 2026-09-12) — 구판의 '보이는 숫자줄만(2자리
#      0.571)' 은 84장 편향 표본 값이라 폐기.
#      쿼드는 이미지와 같은 행렬·같은 순서를 통과한 뒤의 좌표다.
#   3. 값 라벨 — 숫자만. isdigit() assert.
#
# 실측 근거의 정본은 real_baseline.json 이다 — make_real_baseline.py 가 라벨
# 파일(band_boxes 277행·54종, 2026-09-12 재측정)에서 생성한다. 이 파일 머리말에
# 수치를 베끼지 않는다: 세 소비처(이 파일·validate_synth_panel·GLM_TASKS 3.8)가
# 각자 값을 들면 기준선이 다시 갈라진다(2026-09-12 밀도 사고, 카드 「밴드 라벨
# 확장 뒤 합성 밀도·기하 기준선을 재고정한다」). BAND_GEOM 과
# GENERIC_INVERTED_P 는 정본에서 읽는다. PANEL_ATTRS 는 더 이상 정본에서
# 파생하지 않는다 — 사람 선언이다(2026-09-13, PROFILE_INVERTED).
# 칸 폭(피치) 근거는 밴드 라벨이 아니라 육안+DSEG 측정이라 그대로 둔다:
#   칸 폭    실사진 밴드 크롭 육안 + DSEG 측정: 칸 피치 ≈ 0.50~0.60·높이,
#            글리프 폭 ≈ 피치의 0.78~0.84, DSEG7 '8' 자연 폭 0.615·높이,
#            '1' 0.065~0.18·높이(균일 압축으로 상대 폭 보존)
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import cv2
import zlib
import numpy as np

HERE = Path(__file__).resolve().parent
_DIAGNOSTIC_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
sys.path.insert(0, str(HERE))

from lcd_layout import (  # noqa: E402
    Rect as LRect, build_layout, slot_field, band_quad, BAND_MARGIN,
    LAYOUT_MARGIN,
    MID as LMID, TOP as LTOP, BOTTOM as LBOTTOM, TRACK_R as LTRACK_R,
    COLUMN_R as LCOLUMN_R, place_in as lplace)
import synth_profiles as _sp
from synth_profiles import (  # noqa: E402
    PROFILES, DOT_FMTS, dot_text, dot_text_width, _icon, _pick_variant,
    _glyph_mask,
    device_identity, STATEFUL_ELEMENTS, PROFILE_INVERTED, lay_val, REGIONS)
from synth_lcd import (add_band_reflection, add_band_shadow, add_shadow_streak,  # noqa: E402
                       add_glass_highlight, add_local_shadow,
                       seg_text, seg_text_width, seg_weight_from_variant,
                       SEG_WEIGHTS, SEG_SLANT)
from measure_panel_stats import edge_density_outside  # 같은 자(AC#4)  # noqa: E402
# 리더 프레이밍의 정본 — 실사진 팔과 같은 자를 쓴다(tensorflow 를 끌고 오는
# eval_reader 가 아니라 build_cache_v2 에서 가져온다, 2026-09-13).
from build_cache_v2 import framed_src_rect, IN_H, IN_W  # noqa: E402

LONG_SIDE = 896

# 실사진 기준선 정본 — make_real_baseline.py 가 라벨 파일에서 생성한다
# (band_boxes 277행·join 264, 2026-09-12 재측정). 이 파일이 갖가지 분포의
# 단일 출처다: 밀도 목표(REAL_DENSITY), 밴드 기하(BAND_GEOM), 극성(PANEL_ATTRS).
# 값은 정본에서 읽지 않고 이 파일에 베끼면 라벨이 늘 때마다 서로 어긋난다.
with open(HERE / "real_baseline.json", encoding="utf-8") as _f:
    REAL_BASELINE = json.load(_f)

# GM 박스 w/h 실측 히스토그램(2,497장, measure_panel_stats.py aspect 원문).
# 가로형(w/h>=1.3) 구간만 x2 부스트 — 실측 1.44% -> 합성 2.8%, 매우 가로 1.5%
# (실측 0.8%). AC#6 "조금 높게, 소수로". 별도 모델로 나누지 않는다(카드 Notes).
ASPECT_BINS = [
    ((0.5, 0.6), 2), ((0.6, 0.7), 221), ((0.7, 0.8), 1124), ((0.8, 0.9), 645),
    ((0.9, 1.0), 298), ((1.0, 1.1), 109), ((1.1, 1.2), 52), ((1.2, 1.3), 10),
    ((1.3, 1.4), 4 * 2), ((1.4, 1.5), 2 * 2), ((1.5, 1.6), 2 * 2),
    ((1.6, 1.7), 1 * 2), ((1.7, 1.8), 2 * 2), ((1.8, 1.9), 1 * 2),
    ((1.9, 2.0), 5 * 2), ((2.0, 2.1), 2 * 2), ((2.1, 2.2), 8 * 2),
    ((2.3, 2.4), 3 * 2), ((2.4, 2.5), 4 * 2), ((2.6, 2.7), 1 * 2),
    ((2.8, 2.9), 1 * 2),
]
# 가로형은 학습에서 제외한다(사람 지시 2026-09-13). 회전 보정 경로가 없고
# (band_rotation.jsonl 의 사람 노트와 같은 사유), 가로형 프로파일을 넣어도
# 검출기 성적이 안 움직였다(v2: UltraMini 0.554 — 구판 0.548·0.591 과 동급).
# 익명 풀의 종횡비 히스토그램도 세로 구간만 남긴다.
# 2026-09-13: 가로형을 다시 넣는다. 뺐던 이유는 '가로형 프로파일을 넣어도
# 검출기가 안 움직였다'였는데, 그때 프로파일의 종횡비가 검출기 예측 쿼드에서
# 나온 값이라 가로형 기기를 세로로 그리고 있었다(ar 0.797). 사람 라벨로
# 바로잡아 2.103 이 됐으니 이제서야 제대로 된 가로형을 만들 수 있다.
#
# 2026-09-16: 다시 뺀다 — "세로형부터 제대로 동작하면 넣든지 말든지"(사람).
# 포함 게이트에서 가로형 41장이 **통째로 0/41** 이었고(세로형은 32.8%),
# 15% 가 0점으로 깔려 전체 수치를 계속 눌렀다. 세로형을 세운 뒤 돌아온다.
#
# **게이트에서도 같이 뺀다**(eval_band_detector.py --portrait-only). 학습에서만
# 빼고 평가에 남기면 못 배운 것을 채점하는 셈이라 숫자가 영영 안 오른다.
# 표본이 271 -> 230 장이 되므로, 이 뒤의 수치는 **대상이 다른 값**이다 —
# 이전 판과 나란히 놓고 우열을 말하면 안 된다. [[experiment-budget-parity]]
# 2026-09-17: 다시 넣는다. 2026-09-16 에 뺀 조건이 **"세로형부터 제대로
# 동작하면"** 이었고, 그 조건이 충족됐다 — 합성만으로 학습한 synthband_v2 가
# 실촬 세로형 212장에서 실패 5장(2.4%) · IoU 중앙 0.8262 · >=0.75 83% 다
# (eval_synthband_real.py, 기기 단절과 무관하게 실촬 전량이 홀드아웃이다 —
# 이 검출기는 실촬을 한 장도 안 봤다).
# 같은 주석이 경고한 대로 **게이트도 같이 연다.** 학습에서만 빼고 평가에
# 남기면 못 배운 것을 채점하는 셈이다 — 지금 가로형 0.7366 이 정확히 그
# 상태의 수치이고, "모델이 못 한다"가 아니라 "안 가르쳤다"의 측정값이다.
# 2026-09-17: 플래그를 둘로 쪼갠다 — 한 이름이 두 축을 가리키지 않게.
#
# **주의: 쪼갠다고 가로 캔버스가 줄지 않는다.** 처음엔 익명 풀(generic_v1)이
# 가로 캔버스를 뽑는 것이 A3 의 쏠림(매우가로 12.5%, 실측 1.8%의 7배)을
# 만든다고 봤는데 **틀렸다.** A3 를 프로파일별로 세니 매우가로 624장 중
# 620장이 가로형 프로파일 자신이고 generic_v1 은 4장뿐이었다.
# 가로형 기기는 원래 가로 캔버스다 — 프로파일을 켜면 가로 캔버스가 따라온다.
#
# 그러므로 A3 에서 세로형이 무너진 것(실촬 실패 5 -> 58)의 원인은 익명 풀이
# 아니라 **가로형 비중 자체**(13.9%, 실측 2.0%의 7배)로 남는다. 줄이려면
# set_wide_share() 로 비중을 낮추거나 세로형 장수를 그대로 둔 채 가로형을
# 얹어야 한다.
EXCLUDE_WIDE_PROFILES = False   # 가로형 기기 프로파일(ultramini·wide_unknown)
EXCLUDE_WIDE_ASPECT = True      # 익명 풀이 가로 캔버스를 뽑는 것

# 기존 이름은 남기지 않는다 — 한 이름이 두 축을 가리키던 것이 사고의 원인이다.
_AB = [(b, n) for b, n in ASPECT_BINS
       if not (EXCLUDE_WIDE_ASPECT and b[1] > 1.0)]
_BINS = [b for b, _ in _AB]
_WEIGHTS = np.asarray([n for _, n in _AB], np.float64)

# 밴드 기하 — 정본 real_baseline.json 의 p10~p90(기기 균등 band_du — 사람
# 결정 (가) 2026-09-24: 프로파일 12종 균등을 기기 충실로 유지하므로 비교
# 기준도 사진 가중이 아니라 기기 균등. 사진 가중과의 차이는 가로형에서
# 크다 — h p10 0.460→0.418 · cx p10 0.304→0.456: 사진 많은 가로 기기 하나가
# 만든 '밴드가 왼쪽으로 치우친 가로형'이 사진 가중 기준선에는 과장돼
# 있었다(세로형 54기기·가로형 9기기 기준). 값은 정본에서 읽는다.
_RB_BAND = REAL_BASELINE.get("band_du") or REAL_BASELINE["band"]
BAND_GEOM = {
    key: dict(h=(v["h_p10"], v["h_p90"]), cx=(v["cx_p10"], v["cx_p90"]),
              cy=(v["cy_p10"], v["cy_p90"]))
    for key, v in _RB_BAND.items() if key in ("portrait", "wide")
}
# 칸 피치 / 글리프 높이 — 실사진 밴드 크롭 육안 0.50~0.60. 1차가 band_h 를
# 맞추려 상한을 0.56 으로 좁혔으나(2026-09-12 리뷰 지적 6) 실측 근거는 0.60 이고
# band_h 자체는 이 상한과 무관하게 맞았다(합성 0.445~0.446 vs 실사진 0.447,
# synth-band n=300). 원래 근거 범위로 복원한다. 폭 제약(max_w)이 걸리는 패널의
# 높이 깎임은 클램프가 이미 흡수한다.
PITCH_RATIO = (0.50, 0.60)
GLYPH_IN_CELL = (0.78, 0.84)  # 글리프 폭 / 피치 — 같은 육안 근거

# 밀도 — 사후 보고 전용이다(렌더 뒤 manifest.density 로 재서 보고만).
# 비교 기준은 기기 균등 density_du(사람 결정 (가) 2026-09-24): 중앙 0.0154
# vs 사진 가중 0.0178 — 사진 많은 기기가 더 거친 쪽으로 기준을 밀고 있었다.
REAL_DENSITY = REAL_BASELINE["density"]["values"]

# 글리프 평면 자가검사의 잉크 문턱 — 밴드 대비(p95-p5)에 비례한다(카드
# 「글리프 평면 자가검사의 잉크 문턱을 대비에 비례시킨다」, 2026-09-13).
# 구판의 고정 30 은 저대비 패널(대비 열화 카드가 의도적으로 분포를 아래로
# 넓혔다)에서 잉크를 못 넘겨 gpc 가 대비와 단조로 얽혔다 — 검사가 '평면이
# 어긋났다'와 '패널이 흐리다'를 구별하지 못했다(리뷰 2026-09-13 지적 A).
# 계수·바닥의 근거와 스윕은 diag_gpc_threshold.py 와 docs/reports/
# glyph-check-threshold.md.
GPC_INK_K = 0.25       # 문턱 = 밴드 대비 × K
GPC_INK_FLOOR = 12     # 바닥 — 광학 노이즈 σ≤9(렌더 광학 단) 위로

# ── 액정 화이트리스트(AC#14·#15) ─────────────────────────────────────────────
# 액정 안에 그릴 수 있는 알파벳 토큰 전부다. 각 근거는 실사진 id(아틀라스 요소
# 재고표 2026-09-11 + 프로파일 evidence). 이 토큰 밖의 알파벳을 액정에 그리면
# _lcd_text 가 assert 로 죽는다 — GLUCOSEDATE 같은 지어낸 문자열 차단.
LCD_TOKENS = {
    "GLU",                    # 1781, 2498 (green_doctor glulabel)
    "M", "mem", "memory",     # 727, 2498, 1186
    "AC", "PC",               # 식전후 마커 — 관찰 0건, AC#14 목록 요구로 소수 렌더
    "DAY", "AVG",             # 231, 2443, 1911 (+요일수 7·14)
    "OK", "CHECK", "STRIP",   # 120, 694, 695 (도루코 도트줄)
    "CODE",                    # 코드 화면 상태 표시 (On Call Plus 등)
    "am", "pm", "AM", "PM",   # 497
}

# 같은 라벨 부류의 표기 변형. 기기는 이 중 하나만 쓴다.
_MEM_VARIANTS = {"M", "mem", "memory"}
LCD_UNITS = ["mg/dL", "mg /dL", "mg/dl"]   # 843(gmate), 1991, 1058, 1903, #33 99
# 153차(2026-12-05) — mmol/L 표시의 단위 글자. 실물 근거는 DC238 13장(EzSmart)
# 전부 visible_unit "mmol/L" (_diag/dc238_skipped_context_20261121/
# visual_review.json — 소문판 "mmol/l" 은 서술 문장뿐, 구조 필드는 대문자판 하나).
# 이 풀은 값이 mmol/L 소수점 표시일 때만 쓰인다 — mg/dL 기기 선언(texts)과
# 섞지 않는다. 같은 기기가 장마다 다른 변형을 쓰면 실물에 없는 변형을
# 가르치는 규칙(2026-09-12 정정)은 그대로라, 풀이 늘어도 crc32 로 기기당
# 하나만 고른다.
LCD_UNITS_MMOL = ["mmol/L"]
# 154차(2026-12-05) — 소수점 도트의 stroke_plane ID. 153차까지는 이 상수와
# 도트 그리기가 호출부 래퍼(common115/116 이 정의, 127/130 은 common115 참조)
# 에 있었다 — 그래서 render_panel 을 직접 부르면 display_value 는 '10.0' 인데
# 화면 도트·ID_DEC 마스크가 없었다(154차 repro154.json 재현). 정의는 공통
# 생성기 한 곳으로 모은다. 규약: (v // 16) == 11 이면 소수점 전용 대역 —
# 숫자 자리는 (j + 1) * 16 부터라 5자리 값(최고 96)과 겹치지 않는다.
ID_DEC_BASE = 11               # (v // 16) == 11 → 소수점 전용 stroke_plane ID
ID_DEC = ID_DEC_BASE * 16 + 1  # 177
LCD_ICONS = ["battery", "bluetooth", "curved-right", "curved-left",
             "tri-right", "tri-down", "triangle", "blood-drop", "mem-flag",
             "smile"]
# 베젤 인쇄(액정 밖 링 전용). 문자열의 정본은 프로파일의 bezel.texts 다 —
# 여기서 따로 들고 있다가 2026-09-13 에 실제로 갈라졌다(performa_silver 에서
# Performa Nano 를 떼어 별도 프로파일로 세웠는데 이 표에는 그대로 남아, 은색
# Performa 몸체에 'Performa Nano' 가 찍혔다). 파생으로 바꾼다.
BEZEL_TEXTS = {p["id"]: list(p["bezel"]["texts"])
               for p in PROFILES if p.get("bezel")}
_BEZEL_FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_TRIPLEX,
                cv2.FONT_HERSHEY_COMPLEX]

# 프로파일별 극성 — synth_profiles.PROFILE_INVERTED(사람 선언)를 그대로 쓴다.
# 2026-09-13 이전에는 real_baseline.polarity.by_device 에서 파생했는데, 그
# 값을 내는 자가 프로파일 기기 셋을 틀리게 찍었다(Green Doctor·ACURA PLUS·
# Gmate — 사진은 전부 정상). 극성은 기기의 성질이라 재는 대상이 아니라
# 라벨이다. 근거 사진 id 는 PROFILE_INVERTED 옆에 있다.
PANEL_ATTRS = {pid: dict(inverted=inv)
               for pid, inv in PROFILE_INVERTED.items()}

# 학습 코퍼스가 쓰는 프로파일 — 가로형(칼럼/행 가족)은 뺀다. 프로파일 정의는
# 지우지 않는다: 기기 지식이고, 가로형을 다시 넣을 때 근거가 거기 있다.
#
# generic_v1 도 뺀다(사람 지시 2026-09-16). 이유는 하나다: **2자리 값에서 빈
# 앞칸을 라벨하지 않았다.** 밴드 폭이 3자리 장의 0.816 배였다(다른 12종은
# 0.99~1.04). 사람 밴드 라벨 규약은 '빈 앞칸을 포함한 슬롯 필드 전체'다.
#
# 그 원인(legacy 분기가 slots 선언을 (2,3) 으로 덮어쓰던 것)은 아래에서 고쳤고,
# 고친 뒤 비는 0.988 이다. **그래서 뺄 이유가 남아 있는지는 사람이 정한다** —
# 이 플래그를 끄면 돌아온다. 그림의 다른 문제는 확인된 바 없다.
#
# 무엇을 잃는지 적어 둔다: 프로파일 없는 기기(50종 중 36종)는 합성에 대응물이
# 없어진다. 전체의 6.7%(80k 코퍼스에서 5,392장)였다. 게이트에서 그 기기들이
# 오히려 잘 나왔던 것이 generic_v1 덕인지는 **재지 않았다.**
EXCLUDE_GENERIC = False
TRAIN_PROFILES = [p for p in PROFILES
                  if not (EXCLUDE_WIDE_PROFILES
                          and p.get("family") in ("column", "row"))
                  and not (EXCLUDE_GENERIC and p.get("legacy"))]
# 프로파일 추첨 가중치 — 기본은 균등(None). set_wide_share() 로 가로형 비중을
# 올린다. 가로형 판정은 선언(family)이지 측정한 종횡비가 아니다: gluneo_plus 는
# 유리 종횡비가 1.18 로 1 을 넘지만 사람이 세로형이라고 선언했다(2026-09-13).
_PROFILE_WEIGHTS = None
WIDE_FAMILIES = ("column", "row")


# 가로형 비중의 기본값 — **세로형과 가로형을 같은 수로 만든다** (2026-09-17
# 사람 결정, docs/SPEC.md §9.6). 프로파일 균등으로 뽑으면 선언된 가로형이
# 2종뿐이라 2/15 = 13.3% 밖에 안 나온다. 실촬 코퍼스의 가로형 비중(2.0%)도
# 근거가 아니다 — 검출기는 장마다 물체가 하나라 클래스 사전확률이 없고,
# 드문 변종을 덜 학습시키면 그냥 덜 배운다(§2).
DEFAULT_WIDE_SHARE = 0.5


def set_wide_share(share):
    """가로형(family=column/row) 프로파일의 합계 추첨 비중을 share 로 맞춘다.

    기본은 DEFAULT_WIDE_SHARE(0.5) 다 — 이 모듈이 불러올 때 그 값으로 선다.
    share=None 은 **명시적 예외**로, 프로파일 균등(가로형 2/15 = 13.3%)을
    뜻한다. 가로형 안에서, 세로형 안에서는 각각 균등하게 나눈다 —
    기기 하나를 편애하지 않는다.
    """
    global _PROFILE_WEIGHTS
    if share is None:
        _PROFILE_WEIGHTS = None
        return
    wide = [p.get("family") in WIDE_FAMILIES for p in TRAIN_PROFILES]
    nw, nn = sum(wide), len(wide) - sum(wide)
    if nw == 0 or nn == 0:
        raise SystemExit("가로형 또는 세로형 프로파일이 없다 — 비중을 못 맞춘다")
    _PROFILE_WEIGHTS = [(share / nw) if w else ((1.0 - share) / nn)
                        for w in wide]
    _bump_generic()   # 세로형 안에서 generic_v1 비중만 띄운다(아래 선언 참고)


# set_wide_share(DEFAULT_WIDE_SHARE) 호출은 아래 _bump_generic 정의 뒤에서
# 한다 — set_wide_share 가 bump 를 함께 걸기 때문에 정의가 다 끝난 뒤
# 불러야 한다.


# GEN2 2026-10-05 — generic_v1(기기 미상 품) 비중을 세로형 안에서 띄운다.
# 사람 원칙: "혈통에 상관없이... 커다란 숫자글씨가 기준이 되야 한다" —
# 경쟁 인쇄·숫자급 큰 아이콘·자유 배치 같은 '어느 고정 기기에도 속하지
# 않는' 변종은 이 품에서만 나온다(고정 기기는 레이아웃 고정 원칙 때문).
# 가로형 비중 50%(2026-09-17 사람 결정, SPEC §9.6)과 같은 근거다 — 검출기는
# 클래스 사전확률이 없어 드문 변종을 덜 학습시키면 그냥 덜 배운다(§2).
# 실촬의 '이 품에 대응하는 기기' 비중과는 무관하게 학습 비중을 정한다.
GENERIC_SHARE = 0.10


def _bump_generic():
    """세로형 안에서 generic_v1 비중만 GENERIC_SHARE 로 띄운다.

    set_wide_share 가 가중치를 다시 만들 때마다 함께 걸린다 — build_set 이
    굽기 직전 set_wide_share 를 다시 부르므로, 모듈 적재 시점의 일회성
    bump로는 굽기에 반영되지 않는다(GEN2P 5차 감사에서 실제로 그랬다).
    """
    global _PROFILE_WEIGHTS
    if _PROFILE_WEIGHTS is None:
        return
    gi = [i for i, p in enumerate(TRAIN_PROFILES) if p.get("legacy")]
    if not gi:
        return
    gi = gi[0]
    w = list(_PROFILE_WEIGHTS)
    bump = GENERIC_SHARE - w[gi]
    if bump <= 0:
        return
    others = [i for i in range(len(w))
              if i != gi
              and TRAIN_PROFILES[i].get("family") not in WIDE_FAMILIES]
    pool = sum(w[i] for i in others)
    if pool < bump:
        return
    w[gi] = GENERIC_SHARE
    for i in others:
        w[i] *= (pool - bump) / pool
    _PROFILE_WEIGHTS = w


set_wide_share(DEFAULT_WIDE_SHARE)   # 모듈 기본 — 세로형:가로형 = 50:50 (+generic bump)


# generic_v1(기기 미상 잔여 품)은 기기 속성이 없어 기기 일관성 제약도 없다 —
# 렌더마다 실측 코퍼스 반전률로 뽑는다.
GENERIC_INVERTED_P = REAL_BASELINE["polarity"]["inverted_pct"] / 100.0

# 저조도 혼합 확률(2026-10-04 사람 보강 요청 "실화면은 대비가 거의 없는 것도
# 있다") — _c 본체(0.40~1.0)에 더해 이 확률로 0.15~0.40 을 뽑아 실측 최악
# 대비(min 27)에 닿는다. 목표 분포는 real_baseline.polarity, 검증 자는
# _diag/measure_synth_contrast.py.
# 2026-10-04 GEN2: 5% → 12%. GEN1(5%)이 TG 실패 15장 중 11장을 회복했지만
# 남은 점수 미달 장(1709·818·1780 등, 숫자줄 obj 0.01~0.09)이 같은 저대비
# family라 비중을 올린다(사람 승인 "기종추가안하고 다른것들만하자").
LOWC_P = 0.12
# GEN5 축 게이트(2026-11-16 DC238 재판으로 확정, doc/raw/2026-11-16.md Case 5).
# 전부 기본 OFF — 켜지 않으면 기존 출력과 바이트 동일(별도 rng 스트림만 씀).
LOWC_GRAIN = False     # 저대비(c<0.40) 행에 렌더 시 센서 그레인 결합
STROKE_IDS = False     # 획 ID 평면(2026-11-22 glyph-mask 인증): 켜면 값 숫자의
                       # 성분별 ID 를 glyph_plane 과 같은 변환 사슬로 남긴다.
                       # 픽셀·난수 불변 — 인증 렌더에서만 켠다.
WRINKLE_GLARE_P = 0.0  # 주름 플라스틱 반사(구조화 글레어) 발생 확률
_GRAIN_SEED = 0x5A17C0DE
_WRINKLE_SEED = 0x0BADC0DE
# 7 두 종류(사람 결정 2026-10-04 "A+B+C , A+B+C+F 이렇게 두개야") —
# 세그먼트 3개형('7s') 뽑기 확률. 라벨은 두 형태 모두 '7' 이다. 계획
# 빌더(build_plan)와 render_panel 레거시 경로가 같은 값을 쓴다.
SEVEN_3SEG_P = 0.50
# 밴드 직격 그림자(2026-10-04 GEN2, 사람 관찰: "검은색 글씨인데 숫자의
# 90퍼센트정도 어두운 그림자가 드리어져있다") — 숫자줄 상자 면적의 55~95%를
# 밝기 계수 0.25~0.55 로 덮는 깊은 캐스트 그림자를 뽑기 확률만큼 넣는다.
# add_local_shadow(전체 35%, 계수 0.55~0.85, 위치 난수)는 이 조건을 거의
# 만들지 않는다 — 경계가 밴드를 직접 가로지르며 그렇게 깊지 않다.
BAND_SHADOW_P = 0.15
SHADOW_STREAK_P = 0.15          # 긴 사각형 그림자 레이어(2026-10-09)
# 밴드 직격 반사광(2026-10-05 GEN2) — 스펙큘러가 숫자줄을 밝게 씻는 조건.
# gen1_v1 잔여 실패 1709(반사가 125 를 반쯤 지움)·2048·501·525 의 갈래.
# 저조도와 묶지 않는다 — 반사는 밝은 환경에서도 생긴다.
BAND_REFLECT_P = 0.05
# 밴드가 프레임에 잘리는 구도(2026-10-05 GEN2) — 사람 원칙 "커다란 숫자글씨가
# 기준"의 반례 818('05'만 보임)·2317(숫자가 프레임 가장자리에 걸림). 워프
# 사다리가 '유리가 프레임 안에 들어갈 때까지 물러난다'는 규칙 때문에 이 구도는
# 지금까지 0% 로 봉쇄돼 있었다. 비중은 실측 — 사람 GT 밴드 350개 중 프레임
# 가장자리 접촉(≤2px) 5개 = 1.4%. 후보가 밴드 절단(가시 55~99.5%)에
# 당첨되지 않으면 사다리 구도로 흘러 순발률이 절반 남짓이므로, 문턱은
# 그만큼 위로 잡는다(GEN2P 감사로 보정).
BAND_CLIP_P = 0.025
# 최소 밴드 비중(2026-10-05 사람: "지금 필터링기준으로 합성도 바꿔라") —
# 사람 GT 밴드 350개의 최소 면적비 3.67%(p1 4.21%·중앙 8.66%) 이다.
# 2026-09-28 의 줌 하한 복원(0.25)은 '유리' 기준이라 밴드 비중은 프로파일이
# 좁은 장에서 더 내려갔다 — GEN2P 실측: 라벨의 23%가 이 문턱 밑, 9%가 2%
# 밑, 최소 0.66%. 실촬에 없는 스케일을 가르치면 작은 보조텍스트·아이콘을
# 밴드로 발화한다(2026-09-28 오탐 2319·2414 score 0.9 — 당시 기록 '실촬
# 정답 최소 면적비 5.1%', 라벨 346개 기준. 지금 350개로 재니 3.67%).
MIN_BAND_FRAC = 0.0367
# 경쟁 인쇄(2026-10-05 GEN2) — "큰 글씨인데 숫자 아닌 것"의 네거티브.
# gen1_v1 잔여 실패 11장 중 5장이 상자 훔침이었다: 세리프 브랜드 인쇄에
# 상자(1762·1781 — 숫자 97·104 는 또렷했는데)·큰 픽토그램에 상자(1840·2074).
# 숫자급 크기의 비숫자 글리프를 밴드 이웃에 두고 라벨은 숫자줄만 유지해
# '큰 글자 = 밴드' 지름길을 끊는다. generic_v1(기기 일관성 제약이 없는 품,
# 반전률 추출과 같은 규칙)에서만 뽑는다 — 고정 기기에 브랜드 인쇄를
# 렌더마다 랜덤으로 넣으면 기기가 두 물건으로 보인다(레이아웃 고정 원칙).
# green_doctor 는 실물이 화면 상단에 세리프 인쇄를 갖는다(1762·1780·1781
# 근거 — 기기 형질이므로 고정 렌더).
COMP_PRINT_P = 0.45
_COMP_PRINT_H = (0.35, 0.55, 0.8, 1.05)   # 숫자 높이 대비 글자 높이(이산)
_COMP_PRINT_TEXTS = ("GREEN", "GLUCO", "SURE", "NOVA", "CARE", "CHECK",
                     "TOP", "MED", "i-SCAN", "PLUS")


def _sh_poly(poly, ax, thr, side):
    """다각형을 반평면(ax >= thr 또는 ax <= thr)으로 자른다(Sutherland–Hodgman).

    잘림 구도에서 '밴드가 프레임 안에 얼마나 보이는가'를 재는 데 쓴다.
    """
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ka = (a[ax] >= thr) if side > 0 else (a[ax] <= thr)
        kb = (b[ax] >= thr) if side > 0 else (b[ax] <= thr)
        if ka:
            out.append(a)
        if ka != kb:
            t = (thr - a[ax]) / (b[ax] - a[ax])
            out.append(a + t * (b - a))
    return out


def _area(poly):
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i][0], poly[i][1]
        x2, y2 = poly[(i + 1) % len(poly)][0], poly[(i + 1) % len(poly)][1]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def visible_frac(q, w, h):
    """쿼드가 캔버스 안에 남은 면적 비(0~1). 워프 뒤 프레임 절단용."""
    p = [np.asarray(pt, np.float64) for pt in q]
    p = _sh_poly(p, 0, 0.0, +1)
    p = _sh_poly(p, 0, w - 1, -1)
    p = _sh_poly(p, 1, 0.0, +1)
    p = _sh_poly(p, 1, h - 1, -1)
    if len(p) < 3:
        return 0.0
    return _area(p) / max(_area([np.asarray(pt, np.float64) for pt in q]),
                          1e-9)


def sample_wh(rng):
    i = rng.choices(range(len(_BINS)), weights=_WEIGHTS, k=1)[0]
    lo, hi = _BINS[i]
    return rng.uniform(lo, hi)


# 값 분포 — 2026-10-25 사람 결정: 값당 균등(30~599). 구판은 코퍼스 실측
# 분포(2,512행, 2026-09-12, 중앙 121 · 1xx 71%)를 따랐는데, 실기기에서
# 첫 자리 '1' prior 로 붕괴하는 오독(233→1xx)이 보고돼 커버리지 우선으로
# 전환했다. 세그 렌더링은 값과 무관하므로 큰 값 과대표집은 안전하다.
# 상한 599: 대부분 SMBG mg/dL 표시 상한(그 위는 HI 표시로 떨어진다).


def sample_value(rng):
    """값당 균등 30~599 — 각 값이 동일 확률(1xx·2xx·…·5xx 각 17.5%)."""
    return rng.randint(30, 599)


class Placer:
    """배치 충돌 검사 — 텍스트·아이콘·도트줄 전부 사각형으로 검사한다(AC#16).
    경계: 패널 안쪽 사각형. 요소가 패널 안에서 잘리는 일은 배치로 막는다(AC#12).
    프레임(캔버스) 가장자리 클리핑은 이 판에서 만들지 않는다 — 허용이 아니라
    미사용으로 보고한다."""

    def __init__(self, x0, y0, x1, y1):
        self.px0, self.py0, self.px1, self.py1 = x0, y0, x1, y1
        self.rects = []

    def reserve(self, x0, y0, x1, y1, name):
        self.rects.append((x0, y0, x1, y1, name))

    def _fits(self, x0, y0, x1, y1):
        if x0 < self.px0 or y0 < self.py0 or x1 > self.px1 or y1 > self.py1:
            return False
        for a, b, c, d, _ in self.rects:
            if x0 < c and a < x1 and y0 < d and b < y1:
                return False
        return True

    def try_place(self, x0, y0, w, h, name, alternates=()):
        for px, py in ((x0, y0),) + tuple(alternates):
            px, py = int(px), int(py)
            if self._fits(px, py, px + w, py + h):
                self.reserve(px, py, px + w, py + h, name)
                return True
        return False

    # 밴드(숫자 필드) 안에 앉아도 되는 요소 — 실물에서 숫자 옆이 원래 자리다.
    # 아이콘은 여기 없다: green_doctor 의 blood-drop 이 밴드 오른쪽 끝을 7px
    # 파고들어 마지막 자릿수 위에 얹혔다(2026-09-13, n=2600 중 2장).
    BAND_OK = frozenset(("unit", "meal", "arrow"))

    def place_fixed(self, x0, y0, w, h, name, tol=0):
        """기기 고정 레이아웃용. BAND_OK 요소만 밴드 예약을 무시한다.
        tol 은 0 이다 — 하드 검사(_count_overlaps)가 엄밀 겹침을 세므로
        여기서 여유를 두면 배치는 통과하고 검사는 실패한다(같은 세션에서
        glulabel x icon:triangle 3px 겹침이 그렇게 났다)."""
        x0, y0, w, h = int(x0), int(y0), int(w), int(h)
        if x0 < self.px0 or y0 < self.py0 or _x1(x0, w) > self.px1                 or _y1(y0, h) > self.py1:
            return False
        for a, b, c, d, nm in self.rects:
            if nm == "band" and name in self.BAND_OK:
                continue
            if x0 < c - tol and a + tol < x0 + w and y0 < d - tol                     and b + tol < y0 + h:
                return False
        self.reserve(x0, y0, x0 + w, y0 + h, name)
        return True


def _x1(x0, w):
    return x0 + w


def _y1(y0, h):
    return y0 + h


def _lcd_text(img, x, y, text, h, ink, name="", heights=None,
              thick=None, slant=0.0, digit_mask=None, digit_w=None):
    """액정 보조 글자 — **세그먼트 하나뿐이다.**

    2026-09-15 에 도트 매트릭스·인쇄체 두 방식을 만들어 나란히 그려 보였고,
    사람이 실물과 대조한 뒤 정했다: "모든 기기가 seg 다. dot 나 print 없다."
    그래서 방식 선택 노브(profile `aux`)는 도로 걷어냈다 — 아무도 켜지 않을
    스위치를 남기면 같은 혼동이 반복된다(그날 `dot_panel` 이 그랬다).
    바꿀 일이 생기면 그때 다시 만든다.

    (카드 「합성 글리프 네 결함」
    AC#1, 2026-09-13). Hershey 벡터 폰트의 곡선은 세그먼트 LCD 가 낼 수
    없다 — 실사진 722(Gmate)는 값·시간·단위·days 줄이 전부 각진 세그먼트다.
    숫자는 7-세그, 콜론은 사각 점 두 개(synth_lcd.seg_text, 근거 722 '1:27').
    thick·slant 는 큰 숫자의 DSEG 변형(_pick_variant)과 같은 계열 — 한 패널
    안에서 굵기·기울기가 일치한다(사람 리뷰 2026-09-13: 세그먼트도 여러
    종류를 써라). 알파벳 토큰 화이트리스트 assert(AC#14)는 여기서 지킨다.
    heights 를 넘기면 그은 글자 높이를 기록한다(AC#3 크기 종수 검사).
    반환값: 그은 폭 px(배치 예약은 이 값으로)."""
    alpha_ok = LCD_TOKENS | {w for u in LCD_UNITS for w in u.split(" ")
                             if w.isalpha()}
    for w in text.split(" "):
        if w.isalpha() and len(w) >= 2:
            assert w in alpha_ok, f"액정 토큰 위반: {w!r} ({name})"
    if heights is not None:
        heights.add(h)
    return seg_text(img, x, y, text, h, ink, thick=thick, slant=slant,
                    digit_mask=digit_mask, digit_w=digit_w)


def _draw_ghost(img, x, y, dh, w_target, ink, variant, ghost, cache, segs=None):
    """빈 슬롯 잔상 — '8' 전체 획만 옅게. 진한 글리프는 그리지 않는다.
    segs 를 주면 '8' 전체가 아니라 그 세그 부분집합만 그린다(2026-10-06
    오류 분석: 빈 슬롯 잔상이 '8' 이 아니라 2·4 로 읽힌 실오류 #8·#11 —
    잔상은 세그 전체가 아니라 일부만 보인다)."""
    if ghost <= 0:
        return
    g8 = None
    if segs:
        sm = _seg7_masks(variant, dh, w_target, cache)
        parts = [sm[s] for s in segs if s in sm]
        if parts:
            g8 = np.zeros_like(sm.get("8", parts[0]))
            for p in parts:
                g8 |= p
    if g8 is None:
        gkey = (variant, dh, "ghost")
        g8 = cache.get(gkey)
        if g8 is None:
            m8 = _glyph_mask("8", variant, dh)
            if m8 is None:
                return
            w8 = m8.shape[1]
            sx = w_target / max(1, w8)
            gw = max(2, int(round(w8 * sx)))
            if gw != w8:
                m8 = cv2.resize(m8.astype(np.uint8) * 255, (gw, dh),
                                interpolation=cv2.INTER_AREA) > 96
            cache[gkey] = g8 = m8
    gx = x + (w_target - g8.shape[1]) // 2
    region = img[max(0, y):y + dh, max(0, gx):gx + g8.shape[1]]
    blend = region.astype(np.float32) * (1 - ghost) + ink * ghost
    hh = min(region.shape[0], dh)
    ww = min(region.shape[1], g8.shape[1])
    region[:hh, :ww][g8[:hh, :ww]] = blend[:hh, :ww][g8[:hh, :ww]]


# 7-세그 활성 세그 집합(비트 순서 A B C D E F G 와 무관한 문자 이름).
# '7' 읔 두 형태가 있다(2026-10-04 사람 결정 "A+B+C , A+B+C+F") — DSEG
# 원형은 f 까지 켜진 4세그, '7s' 는 f 만 빈다. _on_segs 가 고른다.
_SEG_ON = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
           "5": "afgcd", "6": "afgedc", "7": "abcf", "8": "abcdefg",
           "9": "abcdfg"}


def _on_segs(ch):
    if ch == "7" and _sp.SEVEN_KIND == "7s":
        return "abc"
    return _SEG_ON.get(ch, "")


def _seg7_masks(variant, dh, w_target, glyph_cache):
    """'8' 글리프의 **연결요소 분해**로 7세그 각 획 마스크를 만든다.
    _param_glyph_mask 이 DSEG 래스터를 분해하는 방식과 같다(세그 하나 =
    연결요소 하나). 가로 3개(a·g·d)는 y 중심 순서로, 세로 4개(b·c·f·e)는
    좌우·상하로 분류한다. 글리프를 같은 sx 로 압축해 칸 오른쪽에 정렬하므로
    숫자 간 세그 위치가 맞고, 폰트 변형(굵기·이탤릭·전단)도 자동 일치.
    세그 단위 사건축(2026-10-06 순수 리더 오류 35장 분석)의 기하 원천.

    실측: 압축 리사이즈가 세그 틈을 닫는다 — 자연 종횡비 '8'(무압축)은
    7개로 나오지만 칸 폭으로 압축하는 순간 병합이 시작된다(120px 셀=5개,
    240px 반폭 셀=6개). 그래서 **분해는 자연 종횡비 240px 기준으로 하고**
    세그 마스크를 최종 (dh, w_target) 으로 한 번에 줄인다. 각 세그가 독립
    마스크라 줄여도 다시 병합되지 않고, 작은 크기에서 실제 글리프(병합
    획)와의 경계 차는 호출부가 실제 마스크와의 교집합(kill)/차집합
    (offghost)으로 흡수한다.

    첫 구현은 글리프 대수(f=(4−1)−g 등)로 세웠는데 g=4−1 이 f∪g 라 f 가
    항상 0 이 되는 순환 오류가 있었다 — 자체검증(세그 픽셀수 assert)이
    잡았다. 분해가 7개로 안 나오면 빈 dict: 호출부는 구경로로 그린다."""
    key = ("seg7", variant, dh, w_target)
    hit = glyph_cache.get(key)
    if hit is not None:
        return hit
    ref_h = max(240, dh)
    m8 = _glyph_mask("8", variant, ref_h)
    if m8 is None:
        glyph_cache[key] = {}
        return {}
    cv8 = m8.astype(bool)
    n_, lab_ = cv2.connectedComponents(cv8.astype(np.uint8))
    comps = []
    for i in range(1, n_):
        sel = lab_ == i
        ys, xs = np.nonzero(sel)
        if len(xs) < 8:
            continue
        comps.append((xs.min(), xs.max(), ys.min(), ys.max(), sel))
    if len(comps) != 7:
        glyph_cache[key] = {}
        return {}
    H, W = cv8.shape
    horiz = sorted([c for c in comps if (c[1] - c[0]) > (c[3] - c[2])],
                   key=lambda c: (c[2] + c[3]) / 2)
    vert = [c for c in comps if (c[1] - c[0]) <= (c[3] - c[2])]
    if len(horiz) != 3 or len(vert) != 4:
        glyph_cache[key] = {}
        return {}

    def shrink(sel):
        if sel.shape == (dh, w_target):
            return sel.copy()
        return cv2.resize(sel.astype(np.uint8) * 255, (w_target, dh),
                          interpolation=cv2.INTER_AREA) > 96

    out = {name: shrink(horiz[i][4]) for i, name in enumerate("agd")}
    left = sorted([v for v in vert if (v[0] + v[1]) / 2 < (W - 1) / 2],
                  key=lambda v: (v[2] + v[3]) / 2)
    right = sorted([v for v in vert if (v[0] + v[1]) / 2 >= (W - 1) / 2],
                   key=lambda v: (v[2] + v[3]) / 2)
    if len(left) != 2 or len(right) != 2:
        glyph_cache[key] = {}
        return {}
    out["f"], out["e"] = shrink(left[0][4]), shrink(left[1][4])
    out["b"], out["c"] = shrink(right[0][4]), shrink(right[1][4])
    out["8"] = shrink(cv8)
    glyph_cache[key] = out
    return out


def _paint_stroke_ids(stroke_plane, mask, x, y, base, reg, ch, feat, hh=None, ww=None):
    """배치된 글리프 마스크의 연결요소에 base+1.. ID 를 칠하고 등록한다.
    인증(glyph-mask) 전용 — 픽셀·난수 흐름에 영향 없음."""
    m = mask.astype(np.uint8)
    n_, lab = cv2.connectedComponents(m)
    ids = []
    k = 0
    for i in range(1, n_):
        sel = lab == i
        if sel.sum() < 4:
            continue
        k += 1
        sid = base + k
        h2 = hh if hh is not None else sel.shape[0]
        w2 = ww if ww is not None else sel.shape[1]
        region = stroke_plane[y:y + sel.shape[0], x:x + sel.shape[1]]
        if region.size:
            region[:min(region.shape[0], sel.shape[0]),
                   :min(region.shape[1], sel.shape[1])][
                sel[:region.shape[0], :region.shape[1]]] = sid
        ids.append(sid)
    if reg is not None:
        reg.append(dict(ch=ch, x=int(x), y=int(y), ids=ids,
                        feat=feat if isinstance(feat, dict) else None))


def _draw_digit_uniform(img, x, y, dh, ch, w_target, ink, variant, glyph_cache,
                        plane=None, feat=None, stroke_plane=None,
                        stroke_base=0, stroke_reg=None):
    """숫자 한 자 — DSEG 마스크를 '균일 x-압축' 하나로 세운다(결함 (1)(2) 대응).
    w_target 은 '8' 기준 목록 폭. 같은 패널의 모든 글리프가 같은 sx 를 쓰므로
    상대 폭('1' 이 좁고 '8' 이 넓음)이 보존되고, 글리프는 모두 같은 평면 위에
    있다. plane 을 넘기면 같은 마스크를 자가검사용 평면에도 남긴다(AC#8).

    feat — 세그 단위 사건(2026-10-06 순수 리더 오류 35장 장별 분석 반영).
    None 이면 구경로 그대로. kill/subtle(kind, seg, retain) 은 활성 세그
    하나를 retain 농도로 약하게 그린다(반사줄·그림자가 세그 하나를 국소
    적으로 죽인 실오류 17장). offghost(kind, seg, base, elev) 은 오프 세그
    전체를 base · seg 하나만 elev 로 옅게 얹는다(꺼진 세그가 보여 1→7·
    5→6·0→8 로 읽힌 실오류 11장 — 사람 관찰 2026-10-06: "#22·#23 은 윗가로
    세그먼트가 조금 더 진해서 켜진 세그로 인식", 오프 세그 농도의 위아래
    비대칭). 평면(plane)은 기하를 기록하므로 전체 활성 마스크 그대로 —
    죽은 세그도 자리는 차지한다."""
    key = (variant, dh)
    if key not in glyph_cache:
        glyph_cache[key] = {}
    cache = glyph_cache[key]
    if ch not in cache:
        cache[ch] = _glyph_mask(ch, variant, dh)
    m = cache[ch]
    if m is None:
        return
    if "8" not in cache:
        cache["8"] = _glyph_mask("8", variant, dh)
    m8 = cache["8"]
    sx = w_target / max(1, m8.shape[1])
    w_ch = max(2, int(round(m.shape[1] * sx)))
    # 165차(2026-12-05) — 그리기 영역(슬롯 폭)을 벗어나는 글리프는 **가로 폭만**
    # 맞춘다. 균일 x-압축(sx)은 '8' 기준이라 4·7 처럼 8 보다 넓은 글리프가
    # w_target 을 넘어 왼쪽으로 늘어나 인접 자리 잉크와 겹쳤다(156s25 Bold
    # "114" — 워프 전 자리 교차 310px, 164차에서 겹침은 제거). 그러나 164 는
    # f=w_target/w_ch 통일 축소라 비율 유지 때문에 높이도 같이 줄었다(4:
    # 303→250px — 카드 "숫자 높이를 유지해 합성 자리 겹침을 고치고 학습 노출을
    # 확인한다"). 165 는 높이 dh 와 상하 기준선(마스크 행 [0, dh), dy=0 —
    # 비축소 글리프와 같은 원래 배치)을 유지하고 가로 폭만 w_target 으로
    # 압축한다(INTER_AREA) — 왼쪽 잘라내기가 아니라 전체 획을 보존하는 압축이라
    # 획이 사라지지 않는다. 슬롯 원점(폭==w_target → gx==x)·피치·좁은 1 의
    # 오른쪽 정렬은 그대로다. 렌더·glyph plane·stroke ID 는 아래에서 같은
    # (m, gx, dy) 을 쓴다 — 유효 마스크 위치/기준 하나.
    h_ch = dh
    if w_ch > w_target:
        w_ch = w_target
    if w_ch != m.shape[1] or h_ch != m.shape[0]:
        interp = cv2.INTER_AREA if w_ch < m.shape[1] else cv2.INTER_NEAREST
        m = cv2.resize(m.astype(np.uint8) * 255, (w_ch, h_ch),
                       interpolation=interp) > 96
    if feat is not None:
        segs = _seg7_masks(variant, dh, w_target, glyph_cache)
        seg_m = segs.get(feat.get("seg"))
        if segs and seg_m is not None:
            mcv = np.zeros((dh, w_target), bool)
            ww0 = min(m.shape[1], w_target)
            hh0 = min(m.shape[0], dh)
            # 165차 — 축소 글리프도 높이를 유지해 hh0==dh 다(모든 글리프가 같은
            # 상하 기준선). 배치 식 자체는 불변이다.
            mcv[dh - hh0:, w_target - ww0:] = m[:hh0, :ww0]
            off = segs["8"] & ~mcv
            on = mcv if feat["kind"] == "offghost" else (mcv & ~seg_m)
            region = img[y:y + dh, x:x + w_target]
            hh = min(region.shape[0], dh)
            ww = min(region.shape[1], w_target)
            reg = region[:hh, :ww]
            reg[on[:hh, :ww]] = ink
            if feat["kind"] in ("kill", "subtle"):
                km = (seg_m & mcv)[:hh, :ww]
                if km.any():
                    blend = reg.astype(np.float32) * (1 - feat["retain"]) \
                        + ink * feat["retain"]
                    reg[km] = blend[km]
            else:
                # offghost v2(2026-10-09 사람 정정): 켜진 획은 그대로 완전
                # 잉크 — 꺼진 획들이 **각자 제각각**의 옅은 농도로 보인다.
                # 전체 균일 base + 한 세그 elev 은 실물이 아니었다.
                # seg_alphas = {세그: 개별 농도} — 전부 글씨 농도 못 미침.
                sa = feat.get("seg_alphas")
                if sa:
                    for s_, lv in sa.items():
                        mm = (off & segs[s_])[:hh, :ww]
                        if mm.any():
                            blend = reg.astype(np.float32) * (1 - lv) + ink * lv
                            reg[mm] = blend[mm]
                else:                        # 구형 base/elev — 하위호환
                    for lv, ssel in ((feat.get("base", 0.03), None),
                                     (feat.get("elev", 0.10), feat.get("seg"))):
                        mm = (off if ssel is None
                              else off & segs[ssel])[:hh, :ww]
                        if mm.any():
                            blend = reg.astype(np.float32) * (1 - lv) + ink * lv
                            reg[mm] = blend[mm]
            if plane is not None:
                preg = plane[y:y + dh, x:x + w_target]
                preg[:hh, :ww][mcv[:hh, :ww]] = 255
            if stroke_plane is not None:
                _paint_stroke_ids(stroke_plane, mcv, x, y, stroke_base,
                                  stroke_reg, ch, feat, hh, ww)
            return
        # 세그 분해 실패(폰트 이상 등) — 빈칸보다 구경로가 낫다. 아래로 흘러
        # 간다.
    # 좁은 글리프는 칸 **오른쪽**에 붙는다(2026-09-15). 실물 7-seg 의 '1' 은
    # 세그먼트 b·c — 칸 오른쪽 두 세로획이다. 칸 가운데에 놓으면 실물에 없는
    # 자리에 획이 서고, 끝자리가 1인 값에서 밴드 오른쪽에 없는 여백이 생긴다
    # (실측: 끝자리 1 의 오른쪽 여백 0.232 vs 나머지 0.063~0.094).
    # _glyph_mask 가 잉크 경계로 잘라내므로 폰트의 원래 자리 정보가 사라진다 —
    # 여기서 되살린다.
    gx = x + (w_target - w_ch)
    dy = dh - m.shape[0]          # 165차 — 높이 보존으로 항상 0(상하 기준선 유지).
    region = img[y + dy:y + dh, gx:gx + w_ch]
    hh = min(region.shape[0], m.shape[0])
    ww = min(region.shape[1], m.shape[1])
    region[:hh, :ww][m[:hh, :ww]] = ink
    if plane is not None:
        preg = plane[y + dy:y + dh, gx:gx + w_ch]
        preg[:hh, :ww][m[:hh, :ww]] = 255
    if stroke_plane is not None:
        _paint_stroke_ids(stroke_plane, m, gx, y + dy, stroke_base,
                          stroke_reg, ch, feat, hh, ww)


def _draw_dec_dot(img, x_prev, wt_prev, x_curr, y, dh, ink,
                  plane=None, stroke_plane=None):
    """마지막 두 자리 사이 하단 기준선의 LCD 소수점 도트 — 공통 규약 하나.

    154차(2026-12-05). 153차까지는 이 도트를 호출부 래퍼(common115/116/127/130)
    의 _draw_digit_uniform 훅이 렌더 도중 패치해 그렸다. 그 결함(직접 호출에서
    display_value '10.0' 인데 ID_DEC 픽셀 0 — repro154.json)을 닫으려면 도트의
    결정과 그리기가 공통 진입점 안에 있어야 한다. **그릴지는 display_unit
    결정 하나가 정한다**(호출부가 _render_once 의 숫자 루프에서 _unit_mmol 일
    때만 부른다 — 래퍼가 따로 그리면 두 번 그려진다). 기하는 153차 래퍼 훅과
    문자 단위로 같다(봉인 소수점 장면 재렌더 보존 — verify154 관문): 도트 한
    변 = clamp(간격-2, 4, round(dh*0.11)), 간격 중앙, 숫자 아랫선에 맞춘다.
    좌표는 그린 숫자와 같은 평면이므로 133 체인의 glyph_scale 축은 이 함수를
    감싸 숫자와 같은 성분별 변환을 적용한다(common127 — 새 규약 생산 아님).
    잉크는 값 숫자와 같은 ink, glyph_plane 은 255, stroke_plane 은 ID_DEC(177)
    로 스탬프한다 — 워프·합성·640 투영이 숫자 획과 같은 변환을 통과한다.
    반환: 칠한 상자 (dx0, dy0, dx1, dy1) — 패널 밖 등으로 못 그리면 None."""
    gap_l = x_prev + wt_prev
    gap_r = x_curr
    gap_w = gap_r - gap_l
    dot_s = max(4, min(max(4, gap_w - 2), int(round(dh * 0.11))))
    cx_d = (gap_l + gap_r) // 2
    dx0 = max(0, cx_d - dot_s // 2)
    dx1 = min(img.shape[1], dx0 + dot_s)
    dy1 = min(img.shape[0], y + dh)
    dy0 = max(0, dy1 - dot_s)
    if dx1 <= dx0 or dy1 <= dy0:
        return None
    img[dy0:dy1, dx0:dx1] = ink
    if plane is not None:
        plane[dy0:dy1, dx0:dx1] = 255
    if stroke_plane is not None:
        stroke_plane[dy0:dy1, dx0:dx1] = ID_DEC
    return (int(dx0), int(dy0), int(dx1), int(dy1))


def _dot_time_text(rng, fmt_i=None, fmts=None, widest=False):
    """시간·날짜 줄. 표기 포맷(구분자·12/24시·am 표기)은 기기의 것이라
    fmt_i 로 고정하고, 숫자 내용만 렌더마다 뽑는다(사람 지침 2026-09-13)."""
    pool = fmts or DOT_FMTS
    fmt = pool[rng.randrange(len(pool)) if fmt_i is None else fmt_i % len(pool)]
    if widest:
        # 자리 예약용 — 그 형식이 낼 수 있는 가장 넓은 문자열. 난수를 쓰지
        # 않는다(예약이 렌더마다 흔들리면 예약하는 의미가 없다).
        return fmt.format(h02="88", m02="88", M="12", M02="12",
                          d="31", d02="31", am="pm", AM="PM")
    return fmt.format(h02=f"{rng.randint(0, 12):02d}",
                      m02=f"{rng.randint(0, 59):02d}",
                      M=f"{rng.randint(1, 12)}", M02=f"{rng.randint(1, 12):02d}",
                      d=f"{rng.randint(1, 31)}", d02=f"{rng.randint(1, 31):02d}",
                      # 전역 random 이 아니라 넘겨받은 rng 여야 한다 —
                      # 구판은 여기서만 모듈 전역 난수를 써서 같은 시드로도
                      # 프로세스마다 am/pm 이 달라졌다(재현성 구멍, 2026-09-13
                      # 전수 검토). 렌더러 비결정성 카드의 한 갈래다.
                      am=rng.choice(["am", "pm"]),
                      AM=rng.choice(["AM", "PM"]))


# 손목 비틀림(면내 회전)의 한계각. 사람이 정한다 — 실사진에서 재지 않는다
# ([[no-real-photo-ruler-for-synth]]). 2026-09-15: 1.5 -> 15.
CAM_ROLL_MAX = 25.0
# 좌우·상하로 비스듬한 정도(도). 손으로 든 폰이라 이 폭은 설계값이다 —
# 실사진에는 기울기 정답이 없어 채점할 수 없다(band_det_tilt_real.py 머리말:
# 사람 라벨도 검출기 출력도 전 장이 0.00° 축정렬이다).
CAM_YAW_MAX = 20.0
CAM_PITCH_MAX = 20.0
CAM_POSE_P = 0.92          # 이 확률로 포즈를 준다. 나머지는 정면 촬영이다.

# 촬영 배율 — **얼마나 물러나 찍었는가**. 1.0 이 '유리가 캔버스를 꽉 채움'이고
# 작을수록 멀다. 2026-09-17 까지 이 값은 난수가 아니라 쿼드가 캔버스를 넘칠
# 때만 내려가는 사다리였다. 기본이 1.0 이라 피사체 크기가 사실상 고정이었다.
# 사람 지적: "확대축소도 필요할거같더라".
#
# ── 정정 (2026-09-17, 사람이 잡았다) ───────────────────────────────────
# 처음 이 값을 (0.42, 1.0) 으로 고른 근거는 **Roboflow 데이터셋**이었다.
# Roboflow 는 CC BY 4.0 귀속 의무 때문에 이 계열에서 **배제하기로 한 결정이
# 이미 있었다**(docs/LICENSES.md §1.1 · memory/detector-starts-from-coco-not-gmscreen).
# 배제한 데이터셋이 생성기 설계값으로 되돌아온 셈이라 근거로 쓸 수 없다.
# 사람: "roboflow 데이터셋은 배제하기로했다 맞지?"
#
# 우리 코퍼스로 다시 잰 값(measure_panel_stats.py band-frame, n=271 —
# 사람 밴드 라벨 + LCD 쿼드가 있고 사람 제외 선언에 없는 장, 즉 검출기를
# 채점하는 바로 그 장들). 사진은 **전체 혈당기 사진**이다:
#
#     밴드 상자가 프레임에서 (선형)   p10    중앙    p90    퍼짐
#       실촬 밴드/사진                0.242  0.305  0.409  1.69배
#       합성 밴드/캔버스 (세트 S)      0.287  0.427  0.544  1.90배
#       (참고) 실촬 LCD/사진          0.393  0.490  0.619
#
# 퍼짐은 합성이 이미 더 넓다. 어긋난 것은 **중심**이다 — 합성이 0.427 을
# 배우는데 실촬에서 그 크기인 것은 밴드(0.305)가 아니라 LCD(0.490)다.
# 실제로 전체 사진에 검출기를 돌리면 예측 상자의 94.9%가 LCD 안에 들지만
# 넓이가 정답 밴드의 1.7배다 — 밴드가 아니라 화면을 문다.
#
# **2026-09-17 사람이 선언했다**: "회전과 확대를 매우다양하게 만들자" →
# (0.25, 1.0). 위 표는 선언에 필요했던 재료이지 자동 조정의 입력이 아니다
# (antipatterns/no-real-photo-ruler-for-synth). 값을 바꾸는 사람은 여기에
# **누가 언제 정했는지**를 함께 적을 것. 정본은 docs/SPEC.md §9.3.
#
# 그리고 배율만 내리는 것으로는 부족하다는 점을 같이 볼 것: 지금 물러난
# 자리는 단색 판(bg_col)이 채운다. 실사진의 그 자리에는 혈당기 몸체·손·
# 책상이 있다. 1단 구조(전체 사진 -> 밴드)로 간다면 생성기가 그것을 그려야 한다.
# 2026-09-20 사람 선언: "합성기 수정해.. 모든문제는 합성기수정으로 잡힌다.
# 그리고 혈당기위치를 좀더 가장자리에 있는 이미지도 많이 추가하자"
#
# 하한을 0.25 -> 0.10 으로 내린다. 0.25 로는 **실촬 크기에 닿지 않는다**:
#   밴드 높이 / 긴 변   합성 중앙 0.484 · 실촬 중앙 0.118 · 실촬 p10 0.081
#   배율 0.25 에서 합성이 닿는 최소가 약 0.195 라 실촬 중앙에도 못 미친다.
# 근거는 diag_center_gap.py · BAND_EXP_PLAN §19.3·§21.
#
# **증강으로 줄이는 것과 다르다.** 증강은 이미 그려진 896 그림을 또 줄여
# 획을 뭉갠다(0.20 배면 179px). 여기서는 포즈 단계에서 작게 앉히므로
# 획이 원래 해상도에서 출발한다. 배율 하한을 증강으로 내린 실험은 단조롭게
# 나빠졌다(§20.1) — 같은 '작음'이 아니라는 뜻이다.
# 2026-09-28 0.10 복원 — 하한 0.10 이 TF 에 화면 0.2~3%짜리 초원경 밴드
# 라벨 673장을 만들었고(실촬 정답 최소 면적비 5.1%), 모델이 이를 배워
# 클로즈업 사진의 작은 보조텍스트(화면 0.66%)를 score 0.9 로 밴드로
# 오탐했다(2319·2414, doc/raw/2026-09-28.md). 실촬에 없는 스케일을
# 가르치지 않는다 — 2026-09-17 값으로 되돌린다.
CAM_ZOOM_RANGE = (0.55, 1.0)  # 사람 지시 2026-11-17 "기기크기를 늘려라" —
                               # 원경 사진은 숫자·CODE 다 안 보여 학습 무의미.
                               # 실촬도 기기가 화면의 절반 이상을 차지한다.
# 구도 축의 목표 분포(2026-09-21 카드 B4 가 이 상수들의 근거로 명시):
# 로보플로우 dev 586 의 READING 구도(classify_rf_miss.py — B1 완전 미검출
# 3분할 보고서와 같은 자) area_frac p10 0.0103 / 중앙 0.0266 / p90 0.0527.
# zoom 하한 0.10 은 이 분포의 작은 쪽(조연 구도)을 덮기 위해 09-20 에 사람이
# 선언한 값이다 — 완전 미검출 12장 중 과반이 면적 하위 10% 조연 세션이었다.

# 물러나 찍었을 때 피사체를 **화면 가운데에만 두지 않는다.** 남는 여백의
# 최대 몇 할까지 밀어낼 수 있는가. 0 이면 구판(항상 중앙)이다.
#
# 왜: _zoom_mat 이 캔버스 중심 기준으로 축소해서, 배율을 낮춰도 기기는 늘
# 한가운데 앉았다. 실촬은 그렇지 않다 — 밴드 중심의 화면중앙 거리가
# 학습 코퍼스 중앙 0.058 대 실촬 0.105 이고, 세로 산포는 0.031 대 0.091 로
# 세 배다(diag_center_gap.py).
#
# 여백 비율로 정의하므로 **상자가 화면 밖으로 나가지 않는다** — 1.0 미만이면
# 피사체는 항상 캔버스 안이다.
CAM_OFFCENTER = 0.75           # 2026-09-20 사람 선언

# ── 절차적 배경 (2026-09-19 사람 결정, SPEC §9.7.2) ──────────────────────
#
# 기기 바깥을 단색 판 대신 **방해 구조가 있는 배경**으로 채운다.
#
# 왜: 배경 개입 실험에서, 배율을 고정하고 기기 상자 바깥만 단색으로 덮으면
# 예측이 기기 안에 드는 비율이 9.4% -> 63.2% 로 올랐다. 같은 자리에 같은
# 사각 경계를 두고 **내용만 진짜 배경으로** 바꾸면 기준선 수준(10~14%,
# 4회 제비뽑기)이다. 경계가 아니라 내용이다. 모델은 "프레임의 여러 사각형
# 중 어느 것인가"를 배운 적이 없다 — 학습에 경쟁 사각형이 없었기 때문이다.
#
# **사실적인 장면을 만들지 않는다.** 목표는 책상·천·손의 재현이 아니라,
# 검출기가 표적을 고를 때 실제로 경쟁하는 **구조의 집합**이다(도메인 랜덤화).
# 사실성을 올리는 것은 끝이 없고 이 실험이 재려는 것도 아니다.
#
# 넣는 것:
#   - 여러 공간 크기의 밝기 변화 (다중 옥타브 저주파 장)
#   - 방향성 결 (줄무늬·격자·섬유)
#   - 물체 같은 큰 경계 (회전 사각형·둥근 사각형·타원·굵은 선), **기기나
#     LCD 와 크기가 비슷한 것 포함**
#   - 표적과 특징을 공유하는 방해물 (어두운 테두리 안의 밝은 면, 평행선,
#     분절된 획)
# 안 넣는 것:
#   - **읽히는 7세그먼트 숫자.** 무라벨 정답이 하나 더 생기면 "이미지당 객체
#     1개"가 깨진다. 분절된 획은 글자가 아닌 추상 형태로만 그린다.
#   - 백색잡음만으로 때우기. 실제 배경의 큰 경계·반복 구조와 다르고 416 으로
#     줄이는 과정에서 평균화된다.
#
# 난수: **기기 렌더와 분리된 _brng 만** 쓴다. 여기서 rng 나 _orng 를 소비하면
# 같은 시드에서 기기·자세·값이 달라져 "배경만 바꾼 비교"가 아니게 된다.
PROCEDURAL_BG = False          # generate() 가 세운다. 기본은 구판(단색).
BG_FLAT_P = 0.15               # 이 확률로는 예전처럼 단색만 둔다

# 방해물(디스트랙터) 레이어 — 거절 학습 음성 장면(2026-11-15). 기본 꺼짐:
# generate_scene_groups() 만 켠다. 꺼진 상태의 출력은 기존 코퍼스와
# 픽셀 일치여야 한다(카드 「합성기 음성 장면 렌더」 AC#4).
DISTRACT_LAYER = False
DISTRACT_FAMILY = None         # 이 장면의 계열. None = 단색 대조군(그리지 않음)
PROFILED_SCENES = ("profile_device", "lcd_photo")


def casing_ids_for_scene(scene):
    from profile_meter_scene import CASINGS, LCD_PHOTO_PROFILES

    return LCD_PHOTO_PROFILES if scene == "lcd_photo" else tuple(CASINGS)


def _bg_field(W, H, brng, base):
    """다중 옥타브 저주파 밝기 장. 작은 난수판을 키워서 만든다."""
    out = np.full((H, W), float(base), np.float32)
    for cells, amp in ((2, 0.55), (4, 0.30), (8, 0.18), (16, 0.10)):
        if brng.random() < 0.25:
            continue
        n = np.asarray([[brng.uniform(-1, 1) for _ in range(cells)]
                        for _ in range(cells)], np.float32)
        big = cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)
        out += big * (amp * brng.uniform(20, 70))
    return out


def _bg_grain(f, W, H, brng):
    """방향성 결 — 줄무늬·격자. 천·나무·타일이 남기는 반복 구조."""
    if brng.random() < 0.45:
        return f
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for _ in range(1 if brng.random() < 0.7 else 2):
        ang = brng.uniform(0, np.pi)
        period = brng.uniform(0.01, 0.12) * min(W, H)
        amp = brng.uniform(4, 22)
        proj = xx * np.cos(ang) + yy * np.sin(ang)
        f = f + amp * np.sin(2 * np.pi * proj / max(2.0, period))
    return f


def _bg_shapes(f, W, H, brng, base):
    """물체 같은 큰 경계와 방해물.

    크기를 **기기·LCD 대역까지** 키운다. 작은 얼룩만 뿌리면 '프레임에서 가장
    큰 사각 구조는 여전히 기기 하나'라 경쟁이 생기지 않는다.
    """
    S = min(W, H)
    img = f
    for _ in range(brng.randrange(0, 9)):
        kind = brng.choice(("rect", "round", "ellipse", "line", "framed",
                            "parallel", "dashes"))
        col = float(base) + brng.uniform(-80, 80)
        w = int(S * brng.uniform(0.10, 0.80))
        h = int(S * brng.uniform(0.10, 0.80))
        cx = brng.randrange(0, W)
        cy = brng.randrange(0, H)
        ang = brng.uniform(0, 180)
        lay = np.zeros((H, W), np.float32)
        msk = np.zeros((H, W), np.uint8)
        if kind in ("rect", "round", "framed"):
            box = cv2.boxPoints(((cx, cy), (w, h), ang)).astype(np.int32)
            cv2.fillConvexPoly(msk, box, 255)
            if kind == "framed":
                # 어두운 테두리 안의 밝은 면 — LCD 와 특징을 공유하는 방해물.
                inner = cv2.boxPoints(((cx, cy), (w * 0.82, h * 0.72), ang))
                mi = np.zeros((H, W), np.uint8)
                cv2.fillConvexPoly(mi, inner.astype(np.int32), 255)
                lay[msk > 0] = float(base) - brng.uniform(25, 70)
                lay[mi > 0] = float(base) + brng.uniform(25, 80)
                msk = np.maximum(msk, mi)
            else:
                lay[msk > 0] = col
        elif kind == "ellipse":
            cv2.ellipse(msk, (cx, cy), (max(2, w // 2), max(2, h // 2)),
                        ang, 0, 360, 255, -1)
            lay[msk > 0] = col
        elif kind == "line":
            t = max(2, int(S * brng.uniform(0.005, 0.06)))
            dx = int(np.cos(np.radians(ang)) * S)
            dy = int(np.sin(np.radians(ang)) * S)
            cv2.line(msk, (cx - dx, cy - dy), (cx + dx, cy + dy), 255, t)
            lay[msk > 0] = col
        elif kind == "parallel":
            t = max(1, int(S * brng.uniform(0.004, 0.02)))
            gap = t * brng.randrange(2, 6)
            dx = int(np.cos(np.radians(ang)) * S)
            dy = int(np.sin(np.radians(ang)) * S)
            nx = -np.sin(np.radians(ang))
            ny = np.cos(np.radians(ang))
            for k in range(brng.randrange(3, 8)):
                ox, oy = int(nx * gap * k), int(ny * gap * k)
                cv2.line(msk, (cx - dx + ox, cy - dy + oy),
                         (cx + dx + ox, cy + dy + oy), 255, t)
            lay[msk > 0] = col
        else:   # dashes — 분절된 획. **글자를 만들지 않는다**(추상 형태만)
            t = max(2, int(S * brng.uniform(0.008, 0.03)))
            seg = int(S * brng.uniform(0.03, 0.10))
            for k in range(brng.randrange(3, 9)):
                x0 = cx + int(k * seg * 1.7 * np.cos(np.radians(ang)))
                y0 = cy + int(k * seg * 1.7 * np.sin(np.radians(ang)))
                cv2.line(msk, (x0, y0),
                         (x0 + int(seg * np.cos(np.radians(ang + 90))),
                          y0 + int(seg * np.sin(np.radians(ang + 90)))),
                         255, t)
            lay[msk > 0] = col
        a = (msk > 0).astype(np.float32)
        if brng.random() < 0.5:                       # 초점 밖 물체
            k = 2 * brng.randrange(1, 6) + 1
            a = cv2.GaussianBlur(a, (k, k), 0)
            lay = cv2.GaussianBlur(lay, (k, k), 0)
        alpha = a * brng.uniform(0.45, 1.0)           # 반투명·그림자
        img = img * (1 - alpha) + lay * alpha
    return img


def procedural_bg(W, H, brng, base):
    """기기 바깥을 채울 배경 한 장. **brng 만 소비한다.**"""
    if brng.random() < BG_FLAT_P:
        # 구판 분포도 일부 남긴다 — 단색 배경이 사라지면 그것대로 편향이다.
        return np.full((H, W), float(base), np.float32)
    f = _bg_field(W, H, brng, base)
    f = _bg_grain(f, W, H, brng)
    f = _bg_shapes(f, W, H, brng, base)
    k = 2 * brng.randrange(0, 3) + 1
    if k > 1:
        f = cv2.GaussianBlur(f, (k, k), 0)
    return f


# ── 반사 유형 (카드 「합성 국소 광원 — 전역 그라데이션을 반사 패치로」 AC#3) ──
#
# 실사진에서 관찰한 세 유형이다. 근거 id 는 화면 크롭을 눈으로 보고 고른 것이고,
# 고르는 자는 survey_real_glare.py(밝은 영역 최대 내접 반지름)가 순위만 매겼다 —
# 유형 판정은 자가 하지 않는다.
#
#   streak   가늘고 긴 띠. 형광등·창틀 모서리가 유리에 길게 늘어붙는다.
#            근거: glucose_batch2/2515 (왼쪽 가장자리 세로 띠)
#                  glucose_batch1/2299 (좌상단 대각 띠)
#   specular 뭉툭한 타원 얼룩. 점광원이 유리에서 퍼진 것.
#            근거: glucose_batch1/694 (상단 중앙 얼룩)
#                  glucose_batch1/822 (상단에서 번진 얼룩)
#   window   윤곽이 있는 사각 반사. 어두운 광택 화면이 주변을 **상으로** 비춘다.
#            매끄러운 그라데이션이 아니라 모서리가 보인다.
#            근거: glucose_batch2/2623 (좌하단 구조 있는 반사)
#                  glucose_batch1/2338 (어두운 화면에 비친 실루엣)
#
# 비율과 크기는 **사람이 정한 값이다.** 실사진에 자를 대지 않는다
# ([[no-real-photo-ruler-for-synth]]) — 합성이 기준을 정하고 실사진은 눈으로만
# 본다. 실사진 상위 30장에서 윤곽 있는 반사가 가장 흔해 보였지만, 그 인상으로
# 비율을 못박지 않고 세 유형을 고르게 섞는 쪽을 택했다.
REFLECT_KINDS = ("specular", "streak", "window")
REFLECT_WEIGHTS = (0.45, 0.30, 0.25)

# 반사가 이 알파 이상으로 덮은 화소를 "가렸다" 로 센다. 숫자 필드 기준 비율이
# 매니페스트의 glare_cover 이고 AC#1 이 그 값으로 판정된다.
GLARE_COVER_ALPHA = 0.15


def _reflection_mask(W, H, kind, orng):
    """(마스크 0~1, 알파) — 알파는 부르는 쪽에서 곱한다.

    셋 다 **국소**다. 1판의 전폭 강선도, 2판의 넓은 쐐기도 아니다 — 반장축
    0.38W 는 패널 폭의 76%를 덮어 패치가 아니라 도포였다(2026-09-12).
    """
    msk = np.zeros((H, W), np.float32)
    if kind == "wrinkle":
        # 주름진 투명 플라스틱(스트립 봉투·튜브)이 유리 위에 놓여 빛을
        # 흩뿌린 흔적. 저주파 노이즈 장을 문턍화해 불규칙 밝은 패치를 만든다
        # — 매끈한 타원(specular)과 달리 가장자리가 찢어지고 숫자를 가로질러
        # 번진다. 밝기는 반사라기보다 굴절 조명에 가깝다(국소 증감).
        rngw = np.random.default_rng(int(orng.getrandbits(63)))
        f = rngw.normal(0, 1, (max(8, H // 28), max(8, W // 28)))
        f = cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC)
        k = 2 * 9 + 1
        f = cv2.GaussianBlur(f, (k, k), 0)
        f = (f - f.min()) / max(1e-9, f.max() - f.min())
        thr = float(orng.uniform(0.62, 0.74))     # 패치 커버리지 조절
        msk = np.clip((f - thr) / max(1e-9, 1 - thr), 0, 1).astype(np.float32)
        alpha = float(orng.uniform(0.35, 0.7))
        return msk, alpha
    if kind == "streak":
        # 가늘고 긴 띠. 길이는 넉넉히 주되 두께를 묶는다 — 띠가 숫자를
        # 가로지르더라도 두께가 얇으면 획 하나만 지난다.
        cx, cy = orng.uniform(0, W), orng.uniform(0, H)
        length = orng.uniform(0.25, 0.55) * float(np.hypot(W, H))
        thick = orng.uniform(0.010, 0.035) * H
        cv2.ellipse(msk, (int(cx), int(cy)),
                    (int(length / 2), max(1, int(thick))),
                    orng.uniform(0, 180), 0, 360, 1, -1)
        blur, alpha = 0.03, orng.uniform(0.10, 0.26)
    elif kind == "window":
        # 윤곽이 있는 사각 반사. 창살(mullion)을 한 줄 넣어 매끄러운
        # 그라데이션과 구별되게 한다 — 그게 이 유형의 표식이다.
        rw = orng.uniform(0.12, 0.32) * W
        rh = orng.uniform(0.10, 0.26) * H
        cx = orng.uniform(rw * 0.5, W - rw * 0.5)
        cy = orng.uniform(rh * 0.5, H - rh * 0.5)
        ang = orng.uniform(-30, 30)
        box = cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.int32)
        cv2.fillConvexPoly(msk, box, 1.0)
        if orng.random() < 0.7:                     # 창살 한 줄
            bar = cv2.boxPoints(((cx, cy), (rw, max(2.0, rh * 0.06)), ang))
            cv2.fillConvexPoly(msk, bar.astype(np.int32), 0.0)
        blur, alpha = 0.012, orng.uniform(0.10, 0.24)
    else:                                            # specular
        # 뭉툭한 타원. 기존 동작을 유지한다 — 가장자리에 붙인다.
        edge = orng.randrange(4)
        if edge == 0:
            cx, cy = orng.uniform(0, W), orng.uniform(0, H * 0.2)
        elif edge == 1:
            cx, cy = orng.uniform(0, W), orng.uniform(H * 0.8, H)
        elif edge == 2:
            cx, cy = orng.uniform(0, W * 0.2), orng.uniform(0, H)
        else:
            cx, cy = orng.uniform(W * 0.8, W), orng.uniform(0, H)
        cv2.ellipse(msk, (int(cx), int(cy)),
                    (int(orng.uniform(0.05, 0.20) * W),
                     int(orng.uniform(0.04, 0.15) * H)),
                    orng.uniform(0, 180), 0, 360, 1, -1)
        blur, alpha = 0.04, orng.uniform(0.08, 0.22)

    k = int(max(W, H) * blur) | 1
    if k >= 3:
        msk = cv2.GaussianBlur(msk, (k, k), 0)
    return msk, alpha


# ── LCD 유리 반사층(157차 2026-12-05 — 카드 「LCD 유리 위의 투명 반사를 합성기에서
#    분리해 구현한다」) ──
# 레거시 대각선 반사(156차 AC#1 이 고정한 synth_lcd.add_shadow_streak 밝은 극성 분기)를
# **대체**하는 층 하나. 구조는 156 봉인 실측(정문 _diag/glass_reflect_polarity156_20261205,
# 819 실측 probe156_reflection)에서 온다: 밝은 경계선(주 선 taper+보조 띠 페이드)과
# 그 아래 어두운 물체 반사(D(u)·W(v) 엔벨로프). 156 에 없던 물체 국소 윤곽(819 유리
# 안 사각 테두리)을 SDF 경계선으로 더한다.
#
# 156 과의 의도적 차이 하나 — **반사 아래 획을 마스크로 보존하지 않는다.** 156 은 표시
# 잉크에서 감쇠를 K_SIL_STROKE 로 줄여 획을 살렸지만, 이 층은 표시와 반사를 합성한
# 결과 그대로 둔다(카드 AC#2 "반사 아래 획은 숫자 마스크로 밝기를 복원하거나 뚫어서
# 보존하지 말 것"). 마스크는 지지영역 측정에만 쓴다.
#
# 좌표 규약(156 규약 ④ 계승): 세로 거리·두께 = 유리 높이 분수(hf), 가로 위치·길이 =
# 유리 폭 분수. 층은 **워프 전 유리면 좌표**에서 만들고 밴드·글리프와 같은 카메라
# 워프를 통과한다 — 반사가 숫자와 한 원좌표계에 묶인다([[unnamed-coordinate-frame]]).
GLASS_LINE_REL_Y = 0.825        # 주 선 세로 위치 — 밴드 AABB 높이 비율(156 LINE_REL_Y)
GLASS_LINE_SPAN = 0.90          # 주 선 가로 길이 — 유리 폭 비율(156 LINE_SPAN_FRAC)
GLASS_MAIN_FWHM_HF = 0.010089   # 주 선 FWHM, hf — 156 (819 18px/1784)
GLASS_AUX_FWHM_HF = 0.007847    # 보조 띠 FWHM, hf — 156 (819 14px/1784)
GLASS_AUX_GAP_HF = 0.010652     # 보조 띠 중심 간격(주 중심 위), hf — 156 (819 19px/1784)
GLASS_LINE_OVER_BRIGHT = 1.10   # 주 선 목표 = 유리 창 밝은 성분 중앙값×1.10 — 156 LINE_OVER_INK
GLASS_TAPER_R = 0.7854          # 주 선 우측 taper 비 — 156 (819 185.2/235.75)
GLASS_AUX_OVER_BRIGHT = 0.95    # 보조 띠 목표 비 — 156 AUX_OVER_INK
GLASS_AUX_FADE_U = (0.55, 0.71) # 보조 띠 진폭 페이드 구간 — 156 (819 소멸)
GLASS_SIL_TOP_GAP = (0.030830, 0.057736, 0.11, 0.89)  # 물체 상단 간격 hf @u0.11/u0.89·구간 — 156
GLASS_SIL_BOTTOM_V = 0.91345    # 물체 반사 하단 v — 156 (819 2492−862)/1784
GLASS_SIL_RAMP_HF = 0.016819    # 물체 반사 상하단 완만부, hf — 156 (819 30px/1784)
GLASS_SIL_DARK_KNOTS = [[0.023, 0.511], [0.195, 0.616], [0.366, 0.619],
                        [0.538, 0.676], [0.881, 0.425], [0.95, 0.40]]  # 어두움 D(u) — 156 봉인
GLASS_STROKE_WIN_HF = 0.0336    # 밝은 성분 측정 창(선 중심 ±, hf) — 156 STROKE_REF_WIN_HF
# 물체 국소 윤곽 — 819 참조 눈견 구조 선언(측정값 아니다 — 카드 "실제 819 는 비교판
# 참고용만". 157 봉인 문서에 구조 선언으로 명시한다).
GLASS_OBJ_U0 = 0.02             # 물체 왼쪽 모서리(유리 폭 분수) — 819 유리 왼 가장자리 안쪽
GLASS_OBJ_U1 = 0.62             # 물체 오른쪽 모서리 — 819 반사 물체 테두리 위치(참고)
GLASS_OBJ_CORNER_R_HF = 0.055   # 상단 둥근 모서리 반경, hf — 819 둥근 상단 모서리(참고)
GLASS_OBJ_EDGE_SIG_HF = 0.006   # 윤곽선 두께(가우시안 σ, hf)
GLASS_OBJ_DARK = 10.0           # 반사된 물체 내부 목표 밝기(sRGB) — 검은 판이 아니다(같은 폭 검은 띠 금지)
GLASS_OBJ_EDGE_LIFT = 40.0      # 윤곽선 들어올림(sRGB) — 어두운 물체의 밝은 테두리


def _lcd_glass_reflect_layer(pre, glass_rect, band_quad, seeded=None):
    """유리면 좌표(워프 전 축정렬 유리 사각)에서 LCD 유리 반사층 필드를 만든다.

    난수 0 — 전부 봉인 상수와 pre 영상의 결정적 측정만으로 계산한다. A/B 두 팔이
    같은 기저에서 유리층만 갈리려면 층이 난수 흐름을 건드려서는 안 된다.
    반환 dict(f_main, G_main, f_aux, rho, R_obj, sup, bright_ref, G_L, G_R, G_aux,
              v_line, sig_main, sig_aux, gap_aux) 또는 dict(fail=...).
    합성(워프 뒤 순서 — 156 COMPOSITE_ORDER 계승):
      ① 주 선  f←f+f_main·(G_main(u)−f)   ② 보조 띠 f←f+f_aux·(G_aux−f)
      ③ 물체   f←f·(1−rho)+R_obj·rho     — 획 보존 인수 없음(자연 합성).

    seeded(166차, 2026-12-05) — None 이면 157 기본 변형(밴드 유도) 그대로다. dict 를
    넘기면 반사선 위치(v_line)·폭(fwhm_main_hf·fwhm_aux_hf)·세기(over_bright)와 반사
    물체 위치(obj_u0·obj_u1)를 **인자 값**(호출부가 전용 시드 분포에서 뽑아 봉인 전달)
    으로 쓰고, 세기 앵커 bright_ref 는 밴드가 아니라 **유리 사각 자신**의 창(선 위치 ±
    GLASS_STROKE_WIN_HF·gh × 유리 전 폭) 오츠로 잰다. 형태 상수(taper 0.7854·aux 비율
    0.95·페이드·실루엣·갭)는 157 봉인값 승계다. band_quad 는 seeded 경로에서
    위치·세기에 쓰지 않는다.
    """
    H, W = pre.shape[:2]
    gx0, gy0, gx1, gy1 = float(glass_rect[0]), float(glass_rect[1]), float(glass_rect[2]), float(glass_rect[3])
    gw, gh = gx1 - gx0, gy1 - gy0
    if gw < 40 or gh < 40:
        return dict(fail="glass_too_small")
    qb = band_quad
    bx0, by0 = float(qb[:, 0].min()), float(qb[:, 1].min())
    bx1, by1 = float(qb[:, 0].max()), float(qb[:, 1].max())
    if seeded is not None:
        # 166차 시드 경로 — 위치·폭·세기·물체 위치는 전부 인자(전용 시드가 정함),
        # 세기 앵커는 유리 사각 창 오츠. 밴드 quad 는 쓰지 않는다.
        v_line_f = float(seeded["v_line"])
        if not (0.0 < v_line_f < 1.0):
            return dict(fail="seeded_v_line_range")
        Py = gy0 + v_line_f * gh
        r0 = int(max(0.0, Py - GLASS_STROKE_WIN_HF * gh))
        r1 = int(min(float(H), Py + GLASS_STROKE_WIN_HF * gh))
        c0 = int(max(0.0, gx0))
        c1 = int(min(float(W), gx1))
        win = pre[r0:max(r1, r0 + 1), c0:max(c1, c0 + 1)]
        if win.size < 50:
            return dict(fail="stroke_window_empty")
        thr, _ = cv2.threshold(win, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright = win >= thr
        dark = ~bright
        if bright.sum() < 50 or dark.sum() < 50:
            return dict(fail="otsu_degenerate")
        med_bright = float(np.median(win[bright]))
        med_dark = float(np.median(win[dark]))
        bright_ref = max(med_bright, med_dark)
        G_L = min(255.0, round(float(seeded["over_bright"]) * bright_ref))
        G_R = min(255.0, round(GLASS_TAPER_R * G_L))
        G_aux = min(255.0, round(GLASS_AUX_OVER_BRIGHT * bright_ref))
        sig_main = (float(seeded["fwhm_main_hf"]) * gh) / 2.3548
        sig_aux = (float(seeded["fwhm_aux_hf"]) * gh) / 2.3548
    else:
        if by1 - by0 < 8:
            return dict(fail="band_too_small")
        # 밝은 성분 중앙값 — 선 중심 ±GLASS_STROKE_WIN_HF·gh 창 × 밴드 사각 내 오츠
        # 밝은 클래스. 156 은 봉인 획 마스크 중앙값(140)을 썼는데 그 마스크는 여기
        # 없으므로 같은 창에서 오츠로 성분을 가른다(봉인 창 너비는 같다).
        Py = by0 + GLASS_LINE_REL_Y * (by1 - by0)
        r0 = int(max(0.0, Py - GLASS_STROKE_WIN_HF * gh))
        r1 = int(min(float(H), Py + GLASS_STROKE_WIN_HF * gh))
        c0 = int(max(0.0, bx0))
        c1 = int(min(float(W), bx1))
        win = pre[r0:max(r1, r0 + 1), c0:max(c1, c0 + 1)]
        if win.size < 50:
            return dict(fail="stroke_window_empty")
        thr, _ = cv2.threshold(win, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright = win >= thr
        dark = ~bright
        if bright.sum() < 50 or dark.sum() < 50:
            return dict(fail="otsu_degenerate")
        med_bright = float(np.median(win[bright]))
        med_dark = float(np.median(win[dark]))
        bright_ref = max(med_bright, med_dark)
        G_L = min(255.0, round(GLASS_LINE_OVER_BRIGHT * bright_ref))
        G_R = min(255.0, round(GLASS_TAPER_R * G_L))
        G_aux = min(255.0, round(GLASS_AUX_OVER_BRIGHT * bright_ref))

        sig_main = (GLASS_MAIN_FWHM_HF * gh) / 2.3548
        sig_aux = (GLASS_AUX_FWHM_HF * gh) / 2.3548
    gap_aux = GLASS_AUX_GAP_HF * gh
    v_line = (Py - gy0) / gh
    span_half = GLASS_LINE_SPAN / 2.0

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    in_glass = ((xx >= gx0) & (xx < gx1) & (yy >= gy0) & (yy < gy1)).astype(np.float32)
    uu = (xx - gx0) / gw
    vv = (yy - gy0) / gh
    dy = yy - Py
    in_span = (np.abs(uu - 0.5) <= span_half).astype(np.float32)
    f_main = np.exp(-0.5 * (dy / sig_main) ** 2) * in_span * in_glass
    f_aux = (np.exp(-0.5 * ((dy + gap_aux) / sig_aux) ** 2) * in_span * in_glass)
    fade_t = np.clip((GLASS_AUX_FADE_U[1] - uu) / (GLASS_AUX_FADE_U[1] - GLASS_AUX_FADE_U[0]),
                     0.0, 1.0)
    fade_t[uu <= GLASS_AUX_FADE_U[0]] = 1.0
    f_aux *= fade_t
    # 주 선 taper 목표 장(u 0.05→0.95 선형, 밖 클램프 — 156 규약)
    tt = np.clip((uu - (0.5 - span_half)) / GLASS_LINE_SPAN, 0.0, 1.0)
    G_main = (G_L + (G_R - G_L) * tt).astype(np.float32)
    # 물체 반사 — 상단 간격 u별 · 하단 0.91345 · 완만부(156)
    g011, g089, tu0, tu1 = GLASS_SIL_TOP_GAP
    gap_u = g011 + np.clip((uu - tu0) / (tu1 - tu0), 0.0, 1.0) * (g089 - g011)
    v_top = v_line + gap_u
    ramp = GLASS_SIL_RAMP_HF
    Wv = np.clip(np.minimum(vv - v_top, GLASS_SIL_BOTTOM_V - vv) / ramp, 0.0, 1.0)
    Dk = np.interp(uu, np.array(GLASS_SIL_DARK_KNOTS)[:, 0], np.array(GLASS_SIL_DARK_KNOTS)[:, 1])
    rho = (Dk * Wv * in_glass).astype(np.float32)
    # 물체 국소 윤곽 — 둥근 상단 모서리 + 좌·우·상(경사) 직선부의 SDF 가우시안 경계선.
    # 하단은 연다(819 에서 물체 아래 모서리는 보이지 않는다). 이는 구조 선언값이다.
    # 166차 시드 경로에서는 물체 좌우 위치(u0·u1)가 전용 시드가 정한 인자다.
    obj_u0 = float(seeded["obj_u0"]) if seeded is not None else GLASS_OBJ_U0
    obj_u1 = float(seeded["obj_u1"]) if seeded is not None else GLASS_OBJ_U1
    ox0 = gx0 + obj_u0 * gw
    ox1 = gx0 + obj_u1 * gw
    r = GLASS_OBJ_CORNER_R_HF * gh
    sig_e = GLASS_OBJ_EDGE_SIG_HF * gh
    ytop = gy0 + v_top * gh                      # 상단 모서리는 물체 상단 간격을 따른다
    xL, xR = ox0 + r, ox1 - r
    # 부분별 거리 — 상단(경사 직선, x 클램프), 좌·우 수직(호 끝점부터), 상단 두 호.
    # 호 중심은 (xL, ytop(xL)+r)·(xR, ytop(xR)+r) — 상단선과 좌우변에 접한다.
    d_top = np.abs(yy - ytop) + np.where((xx >= xL) & (xx <= xR), 0.0, np.inf)
    def _ytop_at(x):
        u_ = (x - gx0) / gw
        t_ = min(max((u_ - tu0) / (tu1 - tu0), 0.0), 1.0)
        return float(gy0 + (v_line + g011 + t_ * (g089 - g011)) * gh)
    yL = _ytop_at(xL) + r
    yR = _ytop_at(xR) + r
    d_left = np.abs(xx - ox0) + np.where(yy >= yL, 0.0, np.inf)
    d_right = np.abs(xx - ox1) + np.where(yy >= yR, 0.0, np.inf)
    dLc = np.hypot(xx - xL, yy - yL)
    angL = np.degrees(np.arctan2(-(yy - yL), xx - xL))             # y-위 좌표각
    d_arcL = np.where((angL >= 90.0) & (angL <= 180.0), np.abs(dLc - r), np.inf)
    dRc = np.hypot(xx - xR, yy - yR)
    angR = np.degrees(np.arctan2(-(yy - yR), xx - xR))
    d_arcR = np.where((angR >= 0.0) & (angR <= 90.0), np.abs(dRc - r), np.inf)
    d_edge = np.minimum(np.minimum(np.minimum(d_top, d_left), d_right),
                        np.minimum(d_arcL, d_arcR))
    edge = np.exp(-0.5 * (d_edge / sig_e) ** 2)
    edge[~np.isfinite(edge)] = 0.0
    edge = np.nan_to_num(edge, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    # 반사된 장면광은 **선형광** 값으로 둔다 — 합성이 선형광(add_glass_highlight 규약:
    # "transmission and light reflected by the glass are combined in linear light")이기
    # 때문이다. sRGB 공간 곱셈(156 배경 형태)은 반사 아래 획을 배경과 함께 죽였다(157
    # 스모크 _smoke_AB 에서 확인) — 마스크 복원 없이는 획 추적이 무너진다. 선형광은
    # 같은 감쇠에서 획 대비를 자연 보존한다(합성 결과 그대로 — 카드 AC#2).
    def _srgb_to_lin(c):
        c_ = np.asarray(c, np.float64) / 255.0
        return np.where(c_ <= 0.04045, c_ / 12.92, ((c_ + 0.055) / 1.055) ** 2.4)
    R_obj = (_srgb_to_lin(GLASS_OBJ_DARK + GLASS_OBJ_EDGE_LIFT * edge)).astype(np.float32)

    sup = ((f_main > 0) | (f_aux > 0) | (rho > 0)).astype(np.uint8)
    return dict(f_main=f_main.astype(np.float32), G_main=G_main,
                f_aux=f_aux.astype(np.float32), rho=rho, R_obj=R_obj, sup=sup,
                bright_ref=bright_ref, G_L=float(G_L), G_R=float(G_R), G_aux=float(G_aux),
                v_line=float(v_line), sig_main=float(sig_main), sig_aux=float(sig_aux),
                gap_aux=float(gap_aux))


def render_panel(value, rng, profile=None, scene="panel", trait=None,
                 skip_digits=False, screen_mode="glucose", render_options=None,
                 display_unit=None):
    """물리 패널 한 장. 반환 dict:
      panel   최종 캔버스(uint8, 긴 변 896)
      quad    밴드 쿼드 4x2(float32, 캔버스 픽셀, TL-TR-BR-BL) — 이미지와 같은
              변환을 통과한 좌표
      label   값 라벨(숫자만)
      glyph_plane_check  글리프 평면 자가검사 점수(1에 가까울수록 일관 변환)
      density 최종(광학 뒤) 밴드 밖 엣지 밀도 — 같은 자로 잰 값
      rects   배치 사각형(겹침 0 검증용), dropped  뺀 요소
      display_unit  표시 단위 결정(None|'mgdl'|'mmol_l') — 153차(2026-12-05)
      unit_text_drawn 실제로 액정에 그린 단위 글자(안 그려지면 None)
      display_value 화면에 표시되는 값 문자열(mmol/L 는 마지막 두 자리 사이 점)
    trait — 계획(build_plan)이 정한 설계 축을 주입한다(2026-10-04 사람 설계:
    "각축들의 랜덤값들을 json 으로 만든 후 생성"). 7 종류·프로파일·극성·대비
    계수를 렌더마다 뽑지 않고 계획 행에서 읽는다 — 굽기 전에 축 분포를 감사
    할 수 있고, 렌더러 수정으로 재렌더해도 축 내용이 동결된다.
    밀도는 광학 뒤에 재서 목표에 못 미치면 부족분을 올려 최대 3회 재렌더한다 —
    계수 추측으로 맞추지 않는다(1판의 교훈).
    display_unit — **표시 단위 결정 하나**(153차 카드 「합성 혈당계의 숫자 형식과
    LCD 단위를 일치시킨다」 AC#2). 'mmol_l' 이면 단위 글자를 mmol/L 로 그리고
    display_value 는 소수점 문자열이 된다. 154차(2026-12-05)부터 값 숫자·소수점
    도트·ID_DEC 마스크도 이 결정 하나에서 **이 함수가 직접** 그린다(_draw_dec_dot
    — 153차까지는 common115/116/127/130 의 _draw_digit_uniform 훅이 그려서,
    직접 호출에서는 표시 문자열만 있고 도트 픽셀이 없었다 — repro154.json).
    학습 래퍼는 도트를 다시 그리지 않는다(두 번 그림 금지). None 은 기존 경로
    그대로 — 난수 소비도 픽셀도 바뀌지 않는다(봉인 코퍼스 재렌더 동치 유지)."""
    if render_options is not None:
        allowed = {"zoom_range", "allow_clip_shot", "min_band_frac", "pose_scale",
                   "shared_numeric_layout", "isolated_optics", "shift_x_frac",
                   "confuse", "glass_highlight_p", "glass_highlight_seed",     # 38차 혼동 영역(2026-11-25) — 키가 없으면 아무 것도 안 한다
                   "lcd_glass_reflect",
                   "photo_grip_p", "photo_reflection_p", "photo_closeup_p", "photo_pitch_deg"}
        unknown = set(render_options) - allowed
        if unknown:
            raise ValueError(f"unknown render options: {sorted(unknown)}")
        photo_keys = {"photo_grip_p", "photo_reflection_p", "photo_closeup_p", "photo_pitch_deg"}
        if photo_keys & render_options.keys() and scene != "lcd_photo":
            raise ValueError("photo framing and optics options require lcd_photo")
        for key in ("photo_grip_p", "photo_reflection_p", "photo_closeup_p"):
            if not 0 <= render_options.get(key, 0.0) <= 1:
                raise ValueError(f"{key} must be between 0 and 1")
        if not -35 <= render_options.get("photo_pitch_deg", 0.0) <= 35:
            raise ValueError("photo_pitch_deg must be between -35 and 35")
        if "lcd_glass_reflect" in render_options:
            _lg = render_options["lcd_glass_reflect"]
            if (not isinstance(_lg, dict) or not set(_lg) <= {"legacy_off", "layer", "seeded"}
                    or not all(isinstance(v, bool) for v in _lg.values() if not isinstance(v, dict))):
                raise ValueError("lcd_glass_reflect must be dict(legacy_off=bool, layer=bool[, seeded=dict])")
            # 새 유리층은 157차 AC#1 이 고정한 레거시 대각선 반사(synth_lcd.add_shadow_streak
            # 밝은 극성 분기 — 156 A 기저의 넓은 대각선 밝은 띠)를 **대체**하는 자리다.
            # 레거시를 남긴 채 얹는 조합은 대체가 아니라 이중 반사라 거절한다.
            if _lg.get("layer") and not _lg.get("legacy_off"):
                raise ValueError("lcd_glass_reflect layer requires legacy_off (the layer replaces the legacy overlay)")
            # 166차(2026-12-05) — 시드 변형: 반사선 위치·폭·세기와 반사 물체 위치를
            # **유리면 좌표 분수 + 전용 시드가 정한 값**(호출부가 봉인 분포에서 뽑아 명시
            # 전달)으로 고정한다. 157 기본 변형이 밴드 quad AABB 로 선 위치(Py)와 세기
            # 앵커(bright_ref)를 정하는 것과 다르다 — 카드 "밴드/정답 상자·숫자 높이나
            # 글리프 마스크로 정하지 않는다". 기본 변형( seeded 없음 )은 157 과 완전히
            # 같은 경로다(바이트 동치 — build166 관문이 증명).
            if "seeded" in _lg:
                _sd = _lg["seeded"]
                _need = {"v_line", "fwhm_main_hf", "fwhm_aux_hf", "over_bright",
                         "obj_u0", "obj_u1"}
                if not isinstance(_sd, dict) or set(_sd) != _need \
                        or not all(isinstance(_sd[k], (int, float)) for k in _need):
                    raise ValueError("lcd_glass_reflect seeded must be dict with exactly "
                                     "v_line,fwhm_main_hf,fwhm_aux_hf,over_bright,obj_u0,obj_u1 floats")
                if not _lg.get("layer") or not _lg.get("legacy_off"):
                    raise ValueError("lcd_glass_reflect seeded requires layer=True and legacy_off=True")
        if "confuse" in render_options:
            _c = render_options["confuse"]
            if (not isinstance(_c, dict) or _c.get("arm") not in ("digits", "pattern")
                    or _c.get("region", "lcd") not in ("lcd", "bezel", "rows")):
                raise ValueError("confuse must be dict(arm=digits|pattern, region=lcd|bezel|rows)")
        if not 0 <= render_options.get("glass_highlight_p", 0.0) <= 1:
            raise ValueError("glass_highlight_p must be between 0 and 1")
        if abs(float(render_options.get("shift_x_frac", 0.0) or 0.0)) > 0.5:
            raise ValueError("shift_x_frac must satisfy |v| <= 0.5")
        if "zoom_range" in render_options:
            lo, hi = render_options["zoom_range"]
            if not 0 < lo <= hi <= 1:
                raise ValueError("zoom_range must satisfy 0 < lo <= hi <= 1")
        if render_options.get("min_band_frac", 0) < 0:
            raise ValueError("min_band_frac must be nonnegative")
    # 153차(2026-12-05) — 표시 단위 결정 검증. 코드 화면은 큰 숫자가 보정
    # 코드지 혈당값이 아니므로 mmol/L 표시는 성립하지 않는다(조용히 CODE 로
    # 덮는 대신 명시적으로 거절한다 — 조용한 폴백은 결함을 숨긴다).
    if display_unit not in (None, "mgdl", "mmol_l"):
        raise ValueError(f"unknown display_unit: {display_unit!r}")
    if display_unit == "mmol_l" and screen_mode == "code":
        raise ValueError("mmol_l display is meaningless on a code screen")
    # 7 두 종류 뽑기(사람 결정 2026-10-04 "A+B+C , A+B+C+F 이렇게 두개야") —
    # 장(패널) 단위로 일관 적용(한 LCD 의 폰트 드라이버는 하나다). 라벨은
    # 항상 '7' — 모델이 두 형태 모두 7 로 읽어야 한다. **항상 rng 2개를
    # 소비**한다(값·분기 무관 — 형질 난수 흐름 보존 규칙; 구 SEVEN_A_SCALE
    # 자리를 물려받아 흐름 모양을 유지한다. _u7 는 예비 더미).
    _r7 = rng.random()
    _u7 = rng.uniform(0.15, 0.75)
    _sp.SEVEN_KIND = (trait.get("seven") if trait is not None
                      and "seven" in trait else
                      ("7s" if _r7 < SEVEN_3SEG_P else "7"))
    if scene in PROFILED_SCENES:
        from profile_meter_scene import lcd_profile

        casing_ids = casing_ids_for_scene(scene)
        pid = profile["id"] if profile is not None else rng.choice(casing_ids)
        if pid not in casing_ids:
            raise ValueError(f"{scene} does not support casing {pid!r}")
        profile = lcd_profile(pid)
    elif profile is None:
        # 가중치가 없으면 구판 경로 그대로 — rng.choices 는 randrange 와 난수
        # 소비가 달라서, 갈아끼우면 같은 시드가 다른 코퍼스를 낸다.
        profile = (TRAIN_PROFILES[rng.randrange(len(TRAIN_PROFILES))]
                   if _PROFILE_WEIGHTS is None else
                   rng.choices(TRAIN_PROFILES, weights=_PROFILE_WEIGHTS, k=1)[0])
    pid = profile.get("id", "generic_v1")
    if profile.get("legacy"):
        # 선언을 버리고 새 dict 를 만들던 자리다. 거기서 slots 가 (2,3) 으로
        # 되돌아가, 2026-09-13 에 사람이 지적해 고친 "칸 수는 3 고정"이 다시
        # 덮였다 — 값이 2자리인 장의 밴드가 3자리 장보다 18% 좁았다
        # (2026-09-16 실측: 다른 12종은 0.99~1.04, generic_v1 만 0.816).
        # 사람 밴드 라벨 규약은 '빈 앞칸을 포함한 슬롯 필드 전체'다.
        # 선언을 덮어쓰지 말고 **읽는다**. [[declaration-not-read-by-the-consumer]]
        # icons 도 읽는다(GEN2 2026-10-05) — 여기서 버리면 generic_v1 의
        # 아이콘 선언이 소비처에 닿지 않는다(감사에서 실제로 그랬다:
        # generic 판 30장 전부 icon rects 0).
        profile = dict(id="generic_v1", align="right", italic=False,
                       slots=profile.get("slots", 3),
                       icons=profile.get("icons", ()))
        pid = "generic_v1"
    # mixed 상태는 없앴다(2026-09-13). '같은 이름 아래 두 기기'였던
    # performa_silver 는 performa_silver / performa_nano 로 쪼갰다 — 평균
    # 극성의 유령 기기를 만드는 대신 물건을 둘로 센다.
    if trait is not None and "inverted" in trait:
        inverted = bool(trait["inverted"])
    elif pid == "generic_v1":
        # 기기 미상 익명 풀만 코퍼스 비율에서 뽑는다. 여기서는 특정 기기가
        # 아니라 분포가 맞으면 된다.
        inverted = rng.random() < GENERIC_INVERTED_P
    else:
        inverted = bool(PANEL_ATTRS.get(pid, {}).get("inverted", False))
    # 밀도를 합성의 '목표'로 쓰지 않는다(사람 지시 2026-09-13).
    # 실사진의 엣지 밀도는 화면 내용이 아니라 조도·광원·그림자에 크게 좌우된다
    # — 그 값을 합성에 대입하면 렌더러가 조명 때문에 생긴 숫자를 '내용'으로
    # 맞추려 들고, 근거 없는 요소를 채워 넣게 된다. 실제로 그랬다: 밀도가
    # 목표에 못 미치면 최대 3회 다시 그려 가장 밀도 높은 장을 골랐고(여백
    # 분포가 두꺼운 몸체 쪽으로 기울었다), 모자라면 도트줄·mem·아이콘을 48회
    # 시도로 채워 넣었다.
    #
    # 렌더는 이제 1회다. 화면에 무엇이 있는지는 기기가 정하고, 밀도는 그
    # 결과를 재서 보고만 한다(manifest.density).
    return _render_once(value, rng, profile, pid, inverted, scene=scene,
                        trait=trait, skip_digits=skip_digits,
                        screen_mode=screen_mode, render_options=render_options,
                        display_unit=display_unit)


def _gpc_bg_contrast(img, quad, glass_rect):
    """글리프 평면 검사용 배경·대비. bg 는 유리 영역에서 밴드 쿼드 bbox 를 뺀
    부분의 중앙값이고, 대비는 쿼드 bbox 안 p95-p5 — 실측 자
    measure_polarity.polarity_of 와 같은 정의다."""
    H, W = img.shape[:2]
    px0, py0, px1, py1 = map(round, glass_rect)
    qx0, qx1 = int(quad[:, 0].min()), int(np.ceil(quad[:, 0].max()))
    qy0, qy1 = int(quad[:, 1].min()), int(np.ceil(quad[:, 1].max()))
    glass = img[max(0, py0):min(H, py1),
                max(0, px0):min(W, px1)].astype(np.float32)
    glass[max(0, qy0 - py0):min(glass.shape[0], qy1 - py0),
          max(0, qx0 - px0):min(glass.shape[1], qx1 - px0)] = np.nan
    med = np.nanmedian(glass)
    bg = float(med) if np.isfinite(med) else float(np.median(img))
    band = img[max(0, qy0):min(H, qy1),
               max(0, qx0):min(W, qx1)].astype(np.float32)
    contrast = float(abs(np.percentile(band, 95) - np.percentile(band, 5)))
    return bg, contrast


def gpc_ink_threshold(contrast):
    """잉크 문턱: 밴드 대비(p95-p5)의 비례 계수에 노이즈 위 바닥."""
    return max(GPC_INK_FLOOR, GPC_INK_K * contrast)


def glyph_plane_score(img, quad, glyph_warped, glass_rect, ink_thr=None):
    """글리프 평면 자가검사(AC#8 계승): 같은 변환을 통과한 글리프 마스크
    자리가 최종 이미지에서 실제 잉크(배경과 유의미하게 다른 픽셀)인지 비율로.
    ink_thr=None 이면 대비 비례 문턱(gpc_ink_threshold)을 쓴다 — 구판 고정
    문턱(30)은 진단(diag_gpc_threshold.py)이 재현용으로 넘긴다.
    주의: 워프가 마스크 밖을 borderValue(베젤색) 로 채우므로 0 이 아니라 127 로
    문턱을 낸다 — 0 비교는 캔버스 전체가 sel 이 된다."""
    bg, contrast = _gpc_bg_contrast(img, quad, glass_rect)
    if ink_thr is None:
        ink_thr = gpc_ink_threshold(contrast)
    sel = glyph_warped > 127
    ink = np.abs(img.astype(np.float32) - bg) > ink_thr
    return float((ink & sel).sum()) / max(1, sel.sum())


def _render_once(value, rng, profile, pid, inverted, scene="panel", trait=None,
                 skip_digits=False, screen_mode="glucose", render_options=None,
                 display_unit=None):
    # 코드 화면은 3자리 고정폭 zero-pad(OneTouch Ultra 등 실측: 코드 25→"025").
    # 혈당 판독은 절대 앞에 0 이 안 붙는다 — 자릿수 형태 자체가 구분 신호다.
    options = render_options or {}
    if scene == "lcd_photo":
        # Frame an LCD, without the legacy band-size and band-cropping policy.
        options = {"min_band_frac": 0.0, "allow_clip_shot": False,
                   "photo_grip_p": .10 if pid == "onetouch_ultramini" else .28,
                   "photo_reflection_p": .52,
                   "photo_closeup_p": .95 if pid == "onetouch_ultramini" else .82, **options}
    # 157차(2026-12-05) — LCD 유리 반사층 실험 옵션. 검증은 render_panel 에서 끝난다.
    # legacy_off: 157 AC#1 이 고정한 레거시 대각선 반사(add_shadow_streak 밝은 극성 분기,
    #             156 A 기저의 넓은 대각선 밝은 띠)의 시각 효과만 끈다 — 난수 소비는 보존.
    # layer:      유리면 좌표에서 만든 반사층 하나를 같은 카메라 워프로 얹는다(legacy_off 필요).
    _glass_reflect = options.get("lcd_glass_reflect")
    _streak_apply = not (_glass_reflect is not None and _glass_reflect.get("legacy_off"))
    if scene == "lcd_photo":
        # Keep the optical RNG sequence, but replace the flat stripe in this mode.
        _streak_apply = False
    label = (f"{value:03d}" if screen_mode == "code"
             and not options.get("shared_numeric_layout") else str(value))
    assert label.isdigit(), f"라벨 오염: {label!r}"

    # ── 153차(2026-12-05) 표시 단위 결정 — 이 판의 단위 글자는 여기서 나온다 ──
    # 결함은 소수점(mmol/L) 합성이 단위 글자를 여전히 mg/dL 로 그리는 것이었다
    # (근거 134 정문 s132:gluneo_plus:023 재렌더 — "32.1" 옆 "mg/dL",
    # groups134 봉인 프레임과 바이트 동치 재현, 153차 repro153.json).
    # 단위 글자만 바꾼다 — 위치·높이·스킵 확률 규칙은 기존 그대로다(표시
    # 여부 규칙 보존: 프로파일이 단위를 숨기면 mmol/L 결정이어도 안 그린다,
    # OFF 화면도 기존 규칙 그대로다). 프로파일의 mg/dL texts 는 mmol/L
    # 렌더에서 쓰지 않는다: 이 장의 값이 mg/dL 표시가 아니기 때문이다.
    # 기기당 변형 하나 규칙(2026-09-12 정정)은 LCD_UNITS_MMOL 풀에도 그대로
    # 적용한다 — crc32 결정적 선택.
    _unit_mmol = display_unit == "mmol_l"
    _unit_mmol_text = (LCD_UNITS_MMOL[zlib.crc32(pid.encode("utf-8"))
                                      % len(LCD_UNITS_MMOL)]
                       if _unit_mmol else None)
    _unit_drawn = [None]   # 실제로 액정에 그린 단위 글자(반환 메타·검증 행용)

    # 촬영 변인(광학·카메라 포즈)은 **화면 내용과 독립**이어야 한다. 같은 rng
    # 를 쓰면 요소를 하나 켜는 것만으로 난수 흐름이 밀려 조명과 각도가 통째로
    # 바뀐다 — 에디터에서 "avgrow 를 켰더니 그림자가 생긴다"로 나타났다
    # (사람 보고 2026-09-15). 실제로는 그림자가 35% 확률로 늘 있었고
    # (avgrow 끔 16/40장 · 켬 13/40장) 시드 흐름만 밀린 것이다.
    #
    # 그러면 **무엇을 고쳤는지 비교가 안 된다** — A/B 에서 통제 안 된 변인이
    # 같이 움직이는 것과 같다([[uncontrolled-budget-in-ab-comparison]]).
    # 여기서 한 번 갈라 두면 배치를 바꿔도 조명·각도는 그대로다.
    _oseed = rng.getrandbits(63)
    _orng = random.Random(_oseed)
    _effect_rng = (random.Random(_oseed ^ 0x7A29C4D3)
                   if options.get("isolated_optics") else rng)
    code_boxes = []

    # 38차 rows 영역의 A 팔(2026-11-25, 기본 None): 시간·날짜 보조 줄을 글자 대신
    # 같은 상자의 빗금으로 그린다. B 팔과 자리·높이·너비·잉크값이 같다.
    _conf_opt = options.get("confuse") if isinstance(options.get("confuse"), dict) else None
    _row_pat, _row_log, _aux_log = None, None, None
    if _conf_opt is not None:
        from confuse_axis_38 import row_keys
        _aux_log = _conf_opt.setdefault("_aux_drawn", [])
        if _conf_opt.get("arm") == "pattern" and _conf_opt.get("region") == "rows":
            from confuse_axis_38 import row_pattern
            _row_pat = row_keys(_conf_opt)
            _row_log = _conf_opt.setdefault("_rows_drawn", [])
    _gt_cache = []

    def _gt_rect():
        # GT 밴드 상자(몸체 좌표) — 아래 밴드 쿼드 재구성과 같은 식(슬롯 필드 + BAND_MARGIN).
        if not _gt_cache:
            _a, _b = ((float(x0 - ghost_w), float(x0 + field_w)) if align != "left"
                      else (float(x0), float(x0 + field_w + ghost_w)))
            _q = band_quad(LRect(_a, float(y0), _b, float(y0 + dh)), float(dh),
                           clip=LRect(float(px0), float(py0), float(px1), float(py1)))
            _gt_cache.append((_q.x0, _q.y0, _q.x1, _q.y1))
        return _gt_cache[0]

    def _draw_text(*args, **kwargs):
        # confuse 모드: 모든 보조 글자를 스크래치에 먼저 그려 잉크 상자·획 픽셀 겹침·GT 접촉을 로그한다.
        # 시간·날짜 줄이 GT 밴드 상자나 획 픽셀과 닿으면 두 팔 공통으로 빼고 실패로 센다.
        probe = None
        if _aux_log is not None:
            from confuse_axis_38 import aux_probe
            _nm = str(args[6] if len(args) > 6 else kwargs.get("name", ""))
            probe = aux_probe(*args, **kwargs, lcd_text=_lcd_text, seg_text_width=seg_text_width,
                              stroke_plane=stroke_plane, gt_rect=_gt_rect(),
                              region_rows=bool(_conf_opt.get("region") == "rows" and any(k in _nm for k in row_keys(_conf_opt))))
            _aux_log.append(probe)
            if probe.get("skip"):
                return probe["width"]
        if _row_pat and any(k in str(args[6] if len(args) > 6 else kwargs.get("name", "")) for k in _row_pat):
            return row_pattern(img, *args[1:], **kwargs, lcd_text=_lcd_text, seg_text_width=seg_text_width,
                               log=_row_log, probe=probe)
        width = _lcd_text(*args, **kwargs)
        if args[3] == "CODE":
            code_boxes.append([float(args[1]), float(args[2]),
                               float(args[1] + width), float(args[2] + args[4])])
        return width
    # 배경 난수는 **따로** 둔다(SPEC §9.7.2). 여기서 rng 를 한 번 더
    # 뽑으면 소비 순서가 밀려 같은 시드에서 기기·자세·값이 전부 달라지고,
    # 그러면 '배경만 바꾼 비교'가 아니게 된다. 그래서 **이미 뽑은 씨앗을
    # 변형**해서 만든다 — rng 소비 횟수는 구판과 같다.
    _brng = random.Random(_oseed ^ 0x5DEECE66D)

    # ── 캔버스 — 실측 종횡비, 긴 변 896(AC#1·#6) ──────────────────────────
    lay = profile.get("layout")   # 기기 고정 레이아웃(2026-09-13 재구조)
    # 기기 형질 — 실측이 없는 축까지 기기로 고정한다(사람 지침 2026-09-13).
    # lay 가 없는 generic_v1 은 '여러 기기를 뭉뚱그린 익명 풀'이라 형질이 없다
    # (그게 이 풀의 존재 이유다 — 프로파일 밖 배치의 다양성 하한).
    ident = device_identity(pid) if lay is not None else None
    # 레이아웃 축은 렌더당 한 번만 뽑는다 — 기기가 중심(중앙값), 촬영이 그
    # 주위(p10~p90)를 흔든다. 같은 축을 두 번 뽑으면 밴드 폭과 위치가 서로
    # 다른 장의 것이 섞인다.
    if lay is not None:
        _L = {k: lay_val(lay, k, rng) for k in ("ar", "bw", "bh", "cx", "cy")}
    else:
        _L = None

    def _fix(key, lo, hi):
        """기기 형질 분수를 실제 범위로. 형질이 없으면(익명 풀) 렌더 rng."""
        if ident is None:
            return rng.uniform(lo, hi)
        return lo + (hi - lo) * ident[key]

    _shown_memo = {}

    def _shown(name, p):
        """요소를 이 장에 그리는가. 기기 고정 기기에서 '기기가 가진 요소'는
        항상 그린다 — 있다 없다 하면 같은 기기로 안 보인다. 상태성 요소만
        장마다 켜고 끈다(STATEFUL_ELEMENTS).

        이름별로 답을 기억한다(2026-09-15). 밴드 안 요소의 자리(_allow)를
        떼려면 '그릴지'를 배치 **전에** 알아야 하는데, 결정은 300줄 뒤
        그리는 자리에서 났다. 그래서 안 그리는 장에서도 자리는 떼어 놓았고,
        숫자가 그만큼 왼쪽으로 밀려 오른쪽에 빈 자리가 남았다.
        메모이즈하면 먼저 물어봐도 나중 호출이 같은 답을 받는다 — 난수는
        한 번만 소비된다(호출 순서가 바뀌므로 옛 코퍼스는 재현되지 않는다)."""
        if name in _shown_memo:
            return _shown_memo[name]
        # ── 2026-09-17 사람 선언: "100% 를 배재하자. 6~80% 정도면되지않겠냐" ──
        # 구판은 선언된 기기(ident is not None)의 **비상태성 요소를 p 와 무관하게
        # 항상** 그렸다. 그래서 프로파일에 p=0.4 라고 적어도 100% 로 나왔다 —
        # arrow · bezel · dark_window · daterow · dotrow_below · glulabel ·
        # time · unit 여덟 종류가 그랬다. 확률이 먹던 것은 STATEFUL_ELEMENTS
        # (mem · meal · 아이콘)뿐이었다.
        #
        # 왜 바꾸는가: p=1.0 이면 그 요소가 그 기기의 **상수**가 되고, 검출기가
        # 밴드를 '숫자 모양'이 아니라 '단위 글자 옆'·'시간 줄 위' 같은 지름길로
        # 찾을 수 있다. 지름길은 합성에서 100% 통하고 실촬에서는 안 통한다.
        # docs/SPEC.md §5.4 — 사전학습을 버렸으므로 일반화를 데이터로만 만든다.
        #
        # 구판 정책의 근거(아래 옛 주석)는 "있다 없다 하면 같은 기기로 안 보인다"
        # 였다. 그 대가를 알고 바꾼 것이다 — **기기 충실성을 내주고 일반화 압력을
        # 얻는다.** 되돌리려면 이 맞바꿈부터 반박할 것.
        v = rng.random() < p
        _shown_memo[name] = v
        return v
    # 캔버스(=GM 크롭) 종횡비. 기기 고정 기기는 코퍼스 히스토그램에서 뽑지
    # 않는다 — 그 히스토그램은 54종이 섞인 분포라 한 기기에 씌우면 같은 기기의
    # 크롭이 0.70~0.98 로 흔들리고, 유리 종횡비는 고정인데 캔버스가 흔들리니
    # 남는 몸체 스트립 두께가 장마다 달라진다(사람 지적 2026-09-13: 같은
    # acura_plus 인데 LCD 비율과 브랜드 글자 크기가 다르다). 캔버스는 유리에
    # 마진을 더한 것이므로 그 순서로 만든다: 유리 종횡비(기기) + 마진 비율
    # (기기) -> 캔버스 종횡비. 촬영이 흔드는 것은 아래 '크롭 여유' 하나다.
    if lay is not None:
        _gwr = _L["ar"]                           # 유리 w/h(이 장의 값)
        _z = rng.uniform(0.55, 1.0)               # 크롭 여유(타이트~여유)
        _fl, _fr = ident["mg_l"] * _z, ident["mg_r"] * _z
        _ft, _fb = ident["mg_t"] * _z, ident["mg_b"] * _z
        wh = (_gwr * (1 + _fl + _fr)) / (1 + _ft + _fb)
    else:
        wh = sample_wh(rng)
    if wh >= 1.0:
        W, H = LONG_SIDE, max(64, int(round(LONG_SIDE / wh)))
    else:
        W, H = max(64, int(round(LONG_SIDE * wh))), LONG_SIDE

    # 가로형 empirical 튜플(정본 band.wide_raw, n=39)을 스트립 폭보다 먼저
    # 뽑는다 — tall 밴드 장면의 상하 몸체 얇힘(아래)과 기하 재표본이 이 값을
    # 공유한다. 균등 p10~p90 로는 치우친 가로형 분포(h median 0.747 vs 구간
    # 중앙 0.644)를 놓친다. 두 가족: 칼럼형(w<0.75)·하단행형(w>=0.75, 사람
    # 라벨이 단위·시간까지 밴드에 포함 — 971·497·66·821).
    _wide_t = None
    _wide_row = False
    # 배치 가족은 기기의 성질이지 종횡비의 함수가 아니다(2026-09-13 정정).
    # 구판은 화면 w/h >= 1.0 을 문턱으로 삼았는데, 정사각에 가까운 기기가
    # 장마다 가족을 오갔다 — GluNEO plus 는 세로형 기기에 거의 정사각 화면
    # (쿼드에 따라 0.89~1.23)이고 배치는 '큰 숫자 + 아래 한 줄'인데, 타이트
    # 쿼드에서 ar>1 이 나오면 가로형 정보 칼럼 가족으로 넘어갔다.
    # 기기 고정 프로파일은 family 를 선언한다. 익명 풀만 종횡비로 가른다.
    _fam = profile.get("family")
    if lay is not None:
        if _fam in ("column", "row"):
            _wide_t = (_L["bw"], _L["bh"], _L["cx"], _L["cy"])
            _wide_row = (_fam == "row")
    elif wh >= 1.0:
        _wr = REAL_BASELINE["band"]["wide_raw"]
        _wide_t = _wr[rng.randrange(len(_wr))]
        _wide_row = _wide_t[0] >= 0.75
    # 코드 화면: 칼럼 레이아웃 유지(시각·날짜는 칼럼에 그대로). CODE 는
    # 칼럼이 아니라 밴드 안 하단(숫자 아래 전체 폭)에 그린다 — 칼럼 폭
    # 문제를 우회하면서 우측 정보는 살린다(사람 지시 2026-11-17).
    # 구현: 칼럼의 unit 슬롯에서 CODE 를 스킵하고, 하단행 경로에서 그린다.

    # ── 몸체 + 액정 — GM 크롭과 같은 물건(카드 2026-09-12) ──────────────────
    # 실사진 GM 크롭의 바깥 링(15%) 밀도 2.84% 는 기기 몸체에서 온다 — 몸체 인쇄
    # 브랜드·모델명(Gmate 713·722, CareTouch·MM1000 92·97·100, Boryung 97),
    # 몸체 윤곽 곡선(713·722·92·97·100), 움푹한 베젤과 그림자(233·235).
    # 구판은 균일 베젤 링만 그려 링이 1.73% 에 그쳤다(before, n=296,
    # diag_density_where.py ring). 이 네 요소 이외의 몸체 요소는 근거 없다.
    #
    # 폭 결정(AC#1, 실측): '링 15% 균일 확대'는 기하가 막는다 — 실측
    # band_w/canvas_w 0.827 → 유리 폭 ≥ ~0.84 → 측면 몸체는 편당 ≤ ~0.08.
    # 상단은 band_cy 0.391 − band_h/2(≤0.27) → ≤ ~0.12, 하단은 band 하단
    # (≤ ~0.73) → ≤ ~0.14 여유. 비대칭 확대: 좌우 1~7%, 상 3~12%·하 3~14%.
    # 30% 는 타이트 크롭(전변 0.5~2%, 실물 타이트 GM 박스).
    if lay:
        # 마진은 위에서 캔버스 종횡비를 낼 때 이미 정해졌다 — 같은 비율을
        # 그대로 픽셀로 옮긴다. 그래야 유리 종횡비도 스트립 두께도 기기에
        # 붙어 있고, 장마다 달라지는 것은 크롭 여유(_z)뿐이다.
        mg_l = max(2, int(round(W * _fl / (1 + _fl + _fr))))
        mg_r = max(2, int(round(W * _fr / (1 + _fl + _fr))))
        mg_t = max(2, int(round(H * _ft / (1 + _ft + _fb))))
        mg_b = max(2, int(round(H * _fb / (1 + _ft + _fb))))
    elif rng.random() < 0.30:
        mg_t = int(H * rng.uniform(0.005, 0.02))
        mg_b = int(H * rng.uniform(0.005, 0.02))
        mg_l = int(W * rng.uniform(0.005, 0.02))
        mg_r = int(W * rng.uniform(0.005, 0.02))
    else:
        mg_l = int(W * rng.uniform(0.01, 0.07))
        mg_r = int(W * rng.uniform(0.01, 0.07))
        mg_t = int(H * rng.uniform(0.03, 0.12))
        mg_b = int(H * rng.uniform(0.03, 0.14))
        if _wide_t is not None:
            # 가로형 tall 밴드(UltraMini 류, h 최대 0.86) 장면은 GM 박스가 유리에
            # 꽉 붙는다 — 상하 몸체가 깊으면 밴드가 유리에 못 들어와 기하가
            # 눌린다(재조준 2026-09-12, 칼럼 카드). 실측 밴드 높이에 맞춰 얇힌다.
            _vmax = max(8, int(H * (1.0 - _wide_t[1]) - 12))
            if mg_t + mg_b > _vmax:
                _vs = _vmax / (mg_t + mg_b)
                mg_t, mg_b = max(3, int(mg_t * _vs)), max(3, int(mg_b * _vs))
    # 몸체 플라스틱 톤은 기기의 것이다(흰 Gmate · 남색 OneTouch · 은색
    # Performa). 배경(bg_col)은 촬영 장소라 장마다 다르다.
    body_col = int(_fix("body_u", 50, 190))
    # 배경(몸체 바깥) — **어두울 수도 밝을 수도 있다.**
    #
    # 구판은 `body_col * uniform(0.25, 0.55)` 로 **항상 몸체보다 어두웠다.**
    # 그래서 밴드가 주변보다 늘 밝았고, 모델은 "어두운 바탕의 밝은 사각형"을
    # 찾도록 배웠다. 실촬은 반대다 — 측정(measure_panel_stats tone, 2026-09-20):
    #
    #                     전체밝기 중앙  밴드-주변 밝기차 중앙
    #   합성 V                 61.6          **+63.5**
    #   실촬 Datumo           112.7          **-11.0**
    #   실촬 Roboflow         141.7          **-48.0**
    #
    # **부호가 뒤집혀 있었다.**
    #
    # **2026-09-20 사람 선언**: "배경이 어두울수도 밝을수도 있게 50:50 으로
    # 선언한다." 비율과 범위는 사람이 정한 값이다 — 실촬 측정치에 맞춰
    # 자동으로 되먹이지 않는다(SPEC §6, [[no-real-photo-ruler-for-synth]]).
    # 위 표는 그 선언에 필요했던 재료이지 최적화의 입력이 아니다.
    # 값을 바꾸는 사람은 여기에 **누가 언제 정했는지**를 함께 적을 것.
    # **rng 소비를 늘리지 않는다.** 동전던지기를 rng 에서 뽑으면 구판보다
    # 한 번 더 소비해 같은 시드에서 기기·자세·값이 전부 밀린다 — T/TB 를
    # 같은 시드로 굽는 계약이 깨진다(check_bg_parity 가 그걸 지킨다).
    # 그래서 **따로 만든 _trng 로 동전을 던지고**, 크기는 구판과 같은
    # uniform 한 번으로 정한다.
    _trng = random.Random(_oseed ^ 0x9E3779B9)
    _f = rng.uniform(0.0, 1.0)                       # 구판과 같은 1회 소비
    if _trng.random() < 0.5:
        bg_col = int(body_col * (0.25 + 0.50 * _f))          # 어두운 쪽
    else:
        bg_col = int(min(245, body_col * (1.05 + 0.85 * _f)))  # 밝은 쪽
    img = np.full((H, W), body_col, np.uint8)
    # 기기 영역 마스크 — 배경 합성의 전경이다. **픽셀값 == bg_col 비교로
    # 만들지 않는다**: 실제 기기 픽셀이 우연히 같은 밝기일 수 있다
    # (2026-09-19 자문 지적). 렌더가 아는 것을 그대로 적는다.
    body_mask = np.full((H, W), 255, np.uint8)
    # 몸체 표면 — 완만한 상→하 기울기(플라스틱 조명)
    grad = np.linspace(rng.uniform(-18, -4), rng.uniform(4, 18), H,
                       dtype=np.float32)[:, None]
    img = np.clip(img.astype(np.float32) + grad, 0, 255).astype(np.uint8)
    # 액정 바탕·잉크의 '맨 톤'도 기기의 것이다 — 촬영이 바꾸는 것은 아래
    # 대비 열화 계수와 광학 단(명암·비네팅)이다. 구판은 여기서도 렌더마다
    # 뽑아 같은 기기의 액정이 장마다 다른 색이었다.
    if inverted:
        panel_col = int(_fix("panel_u", 35, 95))
        ink_digit = int(_fix("ink_u", 185, 245))
        ink_small = int(_fix("ink_u", 150, 210))
    else:
        panel_col = int(_fix("panel_u", 150, 215))
        ink_digit = int(_fix("ink_u", 20, 90))
        ink_small = int(_fix("ink_u", 60, 130))
    # 밴드 대비 열화(카드 「합성 열화 상한」): 잉크-패널 간극에 계수를 곱한다.
    # 실사진 대비 분포(median 100.5 · p10 59.5 · p90 182 · min 27 · 40미만
    # 0.72%, real_baseline.json polarity, n=276)의 아래쪽 폭은 씻긴 화면·역광·
    # 저조도 촬영에서 온다 — 글자와 바탕의 간극이 줄어드는 물리 현상이라 렌더
    # 파라미터로 낸다(렌더 후 버리지 않는다, AC#5). 숫자·보조 잉크에 같은 계수
    # — 화면 전체의 세척 상태는 기기·촬영 단위라 함께 움직인다.
    # 저조도 혼합(사람 보강 요청 2026-10-04 "실화면은 대비가 거의 없는 것도
    # 있다"): 본체 0.40~1.0 은 실측 분포 몸통에 맞춘 값 그대로 두고, LOWC_P
    # 확률로 0.15~0.40 을 추가로 뽑는다(실측 min 27 도달). 분포 재검증 자는
    # _diag/measure_synth_contrast.py · 실화면과의 질감 차이(대비만 낮고 노이즈
    # 0 이라 실최악 장과 결이 다르다)는 열화 단에서 c_deg 로 묶는다(아래
    # generate). **항상 rng 2개를 소비**한다(분기 무관 — 흐름 보존).
    # **항상 rng 3개를 소비**한다(분기 무관 — 흐름 보존). 계획(build_plan)이
    # c_deg 를 정해 주면 그 값을 쓴다(축 동결 — 렌더러 수정과 무관).
    _lc_gate = rng.random()
    _lc_u = rng.uniform(0.15, 0.40)
    _c_u = rng.uniform(0.40, 1.0)
    if trait is not None and "c_deg" in trait:
        _c = float(trait["c_deg"])
    elif _lc_gate < LOWC_P:
        _c = _lc_u
    else:
        _c = _c_u
    c_deg = _c      # 아래 코너 행렬 _c 에 덮이기 전에 캡처
    # 저조도 행(c_deg<0.40)은 밴드 직격 그림자와 묶는다(2026-10-04 사람:
    # "그림자 저대비 관찰을 합성데이터 사실성에 적용해야 한다" — 실화면
    # 최악 장은 세척과 캐스트 그림자가 동시 발생한다. 열화 noise·blur 번들과
    # 같은 원리다). 소비하는 난수 수는 그대로 1개 — 문턱만 갈린다.
    _lowc = _c < 0.40
    ink_digit = int(round(panel_col + (ink_digit - panel_col) * _c))
    ink_small = int(round(panel_col + (ink_small - panel_col) * _c))

    # 몸체 윤곡 곡선 — 캔버스 모서리를 라운드로 깎아 배경이 보이게(713·722·
    # 92·97·100). 회전·원근 크롭의 모서리는 몸체 곡면 바깥이 프레임에 들어온
    # 실사진 크롭과 같은 모양새다.
    body_text = None
    # 재조준(2026-09-12): 확률 0.65→0.45, 반경 0.04~0.10→0.03~0.08 — 1차 값은
    # 폐기된 n=84 링 목표(2.84%)에 맞춘 것이라 과했다(새 목표 1.90±0.5%,
    # real_baseline.json ring, n=263).
    # 몸체 모서리는 기기의 형상이다 — 둥근 기기는 언제 찍어도 둥글다.
    _corner_u = ident["corner_u"] if ident is not None else (
        rng.random() if rng.random() < 0.42 else None)
    if _corner_u is not None:
        rr = int(min(W, H) * (0.03 + 0.05 * _corner_u))
        sil = np.zeros((H, W), np.uint8)
        cv2.rectangle(sil, (rr, 0), (W - 1 - rr, H - 1), 255, -1)
        cv2.rectangle(sil, (0, rr), (W - 1, H - 1 - rr), 255, -1)
        for cx_, cy_ in ((rr, rr), (W - 1 - rr, rr),
                         (rr, H - 1 - rr), (W - 1 - rr, H - 1 - rr)):
            cv2.circle(sil, (cx_, cy_), rr, 255, -1)
        img[sil == 0] = bg_col
        body_mask[sil == 0] = 0
        img = cv2.GaussianBlur(img, (3, 3), 0)   # 곡면 부드러운 전이

    px0, py0, px1, py1 = mg_l, mg_t, W - mg_r, H - mg_b
    # 움푹한 베젤 + 그림자(233·235) — 유리 직전 홈(어두운 선)과 홈 바깥
    # 그림자 띠(위쪽 진하게), 가장자리 하이라이트 한 줄.
    # 재조준(2026-09-12): 확률 0.7→0.4, 그림자 강도 0.45→0.36·0.26→0.22,
    # 띠 폭 1.5~3.0→1.2~2.2 — n=84 링 목표에 맞춘 과다였다(위와 같은 근거).
    # 대비 열화 카드에서 링이 상한(2.40%)에 붙어 0.45→0.40 으로 한 단계 더
    # 내렸다(seed 32000 에서 2.42% — 재측정 기록은 synth-degradation-cap.md).
    # 움푹한 베젤 홈도 기기의 형상이다(홈 깊이 포함).
    _groove = (ident["groove"] if ident is not None else rng.random() < 0.40)
    if _groove:
        _gu = ident["groove_u"] if ident is not None else rng.random()
        sh = max(3, int(min(W, H) * (0.008 + 0.012 * _gu)))
        dark = np.clip(panel_col * 0.35, 8, 60)
        cv2.rectangle(img, (px0 - sh, py0 - sh), (px1 + sh, py1 + sh),
                      int(dark), 2)
        shadow = np.zeros((H, W), np.float32)
        top_w = int(sh * rng.uniform(1.2, 2.2))
        for k in range(sh, 0, -1):
            f = 0.36 * (1 - k / sh)
            cv2.rectangle(shadow, (px0 - k, py0 - k), (px1 + k, py1 + k), f, 1)
        cv2.rectangle(shadow, (px0 - sh - top_w, py0 - sh - top_w),
                      (px1 + sh + top_w, py1 + sh + top_w), 0.22, 1)
        shadow *= (255.0 - dark) / max(1.0, shadow.max() * 255)
        img = np.clip(img.astype(np.float32) * (1 - shadow),
                      0, 255).astype(np.uint8)
        hi = int(min(255, body_col + 40))
        cv2.rectangle(img, (px0 - sh - 3, py0 - sh - 3),
                      (px1 + sh + 3, py1 + sh + 3), hi, 1)
    # 유리-몸체 경계 — 실사진에서 이 경계는 오목한 홈의 부드러운 전이다. 하드
    # 채움(img[...] = panel_col)은 판 전체 둘레에 계단을 만들어 Canny 가 통째로
    # 잡았고, 그 사각형이 링 엣지의 약 25% 를 혼자 냈다(재측정 2026-09-12: 링
    # 2.42% 중 경계 ±6px 띠 기여 ~25%, n=120). 2~6px 램프로 페더링한다(초점
    # 흔들림 분포). 날카로운 경계선이 필요한 장은 홈 코드(위, 확률적)가 담당한다.
    feather = rng.uniform(2.0, 6.0)
    _pmask = np.zeros((H, W), np.float32)
    cv2.rectangle(_pmask, (px0, py0), (px1, py1), 1.0, -1)
    _pmask = cv2.GaussianBlur(_pmask, (0, 0), feather / 2.5)
    img = np.clip(img.astype(np.float32) * (1 - _pmask) + panel_col * _pmask,
                  0, 255).astype(np.uint8)

    # 어두운 창(meter 기기) — 액정을 감싼 검은 면. 근거 267·270: 흰 몸체와
    # 액정 사이에 검은 창이 한 겹 있고 미터기 점 열이 그 위에 인쇄돼 있다.
    # 몸체 인쇄(브랜드명)보다 먼저 깐다 — 브랜드명은 흰 몸체 위에 있다.
    # meter 기기 말고도 검은 창을 두른 기기가 있다 — Gmate 는 유리(주황
    # 사각형) 바깥에 검은 띠가 있고 **아주 얇다**(사람 눈검 2026-09-15).
    # meter 에 묶여 있던 것을 프로파일이 직접 선언할 수 있게 푼다:
    #   dark_window=True            meter 와 같은 두께
    #   dark_window=0.20            몸체 여백 대비 배수(작을수록 얇다)
    # 선언하지 않은 기기는 meter 여부로만 결정되므로 옛 동작 그대로다.
    #   dark_window=dict(cover=0.95, tone=0.22)  칠 범위와 어둡기를 따로
    _dw_decl = profile.get("dark_window")
    if profile.get("meter") or _dw_decl:
        _dwd = _dw_decl if isinstance(_dw_decl, dict) else {}
        _wf = _dwd.get("cover") if _dwd else (
            None if _dw_decl in (None, True) else float(_dw_decl))
        _wf = None if _wf is None else float(_wf)
        _wk_r = max(6, int(mg_r * (0.92 if _wf is None else _wf)))
        _wk_t = max(3, int(mg_t * (0.45 if _wf is None else _wf)))
        _wk_b = max(3, int(mg_b * (0.45 if _wf is None else _wf)))
        _wk_l = max(3, int(mg_l * (0.55 if _wf is None else _wf)))
        _wcol = int(np.clip(body_col * float(_dwd.get("tone", 0.22)), 8, 90))
        # 유리 '바깥' 테두리만 칠한다 — 유리 안을 덮으면 이미 그린 액정 바탕과
        # 페더링이 날아간다.
        for _r in ((px0 - _wk_l, py0 - _wk_t, px1 + _wk_r, py0),
                   (px0 - _wk_l, py1, px1 + _wk_r, py1 + _wk_b),
                   (px0 - _wk_l, py0, px0, py1),
                   (px1, py0, px1 + _wk_r, py1)):
            cv2.rectangle(img, (_r[0], _r[1]), (_r[2], _r[3]), _wcol, -1)

    # 몸체 인쇄 — 브랜드·모델명. 문자열은 프로파일 근거(BEZEL_TEXTS)대로,
    # 몸체 인쇄 자체의 근거 사진은 713·722(Gmate)·92·97·100(CareTouch·
    # MM1000·Boryung). 스트립이 글자를 온전히 담을 때만 그린다(잘리지 않는다).
    # 재조준(2026-09-12): 상단 게이트 0.6→0.45, 내부 확률 0.8→0.65 — n=84 링
    # 목표에 맞춘 확률이었다(새 목표는 real_baseline.json ring, n=263).
    # 몸체 인쇄는 기기의 것이다 — 어느 변에 무슨 글자가 찍혀 있는지는 장마다
    # 바뀌지 않는다. 근거 사진 9종 전부 몸체에 브랜드·모델명이 찍혀 있다
    # (842 Gmate · 1058 ONETOUCH Ultra/LIFESCAN · 475 ACURA PLUS · 267
    # ACCU-CHEK Instant · 1911 CareSens N Premier · 120 Premium · 228 GC
    # 녹십자MS ONE · 1781 GREEN Doctor · 1186 ACCU-CHEK Performa, 2026-09-13
    # 눈검). 그래서 기기 고정 기기는 확률 게이트 없이 항상 그린다 — 자리가
    # 모자라면(스트립이 얇은 크롭) 그때만 빠진다.
    # 몸체 인쇄는 변마다 다를 수 있다 — OneTouch Ultra 는 화면 '위'에
    # 'OneTouch Ultra', '아래'에 'LIFESCAN' 이다(실물 1058·2110). 구판은 둘 중
    # 하나만 골라 한 변에 찍었다(사람 지적 2026-09-13: 베젤 렌더링 틀렸다).
    _bz_edges = (("top", mg_t), ("bottom", mg_b))
    _bz_map = {}
    if ident is not None:
        _bz = profile.get("bezel") or {}
        if _bz.get("per_edge"):
            _bz_map = dict(_bz["per_edge"])
        elif _bz.get("edge") and _bz.get("texts"):
            _bz_map = {_bz["edge"]: _bz["texts"][
                ident["bezel_i"] % len(_bz["texts"])]}
    for edge, m_side in _bz_edges:
        if ident is None:
            if edge == "top" and rng.random() >= 0.45:
                continue
            if rng.random() >= 0.55:
                continue
        elif _bz_map and edge not in _bz_map:
            continue          # 기기가 선언한 변에만 찍힌다
        if m_side < 14 or pid not in BEZEL_TEXTS:
            continue
        # 글자 높이는 몸체의 성질이라 유리 폭에 비례한다. 구판은 스트립
        # 두께(m_side)에 비례시켜, 크롭이 달라질 때마다 브랜드명 크기가
        # 같이 변했다(사람 지적 2026-09-13).
        bh = (max(8, int((px1 - px0) * ident["bezel_h"])) if ident is not None
              else max(8, int(m_side * 0.45)))
        if ident is not None and _bz_map:
            text = _bz_map[edge]
        else:
            _bt = BEZEL_TEXTS[pid]
            text = _bt[(ident["bezel_i"] if ident is not None
                        else rng.randrange(8)) % len(_bt)]
        scale = bh / 22.0
        (tw, thh), bl = cv2.getTextSize(text, _BEZEL_FONTS[0], scale, 1)
        if tw > (px1 - px0) * 0.95:
            # 긴 이름은 유리 폭에 맞춰 줄인다(구판은 그냥 포기했다).
            scale *= (px1 - px0) * 0.95 / tw
            bh = max(8, int(22.0 * scale))
            (tw, thh), bl = cv2.getTextSize(text, _BEZEL_FONTS[0], scale, 1)
        if thh + bl + 4 > m_side:
            # 스트립이 글자보다 얇으면 '안 그린다'가 아니라 '잘려 찍힌다'.
            # 실물 GM 크롭이 그렇다 — 475·267 도 브랜드명 윗동이 잘려 있다.
            # 구판은 여기서 포기해 몸체 인쇄가 78장 -> 19장으로 줄었다
            # (유리 폭 기준으로 글자를 키운 직후, 2026-09-13).
            if m_side < (thh + bl) * 0.35:
                continue
        # 인쇄 자리도 기기의 것이다 — 같은 기기에서 브랜드명이 좌우로 떠다니면
        # 다른 물건으로 보인다. 실물은 대개 중앙이다(842·1058·475·267).
        _bfx = (0.5 if ident is not None else rng.uniform(0.2, 0.55))
        bx = mg_l + max(6, int((W - mg_l - mg_r - tw) * _bfx))
        # 검은 베젤 위에 흰 글씨인 기기가 있다 — Gmate 는 유리 바깥 검은 띠에
        # 'Gmate' 가 흰색으로 인쇄돼 있다(사람 눈검 2026-09-15). 몸체 밝기로
        # 잉크를 정하던 식은 몸체가 흰색이면 어두운 글씨를 내므로 반대가 된다.
        # 프로파일이 bezel.on_dark 를 선언한 기기만 흰색으로 간다.
        _bink = (profile.get("bezel") or {}).get("ink")
        if _bink is not None:
            t_ink = int(_bink)
        else:
            t_ink = (int(bg_col * 0.6) if body_col > 110
                     else int(min(255, body_col + 70)))
        # 글자가 유리를 침범하면 안 된다(사람 지적 2026-09-13). 스트립이
        # 얇아 잘릴 때는 캔버스 '바깥쪽'으로 잘리게 민다 — 구판은 스트립
        # 가운데에 놓아 아래쪽이 액정으로 넘어갔다.
        if edge == "top":
            by = min((mg_t - (thh + bl)) // 2, py0 - (thh + bl) - 1)
        else:
            by = max(H - mg_b + (mg_b - (thh + bl)) // 2, py1 + 1)
        cv2.putText(img, text, (bx, by + thh), _BEZEL_FONTS[0], scale,
                    t_ink, 1, cv2.LINE_AA)
        body_text = text
        if not (ident is not None and len(_bz_map) > 1):
            break   # 변마다 다른 글자를 선언한 기기만 둘 다 찍는다

    # 미터기 눈금(카드 「합성 글리프 네 결함」 AC#5) — LCD 창 '바깥' 오른쪽
    # 회색 띠에 인쇄된 점 열(약 10개). 근거 Instant 34장(2026-09-13): 점 열의
    # 모양·위치·밝기가 장마다 같다 — 세그먼트가 아니라 인쇄다. 화살표 요소가
    # 이 열을 가리킨다(arrow 의 meter 가 같은 프로파일에만 있다).
    if profile.get("meter") and mg_r >= 7:
        # 근거 사진 270(2026-09-13 눈검): 점 열은 흰 몸체가 아니라 액정을
        # 감싼 '검은 창' 위에 있다. 구판은 몸체 마진에 그려 밝은 플라스틱
        # 위에 회색 점이 떠 있었다. 창을 먼저 깔고 그 위에 점을 얹는다.
        _nd = 10
        _colh = int((py1 - py0) * 0.80)
        _gy0 = py0 + ((py1 - py0) - _colh) // 2
        _mcx = px1 + mg_r // 2
        _dr = max(1, min(2, mg_r // 6))
        # 점은 창보다 밝다(실물은 청록·붉은 인쇄) — 창 톤 기준으로 올린다.
        _mcol = int(np.clip(body_col * 0.22 + 90, 60, 235))
        for _k in range(_nd):
            _cy = _gy0 + int(_colh * (_k + 0.5) / _nd)
            cv2.circle(img, (_mcx, _cy), _dr, _mcol, -1)

    placer = Placer(px0 + 2, py0 + 2, px1 - 2, py1 - 2)

    # ── 숫자 밴드 — 실측 기하에서 역산. x0 는 '보이는 숫자줄'의 좌측이고
    #    빈 슬롯(잔상)은 그 바깥쪽에 그린다 — 쿼드는 사람 라벨처럼 보이는
    #    숫자줄만 감싼다(실측: 2자리 0.571 vs 3자리 0.810).
    #    기하 비율의 분모는 캔버스(=GM 박스)다(2026-09-12 재앵커). 실측
    #    band_w 0.827 의 분모도 GM 박스이고, 몸체 스트립이 생긴 지금 패널
    #    분모를 쓰면 밴드가 캔버스 대비 커져 기하 AC 가 깨진다. 대신 밴드가
    #    유리(px0..px1) 안에 들어가도록 아래 클램프가 지킨다(구판 우려는
    #    클램프+max_w 축소가 흡수한다).
    key = "portrait" if wh < 1.0 else "wide"
    g = BAND_GEOM[key]
    slots_spec = profile.get("slots") or len(label)
    slots = rng.choice(list(slots_spec)) if isinstance(slots_spec, (tuple,
                                                                    list))         else slots_spec
    slots = max(slots, len(label))
    pw, ph = px1 - px0, py1 - py0
    # _wide_t/_wide_row 는 캔버스 직후(스트립 얇힘과 공유)에서 이미 뽑았다.
    if lay is not None:
        # ── 상/중/하 3분할(사람 설계 2026-09-13) ─────────────────────────
        # "세로 레이아웃이니 혈당을 60~70% 가량 차지하게 하고 상하에 추가정보,
        #  가운데에 혈당정보를 표시하겠다."
        #
        # 밴드 높이를 실측에서 '뽑는' 대신, 위·아래 정보줄이 쓰는 높이를 빼고
        # 남는 가운데를 값이 채우게 한다. 구판은 실측 bh(0.39~0.47)를 그대로
        # 써서 숫자가 작고 아래가 비었다 — 그 실측값 자체가 '아래에 두 줄이
        # 오는 화면'의 결과라, 줄 수에서 역산하는 쪽이 layout 을 제대로 쓴다.
        _aux0 = max(7, int(ph * 0.085))        # 정보줄 글자 높이(잠정)
        _row = int(_aux0 * 1.45)               # 줄 하나가 쓰는 높이
        _n_top = 1 if (profile.get("glulabel")
                       or (profile.get("mem") or {}).get("pos", "").startswith("top")
                       or any(pos.startswith("top")
                              for _k, pos, _p in profile.get("icons", []))) else 0
        _n_bot = 0
        if (profile.get("unit") or {}).get("pos", "").startswith("below"):
            _n_bot += 1
        if (profile.get("time") or profile.get("daterow")
                or profile.get("dotrow_below") or profile.get("avgrow")):
            _n_bot += 1
        _pad_z = max(4, int(ph * 0.025))
        _top_h = _n_top * _row + _pad_z
        _bot_h = _n_bot * _row + _pad_z
        _mid_h = max(int(ph * 0.30), ph - _top_h - _bot_h)
        band_h = _mid_h * 0.96
        _zone_cy = py0 + _top_h + _mid_h / 2.0
    elif _wide_t is not None:
        band_h_frac = _wide_t[1]
        band_h = band_h_frac * H
    else:
        band_h_frac = rng.uniform(*g["h"])
        band_h = band_h_frac * H
    if _wide_row:
        # 행형 쿼드는 목표 폭·높이를 직접 쓰므로 유리 안으로 못 박는다 —
        # 실측 tw 최대 0.95 는 깊은 측면 스트립과 만나면 유리보다 커진다.
        band_h = min(band_h, py1 - py0 - 4)
        dh = int(band_h * 0.64)   # 숫자 64% + 아래 정보행(971·66·821 관찰 비)
        pad_y = max(4, int(band_h * 0.12))
    else:
        # 숫자는 밴드 높이의 92%(사람 지적 2026-09-13: 실물 라벨이 숫자를
        # 꽉 감싼다 — 구판 1.26 제수(79%)는 1차의 가정이라 숫자가 빈약했다.
        # 레이아웃 디버그 시트 layout_debug.png 실물 대비 확인.)
        dh = int(band_h * 0.92)
        pad_y = max(4, int((band_h - dh) / 2))
    # 글리프 폭 / 칸 피치 — 액정 셀의 기하라 기기 형질이다(촬영이 못 바꾼다).
    # 프로파일이 선언하면 그 값을 쓴다(사람 지침 2026-09-15: "한 곳에서
    # 관리하자"). 이 값과 cell 이 함께 자간을 정한다:
    #   칸 폭  = cell * glyph * 숫자높이
    #   자간   = cell * (1 - glyph) * 숫자높이
    # glyph 를 낮추면 글리프는 그대로고 자간만 벌어진다 — 7-seg 는 글리프가
    # 고정 너비라 늘리면 모양이 깨진다.
    _g_r = (float(profile["glyph"]) if profile.get("glyph") is not None
            else (ident["glyph_in_cell"] if ident is not None
                  else rng.uniform(*GLYPH_IN_CELL)))
    if _wide_t is not None and not _wide_row:
        # 칼럼형: 목표 폭(tw·W)에서 피치를 역산한다. 세로형 육안 범위(0.50~0.60)
        # 보다 가는 칸(하한 0.24)도 실측이 요구한다 — UltraMini 가로형 밴드는
        # 좁고 높아(w~0.55·h~0.85) 0.50 이상으론 물리적으로 안 들어간다.
        pad_x0 = max(6, int(dh * 0.20))
        _pr = (_wide_t[0] * W - 2 * pad_x0) / max(1.0, dh * (slots - 1 + _g_r))
        pitch_r = min(0.75, max(0.21, _pr))
    else:
        # 하단행형 숫자는 세로형과 같은 비례(0.50~0.60) — 밴드가 넓은 건 옆
        # 단위·시간을 라벨이 포함해서지 숫자가 뚱뚱해서가 아니다.
        pitch_r = rng.uniform(*PITCH_RATIO)
    glyph_w = int(dh * pitch_r * _g_r)
    pitch = int(dh * pitch_r)
    gap = pitch - glyph_w
    n_vis = len(label)
    lead = slots - n_vis
    field_w = n_vis * pitch - gap
    # 쿼드는 슬롯 필드 전체(slots 칸 — 빈 앞칸 포함)를 감싼다. n=264 재측정에서
    # 사람 밴드 라벨의 2자리 폭은 3자리와 사실상 같다(세로형 median 2자리 0.866
    # vs 3자리 0.891, 2자리의 84% 가 폭 0.75 이상, n=32/185, 2026-09-12,
    # measure_panel_stats band + labels join). 구판의 '보이는 숫자줄만 감싼다
    # (2자리 0.571)' 은 84장 편향 표본에서 잰 값이라 버렸다. 기기 프로파일
    # 11종은 전부 slots=3 이므로 2자리 값도 3칸 필드에 놓이고 라벨도 그렇다.
    align = profile.get("align", "right")
    ghost_w = lead * pitch
    field_all_w = field_w + ghost_w
    quad_w = field_all_w + 2 * max(6, int(dh * 0.20))
    max_w = int(pw * 0.96)
    if quad_w > max_w:              # 폭이 막히면 높이를 줄여 맞춘다
        s = max_w / quad_w
        dh, glyph_w, pitch, gap = (int(dh * s), int(glyph_w * s),
                                   int(pitch * s), int(gap * s))
        field_w = n_vis * pitch - gap
        ghost_w = lead * pitch
        field_all_w = field_w + ghost_w
    # 높이도 유리 안에 들어와야 한다 — band_h 의 분모가 캔버스(H)라 몸체 스트립이
    # 깊은 가로형에서 쿼드가 유리보다 높아져 아래쪽 몸체로 넘쳤다(리뷰 2026-09-12:
    # wide 3/52, 최대 24px). 폭 클램프(max_w)는 폭만 잡는다 — 세로형은 한 장도
    # 발동하지 않는다(0/549, seed 31000 n=600).
    max_h = max(8, min(int(ph * 0.96), ph - 8))
    if dh + 2 * pad_y > max_h:
        s2 = max_h / (dh + 2 * pad_y)
        dh, glyph_w, pitch, gap = (int(dh * s2), int(glyph_w * s2),
                                   int(pitch * s2), int(gap * s2))
        pad_y = max(2, int(pad_y * s2))
        field_w = n_vis * pitch - gap
        ghost_w = lead * pitch
        field_all_w = field_w + ghost_w
    if lay is not None:
        # 밴드 폭도 기기 고정 — dh(높이에서 온 값)는 그대로 두고 피치 비율을
        # 목표 폭에서 역산한다(측정 박스에 숫자를 맞추는 방향). dh 를 불리면
        # 높이(band_h)가 함께 부풀어 두 실측값이 같이 못 박히지 않는다.
        # 폭이 피치 상한(0.85)으로 못 채우는 기기는 폭이 약간 짧아진다 —
        # 숫자를 무한히 납작하게 늘리는 것보다 낫다.
        _pad_x_t = max(6, int(dh * 0.20))
        # _allow 는 배치용 예약이고, **이 장에 실제로 그릴 요소만** 센다
        # (2026-09-15). 쿼드만 내용에 맞춰 줄이고 이걸 안 고치면, 숫자는
        # 그대로 왼쪽으로 밀린 채 쿼드만 오므라들어 빈 자리가 유리 쪽으로
        # 옮겨 갈 뿐이다 — 사람 지적: accuchek_instant 오른쪽 유리 여백이
        # 왼쪽의 2.8배(0.226 vs 0.081)였다.
        # 밴드 안 요소(단위·mem) 폭을 먼저 뗀다 — 실측 band_w 는 사람 라벨로
        # 단위까지 끌어안은 기기(gmate 0.995, 단위가 끝자리에 4~5px)가 있어
        # 숫자 필드가 밴드 전폭을 쓰면 단위가 들어갈 자리가 없다.
        _sl = SEG_SLANT if profile.get("italic") else 0.0
        _aux_est = max(7, int(dh * 0.17))
        _allow = 0
        _u_el = profile.get("unit")
        if (_u_el is not None and _u_el.get("pos") in (
                "right-baseline", "right-mid", "left-mid")
                and _wide_t is None and _shown("unit", _u_el["p"])):
            _uts = _u_el.get("texts") or LCD_UNITS
            _ut = _uts[zlib.crc32(pid.encode("utf-8")) % len(_uts)]
            _allow += (seg_text_width(_ut, _aux_est, _sl)
                       + int(sum(_u_el["gap"]) / 2))
        _mk_el = profile.get("mem")
        if (_mk_el is not None and _mk_el.get("pos") == "right-of-digits"
                and _shown("mem", _mk_el["p"])):
            _mt = {"mem": "mem", "memory": "memory", "M": "M"}.get(
                _mk_el.get("kind", "M"), "M")
            _allow += seg_text_width(_mt, _aux_est, _sl) + int(dh * 0.1)
        # 미터기 화살표 자리는 더 이상 떼지 않는다(2026-09-15). 화살표는 유리
        # 오른쪽 끝 트랙에 있고 숫자 옆이 아니다 — 여기서 폭을 떼면 숫자만
        # 왼쪽으로 밀리고 그만큼이 유리 오른쪽 여백으로 남는다. 겹침은
        # placer 가 막는다.
        _inner = _L["bw"] * pw - 2 * _pad_x_t - _allow
        _pr = _inner / max(1.0, dh * (slots - 1 + _g_r))
        pitch_r = min(0.85, max(0.21, _pr))
        glyph_w = int(dh * pitch_r * _g_r)
        pitch = int(dh * pitch_r)
        gap = pitch - glyph_w
        field_w = n_vis * pitch - gap
        ghost_w = lead * pitch
        field_all_w = field_w + ghost_w
    if lay is not None:
        cx = px0 + _L["cx"] * pw           # 유리 좌표계 — 이 장의 값
        # 세로형은 3분할 가운데에 앉힌다. 칼럼/행형 가로 기기는 실측 cy 그대로.
        cy = (py0 + _L["cy"] * ph) if _fam in ("column", "row") else _zone_cy
    elif _wide_t is not None:
        cx = _wide_t[2] * W
        cy = _wide_t[3] * H
    else:
        cx = rng.uniform(*g["cx"]) * W
        # cy 균등 재표본 — n=264 실측 median 0.407 이 p10~p90(0.365~0.473) 중앙
        # 0.419 와 사실상 같다. 구판의 u^1.6 좌치우침 보정은 편향 표본(median
        # 0.391)에 맞춘 것이라 뗐다(리뷰 2026-09-12 지적: median 만 맞추고 p90 를
        # 눌렀다).
        cy = rng.uniform(*g["cy"]) * H
    fx0 = int(cx - field_all_w / 2)      # 슬롯 필드 전체의 왼쪽
    y0 = int(cy - dh / 2)
    pad_x = max(6, int(dh * 0.20))
    if lay is not None:
        # 기기 고정: 밴드 박스는 실측 폭/중심(유리 안으로 클램프 — gmate 실측
        # 밴드는 유리를 0.75% 넘는다). 필드는 밴드 오른쪽에서 왼쪽으로 배치해
        # 밴드 안 요소(단위·mem) 자리(_allow)를 먼저 확보한다 — 중앙 배치면
        # 몫이 양쪽으로 갈라져 단위가 유리 밖으로 나갔다.
        _bw_eff = min(_L["bw"] * pw,
                      2 * min(cx - (px0 + 2), (px1 - 2) - cx))
        _qx0 = int(cx - _bw_eff / 2)
        _qx1 = int(cx + _bw_eff / 2)
        _u_pos = (profile.get("unit") or {}).get("pos")
        _left_allow = _allow if _u_pos == "left-mid" else 0
        fx0 = _qx0 + pad_x + _left_allow
        if _u_pos == "left-mid":
            x0 = fx0 + (ghost_w if align != "left" else 0)
        elif align != "left":
            x0 = int(_qx1 - pad_x - _allow - field_w)
        else:
            x0 = fx0
        x0 = max(fx0, x0)   # 숫자 필드가 밴드 박스 왼쪽을 못 넘게(2자리 등)
        y0 = max(py0 + 2 + pad_y, min(py1 - 2 - pad_y - dh, y0))
        quad = np.float32([[_qx0, y0 - pad_y], [_qx1, y0 - pad_y],
                           [_qx1, y0 + dh + pad_y], [_qx0, y0 + dh + pad_y]])
        # 하단행형 가로 기기(gluneo_plus 처럼 bw 가 넓은 장)는 아래 정보행
        # 코드가 qx0/qy0/qw 를 쓴다 — 기기 고정 경로에도 같은 이름을 준다.
        # 없으면 UnboundLocalError 로 죽는다(2026-09-13, 실측 분포로 bw 를
        # 흔들기 시작하면서 lay 기기도 행형에 들어갈 수 있게 됐다).
        qx0, qy0, qw = _qx0, y0 - pad_y, _qx1 - _qx0
    elif _wide_row:
        # 쿼드가 목표 폭 전체(단위·시간 포함 — 사람 라벨이 그렇게 감쌌다)
        qw = min(int(_wide_t[0] * W), px1 - px0 - 4)
        qx0 = int(max(px0 + 2, min(px1 - 2 - qw, cx - qw / 2)))
        qy0 = int(max(py0 + 2, min(py1 - 2 - band_h, cy - band_h / 2)))
        fx0 = int(max(qx0 + pad_x,
                      min(qx0 + qw - pad_x - field_all_w, cx - field_all_w / 2)))
        x0 = fx0 + (ghost_w if align != "left" else 0)
        y0 = int(max(qy0 + pad_y,
                     min(qy0 + band_h - pad_y - dh, cy - dh / 2)))
        quad = np.float32([[qx0, qy0], [qx0 + qw, qy0],
                           [qx0 + qw, qy0 + band_h], [qx0, qy0 + band_h]])
    else:
        fx0 = max(px0 + 2 + pad_x, min(px1 - 2 - pad_x - field_all_w, fx0))
        x0 = fx0 + (ghost_w if align != "left" else 0)   # 보이는 숫자줄의 왼쪽
        y0 = max(py0 + 2 + pad_y, min(py1 - 2 - pad_y - dh, y0))
        quad = np.float32([[fx0 - pad_x, y0 - pad_y],
                           [fx0 + field_all_w + pad_x, y0 - pad_y],
                           [fx0 + field_all_w + pad_x, y0 + dh + pad_y],
                           [fx0 - pad_x, y0 + dh + pad_y]])
    # ── 영역 모델로 밴드를 다시 잡는다 (2026-09-15) ────────────────────────
    # 위 계산은 실측 기하에서 역산하면서 패딩·예약을 섞어 빼느라 숫자가 작아지고
    # (유리 폭의 0.62~0.70), 쿼드가 내용과 어긋났다. 영역이 먼저 정해지면
    # 슬롯 필드가 mid 폭을 다 쓰고 쿼드는 그 필드 + 규약 여백이 된다.
    # REGIONS 에 선언이 있는 기기만 탄다 — 없으면 옛 경로 그대로.
    _region_lay = None
    regions = profile.get("regions", REGIONS.get(pid))
    if lay is not None and regions is not None and not _wide_row:
        _region_lay = build_layout(
            LRect(float(px0), float(py0), float(px1), float(py1)), regions)
        _mid = _region_lay[LMID]
        # 칸 기하는 기기 형질이다 — 한 기기의 칸 비례가 장마다 흔들리면 안 된다.
        # 칸 비례(칸 폭 / 숫자 높이)는 기기 형질이다. 전역 범위에서만 뽑으면
        # 기기마다 다른 실물을 못 담는다 — 프로파일이 선언하면 그 값을 쓴다
        # (사람 지침 2026-09-15: "가능하면 디바이스프로필로 컨트롤하자").
        #
        # 이 값이 곧 **숫자 크기**다. 3칸이 유리 폭을 꽉 채우므로 숫자 높이는
        # h = W / (3*asp + 2*gap + 2*margin) 으로 **폭이 정한다**. 칸이 좁을수록
        # 숫자가 커진다. mid 행을 키워도 여기서 걸리면 더 안 커진다.
        _cell_r = (float(profile["cell"]) if profile.get("cell") is not None
                   else (_fix("pitch_u", *PITCH_RATIO) if ident is not None
                         else rng.uniform(*PITCH_RATIO)))
        _asp = _cell_r * _g_r                 # 글리프 폭 / 숫자 높이
        _gap_r = _cell_r * (1.0 - _g_r)       # 칸 사이 간격 / 숫자 높이
        _field, _dh_f, _pitch_f = slot_field(_mid, slots, _asp, _gap_r)
        dh = max(8, int(round(_dh_f)))
        pitch = max(2, int(round(_pitch_f)))
        # slot_field 가 폭을 채우려고 칸을 늘렸을 수 있다 — 반환된 pitch 에서
        # 되읽는다. _asp 를 그대로 쓰면 글리프가 칸보다 좁아 빈틈이 생긴다.
        glyph_w = max(2, int(round(_pitch_f * _g_r)))
        gap = max(0, pitch - glyph_w)
        field_w = n_vis * pitch - gap
        ghost_w = lead * pitch
        field_all_w = field_w + ghost_w
        fx0 = int(round(_field.x0))
        x0 = fx0 + (ghost_w if align != "left" else 0)
        y0 = int(round(_field.y0))
        # band_top/band_bot 은 **배치 기준선**이다 — 이웃 줄(단위·날짜)이
        # 어디에 앉을지를 정한다. 그러므로 라벨 여백(BAND_MARGIN)이 아니라
        # 레이아웃 여백을 써야 한다. 구판은 라벨 값을 써서, 정답 상자만
        # 키우려고 BAND_MARGIN 을 올리면 **그림 속 요소들이 같이 움직였다**
        # (2026-09-16 실측: 같은 시드 200장 중 68장의 그림이 달라졌다).
        pad_x = max(2, int(round(LAYOUT_MARGIN * dh)))
        pad_y = pad_x
        _bq = band_quad(LRect(float(fx0), float(y0),
                              float(fx0 + field_all_w), float(y0 + dh)), dh,
                        clip=LRect(float(px0), float(py0),
                                   float(px1), float(py1)))
        quad = np.float32([[_bq.x0, _bq.y0], [_bq.x1, _bq.y0],
                           [_bq.x1, _bq.y1], [_bq.x0, _bq.y1]])
        band_h = _bq.h
        qx0, qy0, qw = _bq.x0, _bq.y0, _bq.w

    # 밴드 예약 = **슬롯 필드**. 경로마다 다르게 예약하던 것을 통일한다
    # (2026-09-15). 구판은 기기 고정 경로가 '보이는 숫자'만, 무명 풀이 '쿼드
    # 전체'를 예약했다. 쿼드를 슬롯 필드에서 유도하도록 바꾼 뒤로는 무명 풀의
    # 예약이 쿼드보다 넓어져 불변식 1 이 26장 깨졌다. 규약이 하나면 예약도 하나다.
    _rx0 = (x0 - ghost_w) if align != "left" else x0
    placer.reserve(_rx0, y0, _rx0 + field_all_w, y0 + dh, "band")

    # ── 숫자 — DSEG, 균일 압축. 이탤릭은 폰트 변형(전역 shear 없음) ────────
    if lay is not None:
        # 세그먼트 종류도 기기 고정(사람 지침 2026-09-13) — weight 3종 중
        # 프로파일이 정한 하나. 랜덤 변형은 무명 풀(generic_v1)만.
        variant = (__import__("os").environ.get("SYNTH_FORCE_WEIGHT")
                   or lay.get("weight", "Regular"))
        if profile.get("italic"):
            variant = "Italic" if variant == "Regular" else variant + "Italic"
    else:
        variant = _pick_variant(rng, bool(profile.get("italic")))
    # 잔상(사람 선언 2026-09-24): 기기 고유 형질이 아니다 — 같은 기기도
    # 조명·촬영 컨디션에 따라 보이거나 안 보인다. 장면별 rng 로 뽑는다:
    # 대부분 0(안 보임), 보이면 배경색 근처의 옅음으로 0.03 이 흔하고
    # 0.06 도 있다(이산 — 연속 난수 아님).
    # 2026-10-06 순수 리더 오류 35장 분석으로 사다리에 상위 0.10·0.14 를
    # 올린다: 빈 슬롯 잔상이 2·4·8 로 읽힌 실오류 4장(#5·#8·#10·#11)은
    # 식별 가능한 농도였다. 0.03 이 가장 흔한 하중 배치와 0.15 존재
    # 확률은 선언 그대로. randrange(7) 도 난수 한 번 소비라 흐름 모양은
    # 유지된다(단 같은 시드의 코퍼스 픽셀은 달라진다 — GEN3 부터의 값이다).
    # (역사: 2026-09-12 실사진 3종에서 빈 앞칸에 흔적 없어 하향. 옛
    # 확률 0.3·농도 0.16, 다음 0.15·0.04~0.11 은 모두 근거 없는 임의값.)
    ghost = ((0.03, 0.03, 0.03, 0.06, 0.06, 0.10, 0.14)[rng.randrange(7)]
             if rng.random() < 0.15 else 0.0)

    # ── 세그 단위 사건축(2026-10-06, 오류 35장 장별 분석 반영) ──────────
    # 실오류의 83%(29/35)가 '한 숫자의 한 세그먼트' 사건이다 — 활성 세그가
    # 반사줄·그림자·미세 약화로 국소적으로 죘(kill·subtle, 17장)거나, 꺼진
    # 세그가 희미하게 보여(offghost, 11장) 1→7·5→6·0→8 로 읽힌다. 전역
    # 대비가 아니라 세그 단위 국소 현상이라 전역 대비 자(평탄화 잉크 폭)로는
    # 잡히지 않았다. 잔상과 같은 장면별 rng 분류(2026-09-24 사람 선언).
    # 난수 4개는 분기와 무관하게 항상 뽑는다(형질 난수 흐름 보존).
    # SYNTH_FORCE_SEG_AXIS 는 검수 샘플용 강제 노브(SYNTH_FORCE_WEIGHT 와
    # 같은 자리) — 값 결정만 덮고 난수 소비는 그대로다.
    _ax = (rng.random(), rng.randrange(n_vis), rng.random(), rng.random())
    _force = __import__("os").environ.get("SYNTH_FORCE_SEG_AXIS", "")
    _kind = _force if _force in ("kill", "subtle", "offghost", "slotghost") else (
        "kill" if _ax[0] < 0.10 else
        "subtle" if _ax[0] < 0.16 else
        "offghost" if _ax[0] < 0.27 else "")

    def _axpick(u, seq):
        return seq[min(int(u * len(seq)), len(seq) - 1)]

    seg_feat = None      # (자리, 사건 dict) — _draw_digit_uniform feat
    slot_segs = None     # 빈 슬롯 잔상을 '8' 전체가 아닌 세그 일부로
    seg_axis, seg_info = _kind, ""
    if _kind in ("kill", "subtle", "offghost"):
        j = _ax[1]
        ch = label[j]
        if _kind == "offghost" and _on_segs(ch) == "abcdefg":
            j = 0 if j else n_vis - 1        # '8'은 오프 세그가 없다
            ch = label[j]
        if _kind == "offghost":
            offs = [s for s in "abcdefg" if s not in _on_segs(ch)]
            if offs:
                # v2(사람 정정): 꺼진 세그마다 독립적으로 제각각 농도.
                # 이산 사다리(연속 난수 아님)·상한 0.14 — 글씨 농도 못 미침.
                lad = (0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.25, 0.30)
                sa = {s: lad[rng.randrange(len(lad))] for s in offs}
                seg_feat = (j, dict(kind="offghost", seg_alphas=sa))
                seg_info = (f"j{j} '{ch}' 오프세그 제각각 "
                            + " ".join(f"{k}={v}" for k, v in sa.items()))
        elif _on_segs(ch):
            seg_feat = (j, dict(kind=_kind, seg=_axpick(_ax[2], _on_segs(ch)),
                                retain=_axpick(
                                    _ax[3], (0.15, 0.25, 0.35, 0.45, 0.55)
                                    if _kind == "kill" else (0.70, 0.80, 0.90))))
            seg_info = (f"j{j} '{ch}' {seg_feat[1]['seg']}"
                        f"×{seg_feat[1]['retain']}")
        if seg_feat is None:
            seg_axis = ""
    elif _kind == "slotghost":
        # 강제(검수) — v2: 잔상 세그 각자 제각각 농도(사람 정정 2026-10-09)
        lad = (0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.25, 0.30)
        segs_ = _on_segs(_axpick(_ax[2], ("2", "4", "5", "8", "8")))
        slot_segs = {s: lad[rng.randrange(len(lad))] for s in segs_}
        ghost = max(slot_segs.values())
        seg_info = "잔상 제각각 " + " ".join(f"{k}={v}" for k, v in slot_segs.items())
    elif ghost > 0 and _ax[2] < 0.4:
        # 자연 발생분의 40% — v2: 잔상 세그 제각각 농도
        lad = (0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.25, 0.30)
        segs_ = _on_segs(_axpick(_ax[3], ("2", "4", "5", "8")))
        slot_segs = {s: lad[rng.randrange(len(lad))] for s in segs_}
        seg_axis = "slotghost"
        seg_info = "잔상 제각각 " + " ".join(f"{k}={v}" for k, v in slot_segs.items())
    glyph_cache = {}
    _band_clip = [0]        # 밴드 쿼드가 숫자 필드를 잘랐는가(자가검사)
    _dec_rect = [None]      # 소수점 도트 상자(그린 평면 좌표) — 154차, _draw_dec_dot
    _band_shadow = [0]      # 이 장에 밴드 직격 그림자가 들어갔는가(매니페스트용)
    _band_reflect = [0]     # 이 장에 밴드 직격 반사광이 들어갔는가(매니페스트용)
    _comp_print = [0]       # 이 장에 경쟁 인쇄가 들어갔는가(매니페스트용)
    glyph_plane = np.zeros((H, W), np.uint8)
    stroke_plane = np.zeros((H, W), np.int32) if STROKE_IDS else None
    stroke_reg = [] if STROKE_IDS else None
    # skip_digits(2026-11-15 거절 학습 리뷰 상-1): 꺼짐 변형은 숫자를 그리기
    # **전에** 글리프 렌더를 건너뛴다(설계 §1 표 3행 원문). 드로우 함수들은
    # rng 를 소비하지 않으므로 건너뛰어도 난수 흐름이 그대로다 — 같은 시드의
    # 정상 렌더와 몸체·유리·보조 표기·반사·그림자가 전부 동일하고 숫자만
    # 없다. 완성본을 지우면(구판 _erase_digits) 영분산 채움과 반사 이음매가
    # 남아 '음성 지문'이 된다(리뷰 실측: 지운 영역 std 0.00, 경계 단차 >12).
    if not skip_digits:
        for j in range(n_vis):
            ch = label[j]
            _f = None
            if isinstance(seg_feat, list):
                _f = seg_feat[j]
            elif seg_feat and seg_feat[0] == j:
                _f = seg_feat[1]
            _draw_digit_uniform(img, x0 + j * pitch, y0, dh, ch, glyph_w,
                                ink_digit, variant, glyph_cache,
                                plane=glyph_plane, feat=_f,
                                stroke_plane=stroke_plane,
                                stroke_base=(j + 1) * 16, stroke_reg=stroke_reg)
            if _unit_mmol and j == n_vis - 1 and n_vis >= 2:
                # 154차 — 소수점 도트는 표시 단위 결정(display_unit='mmol_l')이
                # 내리는 그림이다. 값 숫자를 그린 **직후 같은 평면에** 그려서
                # 도트가 뒤의 합성·광학·워프를 숫자와 똑같이 통과하게 한다
                # (153차까지의 호출부 훅과 같은 타이밍 — 봉인 재렌더 보존).
                # OFF(skip_digits)·1자리 값에서는 그리지 않는다(기존 규칙 보존).
                _dec_rect[0] = _draw_dec_dot(
                    img, x0 + (n_vis - 2) * pitch, glyph_w,
                    x0 + (n_vis - 1) * pitch, y0, dh, ink_digit,
                    plane=glyph_plane, stroke_plane=stroke_plane)
        for j in range(lead):           # 빈 슬롯 잔상 — 쿼드 안(필드 전체 폭)
            gx_ = x0 - (lead - j) * pitch if align != "left" \
                else x0 + field_w + j * pitch
            if align != "left" and gx_ < px0 + 2:
                continue
            if align == "left" and gx_ + glyph_w > px1 - 2:
                continue
            _draw_ghost(img, gx_, y0, dh, glyph_w, ink_digit, variant, ghost,
                        glyph_cache, segs=slot_segs)
    dropped = []
    used_texts = set()   # 같은 문자열을 한 패널에 반복하지 않는다(몽타주 규칙)

    def maybe(placed, name):
        if not placed:
            dropped.append(name)
        return placed

    band_top, band_bot = y0 - pad_y, y0 + dh + pad_y
    band_l, band_r = fx0 - pad_x, fx0 + field_all_w + pad_x
    last_r = x0 + field_w

    # 보조 글자 크기 — 패널당 하나(AC#3, 카드 2026-09-13). 큰 숫자(dh)와
    # 보조(aux_h) 2종이 최대다. 실사진 722(Gmate)가 그렇다: 값·시간·단위·
    # days 줄의 보조 글자가 전부 같은 높이다. 구판은 요소별로 0.10~0.42dh
    # 여덟 종을 독립 계산해 한 패널에 4~5종이 났다(blind 8/8 지적).
    aux_h = max(7, int(dh * (0.17 if lay is not None
                             else rng.uniform(0.15, 0.19))))
    # 38차 rows 영역(2026-11-25): 보조 줄(시간·날짜)을 혈당 숫자 대비 비율로
    # 키운다. 위 식이 먼저 난수를 소비하므로 흐름은 그대로고 두 팔이 같은 값을 쓴다.
    if (options.get("confuse") or {}).get("aux_h_frac"):
        aux_h = max(7, int(dh * float(options["confuse"]["aux_h_frac"])))
    # 보조 글자의 굵기·기울기는 큰 숫자와 같은 DSEG 변형에서 파생(사람 리뷰
    # 2026-09-13: 세그먼트도 여러 종류). 한 패널 안에선 한 가지, 패널 사이엔
    # Light/Regular/Bold × 이탤릭이 섞인다(변형 분포는 _pick_variant 근거).
    aux_slant = SEG_SLANT if "Italic" in variant else 0.0
    # 보조 글자의 숫자도 큰 숫자와 같은 DSEG 변형을 쓴다 — 한 화면에 글리프
    # 체계가 둘이면 사람 눈에 바로 보인다(2026-09-13).
    _aux_cache = {}

    def _dmask(ch, hh):
        key = (ch, hh)
        if key not in _aux_cache:
            _aux_cache[key] = _glyph_mask(ch, variant, hh)
        return _aux_cache[key]

    def _dw(hh):
        m = _dmask("8", hh)
        return m.shape[1] if m is not None else None
    # 가로형 칼럼은 폭이 좁다 — 가장 긴 항목(시간 '00:00 PM')이 들어가도록
    # 보조 글자를 줄인다. 안 줄이면 단위·시간이 통째로 배치 실패로 빠져 칼럼이
    # 비어 나온다(2026-09-13 실측: UltraMini 칼럼 폭 유리의 19%).
    # 크기 종수는 늘지 않는다 — 가로형 패널의 보조 글자는 이 칼럼뿐이다.
    if _wide_t is not None and not _wide_row:
        _right_col = (fx0 + field_all_w / 2) < (px0 + px1) / 2
        _cw_est = ((px1 - 4) - (band_r + max(6, int(dh * 0.12))) if _right_col
                   else (band_l - max(6, int(dh * 0.12))) - (px0 + 4))
        if _cw_est > 20:
            # 실제로 들어갈 항목 중 가장 긴 것에 맞춘다(고정 문자열로 잡으면
            # 기기 표기가 그보다 길 때 또 탈락한다). mmol/L 렌더는 mmol/L 로
            # 잰다 — mg/dL 보다 넓은 글자를 대표로 안 넣으면 칼럼 보조 글자가
            # mmol/L 폭에 못 들어가 통째로 빠진다(153차).
            _probe = [(_unit_mmol_text
                       if _unit_mmol_text is not None else
                       (profile.get("unit") or {}).get("texts", ["mg/dL"])[0]),
                      "00-00"]
            _tf = (profile.get("time") or {}).get("fmts")
            _probe.append(_tf[0].format(h02="00", m02="00", M="0", M02="00",
                                        d="0", d02="00", am="pm", AM="PM")
                          if _tf else "00:00 PM")
            while (aux_h > 8 and max(seg_text_width(t, aux_h, aux_slant, _dw(aux_h))
                                     for t in _probe) > _cw_est):
                aux_h -= 1
    _seg_w = SEG_WEIGHTS[seg_weight_from_variant(variant)]
    aux_t = max(2, int(round(aux_h * _seg_w)))

    def _auxt(h):
        """높이 h 의 보조 글자 획 두께 — 굵기는 높이에 비례한다.

        구판은 어느 조각에나 aux_t(=aux_h 기준) 를 그대로 먹였다. 절반
        크기로 그린 am/pm 이 큰 글자와 같은 굵기를 쓰니 **혼자 볼드로**
        보였다(사람 지적 2026-09-15, 도루코 프리미엄). 획 굵기는 글자의
        성질이 아니라 **크기의 함수**다 — 같은 액정에서 작은 글자만 굵을
        수는 없다."""
        return max(2, int(round(float(h) * _seg_w)))

    text_heights = {dh}   # 그은 글자 높이 기록(AC#3 — validate 하드 검사)

    # 기기 고정 배치 도구(2026-09-13 재구조): lay 는 요소 자리가 기기별로
    # 하나다 — place_fixed 로 두고, 밴드 아래 요소는 같은 x 구간이면 다음
    # 행으로 쌓는다(실물도 시간줄 위에 days 줄이 쌓인다).
    _below_row1 = []

    def _place(x, y, w, h, name, alts=()):
        if lay is not None:
            return placer.place_fixed(x, y, w, h, name)
        return placer.try_place(x, y, w, h, name, alternates=alts)

    _region_used = {}

    def _rplace(region, w, h, name, align="center", valign="middle", pad=None):
        """영역 안에 놓는다 — 자리가 영역으로 정해지므로 장마다 흔들리지
        않는다(2026-09-15). 못 놓으면 False 를 돌려주고 **밀어내지 않는다**.

        구판은 `_place(x0, band_top - h - 4, ..., alts=((x0, band_bot + 4),))`
        처럼 밴드 기준 좌표에 후보를 달았다. x0 는 값의 자릿수에 따라 움직이고
        (2자리면 한 칸 오른쪽) 후보가 막히면 위/아래가 뒤바뀌어서, 같은 기기인데
        장마다 GLU 가 다른 칸에 떴다(검사 5 slot-stable).

        영역이 없으면(무명 풀·가로형 행형) None 을 돌려 옛 경로가 받게 한다.
        """
        if _region_lay is None or not _region_lay.has(region):
            return None
        reg = _region_lay[region]
        m = pad if pad is not None else max(2.0, 0.02 * reg.h)
        used = _region_used.setdefault(region, [])
        r = lplace(reg, float(w), float(h), align=align, valign=valign,
                   margin=m, used=tuple(used))
        if r is None:
            return False
        used.append(r)
        return placer.place_fixed(int(round(r.x0)), int(round(r.y0)),
                                  int(w), int(h), name)

    def _below_y(x_, w_, near=False):
        """밴드 아래 요소의 y — 유리 '바닥'에 붙인다(사람 지적 2026-09-13:
        아래 공백이 과장 더해 40%다). 구판은 밴드 바로 밑(band_bot+4)에
        붙여서, 밴드가 화면 위쪽에 앉는 기기는 아래가 통째로 비었다.
        두 줄이 겹치면 바닥에서 위로 쌓는다 — 실물도 맨 아래줄이 바닥에
        붙고 그 위에 한 줄이 더 온다."""
        if lay is None:
            return band_bot + 4
        # near=True 는 '값 바로 아래' — 단위가 여기다. 단위는 날짜보다 혈당
        # 표시에 가까워야 한다(사람 지시 2026-09-13). 날짜·시간은 바닥이다.
        if near:
            return band_bot + max(4, int(ph * 0.02))
        _pad_b = max(4, int(ph * 0.03))
        row1 = py1 - _pad_b - aux_h
        row2 = row1 - aux_h - max(4, int(ph * 0.02))
        for bx0, bx1 in _below_row1:
            if x_ < bx1 + 6 and bx0 < x_ + w_ + 6:
                return max(band_bot + 4, row2)
        _below_row1.append((x_, x_ + w_))
        return max(band_bot + 4, row1)

    def _rowx(w_, align_):
        """보조 줄(dotrow_*)의 x — 프로파일이 정한 가로 정렬(2026-09-15).

        구판은 `_gx(0.06)` 하나뿐이라 모든 기기가 왼쪽 붙박이였다. 도루코
        프리미엄은 실촬에서 날짜·시간 줄이 오른쪽에 붙는다. 정렬은 기기의
        성질이므로 코드가 아니라 프로파일이 말한다."""
        if align_ == "right":
            return _gx(0.94) - int(w_)
        if align_ == "center":
            return _gx(0.5) - int(w_) // 2
        return _gx(0.06)

    def _gx(f):
        """캔버스가 아니라 유리의 좌표계 — 구판 int(W*f) 슬롯은 마진이 깊으면
        유리 밖(드롭)으로 나갔다(2026-09-13 실측: active px0=216 vs 0.08W)."""
        return int(px0 + f * pw) if lay is not None else int(W * f)

    # ── 가로형 정보 배치 — 가로형 렌더에만(세로형 경로 무손상, AC#2) ──────
    # 실측 두 가족(정본 band.wide_raw n=39 + 눈검 9장, 2026-09-12):
    #   측면 칼럼형(27/39, band_w<0.75) — 숫자줄 옆에 단위·시간·날짜가 세로로
    #     쌓인다. 근거 951(3:47 PM·7-6·mg/dL·M)·1091(mg/dL·9:09 AM·26.5.2)·
    #     497(mg/dL 세로스택)·1590·1612(UltraMini). v0 재평가에서 검출기가 이
    #     칼럼을 숫자줄로 오인한 것이 최대 약점이었다.
    #   하단 행형(12/39, band_w>=0.75) — 숫자줄 아래 단위·시간 가로 행.
    #     근거 821(DATE·AM 1.29·12:23)·971(mg/dL·AM 9:48)·66(26·PM·12:36)·
    #     497 하단(1/10·11:38 AM).
    # GEN6 코드 화면(2026-11-17): 단위는 **CODE 로 교체**(같은 배치 슬롯).
    # 와이드 칼럼·하단행·세로형 모두 이 교체 뒤에 _ut 를 뽑는다.
    # 식전식후·메모리·GLU 만 억제. 실물 근거 DC238 11번.
    # 코드 화면: 텍스트만 교체한다. 위치·크기·h·p·gap 전부 프로파일의
    # 기존 unit 선언을 그대로 — 레이아웃 시스템이 알아서 배치한다(사람
    # 지시 2026-11-17 "프로파일에 정의돼 있지 않냐"). 식전식후·메모리·GLU
    # 만 억제. 실물 근거 DC238 11번.
    if screen_mode == "code":
        _u_base = dict(profile.get("unit") or {})
        _u_base["texts"] = ["CODE"]
        # p=1.0 필수: CODE 라벨은 코드 화면의 유일한 구분 신호다. 프로파일의
        # 원래 p(0.7 등)를 물려받으면 CODE 없는 코드화면이 나온다(로그로
        # 발견 2026-11-17: onetouch_ultramini p=0.7 → 30% 스킵 + 와이드
        # 칼럼 _shown 0.8 → 추가 20% 스킵 = 44% CODE 소실).
        _u_base["p"] = 1.0
        if "pos" not in _u_base:
            _u_base.update({"pos": "below-center",
                            "gap": (3, 8), "dx": 0.0})
        profile = {**profile, "unit": _u_base, "meal": None,
                   "mem": None, "glulabel": None}
    if _wide_t is not None:
        _uts = (profile.get("unit") or {}).get("texts") or LCD_UNITS
        _ut = _uts[zlib.crc32(pid.encode("utf-8")) % len(_uts)] \
            if (profile.get("unit") or {}).get("texts") else \
            _uts[rng.randrange(len(_uts))]
        # 153차 — mmol/L 렌더는 단위 글자만 mmol/L 로 덮어쓴다. 위 선택식을
        # 그대로 돌린 뒤 덮는다 — generic 풀 rng.randrange 소비를 빼면 난수
        # 흐름이 밀려 같은 시드의 시간·날짜·배치가 통째로 바뀐다. 덮어쓰기만
        # 하면 전후 픽셀 차이가 단위 글자 하나로 국한된다.
        if _unit_mmol_text is not None:
            _ut = _unit_mmol_text
        if _wide_t[0] < 0.75:
            # 칼럼 쪽: 밴드가 유리 왼쪽에 치우쳤으면 오른쪽, 아니면 왼쪽
            _right = (fx0 + field_all_w / 2) < (px0 + px1) / 2
            _cg = max(6, int(dh * 0.12))
            # 칼럼도 **영역**이 있으면 그 영역을 쓴다(2026-09-15). 구판은
            # px0/px1 에서 4px 만 띄워 유리 가장자리에 바로 붙었고, 세로로도
            # py0+6 에서 시작해 위쪽에 딱 붙었다 — 사람 지적: "오른쪽 날짜와
            # 시간 같은 게 패딩이 없어서 위로 붙은 게 문제. 이런 걸 디바이스
            # 프로파일에 넣으라고". 패딩은 REGIONS 의 pad 가 정한다.
            _creg = (_region_lay[LCOLUMN_R]
                     if _region_lay is not None and _region_lay.has(LCOLUMN_R)
                     else None)
            if _creg is not None:
                _cx0, _cx1 = int(round(_creg.x0)), int(round(_creg.x1))
                _cy_top, _cy_bot = int(round(_creg.y0)), int(round(_creg.y1))
            elif _right:
                _cx0 = min(band_r + _cg, px1 - 10)
                _cx1 = px1 - 4
                _cy_top, _cy_bot = py0 + 6, py1 - 2
            else:
                _cx0 = px0 + 4
                _cx1 = max(band_l - _cg, px0 + 10)
                _cy_top, _cy_bot = py0 + 6, py1 - 2
            _cw = _cx1 - _cx0
            if _cw > 26:
                # 칼럼 항목도 기기 고정이다 — UltraMini 8장 전부 시간·날짜·
                # 단위가 같은 자리에 쌓여 있다(1588·1590·1593·1596·1598·1602).
                # 'M'(메모리 회상)만 상태성이다.
                # 쌓는 순서는 실물대로 시간 -> 날짜 -> 단위다
                # (1588 '7:10PM / 8-20 / mg/dL', 1596·1598·1602 동일).
                _items = []
                if _shown("wide:time", 0.8):
                    _items.append(("time", _dot_time_text(
                        rng, ident["time_fmt_i"] if ident else None,
                        (profile.get("time") or {}).get("fmts"))))
                if _shown("wide:date", 0.6):
                    _items.append(("date", f"{rng.randint(1, 12)}-"
                                           f"{rng.randint(1, 31)}"))
                if screen_mode == "code" or _shown("wide:unit", 0.8):
                    _items.append(("unit", _ut))
                if rng.random() < (0.5 if ident is not None else 0.3):
                    _items.append(("mem", "M"))
                # 칸을 고정한다(2026-09-15). 구판은 켜진 항목만 위에서부터
                # 쌓아서, 시간이 꺼진 장은 날짜가 시간 자리로 올라왔다
                # (검사 5: wide:date -> [2, 5]). 실물 액정은 칸이 고정이고
                # 꺼진 칸은 그냥 비어 있다 — 세그먼트가 안 켜질 뿐이다.
                _ORDER = ("time", "date", "unit", "mem")
                _slot_h = max(aux_h + 2,
                              int((_cy_bot - _cy_top) / float(len(_ORDER))))
                _on = dict(_items)
                for _si, _nm in enumerate(_ORDER):
                    if _nm not in _on:
                        continue          # 그 칸은 비워 둔다
                    _txt = _on[_nm]
                    _h_ = aux_h
                    _cy_ = _cy_top + _si * _slot_h
                    _tw_ = seg_text_width(_txt, _h_, aux_slant, _dw(_h_))
                    if _tw_ > _cw or _cy_ + _h_ > _cy_bot:
                        continue
                    if maybe(placer.try_place(_cx0 + (_cw - _tw_) // 2, _cy_,
                                              _tw_, _h_, f"wide:{_nm}"),
                             f"wide:{_nm}"):
                        _r = placer.rects[-1]
                        _draw_text(img, _r[0], _r[1], _txt, _h_, ink_small,
                                  f"wide:{_nm}", heights=text_heights, thick=aux_t, slant=aux_slant,
                                  digit_mask=_dmask, digit_w=_dw(aux_h))
                        used_texts.add(_txt)
                        if _nm == "unit":
                            _unit_drawn[0] = _txt
                        _cy_ = _r[3] + max(6, int(dh * 0.10))
            # 칼럼에서 CODE(=unit) 가 못 들어간 경우 — 하단행으로 물러난다.
            # wide_unknown 의 unit pos="below-right" 는 하단행 위치다.
            # _cw<=26 이면 칼럼·하단행·세로형 세 경로 모두에서 떨어진다.
            if screen_mode == "code" and _ut == "CODE" \
                    and "CODE" not in used_texts:
                _ry = min(int(y0 + dh + max(4, int(dh * 0.10))),
                          int(qy0 + band_h - aux_h - 4))
                if _ry > y0 + dh - 2 and _ry + aux_h < qy0 + band_h:
                    _tw_ = seg_text_width(_ut, aux_h, aux_slant, _dw(aux_h))
                    if qx0 + 10 + _tw_ < fx0 or _tw_ < qw:
                        _draw_text(img, max(int(qx0) + 10, int(qx0 + qw - 10 - _tw_)),
                                  _ry, _ut, aux_h, ink_small, "wide",
                                  heights=text_heights, thick=aux_t,
                                  slant=aux_slant)
                        used_texts.add(_ut)
                        if _ut == "CODE" or _unit_mmol_text is not None:
                            _unit_drawn[0] = _ut
        else:
            # 하단행형 — 정보행은 쿼드 안(밴드 예약 영역)이라 Placer 없이 그린다.
            # 배치 근거: 821(DATE·AM 1.29·12:23)·971(mg/dL·AM 9:48)·
            # 66(26·PM·12:36)·497 하단(1/10·11:38 AM) — 단위 좌·시간 우.
            _ry = min(int(y0 + dh + max(4, int(dh * 0.10))),
                      int(qy0 + band_h - aux_h - 4))
            if _ry > y0 + dh - 2 and _ry + aux_h < qy0 + band_h:
                if rng.random() < 0.85:
                    _tw_ = seg_text_width(_ut, aux_h, aux_slant, _dw(aux_h))
                    if qx0 + 10 + _tw_ < fx0:
                        _draw_text(img, qx0 + 10, _ry, _ut, aux_h, ink_small,
                                  "wide", heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
                        used_texts.add(_ut)
                        _unit_drawn[0] = _ut
                if rng.random() < 0.8:
                    _tt = _dot_time_text(rng)
                    _tw2 = seg_text_width(_tt, aux_h, aux_slant, _dw(aux_h))
                    _tx = int(qx0 + qw - 10 - _tw2)
                    if _tx > fx0 + field_all_w + 6:
                        _draw_text(img, _tx, _ry, _tt, aux_h, ink_small,
                                  "wide", heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
                        used_texts.add(_tt)

    # ── 액정 요소 — 전부 실폭 재서 배치, 패널 밖으로 못 나가게(AC#12) ──────
    # 가로형은 단위를 칼럼/하단행이 담당한다(위) — 프로파일 unit 요소는 세로형만.
    u = profile.get("unit")
    if u and _shown("unit", u["p"]) and _wide_t is None:
        # 단위 표기는 기기의 성질이다 — 같은 기기가 어떤 장은 mg/dL, 어떤 장은
        # mg/dl 이면 실물에 없는 변형을 가르친다(2026-09-12 정정). 프로파일이
        # 선언한 texts 를 쓰고, 여러 개면 프로파일 id 로 결정적으로 고른다.
        # 미식별 잔여 풀(generic_v1)만 전역 변형에서 뽑는다 — 그건 여러 기기를
        # 뭉뚱그린 풀이라 장마다 달라도 된다.
        _uts = u.get("texts")
        if _uts:
            ut = _uts[zlib.crc32(pid.encode("utf-8")) % len(_uts)]
        else:
            ut = LCD_UNITS[rng.randrange(len(LCD_UNITS))]
        # 153차 — mmol/L 덮어쓰기(가로형 칼럼과 같은 근거: rng 흐름 보존).
        if _unit_mmol_text is not None:
            ut = _unit_mmol_text
        # 높이는 aux_h 로 통일(AC#3) — 실사진 722 는 단위·시간이 같은 높이다.
        # 다만 **기기마다 다르다**: Gmate 는 mg/dL 이 날짜·시간 줄보다 작다
        # (사람 눈검 2026-09-15, 실촬 대조). 그래서 프로파일이 배수를 선언할
        # 수 있게 열어 둔다 — 기본 1.0 이라 선언하지 않은 기기는 그대로다.
        uh = max(6, int(round(aux_h * float(u.get("h", 1.0)))))
        # gap 은 below-* 에서 쓰이지 않는다(간격은 hug 가 정한다). 그런데
        # 무조건 꺼내고 있어서, 선언에서 빼면 KeyError 로 렌더가 죽었다
        # (에디터에서 unit 을 다시 넣으면 재현, 2026-09-15). 기본값을 둔다.
        _ugp = u.get("gap", (3, 8))
        ug = int(sum(_ugp) / 2) if lay is not None else int(rng.uniform(*_ugp))
        tw = seg_text_width(ut, uh, aux_slant)
        pos = u["pos"]
        # 단위는 혈당 값과 같은 줄에 놓이지 않는다(사람 규칙 2026-09-13,
        # raw Case 9). 근거 사진 9종 전부 숫자 '아래 오른쪽'이다 — 842(gmate)
        # ·1058(onetouch)·1911(caresens)·228(gc_ms_one)·475(acura)·267
        # (instant)·120(dorucos)·1186(performa)·1781(green_doctor).
        # 프로파일이 같은 줄 자리를 선언하면 여기서 죽는다.
        assert pos not in ("right-baseline", "right-mid", "left-mid"), \
            f"단위가 값과 같은 줄이다: {pid} pos={pos}"
        if pos == "below-right":
            # 숫자 필드 오른끝에 맞춰 값 '바로 아래'. 단위는 날짜보다 값에
            # 가깝다(사람 지시 2026-09-13).
            _ux = max(px0 + 2, min(px1 - 2 - tw, last_r - tw))
            cands = [(_ux, _below_y(_ux, tw, near=True)),
                     (px1 - 2 - tw, _below_y(px1 - 2 - tw, tw, near=True))]
        elif pos == "right-baseline":
            cands = [(last_r + ug, y0 + dh - uh), (last_r + ug, y0 + (dh - uh) // 2)]
        elif pos == "right-mid":
            cands = [(last_r + ug, y0 + (dh - uh) // 2), (last_r + ug, band_bot + 4)]
        elif pos == "left-mid":
            cands = [(x0 - ug - tw, y0 + (dh - uh) // 2),
                     (px0 + 2, band_bot + 4)]
        elif pos == "above-right":
            cands = [(last_r - tw, max(py0 + 2, band_top - uh - 4)),
                     (last_r - tw, py0 + 2)]
        else:  # below
            _ux0 = _gx(0.4)
            cands = [(_ux0, _below_y(_ux0, tw)), (px0 + 2, band_bot + 4)]
        if lay is None:
            cands = cands + [(px0 + 2, band_bot + 4), (px1 - 2 - tw, band_bot + 4)]
        # below-* 단위의 **세로 자리는 hug 가 정한다** — 밴드 아랫변에서
        # hug*숫자높이 만큼 떨어진다. 기기 속성이다(사람 지침 2026-09-15:
        # "세로형일 때 mg/dL 이 숫자에 더 바싹 붙는다. 위에 있든 아래 있든
        # 녹색사각형이 mg/dL 을 자를 만큼 일부 기기들이 그러해").
        # 기준선은 **숫자 아랫변**이다(밴드 아랫변이 아니다). 밴드에서 재면
        # hug=0 이어도 밴드 여백(BAND_MARGIN 0.10)만큼 늘 떠 있다 — 사람
        # 지적 2026-09-15: "hug 가 0일 때도 충분히 안 붙는다".
        #   hug=0     숫자에 닿는다(가장 바싹)
        #   hug=0.10  밴드 경계
        #   hug=0.22  기본
        #
        # 구판은 valign="top" 으로 bottom 영역 맨 위에 **고정**했다. 그래서
        # hug 를 0 으로 줘도 0.45 로 줘도 간격이 64px 로 같았다(실측
        # 2026-09-15). 선언이 코드에 닿지 않는 자리였다.
        #
        # 가로 자리는 여전히 영역이 정한다 — 밴드 기준 x 는 값 자릿수에 따라
        # 흔들린다(검사 5: onetouch_ultra:unit [7,8]).
        _up = None
        if pos.startswith("below"):
            _hug = float(u.get("hug", 0.22))
            _uy = int(round(y0 + dh + _hug * dh))
            if _region_lay is not None and _region_lay.has(LBOTTOM):
                _reg = _region_lay[LBOTTOM]
                if pos.endswith("center"):
                    # 가운데의 기준은 유리가 아니라 **숫자 필드**다 — 숫자가
                    # 오른쪽 정렬인 기기에서 유리 가운데로 잡으면 단위만
                    # 왼쪽으로 밀린다(glulabel top-center 와 같은 이유).
                    # dx 는 거기서 더 밀 양(숫자 필드 폭 대비, + 가 오른쪽).
                    # 실물이 정확히 가운데인 기기는 드물다 — Gmate 는 조금
                    # 오른쪽이다(사람 눈검 2026-09-15).
                    _ux_ = int(round(fx0 + field_all_w / 2 - tw / 2
                                     + float(u.get("dx", 0.0)) * field_all_w))
                    _ux_ = max(int(round(_reg.x0)) + 2,
                               min(int(round(_reg.x1)) - tw - 2, _ux_))
                else:
                    _ux_ = (int(round(_reg.x1)) - tw - 2 if pos.endswith("right")
                            else int(round(_reg.x0)) + 2)
                # 유리를 벗어나지 않게만 당긴다 — 내용을 자르지 않는다.
                _uy = min(_uy, int(round(_reg.y1)) - uh - 2)
                _up = _place(_ux_, _uy, tw, uh + 2, "unit") or None
            if _up is None:
                # 그 자리에 못 놓으면(이웃과 겹침 등) 영역 배치로 물러선다.
                _up = _rplace(LBOTTOM, tw, uh + 2, "unit",
                              align=("right" if pos.endswith("right")
                                     else "center" if pos.endswith("center")
                                     else "left"),
                              valign="top")
        if _up is None:
            _up = _place(cands[0][0], cands[0][1], tw, uh + 2, "unit",
                         alts=cands[1:])
        if maybe(_up, "unit"):
            r = placer.rects[-1]
            _draw_text(img, r[0], r[1], ut, uh, ink_small, "unit",
                      heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
            used_texts.add(ut)
            _unit_drawn[0] = ut

    meal = profile.get("meal")
    if meal and _shown("meal", meal["p"]):
        mt = meal["texts"][rng.randrange(len(meal["texts"]))]
        tw = seg_text_width(mt, aux_h, aux_slant, _dw(aux_h))
        if maybe(_place(last_r + int(dh * 0.1), band_bot - aux_h, tw,
                        aux_h + 2, "meal",
                        alts=((px1 - 2 - tw, band_bot - aux_h),)), "meal"):
            r = placer.rects[-1]
            _draw_text(img, r[0], r[1], mt, aux_h, ink_small, "meal",
                      heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
            used_texts.add(mt)

    # 메모리 표기(mem/memory/M)는 한 기기에 한 종류다 — 문자열이 달라도 같은
    # 라벨 부류이므로 하나를 쓰면 부류 전체를 소진 처리한다. used_texts 가
    # 문자열 단위라 이 처리를 빼면 mem 과 memory 가 한 화면에 같이 뜬다
    # (2026-09-12 montage_fix3 실측 — 12장 중 5장).
    mk = profile.get("mem")
    if mk and _shown("mem", mk["p"]):
        mh = aux_h
        mtxt = {"mem": "mem", "memory": "memory", "M": "M"}.get(mk["kind"], "M")
        mtw = seg_text_width(mtxt, mh, aux_slant)
        _mp = None
        if mk["pos"] in ("top-left", "top-right"):
            _mp = _rplace(LTOP, mtw, mh, "mem",
                          align="left" if mk["pos"].endswith("left") else "right",
                          valign=mk.get("valign", "middle"))
        if mk["pos"] == "top-left":
            cands = ((_gx(0.06), py0 + 4), (_gx(0.08), band_top - mh - 4))
        elif mk["pos"] == "top-right":
            cands = ((_gx(0.6), py0 + 4), (_gx(0.6), band_top - mh - 4))
        elif mk["pos"] == "below-left":
            _mx0 = _gx(0.06)
            cands = ((_mx0, _below_y(_mx0, mtw)), (_mx0, py1 - 2 - mh))
        else:  # right-of-digits
            cands = ((last_r + int(glyph_w * 0.4), y0 + (dh - mh) // 2),
                     (last_r + int(glyph_w * 0.4), py0 + 4))
        cands = [(cx_, cy_) for cx_, cy_ in cands]
        if _mp is None:
            _mp = _place(cands[0][0], cands[0][1], mtw, mh, "mem",
                         alts=cands[1:])
        if maybe(_mp, "mem"):
            r = placer.rects[-1]
            if mk["kind"] == "M-box":
                # 상자 폭은 실제 그은 폭(seg_text_width) 기준 — 구판 mh+2 는
                # 'M' 진폭(셀+간격)보다 좁아 글자가 상자를 뚫었다.
                cv2.rectangle(img, (r[0] - 2, r[1]),
                              (r[0] + seg_text_width("M", mh, aux_slant) + 2,
                               r[3]), ink_small, 1)
                _draw_text(img, r[0], r[1], "M", mh, ink_small, "mem",
                          heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
                used_texts |= _MEM_VARIANTS
            else:
                t = {"mem": "mem", "memory": "memory", "M": "M"}.get(
                    mk["kind"], "M")
                _draw_text(img, r[0], r[1], t, mh, ink_small, "mem",
                          heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
                used_texts |= _MEM_VARIANTS

    gl = profile.get("glulabel")
    if gl and _shown("glulabel", gl.get("p", 0)):
        gtw = seg_text_width("GLU", aux_h, aux_slant, _dw(aux_h))
        # 자리는 top 영역이고, 그 안의 가로 정렬은 기기가 정한다(2026-09-15).
        # 구판은 left 로 못박혀 있었다 — Green Doctor 는 GLU 가 **혈당 숫자
        # 바로 위 가운데**다(사람 눈검, 근거 1781·2498).
        #
        # top-center 는 영역 가운데가 아니라 **숫자 필드 가운데**다. 영역
        # 가운데로 잡으면 유리 기준이라, 숫자가 오른쪽 정렬인 기기에서 GLU 만
        # 왼쪽으로 밀려 '숫자 위'가 아니게 된다.
        _gpos = gl.get("pos", "top-left")
        # 상단 줄 안에서 위/가운데/아래 — 한 기기에서 GLU 와 M 이 **서로 다른
        # 행**인 경우가 있다(Green Doctor, 사람 눈검 2026-09-15). 둘 다
        # valign="middle" 이면 겹침 회피가 둘을 좌우로 밀어 한 줄에 세운다.
        _gva = gl.get("valign", "middle")
        if _gpos == "top-center" and _region_lay is not None                 and _region_lay.has(LTOP):
            _reg = _region_lay[LTOP]
            _gx_ = int(round(fx0 + field_all_w / 2 - gtw / 2))
            _gx_ = max(int(round(_reg.x0)) + 2,
                       min(int(round(_reg.x1)) - gtw - 2, _gx_))
            # hug 를 선언하면 줄(영역)이 아니라 **숫자 윗변**에서 잰다 —
            # 단위의 hug 가 숫자 아랫변에서 재는 것과 짝이다(사람 지시
            # 2026-09-15: "GLU 를 혈당숫자에 바짝붙여라"). 0 이면 숫자에 닿는다.
            # 영역 안으로만 당긴다 — 내용을 자르지 않는다.
            _ghug = gl.get("hug")
            if _ghug is not None:
                _gy_ = int(round(y0 - float(_ghug) * dh - aux_h))
                _gy_ = max(int(round(_reg.y0)) + 2,
                           min(int(round(_reg.y1)) - aux_h - 2, _gy_))
            else:
                _gy_ = (int(round(_reg.y0)) + 2 if _gva == "top"
                        else int(round(_reg.y1)) - aux_h - 2 if _gva == "bottom"
                        else int(round(_reg.y0 + (_reg.h - aux_h) / 2)))
            _gp = _place(_gx_, _gy_, gtw, aux_h, "glulabel") or None
        else:
            _gp = _rplace(LTOP, gtw, aux_h, "glulabel",
                          align="right" if _gpos.endswith("right") else "left",
                          valign=_gva)
        if _gp is None:
            _gp = _place(x0, max(py0 + 2, band_top - aux_h - 4), gtw, aux_h,
                         "glulabel", alts=((x0, band_bot + 4),))
        if maybe(_gp, "glulabel"):
            r = placer.rects[-1]
            _draw_text(img, r[0], r[1], "GLU", aux_h, ink_small, "glulabel",
                      heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
            used_texts.add("GLU")

    a = profile.get("arrow")
    if a and _shown("meter_arrow" if profile.get("meter") else "arrow",
                    a["p"]):
        # 1판에서 320px 용 size(18~30) 를 패널 배율로 곧이곧대로 키운 실수 대신,
        # 글리프 높이 비율로 잡는다 — 실관찰상 화살표는 숫자 높이의 2~3할.
        # 크기를 줄였다(사람 지시 2026-09-13) — 구판 0.24·dh 는 실물보다
        # 컸다. 실물 Instant 의 ▶ 는 숫자 높이의 1.5할쯤이다.
        s = max(6, int(dh * (0.15 if lay is not None
                             else rng.uniform(0.12, 0.20))))
        kinds = [k for k in a["kinds"] if k in LCD_ICONS]
        # 화살표-숫자 간격도 기기의 자리다(구판은 렌더마다 흔들렸다).
        _agp = a.get("gap", (3, 8))          # 없으면 기본값 — 죽지 않는다
        ag = int((sum(_agp) / 2 if ident is not None
                  else rng.uniform(*_agp)) * max(1, dh / 56.0))
        # lay 예약박스는 삼각형 잉크 폭(s) — 2s 박스로 잡으면 밴드 필드에
        # 걸려 하드 검사(overlaps)가 허위 양성을 낸다(실측 2026-09-13).
        _ab = s if lay is not None else 2 * s
        if profile.get("meter"):
            # 미터기 지시 화살표(AC#5): 세로 위치는 혈당값에 대응한다. 실측
            # Instant 34장(값 100~511, 2026-09-13 눈검 inst_all 시트): v100
            # 하단 · v119 하중단 · v123~126 중앙 · v131~135 중상단 · v141~150
            # 상단 상승 · v159+ 상단 포화. y=clamp((v-95)/70, 0, 1) (1=위)이
            # 34장 전부와 어울린다. 후보를 떠다니게 하지 않는다(구판 결함).
            yf = min(1.0, max(0.0, (value - 95) / 70.0))
            ay = int(py0 + 0.10 * (py1 - py0)
                     + (1.0 - yf) * 0.72 * (py1 - py0) - _ab // 2)
            cands = [(px1 - 2 - _ab, ay)]
        else:
            # 오른쪽으로 한정한다(사람 지시 2026-09-13). 구판은 왼쪽·아래까지
            # 후보로 두어 같은 기기에서 화살표가 돌아다녔다.
            ay = y0 + int(dh * 0.30)
            cands = [(last_r + ag, ay), (px1 - 2 - _ab, ay),
                     (px1 - 2 - _ab, band_top - _ab - 4)]
        # 이름을 미터기 여부로 가른다 — 미터기 화살표는 값에 따라 움직이는
        # 지시자라 자리 안정성 검사에서 면제된다(synth_check.MOVES_BY_DESIGN).
        # 일반 화살표는 고정이어야 하므로 면제되면 안 된다.
        _aname = "meter_arrow" if profile.get("meter") else "arrow"
        if maybe(_place(cands[0][0], cands[0][1], _ab, _ab, _aname,
                        alts=cands[1:]), _aname):
            r = placer.rects[-1]
            _icon(img, kinds[0] if ident is not None
                  else kinds[rng.randrange(len(kinds))],
                  (r[0] + r[2]) // 2, (r[1] + r[3]) // 2, s, ink_small)

    for kind, pos, p in profile.get("icons", []):
        # 구판은 lay·p>=0.85 에서 `rng.random() > 0.0` 이라 아이콘을 늘
        # 건너뛰었다(항상 그리려던 의도의 반대). _shown 이 그 자리다.
        if kind not in LCD_ICONS or not _shown(f"icon:{kind}", p):
            continue
        # non-lay(= generic_v1, POOL 품)은 크기까지 뽑는다 — GEN2 2026-10-05
        # 상한을 0.95 로 넓힌다: 1840·2074 은 gen1_v1 이 숫자가 아니라
        # 숫자급 크기 픽토그램에 상자를 놨다. 고정 기기(lay)의 아이콘은
        # 기기 형질이라 0.34 고정을 그대로 둔다.
        s = max(8, int(dh * (0.34 if lay is not None
                             else rng.uniform(0.28, 0.95))))
        # lay 예약박스는 잉크 폭(s) — 2s 박스는 밴드/이웃과 허위 겹침(arrow 와
        # 같은 사유). 중심은 구판 자리 그대로. right-mid 는 숫자 필드 오른쪽
        # 남은 띠에 맞게 크기를 줄인다 — 밴드가 유리의 9할을 쓰는 기기
        # (caresens 0.918·green_doctor 0.919)의 플래그는 실물도 가장자리에
        # 작게 붙는다.
        # 예약박스는 잉크 폭(s)으로 통일한다(GEN2 2026-10-05) — non-lay 의
        # 2s 예약은 큰 아이콘 축(0.95dh)에서 배치를 전멸시켰다(감사: generic
        # 판 icon rects 0). lay 와 같은 판정으로 바꾼다.
        _ib = s
        if lay is not None and pos in ("right-mid", "right-of-digits"):
            # 오른쪽 끝에 붙인다 — 크기는 숫자 필드 오른쪽 남은 폭이 정한다.
            _avail = max(0, px1 - 4 - (x0 + field_w))
            _ib = min(_ib, max(10, int(_avail)))
            s = _ib
            cands = ((px1 - 2 - _ib, y0 + int(dh * 0.45) - _ib // 2),)
            _placed = _place(cands[0][0], cands[0][1], _ib, _ib,
                             f"icon:{kind}")
            if _placed:
                r = placer.rects[-1]
                _icon(img, kind, (r[0] + r[2]) // 2, (r[1] + r[3]) // 2, s,
                      ink_small, pos=pos)
            maybe(_placed, f"icon:{kind}")
            continue
        _sh = (2 * s - _ib) // 2
        if pos == "top-right":
            cands = ((px1 - 2 - 2 * s + _sh, py0 + 2),
                     (px1 - 2 - 2 * s, band_top - 2 * s - 4))
        elif pos == "top-left":
            cands = ((px0 + 2, py0 + 2), (px0 + 2, band_top - 2 * s - 4))
        else:  # right-mid
            cands = ((px1 - 2 - 2 * s + _sh, y0 + int(dh * 0.45) + _sh),
                     (px1 - 2 - 2 * s, band_bot + 4))
        if maybe(_place(cands[0][0], cands[0][1], _ib, _ib,
                        f"icon:{kind}", alts=cands[1:]), f"icon:{kind}"):
            r = placer.rects[-1]
            _icon(img, kind, (r[0] + r[2]) // 2, (r[1] + r[3]) // 2, s,
                  ink_small, pos=pos)

    # 경쟁 인쇄(GEN2 2026-10-05) — 사람 원칙: "커다란 숫자글씨가 기준이
    # 되야 한다. 혈통·기기 모양과 무관하게." gen1_v1 잔여 실패 11장 중
    # 5장은 검출기가 숫자가 아니라 큰 인쇄물에 반응한 상자 훔침이었다
    # (1762·1781: 세리프 'GREEN' 인쇄에 상자, 숫자 97·104 는 또렷했음).
    # 숫자급 높이의 비숫자 글리프를 밴드 위쪽에 두고 라벨은 숫자줄만
    # 유지해 '큰 글자 = 밴드' 지름길을 끊는다. 범위는 COMP_PRINT_P 머리글
    # 참고 — green_doctor 실물 인쇄는 고정, generic_v1 은 뽑기다.
    _cp_text = None
    if pid == "green_doctor":
        _cp_text = "GREEN"                  # 실물(1762·1780·1781)
    elif pid == "generic_v1" and rng.random() < COMP_PRINT_P:
        _cp_text = _COMP_PRINT_TEXTS[rng.randrange(len(_COMP_PRINT_TEXTS))]
    if _cp_text is not None:
        _want = max(7, int(dh * (0.60 if pid == "green_doctor"
                                 else _COMP_PRINT_H[rng.randrange(
                                     len(_COMP_PRINT_H))])))
        # 높이를 내림차로 시도하고 자리도 여러 후보를 돌린다 — 고정 기기의
        # 상단 중앙은 glulabel·mem 이 이미 쓰는 일이 흔하다(GEN2P 두 번째
        # 감사: green_doctor 0/8, 원인은 glulabel 충돌). 밴드 오른쪽 후보는
        # 818 의 큰 mg/dL 옆 인쇄 재현. 0.28dh 미만은 경쟁 인쇄로서
        # 의미가 없어 그리지 않는다.
        for _frac in (1.0, 0.75, 0.5):
            _h = max(7, int(_want * _frac))
            if _h < 0.28 * dh:
                break
            _sc = _h / 22.0
            (_tw, _th), _bl = cv2.getTextSize(_cp_text,
                                              cv2.FONT_HERSHEY_TRIPLEX,
                                              _sc, 1)
            _tw = max(_tw, 4)
            _cands = [((px0 + px1 - _tw) // 2, py0 + 2),
                      (int(x0 + field_w) + 8, int(y0)),
                      (px1 - 6 - _tw, py0 + 2),
                      (px0 + 6, py0 + 2)]
            if _place(_cands[0][0], _cands[0][1], _tw, _h, "comp_print",
                      alts=_cands[1:]):
                r = placer.rects[-1]
                cv2.putText(img, _cp_text, (r[0], r[1] + _th),
                            cv2.FONT_HERSHEY_TRIPLEX, _sc, ink_small,
                            max(1, _h // 18), cv2.LINE_AA)
                _comp_print[0] = 1
                break

    # 도트매트릭스 줄은 실제로 도트 패널인 기기만(AC#1) — dorucos_premium
    # (dot_panel, 근거 120·694·695). 다른 프로파일의 dotrow_* 요소는 실사진이
    # 세그먼트라(228·800·1903·1911 확인, 2026-09-13) 세그먼트로 그린다.
    _dotp = bool(profile.get("dot_panel"))
    da = profile.get("dotrow_above")
    if da and _shown("dotrow_above", da["p"]):
        txt = da["texts"][(ident["dotrow_i"] if ident is not None
                           else rng.randrange(8)) % len(da["texts"])]
        if _dotp:
            glyph = aux_h
            wpx = dot_text_width(txt, aux_h)
            hpx = aux_h + 4
        else:
            glyph = None
            wpx = seg_text_width(txt, aux_h, aux_slant, _dw(aux_h))
            hpx = aux_h
        _da0 = _rowx(wpx, da.get("align", "left"))
        if maybe(_place(_da0, py0 + 2, wpx, hpx, "dotrow_above"),
                 "dotrow_above"):
            r = placer.rects[-1]
            if _dotp:
                dot_text(img, r[0], r[1], txt, glyph, ink_small)
            else:
                _draw_text(img, r[0], r[1], txt, aux_h, ink_small,
                          "dotrow_above", heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
            used_texts.add(txt)
    db = profile.get("dotrow_below")
    if db and _shown("dotrow_below", db["p"]):
        txt = _dot_time_text(rng, ident["time_fmt_i"] if ident else None,
                             db.get("fmts"))
        # 자리는 고정, 켜지는 세그먼트만 바뀐다(2026-09-15). 실제 문자열 폭으로
        # 예약하면 '9-1' 과 '12-31' 에서 줄 폭이 달라져 같은 기기의 점줄이
        # 장마다 다른 자리에 잡힌다(검사 5: gc_ms_one:dotrow_below [6, 7]).
        # 액정의 점줄은 칸 수가 정해져 있고 짧은 값은 칸을 비울 뿐이다 —
        # 그래서 **그 형식이 낼 수 있는 가장 넓은 문자열**로 폭을 예약한다.
        _txt_wide = _dot_time_text(rng, ident["time_fmt_i"] if ident else None,
                                   db.get("fmts"), widest=True)
        # am/pm 만 작게 그리는 기기가 있다 — 도루코 프리미엄은 날짜·시간
        # 높이의 절반이고 **윗선**에 맞춰 붙는다(사람 눈검 2026-09-15).
        # 프로파일이 `ampm`(aux_h 대비 배수)을 선언한 기기만 이 경로를 탄다.
        # 한 문자열로 그리면 조각마다 높이를 줄 수 없다.
        _amr = db.get("ampm")
        _amh = max(5, int(round(aux_h * float(_amr)))) if _amr else None
        _amv = db.get("ampm_valign", "bottom")

        def _split_ampm(txt_):
            """[(문자열, 높이), ...] — am/pm 토큰만 다른 높이로 가른다."""
            if not _amh:
                return None
            for _tok in ("am", "pm", "AM", "PM"):
                _i = txt_.find(_tok)
                if _i >= 0:
                    return [(txt_[:_i], aux_h), (_tok, _amh),
                            (txt_[_i + len(_tok):], aux_h)]
            return None

        _dparts = _split_ampm(txt)
        _dwide = _split_ampm(_txt_wide)
        if _dotp:
            glyph = aux_h
            wpx = dot_text_width(_txt_wide, aux_h)
            hpx = aux_h + 4
        elif _dwide:
            glyph = None
            wpx = sum(seg_text_width(a, b, aux_slant, _dw(b))
                      for a, b in _dwide if a)
            hpx = aux_h
        else:
            glyph = None
            wpx = seg_text_width(_txt_wide, aux_h, aux_slant, _dw(aux_h))
            hpx = aux_h
        _db0 = _rowx(wpx, db.get("align", "left"))
        if maybe(_place(_db0, _below_y(_db0, wpx), wpx, hpx,
                        "dotrow_below"), "dotrow_below"):
            r = placer.rects[-1]
            if _dotp:
                dot_text(img, r[0], r[1], txt, glyph, ink_small)
            elif _dparts:
                _cx = r[0]
                for _txt2, _h2 in _dparts:
                    if not _txt2:
                        continue
                    # 윗선/밑선 — 작은 조각을 어디에 붙일지는 기기의 성질이다.
                    _y2 = r[1] if _amv == "top" else r[1] + aux_h - _h2
                    _draw_text(img, _cx, _y2, _txt2, _h2, ink_small,
                              "dotrow_below", heights=text_heights,
                              thick=_auxt(_h2), slant=aux_slant,
                              digit_mask=_dmask, digit_w=_dw(_h2))
                    _cx += seg_text_width(_txt2, _h2, aux_slant, _dw(_h2))
            else:
                _draw_text(img, r[0], r[1], txt, aux_h, ink_small,
                          "dotrow_below", heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
            used_texts.add(txt)

    t = profile.get("time")
    # 가로형은 시간·날짜·단위를 칼럼/하단행이 이미 그렸다(위) — 여기서 또
    # 그리려다 배치에 실패하고 'time' 이 뺀 요소로 잡혔다(2026-09-13, n=150
    # 에서 8건). 단위(unit)와 같은 규칙으로 세로형에만 건다.
    if t and _wide_t is None and _shown("time", t["p"]):
        # 시간줄도 보조 글자 크기(AC#3 — 실사진 722 는 시간·단위가 같은 높이).
        # 7-세그 + 사각 점 콜론으로 그은다(구판 put_7seg_text 는 폭을 임의
        # 폭으로 늘려 숫자 비율이 깨졌다 — seg_text 는 글리프 비율 유지).
        # 프로파일이 표기 형식을 선언하면 그걸 쓴다 — 실물 Gmate 는 한 줄에
        # '날짜 AM/PM 시간' 이 같이 뜬다(사람 눈검 2026-09-15, 실촬 대조).
        # 구판은 HH:MM 으로 못박혀 있어 time.fmts 선언이 닿지 않았다.
        # 형식은 **기기의 것**이라 ident 로 고정하고 숫자만 렌더마다 뽑는다
        # (_dot_time_text 머리말). fmts 가 없으면 옛 동작 그대로다.
        _tfm = t.get("fmts")
        hh = (_dot_time_text(rng, fmt_i=(ident["dotrow_i"] if ident is not None
                                         else None), fmts=_tfm)
              if _tfm else
              f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}")
        # am/pm 만 작게·하단정렬로 그리는 기기가 있다 — 실물 Gmate 는 날짜와
        # 시간 사이의 'pm' 이 mg/dL 과 같은 크기로 밑선에 맞춰 붙는다
        # (사람 눈검 2026-09-15). 프로파일이 `ampm`(aux_h 대비 배수)을
        # 선언한 기기만 이 경로를 탄다 — 선언이 없으면 한 크기로 그린다.
        _amr = t.get("ampm")
        _ampm_h = max(5, int(round(aux_h * float(_amr)))) if _amr else None
        _parts = None          # [(문자열, 높이), ...] — 왼쪽부터
        if _ampm_h:
            for _tok in ("am", "pm", "AM", "PM"):
                _i = hh.find(_tok)
                if _i >= 0:
                    _parts = [(hh[:_i], aux_h), (_tok, _ampm_h),
                              (hh[_i + len(_tok):], aux_h)]
                    break
        if _parts:
            tw = sum(seg_text_width(a, b, aux_slant, _dw(b))
                     for a, b in _parts if a)
        else:
            tw = seg_text_width(hh, aux_h, aux_slant, _dw(aux_h))
        # 시간줄이 숫자 **위**인 기기가 있다 — ACCU-CHEK Instant 267·270 의
        # 맨 윗줄 '12:18am 10.5'. 구판에는 top-* 분기가 없어서 프로파일이
        # pos="top-left" 를 선언해도 조용히 below 로 떨어졌다. accuchek_active
        # 도 top-left 를 선언한 채 아래에 그려지고 있었다(2026-09-15).
        #
        # top 은 **영역**에 놓는다. 밴드 기준 좌표를 쓰면 값 자릿수에 따라
        # 흔들린다(_rplace 머리말). 영역에 못 놓으면 아래로 흘려보내지 않고
        # 그리지 않는다 — 흘려보내면 같은 기기에서 시간이 위아래를 오가
        # 검사 5(slot-stable)가 깨진다.
        _tpos = t["pos"]
        # 하단 행을 세 칸으로 나누는 기기가 있다 — 실물 Gmate 는 날짜(왼)·
        # am/pm(가운데)·시각(오른)이 한 줄에 나란히 뜨고, am/pm 만 mg/dL 과
        # 같은 크기로 밑선에 맞춰 작게 붙는다(사람 눈검 2026-09-15).
        #
        # 한 문자열로 그리면 가운데 정렬이 세 조각의 합에 걸려 am/pm 이
        # 가운데로 안 온다. 그래서 **세 요소로 나눠 각각 영역에 놓는다** —
        # 자리가 영역으로 정해지므로 값 자릿수에 흔들리지 않는다.
        # 이 경로는 pos="row-bottom" 을 선언한 기기만 탄다.
        if _tpos == "row-bottom" and _region_lay is not None                 and _region_lay.has(LBOTTOM):
            _dfm = t.get("date_fmt", "{M}-{d}")
            _hfm = t.get("hm_fmt", "{h02}:{m02}")
            _apm = "pm" if rng.random() < 0.5 else "am"
            _dtx = _dot_time_text(rng, fmt_i=0, fmts=[_dfm])
            _htx = _dot_time_text(rng, fmt_i=0, fmts=[_hfm])
            _aph = max(5, int(round(aux_h * float(t.get("ampm", 0.72)))))
            _bot = _region_lay[LBOTTOM]
            _base = int(round(_bot.y1)) - 2
            # 하단 행은 **고정 칸 셋**이고 각 칸 안에서 오른쪽에 붙는다
            # (사람 지침 2026-09-15: "모두 우측정렬로"). 왼쪽 정렬이면 한 자리
            # 달(9-3)과 두 자리 달(12-25)에서 오른쪽 끝이 움직인다 — 실물
            # 액정은 칸이 고정이고 값이 오른쪽부터 찬다. 숫자 필드가
            # align="right" 인 것과 같은 이유다.
            #
            # 칸 너비는 **그 형식이 낼 수 있는 가장 넓은 문자열**로 잡는다.
            # 균등 3등분으로 했더니 시각(188px)이 칸(168px)보다 넓어 옆 칸을
            # 침범해 통째로 빠졌다(2026-09-15 실측). 예약이 내용보다 좁으면
            # 요소가 조용히 사라진다.
            #
            # 오른쪽부터 쌓는다 — 오른쪽 끝(시각)이 유리에 붙어 고정되고,
            # 남는 여유는 왼쪽에 남는다.
            # 칸의 **순서**도 기기가 정한다 — Gmate 는 날짜·am/pm·시각인데
            # Green Doctor 는 am/pm·날짜·시각이다(사람 눈검 2026-09-15).
            _cells = {
                "date": (_dot_time_text(rng, fmt_i=0, fmts=[_dfm],
                                        widest=True), aux_h, "timedate", _dtx),
                "ampm": ("pm", _aph, "ampm", _apm),
                "time": (_dot_time_text(rng, fmt_i=0, fmts=[_hfm],
                                        widest=True), aux_h, "time", _htx),
            }
            _order = t.get("order") or ["date", "ampm", "time"]
            _wide = [_cells[k] for k in _order if k in _cells]
            _gapx = max(4, int(aux_h * 0.45))
            _cellw = [seg_text_width(w, h, aux_slant, _dw(h))
                      for w, h, _, _ in _wide]
            # 줄 전체를 어느 쪽에 붙일지도 기기가 정한다. 어느 쪽이든 **칸은
            # 최댓값으로 예약하고** 내용을 그 칸 안에 붙인다 — 그래야 한 자리
            # 달(9-3)과 두 자리 달(12-25)에서 줄이 흔들리지 않는다. 실물
            # 액정은 칸이 고정이고 값이 칸 안에서 찬다.
            _rowal = t.get("row_align", "right")
            _lefts, _rights = [], []
            if _rowal == "left":
                _l = int(round(_bot.x0)) + 2
                for _cw in _cellw:
                    _lefts.append(_l)
                    _l += _cw + _gapx
                _rights = [None] * len(_wide)
            else:
                _r = int(round(_bot.x1)) - 2
                for _cw in reversed(_cellw):
                    _rights.insert(0, _r)
                    _r -= _cw + _gapx
                _lefts = [None] * len(_wide)
            for (_wtxt, _hgt, _nm, _txt), _left, _right in zip(
                    _wide, _lefts, _rights):
                _w = seg_text_width(_txt, _hgt, aux_slant, _dw(_hgt))
                _x = (int(round(min(_bot.x1 - _w - 1, _left)))
                      if _left is not None
                      else int(round(max(_bot.x0 + 1, _right - _w))))
                if not maybe(_place(_x, _base - _hgt, _w, _hgt + 2, _nm), _nm):
                    continue
                _rr = placer.rects[-1]
                # 밑선을 맞춘다 — 작은 am/pm 이 위로 뜨지 않게.
                _draw_text(img, _rr[0], _base - _hgt, _txt, _hgt, ink_small,
                          _nm, heights=text_heights, thick=_auxt(_hgt),
                          slant=aux_slant, digit_mask=_dmask,
                          digit_w=_dw(_hgt))
            _tpos = "__done__"
        if _tpos.startswith("top"):
            _tok = _rplace(LTOP, tw, aux_h + 2, "time",
                           align="right" if _tpos.endswith("right") else "left",
                           valign="middle")
            if _tok is None:        # 영역 자체가 없다(무명 풀) — 옛 경로로
                _tpos = "below-left"
            else:
                _tok = maybe(_tok, "time")
        if _tpos == "below-center" and _tpos != "__done__":
            # 가운데 정렬은 영역이 정한다 — 밴드 기준 좌표로는 값 자릿수에
            # 따라 중심이 움직인다.
            _tok = _rplace(LBOTTOM, tw, aux_h + 2, "time",
                           align="center", valign="bottom")
            if _tok is None:
                _tpos = "below-left"
            else:
                _tok = maybe(_tok, "time")
        if not _tpos.startswith("top") and _tpos not in ("below-center",
                                                         "__done__"):
            if _tpos == "below-right":
                cands = ((_gx(0.55), band_bot + 4), (px1 - 2 - tw, band_bot + 4))
            else:
                cands = ((_gx(0.08), band_bot + 4), (px0 + 2, py1 - 2 - aux_h))
            _tx0, _ty0 = cands[0]
            if lay is not None:
                _ty0 = _below_y(_tx0, tw)
            _tok = maybe(_place(_tx0, _ty0, tw, aux_h, "time",
                                alts=cands[1:]), "time")
        if _tpos != "__done__" and _tok:
            r = placer.rects[-1]
            if _parts:
                # 밑선을 맞춘다 — 작은 조각은 아래로 내려 붙인다.
                _base = r[1] + aux_h
                _cx = r[0]
                for _txt, _h in _parts:
                    if not _txt:
                        continue
                    _draw_text(img, _cx, _base - _h, _txt, _h, ink_small, "time",
                              heights=text_heights, thick=_auxt(_h),
                              slant=aux_slant, digit_mask=_dmask,
                              digit_w=_dw(_h))
                    _cx += seg_text_width(_txt, _h, aux_slant, _dw(_h))
            else:
                _draw_text(img, r[0], r[1], hh, aux_h, ink_small, "time",
                          heights=text_heights, thick=aux_t, slant=aux_slant,
                          digit_mask=_dmask, digit_w=_dw(aux_h))

    _avp = profile.get("avgrow", {}).get("p", 0)
    if _avp and _shown("avgrow", _avp):
        txt = f"{rng.choice(['7', '14'])} DAY AVG"
        num = f"{rng.randint(1, 999):03d}"
        tw = seg_text_width(txt + "  " + num, aux_h, aux_slant, _dw(aux_h))
        _ax0 = _gx(0.08)
        if maybe(_place(_ax0, _below_y(_ax0, tw), tw, aux_h + 2, "avgrow"),
                 "avgrow"):
            r = placer.rects[-1]
            w1 = _draw_text(img, r[0], r[1], txt, aux_h, ink_small, "avgrow",
                           heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
            _draw_text(img, r[0] + w1 + max(2, aux_h // 3), r[1], num, aux_h,
                      ink_small, "avgrow", heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
            used_texts.add(txt)

    _dtp = profile.get("daterow", {}).get("p", 0)
    if _dtp and _shown("daterow", _dtp):
        # '#기록번호' 는 뺐다 — 사람이 실물에서 본 적 없다고 했다(2026-09-13).
        txt = f"{rng.randint(1, 12)}-{rng.randint(1, 31)}"
        tw = seg_text_width(txt, aux_h, aux_slant, _dw(aux_h))
        _dx0 = _gx(0.06)
        if maybe(_place(_dx0, _below_y(_dx0, tw), tw, aux_h + 2, "daterow"),
                 "daterow"):
            r = placer.rects[-1]
            _draw_text(img, r[0], r[1], txt, aux_h, ink_small, "daterow",
                      heights=text_heights, thick=aux_t, slant=aux_slant,
                  digit_mask=_dmask, digit_w=_dw(aux_h))
            used_texts.add(txt)

    # 밀도 채움 블록은 지웠다(2026-09-13, 사람 지시). 실사진 엣지 밀도는
    # 조도·광원·그림자가 크게 좌우하는 값이라 합성의 목표로 쓸 수 없다 —
    # 목표로 쓰면 렌더러가 조명 때문에 생긴 숫자를 '내용'으로 맞추려 들고,
    # 근거 없는 도트줄·mem·아이콘을 화면에 채워 넣는다. 화면에 무엇이 있는지는
    # 기기가 정한다. 밀도는 렌더 뒤에 재서 보고만 한다(manifest.density).

    # ── 밴드 쿼드를 실제로 그려진 것에서 다시 만든다 (2026-09-14) ──────────
    # 그 전에는 쿼드 폭을 실측 분포(_L["bw"])에서 먼저 뽑고 숫자를 그 안에
    # 오른쪽 정렬로 끼워 넣었다. 그래서 쿼드와 내용이 어긋날 수 있었고,
    # _allow(단위·mem·화살표 자리)를 프로파일 '선언' 기준으로 떼어 놓은 탓에
    # 그 요소가 이 장에 안 그려지면 오른쪽에 빈 자리가 남았다. 그 빈 자리가
    # 그대로 정답이 되어 "저기까지가 숫자줄이다" 를 가르쳤다.
    #   측정(40k): 오른쪽 여백/밴드높이 median
    #     onetouch_ultramini 0.461 · caresens_n_premier 0.443 · accuchek_instant 0.397
    #     나머지 11종 0.13~0.19 (= pad_x, 좌우 대칭이라 정상)
    # 이제 순서를 뒤집는다 — 다 그린 뒤에 그린 것을 감싼다. 여백은 좌우 대칭
    # 패딩 하나뿐이고, 예약해 놓고 안 쓴 자리는 쿼드에 들어오지 않는다.
    #
    # 감싸는 것: 슬롯 필드 전체(빈 앞자리 포함 — 사람 라벨 규약과 같다) +
    # 밴드 줄에 실제로 놓인 요소(단위·mem·meal·화살표). '밴드 줄'은 세로
    # 중심이 숫자 높이 안에 든 것으로 판정한다 — 아래 정보줄을 끌어들이지 않는다.
    # 슬롯 필드는 **실제로 숫자가 놓인 x0** 에서 잡는다. fx0 를 쓰면 안 된다 —
    # fx0 는 옛 밴드(_bw_eff)의 왼쪽 + 패딩이라 숫자가 어디 놓였는지와 무관하고,
    # 그걸 기준으로 삼으면 옛 밴드의 남는 폭을 그대로 물려받는다(2026-09-15,
    # 사람 지적: acura_plus · caresens_n_premier · accuchek_instant ·
    # wide_unknown · onetouch_ultramini 에서 우측 여백이 그대로였다).
    # 빈 슬롯(ghost_w)은 정렬 방향의 반대편에 붙는다 — 오른쪽 정렬이면 왼쪽에.
    if align != "left":
        _bx0, _bx1 = float(x0 - ghost_w), float(x0 + field_w)
    else:
        _bx0, _bx1 = float(x0), float(x0 + field_w + ghost_w)
    _by0, _by1 = float(y0), float(y0 + dh)
    # 세로로 겹친다고 다 넣으면 안 된다 — 미터기 화살표는 유리 오른쪽 끝
    # '트랙'에 있는 지시자라 숫자줄에서 멀리 떨어져 있는데, 세로 중심만 보면
    # 밴드 줄에 든 것으로 잡혀 그 사이 빈 공간까지 통째로 삼킨다
    # (2026-09-15 사람 지적: accuchek_instant, 유리 오른쪽 여백이 왼쪽의
    # 2.7배). 그래서 **가로로 붙어 있는 것만** 넣는다.
    # 화살표는 아예 넣지 않는다(2026-09-15). 거리 조건(dh*0.6)으로 걸러 봤지만
    # accuchek_instant 처럼 트랙이 숫자에 가까운 기기에서는 여전히 들어왔다.
    # 화살표는 값을 가리키는 **지시자**이지 숫자줄의 일부가 아니다 — 거리로
    # 판정할 일이 아니라 종류로 뺄 일이었다.
    # 밴드는 **숫자줄**이다. 단위·M·식사표시는 넣지 않는다(2026-09-15).
    # 넣어 봤더니 M 이 숫자 옆에 있는 기기에서 쿼드가 M 까지 감쌌고, 사람이
    # "단위는 딴 데 두고 M 만 숫자 옆? 넌센스" 라고 지적했다. 무엇을 넣을지
    # 거리로 판정하려던 것부터가 틀렸다 — 규약이 '숫자줄' 하나면 규칙도 하나다.
    # 규약을 '숫자+단위' 로 바꾸기로 하면 여기 한 줄만 되살리면 된다.
    # 유리로 클램프하되 **패딩만** 줄인다. 내용 경계를 넘어 자르면 안 된다 —
    # 숫자가 유리 가장자리에 가까운 기기에서 밴드가 숫자를 잘라 먹는다
    # (2026-09-15 사람 지적: caresens_n_premier · accuchek_instant ·
    # acura_plus). min(_b*, ...) 이 그 하한을 지킨다.
    # 밴드 = **슬롯 필드**다. 잉크가 아니라 칸이 기준이다(사람 지침 2026-09-15:
    # "7-seg 니까 왼쪽이 1로 시작하면 여백을 충분히 줘야지. 반대로 오른쪽 끝
    # 숫자는 여백이 너무 크면 안 된다"). 앞자리가 1이면 칸은 그대로 있고 잉크만
    # 좁다 — 잉크에 맞추면 그 칸이 사라진다.
    #
    # 여백은 lcd_layout.BAND_MARGIN 하나가 정하고, 붙이는 곳은 band_quad
    # **한 군데뿐**이다(2026-09-15). 전에는 여기서 따로 패딩을 더하거나 빼면서
    # 위 영역 블록이 붙인 여백을 덮어썼다 — 실측하니 쿼드가 슬롯 필드와 한
    # 픽셀도 다르지 않았다(63~654 vs 63~654). 규약이 하나면 구현도 하나다.
    _bq2 = band_quad(LRect(_bx0, _by0, _bx1, _by1), float(dh),
                     clip=LRect(float(px0), float(py0), float(px1), float(py1)))
    _qx0 = max(0.0, _bq2.x0); _qy0 = max(0.0, _bq2.y0)
    _qx1 = min(float(W - 1), _bq2.x1); _qy1 = min(float(H - 1), _bq2.y1)
    if _qx1 - _qx0 >= 8 and _qy1 - _qy0 >= 8:
        quad = np.float32([[_qx0, _qy0], [_qx1, _qy0],
                           [_qx1, _qy1], [_qx0, _qy1]])
        # 자가검사: 밴드 쿼드는 숫자 필드를 통째로 담아야 한다. 사람이 눈으로
        # 찾아야 했던 결함이라 여기서 센다 — generate() 가 합계를 인쇄한다.
        if not (_qx0 <= _bx0 + 0.5 and _qx1 >= _bx1 - 0.5
                and _qy0 <= _by0 + 0.5 and _qy1 >= _by1 - 0.5):
            _band_clip[0] += 1

    # ── 38차 혼동 영역(2026-11-25, 기본 꺼짐) — render_options["confuse"] 가
    # 있을 때만 액정 요소와 밴드 쿼드 뒤·광학 앞에 숫자 형태(B) 또는 맞춤
    # 비문자 패턴(A)을 그린다. 구현은 confuse_axis_38.py — 난수는 _oseed
    # 파생 스트림만 쓰고 placer 에 예약하지 않는다(두 팔의 rects·밴드·획
    # 평면이 같아야 한다). 없으면 아무 것도 안 하므로 기존 해시가 불변이다.
    _conf = options.get("confuse")
    if _conf is not None:
        from confuse_axis_38 import confuse_apply
        confuse_apply(_conf, img, _oseed, dict(
            variant=variant, slant=aux_slant, seg_w=_seg_w, ink_small=ink_small,
            glass=(px0, py0, px1, py1), band=(x0, y0, field_w, dh),
            band_ext=(band_l, band_top, band_r, band_bot), margins=(mg_t, mg_b, mg_l, mg_r),
            body_col=body_col, bg_col=bg_col, profile=profile, placer=placer,
            seg_text=seg_text, seg_text_width=seg_text_width, glyph_mask=_glyph_mask,
            font=_BEZEL_FONTS[0], W=W, H=H))

    # ── 광학 — 노이즈·블러·명암·비네팅·국소 그림자·연한 반사패치(결함 (7)) ──
    # 광학 노이즈도 넘겨받은 rng 에서 파생시킨다 — np.random 전역을 쓰면
    # 호출자가 np.random.seed 를 부른 경우에만 재현되고, 그렇지 않은 경로
    # (synth_panel.py gen)는 같은 시드로도 매번 다른 그림을 낸다(2026-09-13
    # 전수 검토). 렌더러 비결정성 카드의 나머지 갈래다.
    _npr = np.random.default_rng(_orng.getrandbits(63))
    img = np.clip(img.astype(np.float32)
                  + _npr.normal(0, _orng.uniform(2, 9), img.shape),
                  0, 255).astype(np.uint8)
    if _orng.random() < 0.4:
        img = cv2.GaussianBlur(img, (3, 3), _orng.uniform(0.3, 1.0))
    if _orng.random() < 0.3:
        img = cv2.GaussianBlur(img, (5, 5), _orng.uniform(0.5, 1.2))
    a_, b_ = _orng.uniform(0.75, 1.25), _orng.uniform(-25, 25)
    img = np.clip(img.astype(np.float32) * a_ + b_, 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    d2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    img = np.clip(img.astype(np.float32) * (1.0 - _orng.uniform(0.08, 0.22) * d2),
                  0, 255).astype(np.uint8)
    if _orng.random() < 0.35:
        shaded = add_local_shadow(img, _effect_rng)
        if scene != "lcd_photo":
            img = shaded
    # 밴드 직격 그림자(GEN2 2026-10-04) — 난수 소비는 기존 블록 뒤에 이어
    # 붙인다. quad 는 이 시점의 패널 좌표 밴드 사각형(워프는 이후)이므로
    # 그림자도 밴드와 함께 워프된다. 저조도 행은 묶음으로 확률이 오른다.
    if _orng.random() < (0.35 if _lowc else BAND_SHADOW_P):
        _gaps = [float(x0 + kk * pitch) for kk in range(1, n_vis)]
        # cover 모드 재료(2026-10-09 사람 조건 통합): 0도 사각형이 LCD 전체
        # 높이를 덮어 1~2글자를 가린다 — 앞두글자(왼쪽 유리끝까지 뻗음)·
        # 뒤한글자(오른쪽 끝까지)·rand(대상 칸만). 어두운 판=그림자 방향,
        # 밝은 판=하이라이트 방향(축 내부 극성 규칙이 정한다).
        # cover 모드(2026-10-10 사람 재설계): "사각형 레이어로 이미지를 가리
        # 고, 중앙을 중심으로 패닝 — 숫자를 위아래·좌우로 가린다. 상하%·좌우%
        # 로 크기를 정하고 패닝으로 위치를 정한다. 디짓 단위 분기(front/back/
        # rand)는 없앰 — 연속 파라미터가 특수 케이스(앞두글자=넓게 왼쪽 패닝
        # ·끝한글자=좁게 오른쪽 패닝·전체=100%)를 포함한다.
        # SYNTH_COVER="w,h,panx,pany" (0~1 비율, 팬은 -1~1) — 검수 강제.
        # 강제(SYNTH_COVER)는 30% 게이트를 우선한다 — 게이트 안쪽에 두면
        # 못 넘은 시드에서 무시되고 폴백(밴드 전체)만 그려져 검수판 9장이
        # 전부 동일해지는 사고가 났다(2026-10-10 실측).
        _cv = __import__("os").environ.get("SYNTH_COVER", "")
        _cov = None
        if _cv or _orng.random() < 0.30:
            if _cv:
                _w, _h, _px, _py = [float(v) for v in _cv.split(",")]
            else:
                _w, _h = _effect_rng.uniform(0.25, 1.0), _effect_rng.uniform(0.35, 1.0)
                _px, _py = _effect_rng.uniform(-0.55, 0.55), _effect_rng.uniform(-0.35, 0.35)
            _bw, _gh = float(px1 - px0), float(py1 - py0)
            _cx, _cy = (px0 + px1) / 2.0, (py0 + py1) / 2.0
            _hx = _w * _bw / 2.0
            _hy = _h * _gh / 2.0
            _cov = dict(xs=int(max(px0, _cx + _px * _bw - _hx)),
                        xe=int(min(px1, _cx + _px * _bw + _hx)),
                        y0=int(max(py0, _cy + _py * _gh - _hy)),
                        y1=int(min(py1, _cy + _py * _gh + _hy)))
        shaded = add_band_shadow(img, _effect_rng, (float(quad[0][0]), float(quad[0][1]),
                                         float(quad[2][0]), float(quad[2][1])),
                              ink=(ink_digit if inverted else None),
                              gaps=_gaps, cover=_cov)
        if scene != "lcd_photo":
            img = shaded
            _band_shadow[0] = 1

    # 긴 사각형 그림자 레이어(2026-10-09 사람: "레이어로 긴 사각형을 LCD 위에
    # 랜덤 투영") — 손가락·이물 캐스트 그림자. 강제 노브 SYNTH_FORCE_STREAK.
    if __import__("os").environ.get("SYNTH_FORCE_STREAK") or _orng.random() < SHADOW_STREAK_P:
        img = add_shadow_streak(img, _effect_rng, (float(quad[0][0]), float(quad[0][1]),
                                           float(quad[2][0]), float(quad[2][1])),
                                ink=(ink_digit if inverted else None),
                                **({} if _streak_apply else {"apply": False}))
        if _streak_apply or scene != "lcd_photo":
            _band_shadow[0] = 1

    # 밴드 직격 반사광(GEN2 2026-10-05) — 난수 소비는 그림자 블록 뒤에
    # 이어 붙인다. 저조도와 묶지 않는다(반사는 밝은 곳에서도 생긴다).
    if _orng.random() < BAND_REFLECT_P:
        reflected = add_band_reflection(img, _effect_rng,
                                  (float(quad[0][0]), float(quad[0][1]),
                                   float(quad[2][0]), float(quad[2][1])))
        if scene != "lcd_photo":
            img = reflected
            _band_reflect[0] = 1
    # 개수도 줄인다(2026-09-12): 크기만 줄였더니 작은 얼룩이 서너 개 겹쳐
    # 실물에 없는 반점 무늬가 됐다. 대부분 0~1개, 가끔 2개.
    _glare_log = []
    _cover = np.zeros((H, W), np.float32)      # 누적 알파 — AC#1 측정용
    for _ in range(_orng.choice([0, 0, 1, 1, 1, 2])):
        kind = _orng.choices(REFLECT_KINDS, weights=REFLECT_WEIGHTS)[0]
        # GEN5 축2 — 구조화 글레어(사람 관찰 GT374: '주름진 플라스틱 튜브
        # 반사가 숫자 모양을 왜곡'). 별도 스트림 우선 판정: P>0 이고 당첨이면
        # wrinkle 으로 갈음, 아니면 구판 종류 선택이 그대로 흐른다(해시 불변).
        if WRINKLE_GLARE_P > 0 and random.Random(
                _oseed ^ _WRINKLE_SEED).random() < WRINKLE_GLARE_P:
            kind = "wrinkle"
        msk, alpha = _reflection_mask(W, H, kind, _orng)
        # 몸체 위 반사는 몸체 톤 기준 — 마스크 무게중심 픽셀에서 시작한다(구판은
        # 패널색 고정이라 어두운 몸체에 하얀 도포가 얹혔다).
        ys, xs = np.nonzero(msk > 0.5)
        if len(ys) == 0:
            continue
        gc_y = int(np.clip(ys.mean(), 0, H - 1))
        gc_x = int(np.clip(xs.mean(), 0, W - 1))
        # 38차: confuse 옵션이 켜진 두 팔은 광학을 고정해야 하므로 몸체색 기준으로
        # 통일한다(마스크 중심이 혼동 영역에 걸리면 팔마다 밝기가 달라진다).
        glare_base = body_col if (options.get("isolated_optics")
                                  or options.get("confuse")) else int(img[gc_y, gc_x])
        glare = min(255, glare_base + _orng.uniform(40, 90))
        if scene == "lcd_photo":
            continue
        msk = msk * alpha
        img = np.clip(img.astype(np.float32) * (1 - msk) + glare * msk,
                      0, 255).astype(np.uint8)
        _cover = np.maximum(_cover, msk)
        _glare_log.append({"kind": kind, "alpha": round(alpha, 3)})

    # AC#1 의 자 — 반사가 숫자 필드를 얼마나 덮었나. 매니페스트에 남겨
    # validate_synth_panel 이 전량으로 셀 수 있게 한다. 눈으로 12장을 보고
    # "안 덮는다" 고 말하지 않으려고 숫자로 남긴다.
    _fx0, _fy0 = int(max(0, _bx0)), int(max(0, _by0))
    _fx1, _fy1 = int(min(W, _bx1)), int(min(H, _by1))
    if _fx1 > _fx0 and _fy1 > _fy0:
        _fld = _cover[_fy0:_fy1, _fx0:_fx1]
        _glare_cover = float((_fld >= GLARE_COVER_ALPHA).mean())
    else:
        _glare_cover = 0.0

    # ── 기하: 키스톤 -> 회전, 이미지와 쿼드·글리프 마스크가 같은 행렬을
    #    같은 순서로 통과한다(AC#3·#8). 전역 shear 는 없다 — 카메라가 평면을
    #    찍으면 사다리꼴이지 평행사변형이 아니다. 쿼드(점 집합)는 이미지 워프와
    #    수학적으로 같은 변환의 점 전용 경로(perspectiveTransform·transform)로
    #    돌린다 — 이미지 워프 함수에 점을 넣는 것은 값/좌표 혼동이다.
    scene_kind = "panel"
    if scene not in ("panel", "device", "mixed", "photo_device", *PROFILED_SCENES):
        raise ValueError(f"unknown scene: {scene}")
    photo_meta = None
    # Independent RNG: adding a body must not change the next sample's LCD,
    # camera draws, or background draws. All geometry is shifted together here.
    _srng = random.Random(_oseed ^ 0x6A09E667)
    # 2026-09-28 device 비중 0.7 -> 0.5 — mixed 의 70% 가 전체기기 장면이라
    # TF 에서 밴드면적 30%+(클로즈업)가 1.9% 뿐었고 2317(LCD 만 확대) 형을
    # 못 배웠다. panel(LCD 크롭) 비중을 늘려 스케일 상위를 보강한다.
    if scene in ("device", "photo_device", *PROFILED_SCENES) or (scene == "mixed" and _srng.random() < .5):
        if scene in PROFILED_SCENES:
            from profile_meter_scene import compose_profile_meter
            frame_rng = random.Random(_oseed ^ 0x5E2D64C7) if scene == "lcd_photo" else None
            img, body_mask, glyph_plane, (ox, oy), photo_meta = compose_profile_meter(
                img, glyph_plane, (px0, py0, px1, py1), _srng, pid, frame_rng=frame_rng)
        elif scene == "photo_device":
            from photo_meter_scene import compose_photo_meter
            img, body_mask, glyph_plane, (ox, oy), photo_meta = compose_photo_meter(
                img, body_mask, glyph_plane, (px0, py0, px1, py1), _srng, body_col)
        else:
            from device_scene import compose
            img, body_mask, glyph_plane, (ox, oy) = compose(
                img, body_mask, glyph_plane, _srng, body_col, bg_col)
        if stroke_plane is not None:
            # compose 는 glyph_plane 을 새 캔버스 (ox,oy) 에 붙인다 —
            # stroke_plane 도 같은 오프셋·새 캔버스로 옮긴다(2026-11-23 QA).
            sp_out = np.zeros_like(stroke_plane, shape=(*img.shape[:2],))[:shape[0], :shape[1]] if False else np.zeros(img.shape[:2], np.int32)
            h_, w_ = stroke_plane.shape
            sp_out[oy:oy+h_, ox:ox+w_] = stroke_plane[:min(h_, sp_out.shape[0]-oy),
                                                     :min(w_, sp_out.shape[1]-ox)]
            stroke_plane = sp_out
            if stroke_reg is not None:
                for e in stroke_reg:
                    e["x"] += int(ox)
                    e["y"] += int(oy)
        quad = quad + np.float32([ox, oy])
        code_boxes = [[r[0]+ox, r[1]+oy, r[2]+ox, r[3]+oy] for r in code_boxes]
        px0, px1, py0, py1 = px0+ox, px1+ox, py0+oy, py1+oy
        placer.rects = [(r[0]+ox, r[1]+oy, r[2]+ox, r[3]+oy, *r[4:])
                        for r in placer.rects]
        H, W = img.shape
        # Keep the raster budget equal to the existing panel corpus. The body
        # adds scene context, not extra input pixels. Resize every plane and
        # coordinate using the actual integer output dimensions.
        scale = LONG_SIDE / max(H, W)
        nh, nw = max(1, round(H*scale)), max(1, round(W*scale))
        sx, sy = nw/W, nh/H
        if scene == "lcd_photo":
            bx0, by0, bx1, by1 = photo_meta.pop("lcd_border_rect")
            lcd_border = np.float32([[bx0*sx, by0*sy], [bx1*sx, by0*sy],
                                     [bx1*sx, by1*sy], [bx0*sx, by1*sy]])
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        body_mask = cv2.resize(body_mask, (nw, nh), interpolation=cv2.INTER_AREA)
        glyph_plane = cv2.resize(glyph_plane, (nw, nh), interpolation=cv2.INTER_NEAREST)
        if stroke_plane is not None:
            stroke_plane = cv2.resize(stroke_plane, (nw, nh),
                                       interpolation=cv2.INTER_NEAREST).astype(np.int32)
        quad *= np.float32([sx, sy])
        code_boxes = [[r[0]*sx, r[1]*sy, r[2]*sx, r[3]*sy] for r in code_boxes]
        px0, px1, py0, py1 = px0*sx, px1*sx, py0*sy, py1*sy
        placer.rects = [(r[0]*sx, r[1]*sy, r[2]*sx, r[3]*sy, *r[4:])
                        for r in placer.rects]
        H, W = nh, nw
        mg_l, mg_r, mg_t, mg_b = px0, W-px1, py0, H-py1
        scene_kind = "device"
    quad0 = quad.copy()
    gp0 = glyph_plane.copy()
    pre = img.copy()
    # 157차 — 유리 반사층 필드를 워프 전 유리면 좌표에서 만든다. 난수 0(결정적)이라
    # A(legacy_off·층 없음)/B(legacy_off·층 있음) 두 팔이 같은 기저를 공유한다.
    _glass_layer = None
    if _glass_reflect is not None and _glass_reflect.get("layer"):
        _glass_layer = _lcd_glass_reflect_layer(pre, (px0, py0, px1, py1), quad0,
                                                seeded=_glass_reflect.get("seeded"))
    # 워프 경계색 — 물러나 찍으면 드러나는 것은 **몸체가 아니라 촬영 장소**다.
    # 구판은 body_col 이었다. 줌이 사다리의 예외 경로였을 때는 가장자리
    # 실오라기라 무해했지만, 배율을 난수로 돌리는 순간 화면의 상당 부분이
    # 몸체색 판이 된다. bg_col 은 826 행(실루엣 바깥)이 이미 쓰는 같은 값이다.
    fillc = int(bg_col)
    # ── 카메라 포즈에서 호모그래피 (2026-09-15) ────────────────────────────
    # 구판은 네 모서리를 각각 독립 난수로 밀어 사다리꼴을 만들었다(fx·fy 8개).
    # 자유도가 8 이라 카메라로는 나올 수 없는 구도가 섞였다 — 사람 지적:
    # "퍼스펙티브 말고 카메라로 찍었을 때 나올 수 없는 구도가 보인다".
    # 실제 카메라의 자유도는 **회전 3 + 거리 1** 이다. 평면을 그 포즈로 투영하면
    # 나오는 사다리꼴만 나온다 — 물리적으로 가능한 구도만 생성된다.
    #
    # roll 이 구판의 회전(ang)을 흡수한다. 따로 돌리지 않는다 — 회전과 원근을
    # 두 단계로 나누면 그 조합이 다시 카메라 밖으로 나갈 수 있다.
    do_pose = _orng.random() < CAM_POSE_P
    # 코드 화면은 각도를 40% 로 제한(사람 지시 2026-11-17 "극단적인
    # yaw pitch roll 돌릴 필요 없다") — 코드 화면은 사용자가 의도적으로
    # 확인하러 찍는 것이므로 구도가 반듯하다. CODE 라벨·숫자가 읽혀야
    # 학습이 성립하는데 극단 회전은 그 자체를 파괴한다.
    _pose_scale = options.get("pose_scale", 0.4 if screen_mode == "code" else 1.0)
    cam_yaw = _orng.uniform(-CAM_YAW_MAX * _pose_scale,
                             CAM_YAW_MAX * _pose_scale)
    cam_pitch = _orng.uniform(-CAM_PITCH_MAX * _pose_scale,
                              CAM_PITCH_MAX * _pose_scale)
    if "photo_pitch_deg" in options:
        cam_pitch = options["photo_pitch_deg"]
        do_pose = True
    # 손목 비틀림. ±1.5 는 굶주린 값이었다 — 합성 기울기 중앙값 0.63°/p90
    # 1.50° 라 사실상 꼿꼿한 판만 배웠고, 검출기가 실촬의 기울어진 밴드에서
    # 숫자를 잘랐다. 사람이 15도까지 넣으라고 정했다(2026-09-15).
    # 0 근처에 몰린 분포다 — 실제로 크게 비트는 장은 드물고, 균등하게 뿌리면
    # 흔한 구도(거의 반듯함)를 오히려 덜 보게 된다.
    cam_roll = max(-CAM_ROLL_MAX * _pose_scale,
                   min(CAM_ROLL_MAX * _pose_scale,
                       _orng.gauss(0.0, CAM_ROLL_MAX * _pose_scale / 2.0)))
    cam_fk = _orng.uniform(1.6, 3.2)        # 초점거리 / 긴 변 (폰 렌즈 대역)
    _zoom_range = options.get("zoom_range", CAM_ZOOM_RANGE)
    cam_zoom = _orng.uniform(*_zoom_range)   # 이 장의 촬영 배율(1.0=꽉 참)
    # 잘림 구도(GEN2 2026-10-05) — 두 값은 항상 뽑는다(난수 소비 개수는
    # 코드 경로와 무관하게 일정). 쓰는가만 clip_shot 이 정한다.
    clip_shot = _orng.random() < BAND_CLIP_P
    if not options.get("allow_clip_shot", True):
        clip_shot = False
    clip_over = _orng.uniform(1.02, 1.30)       # 유리 프레임 접촉 배율에서의 초과
    # 화면 내 위치는 **별도 흐름**에서 뽑는다. _orng 소비를 늘리면 같은 씨앗의
    # 구판 코퍼스와 기기·자세·값이 전부 어긋나 '한 축만 바꾼 비교'가 깨진다
    # (_brng·_srng·_trng 와 같은 규약).
    _prng = random.Random(_oseed ^ 0x7F4A7C15)
    _off_fx = _prng.uniform(-CAM_OFFCENTER, CAM_OFFCENTER)
    _off_fy = _prng.uniform(-CAM_OFFCENTER, CAM_OFFCENTER)
    src = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])

    def _mats(shrink, zoom=1.0):
        """반환 (Mk, Mr) — 뒤쪽 코드가 두 단계를 기대하므로 모양을 맞춘다.
        이제 원근에 전부 담고 Mr 은 늘 None 이다.

        zoom<1 은 **같은 포즈로 조금 뒤에서 찍은 것**이다. 쿼드가 캔버스를
        넘을 때 포즈를 줄이는 대신 이걸 줄인다(2026-09-16) — 자세한 이유는
        아래 루프 머리말.
        """
        if not do_pose or shrink <= 0:
            if zoom >= 0.999:
                return None, None
            return _zoom_mat(zoom), None
        ry, rx, rz = (np.radians(cam_yaw * shrink),
                      np.radians(cam_pitch * shrink),
                      np.radians(cam_roll * shrink))
        cy_, sy_ = np.cos(ry), np.sin(ry)
        cp_, sp_ = np.cos(rx), np.sin(rx)
        cr_, sr_ = np.cos(rz), np.sin(rz)
        Ry = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
        Rx = np.array([[1, 0, 0], [0, cp_, -sp_], [0, sp_, cp_]])
        Rz = np.array([[cr_, -sr_, 0], [sr_, cr_, 0], [0, 0, 1]])
        R = Rz @ Rx @ Ry
        f = cam_fk * max(W, H)
        d = f                      # 화면이 대략 원래 크기로 보이는 거리
        out = []
        for (x_, y_) in src:
            P = np.array([x_ - W / 2.0, y_ - H / 2.0, 0.0])
            Q = R @ P + np.array([0.0, 0.0, d])
            if Q[2] <= 1e-6:
                return None, None
            out.append([f * Q[0] / Q[2] + W / 2.0, f * Q[1] / Q[2] + H / 2.0])
        out = np.float32(out)
        if zoom < 0.999:
            # 포즈 뒤에 배율을 곱한다 — 중심은 캔버스 중심이다.
            c = np.float32([W / 2.0, H / 2.0])
            out = (out - c) * zoom + c
        Mk = cv2.getPerspectiveTransform(src, out.astype(np.float32))
        Mr = None
        return Mk, Mr

    def _zoom_mat(z):
        """축소하고 **화면 안 임의의 자리에** 앉힌다.

        구판은 캔버스 중심 고정이라 물러나 찍어도 기기가 늘 한가운데였다.
        밀어내는 폭은 **남는 여백의 비율**로 정하므로(CAM_OFFCENTER<1)
        피사체가 캔버스를 벗어나지 않는다. 사다리가 배율을 더 낮추면
        여백이 커지고 밀 수 있는 폭도 같이 커진다 — 비율로 정의한 덕이다.
        """
        c = np.float32([[W / 2.0, H / 2.0]])
        dst = (src - c) * z + c
        if CAM_OFFCENTER > 0.0 and z < 0.999:
            dst = dst + np.float32([[_off_fx * (1.0 - z) * W / 2.0,
                                     _off_fy * (1.0 - z) * H / 2.0]])
        return cv2.getPerspectiveTransform(src, dst.astype(np.float32))

    def _warp_img(im, interp, Mk, Mr, border=None):
        # border=None 이면 이미지용 몸체 톤(fillc). 글리프 평면은 0 을 넘겨야
        # 한다 — 몸체색이 127 을 넘는 패널에서 마스크 경계가 sel 로 뒤집혀
        # glyph_plane_check 가 붕괴했다(2026-09-12, check 0.15, sel 9.4만px).
        # 구판은 베젤색 40~90 이 항상 127 밑이라 우연히 안 터졌다.
        bv = fillc if border is None else border
        out = im
        if Mk is not None:
            out = cv2.warpPerspective(out, Mk, (W, H), flags=interp,
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=bv)
        if Mr is not None:
            out = cv2.warpAffine(out, Mr, (W, H), flags=interp,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=bv)
        return out

    def _warp_pts(q, Mk, Mr):
        out = q.reshape(-1, 1, 2).astype(np.float32)
        if Mk is not None:
            out = cv2.perspectiveTransform(out, Mk)
        if Mr is not None:
            out = cv2.transform(out, Mr)
        return out.reshape(-1, 2)

    def _in(q):
        return (q[:, 0].min() >= 0 and q[:, 0].max() <= W - 1
                and q[:, 1].min() >= 0 and q[:, 1].max() <= H - 1)

    # 쿼드가 캔버스를 넘으면 **뒤로 물러나 찍는다** — 포즈는 그대로 두고
    # 배율만 줄인다(2026-09-16).
    #
    # 구판은 포즈를 (1.0, 0.5, 0.25, 0.0) 으로 깎아 맞췄다. 그러면 라벨 상자를
    # 키울 때마다 쿼드가 더 쉽게 캔버스를 넘어 **촬영 각도가 같이 줄었다** —
    # 라벨만 바꾸려던 A/B 에서 촬영 변인이 따라 움직인다. 실측(3k, 같은 시드):
    #     BAND_MARGIN   |기울기| 중앙   포즈가 죽은 장
    #        0.10          3.84°         39/300 (13.0%)
    #        0.22          2.15°         51/300 (17.0%)
    #        0.30          1.72°         68/300 (22.7%)
    # 0.10 에서도 13% 가 이미 반듯해져 있었다 — cam_roll(당시 ±15°, 현재 ±25°)을 넓힌 효과가
    # 그만큼 깎이고 있었다.
    #
    # 물러나 찍는 것은 실촬에 있는 구도지만 **각도를 펴서 찍는 구도는 없다**.
    # [[uncontrolled-budget-in-ab-comparison]]
    # 배율은 **유리**로 정한다 — 그림 쪽 값이다. 라벨 쿼드로 정하면 라벨을
    # 키운 장만 더 물러나 찍혀 그림이 달라진다(2026-09-16 실측: 200장 중
    # 68장이 달랐다). 촬영 배율은 '무엇을 정답으로 적을까'와 무관해야 한다.
    _glass0 = np.float32([[px0, py0], [px1, py0], [px1, py1], [px0, py1]])
    Mk = Mr = None
    _clip_used = False
    pose_applied = do_pose

    def _z_touch(q):
        """q 의 네 모서리가 프레임에 막 닿는 확대 배율(중심 기준)의 최솟값.

        잘림 구도와 최소 밴드 비중 게이트가 같은 계산을 쓴다."""
        c0, c1 = W / 2.0, H / 2.0
        zt = []
        for _k in range(4):
            for _ax, _cb, _cc in ((0, 0.0, c0), (0, W - 1, c0),
                                  (1, 0.0, c1), (1, H - 1, c1)):
                _d = q[_k][_ax] - _cc
                if abs(_d) < 1e-6:
                    continue
                _z = (_cb - _cc) / _d
                if _z > 1.0:
                    zt.append(_z)
        return min(zt) if zt else None

    if clip_shot:
        # 잘림 구도(GEN2 2026-10-05) — 사다리('유리가 프레임 안에 들어갈
        # 때까지 물러난다')를 건너뛰고 오히려 확대해 유리가 프레임을 넘게
        # 한다. 818('05'만 보임)·2317(숫자가 프레임 가장자리에 걸림) 재현.
        # 라벨은 '보이는 만큼' — 아래 quad clip 과 사람 GT 350개 중 가장자리
        # 접촉 5개가 같은 규약이다. 숫자가 절반(55%)은 보여야 쓸모 있는
        # 라벨이고, 99.5% 이상이면 잘린 게 아니라 사다리 구도와 같다.
        Mk, Mr = _mats(1.0, cam_zoom)
        if Mk is None:
            clip_shot = False          # 포즈가 없는 장은 확대해도 못 자른다
        else:
            # **밴드**가 프레임에 '막 닿는' 배율을 찾아 그 위로만 확대한다.
            # 유리 기준으로는 밴드가 유리 중앙에 있어 닿는 배율의 1.3 배를
            # 곱해도 밴드가 안 잘린다 — 접촉 기준을 밴드로 잡는다(두 번째
            # 감사: 유리 기준 clip_shot 2/300).
            z_touch = _z_touch(_warp_pts(quad0, Mk, Mr))
            Mz = _zoom_mat((z_touch if z_touch else 1.0) * clip_over)
            Mk = Mz @ Mk
            if 0.55 <= visible_frac(_warp_pts(quad0, Mk, Mr), W, H) <= 0.995:
                _clip_used = True
            else:
                Mk = Mr = None         # 밴드가 안 잘리는 주사위 — 정상 사다리로
    if not _clip_used:
        # 사다리는 이제 **이 장의 배율에서 출발**한다. 원래 역할(넘치면 더 물러난다)
        # 은 그대로고, 출발점만 1.0 고정에서 난수로 바뀌었다.
        for _step in (1.0, 0.92, 0.84, 0.76, 0.68, 0.60):
            zoom = cam_zoom * _step
            Mk, Mr = _mats(1.0, zoom)
            if _in(_warp_pts(_glass0, Mk, Mr)):
                break
        else:
            # 그래도 안 들어가면 포즈를 포기한다 — 자르는 것보다는 낫다.
            Mk, Mr = _mats(0.0)
            pose_applied = False
        # 최소 밴드 비중 게이트(GEN2 2026-10-05) — 라벨이 사람 GT 최소
        # (MIN_BAND_FRAC) 밑으로 내려가면 포즈는 그대로 두고 중심 확대로
        # 끌어올린다. 유리가 프레임을 넘을 만큼은 키우지 않는다(확대 상한
        # = 유리 접촉 배율). 잘림 구도는 이미 밴드 접촉 배율 위라 여기서
        # 걸리지 않는다. 문턱은 **면적비**(밴드/화면)다 — visible_frac 은
        # 프레임 안에 들어가는 비율이라 사다리 경로에서 늘 1.0 이다(첫 판을
        # 그 값으로 굽고야 알았다).
        _bq = _warp_pts(quad0, Mk, Mr) if Mk is not None else quad0
        _brel = _area([np.asarray(_p, np.float64) for _p in _bq]) / (W * H)
        _minimum_band = options.get("min_band_frac", MIN_BAND_FRAC)
        if _brel < _minimum_band:
            _z = float(np.sqrt(_minimum_band / _brel)) * 1.03
            _zg = _z_touch(_warp_pts(_glass0, Mk, Mr) if Mk is not None
                           else _glass0)
            if _zg is not None:
                _z = min(_z, _zg * 0.999)
            Mz = _zoom_mat(_z)
            Mk = Mz if Mk is None else (Mz @ Mk)
    closeup_applied = False
    if scene == "lcd_photo" and _zoom_range[1] > .35:
        from photo_meter_scene import lcd_closeup_matrix

        framing_rng = random.Random(f"{_oseed}:lcd-closeup")
        if framing_rng.random() < options["photo_closeup_p"]:
            reframe = lcd_closeup_matrix(_warp_pts(_glass0, Mk, Mr), W, H, framing_rng, pid)
            if reframe is not None:
                Mk = reframe if Mk is None else reframe @ Mk
                closeup_applied = True
    # 화면 안 가로 이동(2026-11-24, 옵션·기본 꺼짐). 포즈 경로(_mats)는 캔버스 중심 기준이라
    # _off_fx 가 들어가지 않는다 — 비포즈 경로(_zoom_mat)에만 있다. 옵션을 주면 최종 행렬에
    # 정수 가로 이동(긴 변의 비율)을 합성한다. 기기 이미지·커버리지·방해물·글리프/획 평면·쿼드가
    # 모두 이 행렬을 통과해 같이 움직이고, 워프 뒤에 깔리는 절차 배경은 제자리다. 난수를 쓰지
    # 않는다 — 옵션을 안 주면 어떤 경로도 바뀌지 않는다. 사다리·최소 밴드 게이트는 이 이동을
    # 모르고 끝나므로, 밀어낸 뒤 유리나 숫자 줄이 프레임을 넘는지는 호출자가 따로 본다.
    _shift_x_px = 0
    _sxf = float(options.get("shift_x_frac", 0.0) or 0.0)
    if _sxf:
        _shift_x_px = int(round(_sxf * max(W, H)))
        _Mt = np.array([[1.0, 0.0, float(_shift_x_px)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        Mk = _Mt if Mk is None else (_Mt @ np.asarray(Mk, np.float64))
    img = _warp_img(pre, cv2.INTER_LINEAR, Mk, Mr)
    # 기기 커버리지를 **같은 행렬로** 워프한다. PROCEDURAL_BG 가 꺼져
    # 있어도 계산한다 — 자가검사가 '기기 내부가 두 코퍼스에서 같은가'를
    # 이걸로 본다. 값 비교로 전경을 추정하면 안 된다.
    cover = _warp_img(body_mask, cv2.INTER_LINEAR, Mk, Mr, border=0)
    # ── 방해물 레이어(거절 학습) — 기기와 같은 행렬로 워프해 기기 **뒤**에
    # 깔린다. 음성(기기 없음) 프레임 = base(배경+방해물) 그 자체. 양성·음성이
    # 같은 워프·같은 배경·같은 방해물을 공유한다(설계 §1 표 3·4행).
    neg_frame = None
    if photo_meta is not None:
        from photo_meter_scene import composite_scene
        premultiplied = pre.astype(np.float32) * (body_mask.astype(np.float32) / 255)
        foreground = _warp_img(premultiplied, cv2.INTER_LINEAR, Mk, Mr, border=0)
        texture_rng = np.random.default_rng(_oseed ^ 0x46C33D1A) if scene == "lcd_photo" else None
        img, neg_frame, photo_meta = composite_scene(
            foreground, cover, _brng, photo_meta, texture_rng=texture_rng)
    elif PROCEDURAL_BG or DISTRACT_LAYER:
        # 위 커버리지를 쓴다. 경계의 반투명(안티앨리어싱)
        # 은 그대로 살려 합성한다 — 기기만 선명하고 배경만 흐린 합성 경계
        # 지름길을 만들지 않기 위해서다(SPEC §9.7.2).
        a = (cover.astype(np.float32) / 255.0)[..., None] if img.ndim == 3             else cover.astype(np.float32) / 255.0
        bgim = (procedural_bg(W, H, _brng, bg_col) if PROCEDURAL_BG
                else np.full((H, W), float(bg_col), np.float32))
        base = bgim
        if DISTRACT_LAYER:
            # 계열이 정해졌으면 **워프 후에도** 보여야 한다(2026-11-16 GEN4
            # 재검증 실패의 교훈): 붙임 클램프는 워프 전 캔버스와의 겹침만
            # 보장한다 — 카메라 zoom-out 이 그린 패치를 프레임 밖으로 밀면
            # std=0 단색 프레임이 되어 계열 라벨과 어긋나고 교차풀 충돌을
            # 낸다(실측: sg_20261121_2675 — mosaic 계열인데 flat). 재추출은
            # 시드+시도횟수의 결정적 함수라 재현성은 그대로.
            _dw = _dmw = None
            for _attempt in range(4):
                _drng = random.Random(_oseed ^ _DISTRACT_SEED ^ _attempt)
                dcan, dmask = draw_distractors(W, H, _drng, DISTRACT_FAMILY)
                if DISTRACT_FAMILY is None:
                    break
                _dw = _warp_img(dcan, cv2.INTER_LINEAR, Mk, Mr, border=0)
                _dmw = _warp_img(dmask, cv2.INTER_LINEAR, Mk, Mr, border=0)
                if float(_dmw.mean()) >= 0.001:      # 워프 후 가시
                    break
            if dmask.any():
                dwarp = (_dw if _dw is not None
                         else _warp_img(dcan, cv2.INTER_LINEAR, Mk, Mr, border=0))
                dm_w = (_dmw if _dmw is not None
                        else _warp_img(dmask, cv2.INTER_LINEAR, Mk, Mr, border=0))
                da = dm_w.astype(np.float32) / 255.0
                base = np.clip(base * (1.0 - da) + dwarp * da, 0, 255)
            neg_frame = base.astype(np.uint8)
        img = np.clip(img.astype(np.float32) * a + base * (1.0 - a),
                      0, 255).astype(np.uint8)
    quad = _warp_pts(quad0, Mk, Mr)
    # 라벨이 프레임을 넘으면 **보이는 만큼만** 남긴다. 사다리 구도에서는
    # 유리가 프레임 안이라 잘리는 것이 여백뿐이지만, 잘림 구도(clip_shot)
    # 에서는 숫자 필드 자체가 잘린다 — 사람 GT 밴드 350개 중 가장자리 접촉
    # 5개(818·2317 류)와 같은 규약이다.
    quad = np.stack([np.clip(quad[:, 0], 0, W - 1),
                     np.clip(quad[:, 1], 0, H - 1)], 1).astype(np.float32)
    glyph_warped = _warp_img(gp0, cv2.INTER_NEAREST, Mk, Mr, border=0)
    stroke_warped = (_warp_img(stroke_plane, cv2.INTER_NEAREST, Mk, Mr, border=0)
                     if stroke_plane is not None else None)
    # 유리(=실사진의 GM 화면 쿼드에 해당) 도 같은 행렬을 통과시킨다. 리더
    # 프레이밍이 이 쿼드에서 나온다 — 실사진 팔은 GM 쿼드 + BOX_MARGIN 이고
    # 합성도 같아야 한다(reader_onnx_spec.md 프레임 조립).
    glass_quad = _warp_pts(
        np.float32([[px0, py0], [px1, py0], [px1, py1], [px0, py1]]), Mk, Mr)

    # 글리프 평면 자가검사(AC#8) — 점수 계산과 bg·문턱 선정 이력은
    # glyph_plane_score / _gpc_bg_contrast 안에 있다. bg 후보 셋 다 결함이
    # 있었다(2026-09-12): 전체 중앙값은 몸체가 절반을 차지한 뒤 몸체 톤
    # (p10 0.99→0.56), 워프 전 유리 좌표는 회전·키스톤 장에서 몸체를 집고,
    # 쿼드 안 중앙값은 대형 숫자 패널에서 숫자 톤에 떨어진다(panel_31000_
    # 149, 반전·check 0.088). 쿼드 '바깥 유리'가 정답이다.
    if glyph_warped.max() > 0:
        # 가로 이동 레버가 기기를 옮겼으면 자가검사의 유리 사각형도 같이 옮긴다 — 워프 전 사각형을
        # 그대로 넘기면 이동 뒤 이미지에서 유리를 덮지 못해 배경 추정이 틀어진다(점수만 하락).
        gpc = glyph_plane_score(img, quad, glyph_warped,
                                (px0 + _shift_x_px, py0, px1 + _shift_x_px, py1))
    else:
        gpc = 0.0

    # GEN5 축1 — 저대비 × 센서 노이즈 결합(사람 관찰 GT329: '디더링처럼
    # 희미/강한 픽셀 혼재'). 저조도 촬영의 고ISO 그레인은 c_deg 가 낮은 장에
    # 함께 온다 — 구판 저조도 행은 노이즈 0 이었고(코드 주석이 지적하던
    # 간극) 실최악 장과 결이 달랐다. 별도 시드 스트림: 게이트 OFF 면 난수를
    # 아예 소비하지 않는다(기존 해시 불변).
    if LOWC_GRAIN and c_deg < 0.40:
        _sigma = 5.0 + (0.40 - c_deg) * 38.0    # c=0.15 → σ≈14.5
        _grain = np.random.default_rng(
            _oseed ^ _GRAIN_SEED).normal(0.0, _sigma, img.shape)
        img = np.clip(img.astype(np.float32) + _grain, 0, 255).astype(np.uint8)

    # 157차 — LCD 유리 반사층 합성. 밴드·글리프와 같은 카메라 워프(Mk/Mr)를 통과한
    # 필드를 유리 위에 얹는다. 합성 순서는 156 규약 계승: 주 선 → 보조 띠 → 물체 반사.
    # **획 보존 인수는 없다** — 표시와 반사를 합성한 결과 그대로(카드 AC#2). glass_highlight
    # 와 같은 자리(센서 그레인 뒤)가 이 파일의 유리 효과 규약이다. 지지 마스크는 측정용으로만
    # 반환한다(반사 아래 획을 되살리는 데 쓰지 않는다).
    _glass_meta = None
    if _glass_layer is not None and "fail" not in _glass_layer:
        def _wfield(fld):
            return _warp_img(fld, cv2.INTER_LINEAR, Mk, Mr, border=0)
        _f1 = _wfield(_glass_layer["f_main"])
        _G1 = _wfield(_glass_layer["G_main"])
        _f2 = _wfield(_glass_layer["f_aux"])
        _rho = _wfield(_glass_layer["rho"])
        _robj = _wfield(_glass_layer["R_obj"])
        _supw = (_wfield(_glass_layer["sup"].astype(np.float32)) > 0)
        # 측정용 마스크(판정 보조) — 지지영역 안 계량 세분화: 선 코어·세척 코어.
        # 워프 필드 세트(f_main_w·f_aux_w·G_main_w·rho_w·R_obj_w)는 봉인 수식으로 최종
        # 판을 A 에서 재구성해 바이트 검산하는 — 검증 전용 출력이다. 합성에는 쓰지 않는다.
        _linec = (_wfield(_glass_layer["f_main"].astype(np.float32)) >= 0.5)
        _washc = (_wfield(_glass_layer["rho"].astype(np.float32)) >= 0.3)
        _fmw = _wfield(_glass_layer["f_main"].astype(np.float32))
        _Gmw = _wfield(_glass_layer["G_main"].astype(np.float32))
        _faw = _wfield(_glass_layer["f_aux"].astype(np.float32))
        _rhow = _wfield(_glass_layer["rho"].astype(np.float32))
        _robjw = _wfield(_glass_layer["R_obj"].astype(np.float32))
        _imf = img.astype(np.float32)
        _imf = _imf + _f1 * (_G1 - _imf)
        _imf = _imf + _f2 * (_glass_layer["G_aux"] - _imf)
        # 물체 반사 — 선형광 합성. 전송 표시광과 반사 장면광을 선형에서 섞는다
        # (add_glass_highlight 규약과 같다). 획 보존 인수는 없다 — 아래 획은
        # 이 합성의 결과로 남는다(카드 AC#2). rho==0 픽셀은 원본 바이트를 그대로
        # 둔다 — sRGB 왕복변환의 ±1 LSB 가 프레임 전체에 흘러 나쁘지 않게(157
        # 첫 빌드에서 실측한 함정: 전체 재인코딩 시 프레임 밖 97k 픽셀 ±1).
        _touch = _rho > 0
        if _touch.any():
            _enc = np.clip(_imf[_touch], 0.0, 255.0) / 255.0
            _lin = np.where(_enc <= 0.04045, _enc / 12.92,
                            ((_enc + 0.055) / 1.055) ** 2.4)
            _out = _lin * (1.0 - _rho[_touch]) + _robj[_touch] * _rho[_touch]
            _enc2 = np.where(_out <= 0.0031308, _out * 12.92,
                             1.055 * np.power(np.clip(_out, 0.0, None), 1 / 2.4) - 0.055)
            _imf[_touch] = np.clip(_enc2, 0.0, 1.0) * 255.0
        img = np.clip(_imf, 0, 255).astype(np.uint8)
        _glass_meta = dict(bright_ref=round(float(_glass_layer["bright_ref"]), 2),
                           G_L=float(_glass_layer["G_L"]), G_R=float(_glass_layer["G_R"]),
                           G_aux=float(_glass_layer["G_aux"]),
                           v_line=round(float(_glass_layer["v_line"]), 4),
                           n_support_px=int(_supw.sum()),
                           support=_supw.astype(np.uint8),
                           line_core=_linec.astype(np.uint8),
                           wash_core=_washc.astype(np.uint8),
                           f_main_w=_fmw, G_main_w=_Gmw,
                           f_aux_w=_faw, rho_w=_rhow, R_obj_w=_robjw)
    _glass_return = None
    if _glass_reflect is not None:
        _glass_return = dict(
            legacy_off=bool(_glass_reflect.get("legacy_off")),
            layer_fired=bool(_glass_meta is not None),
            layer_fail=(None if _glass_layer is None or "fail" not in _glass_layer
                        else _glass_layer["fail"]),
        )
        if _glass_meta is not None:
            _glass_return.update(_glass_meta)

    # Sample on an independent stream so the effect can be compared at fixed
    # geometry, and shares its position across variants of a scene.
    glass_highlight = None
    glass_highlight_p = options.get("glass_highlight_p", 0.0)
    if glass_highlight_p:
        glass_seed = options.get("glass_highlight_seed", _oseed)
        glass_rng = random.Random(f"{glass_seed}:glass-highlight")
        if glass_rng.random() < glass_highlight_p:
            img, glass_highlight = add_glass_highlight(img, glass_rng, glass_quad, quad)

    if scene == "lcd_photo":
        from photo_meter_scene import add_lcd_photo_reflection, camera_grip, composite_grip

        reflection = None
        reflection_rng = random.Random(f"{_oseed}:lcd-reflection")
        if reflection_rng.random() < options["photo_reflection_p"]:
            img, reflection = add_lcd_photo_reflection(
                img, glass_quad, reflection_rng, pid, surroundings=neg_frame)
        grip_meta = None
        grip_rng = random.Random(f"{_oseed}:meter-grip")
        if grip_rng.random() < options["photo_grip_p"]:
            grip = camera_grip(cover, glass_quad, grip_rng, photo_meta["light"],
                               wrap_side=pid == "performa_silver")
            if grip is not None:
                img = composite_grip(img, grip)
                if neg_frame is not None:
                    neg_frame = composite_grip(neg_frame, grip)
                hidden = (grip[0] > .5) & (glyph_warped != 0)
                grip_meta = {**grip[3], "glyph_pixels_covered": int(hidden.sum())}
                glyph_warped[hidden] = 0
                if stroke_warped is not None:
                    stroke_warped[grip[0] > .5] = 0
        photo_meta.update(grip=grip_meta, lcd_reflection_layer=reflection, closeup=closeup_applied,
                          pitch_deg=round(cam_pitch, 2) if pose_applied else 0.0)

    dens = _density_outside(img, quad)
    # 숫자 필드를 워프 후 이미지 좌표로 옮겨 **축정렬 상자**로 만든다.
    # 행렬(warp)을 매니페스트에 내보내지 않는 이유: 행렬 + 워프 전 좌표가
    # 있으면 기울어진 쿼드를 그대로 복원할 수 있다. 쿼드를 뺀 이유가
    # '모델이 기울기·펴짐까지 스스로 배우게 한다'인데(docs/SPEC.md §9.5),
    # 복원 경로를 남기면 뺀 것이 아니다. **도구가 아니라 결과를 준다.**
    _br = next((r for r in placer.rects if r[4] == 'band'), None)
    if _br is None:
        digit_box = None
    else:
        _c = np.float32([[[_br[0], _br[1]], [_br[2], _br[1]],
                          [_br[2], _br[3]], [_br[0], _br[3]]]])
        _cw = _c[0] if Mk is None else cv2.perspectiveTransform(_c, Mk)[0]
        digit_box = [float(_cw[:, 0].min()), float(_cw[:, 1].min()),
                     float(_cw[:, 0].max()), float(_cw[:, 1].max())]
    context = []
    for r in code_boxes:
        cq = _warp_pts(np.float32([[r[0], r[1]], [r[2], r[1]],
                                  [r[2], r[3]], [r[0], r[3]]]), Mk, Mr)
        context.append(dict(box=[float(cq[:, 0].min()), float(cq[:, 1].min()),
                                 float(cq[:, 0].max()), float(cq[:, 1].max())],
                            visible_fraction=float(visible_frac(cq, W, H))))
    return dict(panel=img, quad=np.asarray(quad, np.float32), label=label,
                digit_box=digit_box,
                # 153차(2026-12-05) 표시 단위 메타 — 호환용 정수 label 의 기존
                # 의미(그린 숫자 나열)는 그대로 두고, 실제 표시 문자열·단위를
                # 명시한다. unit_text_drawn 은 세 단위 슬롯(가로 칼럼·하단행·
                # 세로)이 실제로 그린 글자다(미그림 None).
                display_unit=display_unit,
                unit_text_drawn=_unit_drawn[0],
                display_value=(f"{label[:-1]}.{label[-1]}"
                               if (_unit_mmol and len(label) >= 2) else str(label)),
                # 154차(2026-12-05) 소수점 메타 — display_unit 결정과 한 몸.
                # dec_drawn  실제로 도트를 그렸는가(mmol/L 이어도 OFF·1자리면
                #            False — 153차까지 래퍼 훅의 dec_drawn 과 같은 뜻).
                # dec_rect   도트 상자(워프 전 패널 좌표, rects 와 같은 계) —
                #            미그림 None. [[unnamed-coordinate-frame]]
                # dec_mask   도트 픽셀 마스크 — **워프 후 최종 프레임 좌표**다
                #            (반환 stroke_plane·quad·digits_box 와 같은 계라
                #            도트·숫자 획·밴드가 하나의 원좌표 규약에 묶인다).
                #            STROKE_IDS=False 렌더는 stroke_plane 없듯 None.
                dec_drawn=bool(_dec_rect[0] is not None),
                dec_rect=([int(v) for v in _dec_rect[0]]
                          if _dec_rect[0] is not None else None),
                **({"dec_mask": (np.asarray(stroke_warped) == ID_DEC)
                    if stroke_warped is not None else None} if STROKE_IDS else {}),
                # 거절 학습 변형 파생물(2026-11-15) — DISTRACT_LAYER 를 켠
                # 장면 굽기에서만 not-null. neg_frame=기기 없는 음성 프레임,
                # glyph_mask=워프 후 숫자 글리프 평면(꺼짐 변형의 지움 마스크),
                # distractor_family=이 장면의 방해물 계열.
                neg_frame=neg_frame, glyph_mask=glyph_warped,
                distractor_family=(photo_meta["prop"] if photo_meta is not None
                                   else DISTRACT_FAMILY if DISTRACT_LAYER else None),
                # 기기 커버리지(워프 후). 자가검사가 '기기 내부가 두
                # 코퍼스에서 같은가'를 이걸로 본다. 매니페스트에는 안 적는다.
                cover=cover,
                band_clip=int(_band_clip[0]),
                band_shadow=int(_band_shadow[0]),
                band_reflect=int(_band_reflect[0]),
                comp_print=int(_comp_print[0]),
                # 세그 단위 사건축(2026-10-06) — 종류와 파라미터. 매니페스트
                # 스키마는 그대로(소비처가 없다), 검수·샘플 도구가 읽는다.
                seg_axis=seg_axis, seg_info=seg_info,
                clip_shot=int(_clip_used),
                glare=_glare_log, glare_cover=round(_glare_cover, 4),
                glass_quad=np.asarray(glass_quad, np.float32),
                **({"lcd_quad": _warp_pts(lcd_border, Mk, Mr)} if scene == "lcd_photo" else {}),
                **({"glass_highlight": glass_highlight} if glass_highlight_p else {}),
                **({"lcd_glass_reflect": _glass_return} if _glass_return is not None else {}),
                # rects 는 **워프 전 패널 좌표**다(그리는 동안 기록한다).
                # quad·glass_quad 는 워프 후다. 두 좌표계를 섞어 비교하면
                # 기울어진 장에서 허위 위반이 난다(2026-09-15에 실제로 냈다) —
                # 그래서 워프 전 밴드 쿼드를 quad_panel 로 같이 남긴다.
                # [[unnamed-coordinate-frame]]
                rects=placer.rects, quad_panel=np.asarray(quad0, np.float32),
                # Runtime diagnostics only; never exported as training geometry.
                glass_rect_panel=[float(px0), float(py0), float(px1), float(py1)],
                camera_diagnostic=dict(requested_zoom=float(cam_zoom),
                                       configured_zoom_range=list(_zoom_range),
                                       roll_max=CAM_ROLL_MAX, lowc_grain=LOWC_GRAIN,
                                       wrinkle_glare_p=WRINKLE_GLARE_P,
                                       shift_x_px=_shift_x_px,
                                       **({"render_options": options} if render_options is not None else {})),
                code_context=dict(drawn=bool(context), image_coordinate_boxes=context,
                                  legibility="unknown", evidence="render geometry only; final pixels require review"),
                dropped=dropped, wh=W / H, W=W, H=H,
                c_deg=c_deg,
                profile=pid, inverted=bool(inverted), scene=scene_kind,
                **({"photo_scene": photo_meta} if photo_meta is not None else {}),
                glyph_plane_check=round(gpc, 4),
                glyph_warped=glyph_warped,
                **({"stroke_plane": stroke_warped, "stroke_registry": stroke_reg}
                   if STROKE_IDS else {}),
                density=dens if dens is not None else 0.0,
                bezel=body_text, margin=max(mg_t, mg_b, mg_l, mg_r),
                margins=[mg_t, mg_b, mg_l, mg_r],
                text_heights=sorted(text_heights))


def _density_outside(img, quad):
    q = np.asarray(quad, np.float64)
    H, W = img.shape[:2]
    return edge_density_outside(
        img, (q[:, 0].min() / W, q[:, 1].min() / H,
              q[:, 0].max() / W, q[:, 1].max() / H), exclude_frame=0.03)


def reader_view(sample):
    """리더 입력(320x160). 실사진 팔과 **같은 자**로 만든다 —
    build_cache_v2.framed_src_rect(GM 쿼드의 축정렬 박스를 BOX_MARGIN 10% 로
    사방 확장) -> 원근 워프. 정본은 reader_onnx_spec.md '프레임 조립'이다.

    2026-09-13 정정: 구판은 패널 캔버스 '전체'를 워프했다. 그런데 합성 캔버스의
    몸체 마진은 기기 형질이라 사방 1~15% 로 제각각이고, 실사진 팔은 언제나
    10% 다. 학습-추론 전처리가 갈라지면 그 자체가 성능 저하다(spec 3항).
    기하 구현을 여기서 다시 짜지 않는다 — 같은 함수를 부른다
    (antipatterns/duplicated-geometry-implementation).
    """
    img = sample["panel"]
    src = framed_src_rect(img, sample["glass_quad"])
    dst = np.float32([[0, 0], [IN_W - 1, 0], [IN_W - 1, IN_H - 1],
                      [0, IN_H - 1]])
    Mp = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, Mp, (IN_W, IN_H))
    rq = cv2.perspectiveTransform(sample["quad"][None, :, :], Mp)[0]
    return warped, np.asarray(rq, np.float32)


# ── 열화 사슬 축 (2026-09-21 카드 — 사람 결정 #10) ─────────────────────
# 배포(갤러리 사진) 품질을 학습 분포에 반영한다. 사슬 순서는 BAND_EXP_PLAN §7
# (블러 → ISO 잡음 → JPEG 재압축). **이미지 전체(패널 포함)에** 걸린다 —
# 패널만 선명하면 모델이 배우는 건 '시끄러운 배경 무시'지 '열화된 기기
# 탐지'가 아니다. 세 축은 각자 독립 토글·세기다 — 한 축 세기가 다른 축을
# 끌고 가면 요소별 조율이 무너진다(coupled-budget-loop-defeats-per-
# element-tuning). 난수는 렌더 rng 와 **별도 스트림**에서 뽑는다: 열화를
# 꺼면 기존 코퍼스와 바이트 동일 재현, 켜도 레이아웃·정답 box 는 그대로다.

def parse_degrade(s):
    """'blur=0.3:1.2,noise=3:10,jpeg=70:95' -> {축: (lo, hi)}.
    'off'·빈 문자열 → None(무변환). 축 이름 off 로 단일 토글도 된다."""
    if not s or s == "off":
        return None
    out = {}
    for part in s.split(","):
        k, _, v = part.partition("=")
        k = k.strip()
        if k not in ("blur", "noise", "jpeg"):
            raise SystemExit(f"모르는 열화 축: {k!r} — blur·noise·jpeg")
        v = v.strip()
        if not v or v == "off":
            continue
        lo, _, hi = v.partition(":")
        out[k] = (float(lo), float(hi if hi else lo))
    return out or None


def degrade(img, rng, spec):
    """사슬을 이미지 전체에 적용하고 (이미지, 적용 세기) 를 돌려준다.

    noise 는 ISO 잡음의 근사다 — 밝기 의존(shot) 성분과 고정(read) 성분을
    0.65:0.35 로 섞은 클립 가우시안. 센서 시뮬레이션이 아니라 '어두운
    부분이 더 시끄러운' 분포 특성만 재현한다(정확한 물성은 요구 사항이
    아니다 — 학습 분포가 배포를 닮게 하는 것이 목적이다).
    """
    out = img
    ap = {}
    if spec.get("blur"):
        lo, hi = spec["blur"]
        sig = rng.uniform(lo, hi)
        if sig > 0.01:
            out = cv2.GaussianBlur(out, (0, 0), sig)
        ap["blur"] = round(sig, 3)
    if spec.get("noise"):
        lo, hi = spec["noise"]
        v = rng.uniform(lo, hi)
        if v > 0.05:
            nrng = np.random.RandomState(rng.randrange(1 << 30))
            f = out.astype(np.float32)
            dep = 0.35 + 0.65 * f / 255.0
            out = np.clip(f + nrng.normal(0.0, 1.0, f.shape) * (v * dep),
                          0, 255).astype(np.uint8)
        ap["noise"] = round(v, 2)
    if spec.get("jpeg"):
        lo, hi = spec["jpeg"]
        q = int(round(rng.uniform(lo, hi)))
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        ap["jpeg"] = q
    return out, ap


# ── 방해물(디스트랙터) 레이어 — 거절 학습 음성 장면 (2026-11-15) ──────────
#
# 설계 정본 docs/reports/mosaic-rejection-training-design.md §1 표 2행.
# 혈당계가 아닌 것이 검출기를 속이는 계열 세 가지:
#   mosaic  사각형 모자이크·격자·직물형 반복무늬. 출발점은
#           audit_bundle_rejection.py 의 사각 패치 — 그 무늬가 실제로 확인
#           시트를 열었다(doc/raw/2026-11-14.md Case 1, pattern_01 0.9868).
#   print   가격표·포장지·키보드의 문자와 숫자(인쇄체).
#   seg7    시계·계산기·온도계 7-세그 표시 — 소수점·콜론 포함, 혈당값처럼
#           보이는 2~3자리 숫자도 넣는다(설계 §1).
#
# 난수 규약: 이 레이어는 _drng(독립 파생 스트림)만 소비한다. 양성 난수
# 흐름(_orng·_brng·_srng·_trng·_prng)이 한 칸도 밀리지 않는다 — 시드가 같으면
# 방해물 on/off 와 무관하게 양성 픽셀이 동일해야 한다.
DISTRACTOR_FAMILIES = ("mosaic", "print", "seg7")
_DISTRACT_SEED = 0xD1574AC7   # 기존 파생 스트림 상수(0x5DEECE66D·0x9E3779B9
                              # ·0x6A09E667·0x7F4A7C15)와 겹치지 않는 값


def _paste_patch(dst, mask, x0, y0, patch):
    """패치를 dst 에 덮어 붙이고 그린 영역을 mask 에 칠한다(경계 클리프)."""
    ph, pw = patch.shape
    x0, y0 = int(x0), int(y0)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(dst.shape[1], x0 + pw), min(dst.shape[0], y0 + ph)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    dst[sy0:sy1, sx0:sx1] = patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    mask[sy0:sy1, sx0:sx1] = 255


def _prop_jitter(patch, drng, p_strength=0.05, roll_max=25.0):
    """소품 배치용 변형 — 작은 원근 + 회전. 카메라 포즈(_render_once 의
    호모그래피)와는 별개다: 이건 책상 위 인쇄물이 비스듬히 놓인 것이다."""
    h, w = patch.shape
    s = p_strength * min(w, h)
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    quad = src + np.float32([[drng.uniform(-s, s), drng.uniform(-s, s)]
                             for _ in range(4)])
    Mp = cv2.getPerspectiveTransform(src, quad)
    patch = cv2.warpPerspective(patch, Mp, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
    ang = drng.uniform(-roll_max, roll_max)
    Mr = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
    return cv2.warpAffine(patch, Mr, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _distractor_mosaic(dcan, dmask, drng, W, H):
    """계열 1 — 사각형 모자이크·격자·직물형 반복무늬. 패치 크기·밀도·대비·
    불규칙 간격·원근·반복을 장면별로 바꾼다(설계 §1). 크기 하한 0.18 —
    리뷰 중-2 실측에서 양성의 방해물이 중앙 기기에 89~92% 가려지기만 해
    '온전히 보이는 방해물=거절'을 위치로 외울 위험을 줄인다."""
    mode = drng.choice(("tiles", "grid", "weave"))
    pw = max(48, int(drng.uniform(0.18, 1.0) * W))
    ph = max(48, int(drng.uniform(0.18, 1.0) * H))
    base = drng.uniform(60, 210)
    pimg = np.full((ph, pw), base, np.float32)
    if mode == "tiles":
        # audit 재현 계열 — 숫자 없는 사각 패치 무리. 확인 시트를 실제로 연
        # 무늬가 이것이라 건너뛰지 않고 변형으로 키운다.
        n = max(12, int(drng.uniform(60, 260) * (pw * ph) / (640 * 480)))
        for _ in range(n):
            x, y = drng.uniform(0, pw - 4), drng.uniform(0, ph - 4)
            w = drng.uniform(4, max(5.0, pw * 0.10))
            h = drng.uniform(4, max(5.0, ph * 0.10))
            shade = drng.uniform(20, 235)
            cv2.rectangle(pimg, (int(x), int(y)),
                          (int(min(pw - 1, x + w)), int(min(ph - 1, y + h))),
                          shade, -1)
    elif mode == "grid":
        cell = drng.uniform(12, 56)
        lw = max(1, int(cell * drng.uniform(0.04, 0.18)))
        shade = drng.uniform(25, 120)
        gap = drng.uniform(0.0, 0.35) * cell      # 불규칙 간격의 폭
        for gx in np.arange(drng.uniform(0, gap), pw, cell):
            cv2.line(pimg, (int(gx), 0), (int(gx), ph - 1), shade, lw)
        for gy in np.arange(drng.uniform(0, gap), ph, cell):
            cv2.line(pimg, (0, int(gy)), (pw - 1, int(gy)), shade, lw)
        if drng.random() < 0.4:                    # 일부 셀만 채운 변형
            fill = drng.uniform(20, 235)
            for gx in np.arange(0, pw - cell, cell * 2):
                for gy in np.arange(0, ph - cell, cell * 2):
                    if drng.random() < 0.3:
                        cv2.rectangle(pimg, (int(gx + lw), int(gy + lw)),
                                      (int(gx + cell - lw), int(gy + cell - lw)),
                                      fill, -1)
    else:  # weave — 직물: 두 방향 줄무늬 겹침(반투명)
        period = drng.uniform(5, 24)
        a1, a2 = drng.uniform(25, 235), drng.uniform(25, 235)
        for gx in np.arange(0, pw, period):
            cv2.line(pimg, (int(gx), 0), (int(gx), ph - 1), a1,
                     max(1, int(period * drng.uniform(0.2, 0.6))))
        for gy in np.arange(0, ph, period):
            cv2.line(pimg, (0, int(gy)), (pw - 1, int(gy)), a2,
                     max(1, int(period * drng.uniform(0.2, 0.6))))
        pimg = _prop_jitter(pimg, drng)
        # 붙임 위치는 프레임 전역(리뷰 중-2) — 구판 [-0.1, 0.7] 상자는 좌상단
        # 편향으로 중앙 기기 뒤에만 들어갔다. 부분 이탈(프레임 밖 잘림)도
        # 실사진 방해물의 늘 있는 모습이다.
        # 패치의 최소 40% 는 프레임 안 — 완전 프레임 밖 붙임(선언한 계열이
        # 아무것도 안 그리는 퇴화)을 막는다. 단색 충돌의 절반을 냈다.
        _paste_patch(dcan, dmask, drng.uniform(-0.6 * pw, W - 0.4 * pw),
                     drng.uniform(-0.6 * ph, H - 0.4 * ph), pimg)


_PRINT_WORDS = ("SALE", "MILK", "CEREAL", "VITAMIN", "DIGITAL", "THERMO",
                "COFFEE", "SPECIAL", "MARKET", "BREAD", "JUICE", "Organic",
                "Natural", "Family", "Premium", "Classic")


def _distractor_print(dcan, dmask, drng, W, H):
    """계열 2 — 가격표·포장지·키보드의 문자와 숫자. 실사진 방해물의 대부분이
    인쇄물이다(설계 §2). 숫자는 혈당값과 같은 자리수도 낸다."""
    for _ in range(drng.randint(1, 3)):
        kind = drng.choice(("tag", "keyboard", "pack"))
        pw = max(72, int(drng.uniform(0.18, 0.55) * W))
        ph = max(56, int(drng.uniform(0.14, 0.45) * H))
        card = float(drng.uniform(180, 245))
        pimg = np.full((ph, pw), card, np.float32)
        ink = float(drng.uniform(20, 90))
        if kind == "tag":
            y = int(ph * 0.22)
            for _ in range(drng.randint(1, 3)):
                word = drng.choice(_PRINT_WORDS)
                cv2.putText(pimg, word, (6, y), cv2.FONT_HERSHEY_SIMPLEX,
                            drng.uniform(0.4, 0.8), ink, 1, cv2.LINE_AA)
                y += max(18, int(ph * 0.16))
            # 큰 숫자 — 가격. 혈당값 자리수(2~3)와 겹치게.
            price = drng.choice((f"{drng.randint(3, 599)}",
                                 f"{drng.randint(10, 99)}",
                                 f"{drng.randint(100, 599) // 100},"
                                 f"{drng.randint(100, 999) % 100:02d}"))
            cv2.putText(pimg, price, (6, ph - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        drng.uniform(0.9, 1.6), ink, 2, cv2.LINE_AA)
        elif kind == "keyboard":
            rows = drng.randint(2, 4)
            cols = drng.randint(6, 11)
            cw, chh = (pw - 8) / cols, (ph - 8) / max(1, rows)
            for r in range(rows):
                for c in range(cols):
                    x0, y0 = 4 + c * cw, 4 + r * chh
                    cv2.rectangle(pimg, (int(x0) + 1, int(y0) + 1),
                                  (int(x0 + cw) - 1, int(y0 + chh) - 1),
                                  drng.uniform(60, 140), -1)
                    ch = drng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
                    cv2.putText(pimg, ch,
                                (int(x0 + cw * 0.25), int(y0 + chh * 0.72)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                float(drng.uniform(200, 255)), 1, cv2.LINE_AA)
        else:  # pack — 포장지: 상품명 줄 + 바코드 무늬
            cv2.putText(pimg, drng.choice(_PRINT_WORDS), (6, int(ph * 0.3)),
                        cv2.FONT_HERSHEY_SIMPLEX, drng.uniform(0.5, 0.9),
                        ink, 1, cv2.LINE_AA)
            bx = int(pw * 0.08)
            for _ in range(int(pw * 0.8 / 3)):
                bw_ = drng.uniform(1, 4)
                cv2.line(pimg, (int(bx), int(ph * 0.55)),
                         (int(bx), int(ph * 0.9)), ink, int(bw_))
                bx += bw_ + drng.uniform(1.5, 4.0)
        pimg = _prop_jitter(pimg, drng)
        _paste_patch(dcan, dmask,
                     # 위치 전역화·부분 이탈 허용(리뷰 중-2)·최소 40% 겹침
                     drng.uniform(-0.6 * pw, W - 0.4 * pw),
                     drng.uniform(-0.6 * ph, H - 0.4 * ph),
                     pimg)


def _distractor_seg7(dcan, dmask, drng, W, H):
    """계열 3 — 시계·계산기·온도계의 7-세그 표시. 소수점·콜론을 그리고
    혈당값처럼 보이는 2~3자리 숫자를 포함한다(설계 §1). 핵심 글리프는
    본체 렌더러와 같은 seg_text 다 — 합성 외부 폰트를 들이지 않는다."""
    for _ in range(drng.randint(1, 2)):
        kind = drng.choice(("clock", "calc", "thermo"))
        pw = max(64, int(drng.uniform(0.16, 0.5) * W))
        ph = max(48, int(drng.uniform(0.12, 0.4) * H))
        body = float(drng.uniform(150, 235))
        pimg = np.full((ph, pw), body, np.float32)
        win = float(drng.uniform(15, 70))          # 표시창(어두운 LCD)
        wx0, wy0 = int(pw * 0.08), int(ph * 0.18)
        wx1, wy1 = pw - int(pw * 0.08), ph - int(ph * 0.18)
        cv2.rectangle(pimg, (wx0, wy0), (wx1, wy1), win, -1)
        ink = float(min(255, win + drng.uniform(120, 190)))
        if kind == "clock":
            text = f"{drng.randint(0, 23):02d}:{drng.randint(0, 59):02d}"
        elif kind == "calc":
            # 계산기는 혈당값과 같은 자리수의 독립 숫자를 자주 보여준다.
            text = (f"{drng.randint(30, 599)}" if drng.random() < 0.5
                    else f"{drng.randint(1, 9)}.{drng.randint(0, 9):02d}")
        else:  # thermo — 소수점이 붙은 2~3자 (36.5 류)
            text = f"{drng.randint(30, 42)}.{drng.randint(0, 9)}"
        dh = max(8, int((wy1 - wy0) * 0.72))
        # seg_text 는 uint8 캔버스에 긋는다 — float 캔버스에 직접 그리면
        # 내부에서 uint8 가정 마스크가 어긋난다. 창만 uint8 로 그려 되붙인다.
        win_w, win_h = wx1 - wx0, wy1 - wy0
        wcan = np.full((win_h, win_w), int(win), np.uint8)
        seg_text(wcan, 3, max(1, (win_h - dh) // 2), text, dh, int(ink))
        wr = wcan.astype(np.float32)
        pimg[wy0:wy1, wx0:wx1] = np.where(wr != int(win), wr, pimg[wy0:wy1, wx0:wx1])
        pimg = _prop_jitter(pimg, drng)
        _paste_patch(dcan, dmask,
                     drng.uniform(-0.6 * pw, W - 0.4 * pw),
                     drng.uniform(-0.6 * ph, H - 0.4 * ph), pimg)


def draw_distractors(W, H, drng, family):
    """방해물 한 레이어를 그린다. 반환 (dcan float32, dmask uint8).
    family=None 은 대조군 — 그리지 않고 돌려준다(단색 프레임)."""
    dcan = np.zeros((H, W), np.float32)
    dmask = np.zeros((H, W), np.uint8)
    if family == "mosaic":
        _distractor_mosaic(dcan, dmask, drng, W, H)
    elif family == "print":
        _distractor_print(dcan, dmask, drng, W, H)
    elif family == "seg7":
        _distractor_seg7(dcan, dmask, drng, W, H)
    elif family is not None:
        raise ValueError(f"unknown distractor family: {family!r}")
    return dcan, dmask


def build_plan(count, seed, degrade_spec=None, lowc_p=None, seven_p=None):
    """설계 축(값·프로파일·극성·7종류·대비계수·열화강도)을 먼저 뽑아 계획
    행을 만든다 — 사람 설계(2026-10-04 "각축들의 랜덤값들을 json 으로 만든
    후 생성"). 렌더는 계획 행의 순수 함수가 되어 세 가지가 풀린다:
      ① 굽기 전에 축 분포를 감사한다(수만 장 렌더 전에 7s/저대비 비중 확인)
      ② 행 단위 재개 — 완료 행은 건너뛴다(레거시 순차 스트림은 불가)
      ③ 렌더러 수정 후 재렌더해도 축 내용이 동결돼 전·후 비교가 깨지지 않는다
    세부 지터(요소 위치·노이즈 필드 등)는 계획에 안 넣고 렌더 시
    (seed, i) 파생 rng 가 쥔다 — 계획은 '설계 축'만 담는다.
    저조도 번들: c_deg 가 낮은 행은 열화(noise·blur)도 함께 세게 뽑는다.
    실화면 최악 장은 대비 부족·노이즈·블러가 한 사진 조건으로 함께 오기
    때문이다(lowc_synth_vs_real_v1.png 판정: 대비만 낮춘 깨끗한 합성은
    실최악 장과 결이 다르다)."""
    lowc_p = LOWC_P if lowc_p is None else lowc_p
    seven_p = SEVEN_3SEG_P if seven_p is None else seven_p
    prng = random.Random(f"plan:{seed}")        # 렌더 rng 와 별개 스트림
    rows = []
    for i in range(count):
        val = sample_value(prng)
        prof_i = (prng.randrange(len(TRAIN_PROFILES))
                  if _PROFILE_WEIGHTS is None else
                  prng.choices(range(len(TRAIN_PROFILES)),
                               weights=_PROFILE_WEIGHTS, k=1)[0])
        pid = TRAIN_PROFILES[prof_i].get("id", "generic_v1")
        if pid == "generic_v1":
            inverted = prng.random() < GENERIC_INVERTED_P
        else:
            inverted = bool(PANEL_ATTRS.get(pid, {}).get("inverted", False))
        seven = "7s" if prng.random() < seven_p else "7"
        c_deg = (prng.uniform(0.15, 0.40) if prng.random() < lowc_p
                 else prng.uniform(0.40, 1.0))
        deg = {}
        if degrade_spec:
            for k, (lo, hi) in degrade_spec.items():
                v = prng.uniform(lo, hi)
                if k in ("noise", "blur"):
                    v *= 1.0 + (1.0 - c_deg) * 1.2
                    v = min(v, hi * 2.2)
                deg[k] = round(v, 3)
        rows.append(dict(i=i, id=f"panel_{seed}_{i}", value=int(val),
                         profile_idx=prof_i, profile=pid, inverted=inverted,
                         seven=seven, c_deg=round(c_deg, 4), degrade=deg))
    return rows


def _write_diagnostic(out, name, sample, seed, applied_degrade=None):
    """Bind diagnostic geometry to final PNG bytes outside training manifest.

    panel_pre_camera is AFTER optional body translation and raster-budget resize.
    No homography is exported. Training loaders never read diagnostics.jsonl.
    """
    out = Path(out)
    path = out / "images" / f"{name}.png"
    rec = dict(id=name, image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               seed=seed, degrade=applied_degrade or {},
               diagnostic_schema_version=1,
               source_sha256=_DIAGNOSTIC_SOURCE_SHA256)
    if sample is not None:
        rec.update(
            coordinate_frames={k: "panel_pre_camera" for k in
                               ("rects", "quad_panel", "glass_rect_panel")},
            rects=[[float(v) for v in r[:4]] + list(r[4:]) for r in sample["rects"]],
            quad_panel=np.asarray(sample["quad_panel"], float).tolist(),
            glass_rect_panel=sample["glass_rect_panel"],
            clip_shot=int(sample.get("clip_shot", 0)),
            band_clip_pre_camera=int(sample.get("band_clip", 0)),
            band_shadow=int(sample.get("band_shadow", 0)),
            band_reflect=int(sample.get("band_reflect", 0)),
            seg_axis=sample.get("seg_axis", ""), seg_info=sample.get("seg_info", ""),
            glyph_plane_check=sample["glyph_plane_check"],
            gpc_stage="post_camera_before_lowc_grain_and_external_degrade",
            camera_requested=sample["camera_diagnostic"])
        if "glass_highlight" in sample:
            rec["glass_highlight"] = sample["glass_highlight"]
        if sample.get("code_context", {}).get("drawn"):
            rec["code_context"] = sample["code_context"]
        if "photo_scene" in sample:
            rec["photo_scene"] = sample["photo_scene"]
    with (out / "diagnostics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")


def generate(count, seed0, out_dir, with_reader=False, bg="flat", scene="panel",
             degrade_spec=None, plan_rows=None):
    """plan_rows 를 주면 계획 모드(재개 가능) — 없으면 구판 순차 스트림
    재현(옛 세트 재현용, 재개 불가)."""
    global PROCEDURAL_BG
    PROCEDURAL_BG = (bg == "procedural")
    out = Path(out_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed0)
    manifest = []
    viol_total = 0
    clip_total = 0          # 밴드 쿼드가 숫자 필드를 자른 장 수(자가검사)
    mf_path = out / "manifest.jsonl"
    mf = None
    done_ids = set()
    if plan_rows is not None:
        # ── 재개(사람 요청 2026-10-04 "생성중 멈춰도 이어서 진행할 수 있는
        # 구조"): 매니페스트는 행 단위 append. 재시작하면 이미지가 멀쩡한
        # 완료 행은 건너뛴다 — 계획 모드는 행별 파생 rng 라 잔여 스트림을
        # 소진할 필요가 없다. 이미지가 없거나 깨진 꼬리 행은 매니페스트에서
        # 잘라 내고 다시 렌더한다.
        keep = []
        if mf_path.exists():
            for ln in mf_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if cv2.imread(str(img_dir / f"{rec['id']}.png"),
                              cv2.IMREAD_GRAYSCALE) is not None:
                    keep.append(ln)
                    done_ids.add(rec["id"])
                    viol_total += int(rec.get("overlaps", 0))
                    clip_total += int(rec.get("band_clip", 0))
                else:
                    print(f"[재개] {rec['id']}: 이미지 없음/깨짐 — 다시 렌더")
        mf_path.write_text("\n".join(keep) + ("\n" if keep else ""),
                           encoding="utf-8")
        mf = open(mf_path, "a", encoding="utf-8")
        print(f"[재개] 완료 {len(done_ids)}/{count}장 — 이어서 굽는다",
              flush=True)
    for i in range(count):
        name = f"panel_{seed0}_{i}"
        if name in done_ids:
            continue
        if plan_rows is not None:
            row = plan_rows[i]
            rng_i = random.Random(f"{seed0}:{i}")   # 세부 지터 전용(행별 독립)
            s = render_panel(row["value"], rng_i,
                             profile=TRAIN_PROFILES[row["profile_idx"]],
                             scene=scene, trait=row)
            if row.get("degrade"):
                spec2 = {k: (v, v) for k, v in row["degrade"].items()}
                s["panel"], s["degrade"] = degrade(
                    s["panel"], random.Random(0), spec2)
        else:
            val = sample_value(rng)
            s = render_panel(val, rng, scene=scene)
            # 열화 사슬 — 렌더 rng 와 별개 스트림: 시드가 같으면 열화 on/off 와
            # 무관하게 레이아웃·정답 box 가 동일하다(위 주석 참조).
            if degrade_spec:
                s["panel"], s["degrade"] = degrade(
                    s["panel"], random.Random(seed0 * 1_000_003 + i),
                    degrade_spec)
        if scene != "panel":
            lo, hi = s["quad"].min(0), s["quad"].max(0)
            dc = s["digit_box"]
            _dc_ok = (dc is not None and np.all(lo <= np.asarray(dc[:2]) + 1)
                      and np.all(hi >= np.asarray(dc[2:]) - 1))
            # 잘림 구도(GEN2 2026-10-05)는 라벨 쿼드가 '보이는 만큼'이라
            # 숫자 상자 전체보다 작다 — 워프 단계에서 밴드 가시 면적 55%
            # 이상을 이미 보장했다. 나머지 장은 종전대로 완전 포함.
            if not _dc_ok and not s.get("clip_shot"):
                raise AssertionError(f"digit containment: {name}")
        cv2.imwrite(str(out / "images" / f"{name}.png"), s["panel"])
        q = np.round(s["quad"], 2)
        assert q[:, 0].min() >= 0 and q[:, 0].max() <= s["W"] - 1, \
            f"쿼드가 캔버스 밖: {name}"
        assert q[:, 1].min() >= 0 and q[:, 1].max() <= s["H"] - 1, \
            f"쿼드가 캔버스 밖: {name}"
        assert s["label"].isdigit()
        viol = _count_overlaps(s["rects"])
        viol_total += viol
        clip_total += int(s.get("band_clip", 0))
        rec = dict(
            id=name, profile=s["profile"], w=s["W"], h=s["H"],
            wh=round(s["wh"], 4),
            # ── 정답은 축정렬 사각형 하나다 (2026-09-17 사람 결정) ──────
            # 구판은 쿼드 4점을 정답으로 줬다. 검출기는 축정렬 사각형만
            # 내므로(docs/SPEC.md §1) 정답과 출력의 형식이 달랐고, 그
            # 차이를 소비하는 쪽마다 따로 외접상자를 계산했다.
            # 정답을 하나로 못박는다: box = [x0, y0, x1, y1].
            box=[round(float(q[:, 0].min()), 1), round(float(q[:, 1].min()), 1),
                 round(float(q[:, 0].max()), 1), round(float(q[:, 1].max()), 1)],
            # digit_box — **정답이 아니다. 측정용이다.** 숫자 필드의 축정렬
            # 상자(이미지 좌표). '예측 상자가 숫자를 온전히 담았는가'를 잰다.
            digit_box=None if s["digit_box"] is None
            else [round(float(v), 1) for v in s["digit_box"]],
            label=s["label"], scene=s["scene"],
            # 유리 쿼드 — 리더 프레이밍의 입력(실사진의 GM 쿼드에 해당).
            # LCD 전체 박스 정답의 원료다(224차: COCO lcd_screen 카테고리로
            # 노출 — build_synth_coco.py).
            glass_quad=np.round(s["glass_quad"], 2).tolist(),
            # 좌표 프레임 근거([[frame-provenance-binding]]) — 한 행에 워프 후
            # 와 워프 전 좌표가 섞여 저장되므로 필드별 좌표계를 행 자체에
            # 명기한다. canvas_post_camera = 저장 이미지의 캔버스 픽셀이고 그
            # 프레임 크기가 이 행의 w×h 다(전수 검증의 유일한 근거).
            # 소비자가 좌표계를 추측하지 않게 한다([[unnamed-coordinate-frame]]).
            frames={"box": "canvas_post_camera",
                    "digit_box": "canvas_post_camera",
                    "glass_quad": "canvas_post_camera",
                    "rects": "panel_pre_camera"},
            inverted=s["inverted"], glyph_plane_check=s["glyph_plane_check"],
            text_heights=s["text_heights"],
            density=round(float(s["density"]), 5),
            glare=s["glare"], glare_cover=s["glare_cover"],
            rects=[[round(float(v), 1) for v in r[:4]] + [r[4]]
                   for r in s["rects"]],
            dropped=s["dropped"], overlaps=viol,
            band_clip=int(s.get("band_clip", 0)),
            band_shadow=int(s.get("band_shadow", 0)),
            band_reflect=int(s.get("band_reflect", 0)),
            comp_print=int(s.get("comp_print", 0)),
            # 세그 단위 사건축(2026-10-06) — 빈 값은 스키마에서 뺀다(축 없는
            # 장이 대다수라 매니페스트를 채우는 걸 막는다). 소비처는 아직
            # 없고, 굽기 후 축 분포 감사·리더 증강 선별이 읽는다.
            **({"seg_axis": s["seg_axis"], "seg_info": s["seg_info"]}
               if s.get("seg_axis") else {}),
            clip_shot=int(s.get("clip_shot", 0)),
            margin=s["margin"],
            margins=s["margins"],
        )
        if plan_rows is not None:
            row = plan_rows[i]
            rec["seven"] = row["seven"]
            rec["c_deg"] = row["c_deg"]
        if s["bezel"]:
            rec["bezel"] = s["bezel"]
        if s.get("degrade"):
            rec["degrade"] = s["degrade"]
        if with_reader:
            rv, rq = reader_view(s)
            (out / "reader").mkdir(exist_ok=True)
            cv2.imwrite(str(out / "reader" / f"{name}.png"), rv)
            rec["quad_reader"] = np.round(rq, 2).tolist()
        manifest.append(rec)
        _write_diagnostic(out, name, s, f"{seed0}:{i}", s.get("degrade"))
        if mf is not None:                  # 계획 모드 — 행 단위 append·플러시
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()
        if (i+1) % 250 == 0:
            print(f"rendered {i+1}/{count} scene={scene}", flush=True)
    if mf is not None:
        mf.close()
    else:
        with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
            for m in manifest:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"generated {count} panels -> {out}")
    print(f"layout overlap violations: {viol_total}")
    print(f"band quad clipped digits: {clip_total}")
    return viol_total


def _write_targets_v2(out, name, kind, sample, seed):
    """Research sidecar, never a reinterpretation of legacy label/has_band.

    A renderer's intended value and geometry are not a final-crop readability
    certificate. A downstream reviewed crop may supply numeric/blank evidence;
    until then no invisible full value or context-only CODE blank is taught.
    """
    out = Path(out)
    path = out / "images" / f"{name}.png"
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    image_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    content = {"pos": "glucose", "far": "glucose", "code": "code",
               "off": "off_lcd", "neg": "no_device"}[kind]
    box = None
    if sample is not None and kind in ("pos", "far", "code"):
        q = np.asarray(sample["quad"])
        box = [float(q[:, 0].min()), float(q[:, 1].min()),
               float(q[:, 0].max()), float(q[:, 1].max())]
    rec = dict(id=name, target_schema_version=2, image_sha256=image_hash,
               w=int(image.shape[1]), h=int(image.shape[0]), seed=seed,
               content_kind=content, digit_band_present=False if kind in ("off", "neg") else None,
               detector_target="negative" if kind in ("off", "neg") else "ignore",
               box=box, reader_target_kind="ignore", reader_label=None,
               legibility="unknown", crop_state="not_selected",
               target_evidence=dict(method="renderer_plan_and_final_png_binding",
                   reason="final_reader_crop_not_selected_or_visually_verified",
                   image_sha256=image_hash, crop_sha256=None, crop_state="not_selected",
                   model_prediction_is_ground_truth=False,
                   intended_numeric_value=None if sample is None else sample["label"]))
    if sample is not None and kind == "code":
        rec["code_context"] = sample.get("code_context")
    with (out / "targets_v2.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")


def generate_scene_groups(count, seed0, out_dir, scene="device",
                          families=DISTRACTOR_FAMILIES, plain_p=0.10,
                          degrade_spec=None, sheet_n=8, roll_max=None,
                          lowc_grain=False, wrinkle_glare_p=0.0, code_p=0.0,
                          far_p=0.0, zoom_min=None, target_mode="legacy",
                          device_profile=None, glass_highlight_p=0.0):
    """거절 학습용 장면 그룹 굽기(2026-11-15) — 설계 §1 표 3행.

    장면 그룹 하나 = 배경·방해물 배치·촬영 계획을 **한 번** 뽑아 세 변형이
    공유한다: 정상(값 표시) / 기기 없음(음성) / 꺼짐(숫자만 없는 음성).
    양성은 render_panel 기존 경로를 그대로 지나고(난수 흐름 무변), 음성 둘은
    그 렌더가 돌려준 neg_frame·glyph_mask 에서 파생한다 — 그룹 시드로
    재생성하면 세 변형이 모두 재현된다(카드 AC#1).

    매니페스트 행은 scene_group_id·scene_kind·distractor_family·seed·
    has_band·(음성 사유 neg_reason) 를 남긴다. 양성의 label·box 는 기존
    스키마 그대로, 음성은 label=null·box=null(설계 §1 표 5행).
    """
    out = Path(out_dir)
    profile_ids = ()
    if scene in PROFILED_SCENES:
        profile_ids = casing_ids_for_scene(scene)
        if device_profile is not None:
            if device_profile not in profile_ids:
                raise ValueError(f"{scene} does not support casing {device_profile!r}")
            profile_ids = (device_profile,)
    elif device_profile is not None:
        raise ValueError("device_profile requires profile_device or lcd_photo scenes")
    if target_mode not in ("legacy", "experimental_v2"):
        raise ValueError(f"unknown target_mode: {target_mode}")
    if not 0 <= glass_highlight_p <= 1:
        raise ValueError("glass_highlight_p must be between 0 and 1")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"scene-group output is not empty; preserve it and use a new directory: {out}")
    paired_options = (dict(shared_numeric_layout=True, pose_scale=1.0,
                           isolated_optics=True) if target_mode == "experimental_v2" else None)
    global PROCEDURAL_BG, DISTRACT_LAYER, DISTRACT_FAMILY, CAM_ROLL_MAX
    global LOWC_GRAIN, WRINKLE_GLARE_P, CAM_ZOOM_RANGE
    _saved = (CAM_ROLL_MAX, LOWC_GRAIN, WRINKLE_GLARE_P, CAM_ZOOM_RANGE)
    if roll_max is not None:
        CAM_ROLL_MAX = float(roll_max)
    LOWC_GRAIN = lowc_grain
    WRINKLE_GLARE_P = wrinkle_glare_p
    # GEN10 스케일 축(2026-11-18 측정): 실밴드 높이/이미지 중앙 0.155 vs
    # 합성 0.273 — 합성 기기가 약 2배 크다. 줌 하한을 내려 실측 p10
    # (0.104)까지 덮는다. 원경 음성(0.20~0.35)과는 별개 축 — 이건 양성
    # 프레임의 기기가 작아지는 것(0.40~1.0), 읽기 가능성은 유지된다.
    if zoom_min is not None:
        CAM_ZOOM_RANGE = (float(zoom_min), CAM_ZOOM_RANGE[1])
    (out / "images").mkdir(parents=True, exist_ok=True)
    grng = random.Random(f"{seed0}:plan")     # 계열·대조군 선택만(장면 내용 아님)
    mf = open(out / "manifest.jsonl", "a", encoding="utf-8")
    n_pos = n_neg = n_off = 0
    viol_total = 0
    try:
        for i in range(count):
            gid = f"sg_{seed0}_{i}"
            fam = None if grng.random() < plain_p else grng.choice(families)
            seed_i = f"{seed0}:g{i}"
            scene_profile = ({"id": random.Random(f"{seed_i}:device").choice(profile_ids)}
                             if profile_ids else None)
            rng_i = random.Random(seed_i)
            PROCEDURAL_BG = True        # 음성 프레임은 배경이 곧 장면이다
            DISTRACT_LAYER = True
            DISTRACT_FAMILY = fam
            scene_options = paired_options
            if glass_highlight_p:
                scene_options = {**(paired_options or {}), "glass_highlight_p": glass_highlight_p,
                                 "glass_highlight_seed": seed_i}
            s = render_panel(sample_value(rng_i), rng_i, scene=scene, profile=scene_profile,
                             render_options=scene_options)
            # 꺼짐 변형 — 같은 시드로 **다시 렌더**하되 숫자 글리프만 건너뛴다
            # (리뷰 상-1: 완성본 지우기가 아니라 '그리기 전에 건너뛰기').
            # 값 추출과 렌더가 같은 스트림을 순서대로 소비한다 — 정상 변형과
            # 난수 흐름이 완전히 같아 몸체·보조 표기·반사·그림자가 동일하다.
            rng_o = random.Random(seed_i)
            s_off = render_panel(sample_value(rng_o), rng_o, scene=scene, profile=scene_profile,
                                 skip_digits=True, render_options=scene_options)
            if scene == "lcd_photo":
                if (s["panel"].shape != s_off["panel"].shape
                        or not np.array_equal(s["glass_quad"], s_off["glass_quad"])):
                    raise AssertionError(f"{gid}: blank LCD changed the camera geometry")
            variants = [("pos", s["panel"]), ("off", s_off["panel"])]
            variant_samples = {"pos": s, "off": s_off}
            if code_p > 0 and grng.random() < code_p:
                # GEN6 제4변형 — 같은 장면에서 기기가 코드 화면을 보인다.
                # 코드값은 혈당 검증기(10~600)가 절대 통과시키지 않는 범위만:
                # 70% 601~999(상한 초과) + 30% 1~9(하한 미만). 값 검증이
                # 백업 방어선이다(1층=검출기 거절, 2층=값 검증, 3층=사람 확인).
                rng_c = random.Random(seed_i)
                if target_mode == "experimental_v2":
                    # Consume the same numeric draw before profile/pose selection.
                    # Equal value and width remove out-of-range/zero-pad shortcuts.
                    code_val = sample_value(rng_c)
                else:
                    _cr = random.Random(f"{seed_i}:code")
                    code_val = _cr.randint(601, 999) if _cr.random() < 0.7 else _cr.randint(1, 9)
                s_code = render_panel(code_val, rng_c, scene=scene, profile=scene_profile,
                                      screen_mode="code", render_options=scene_options)
                if target_mode == "experimental_v2":
                    assert s_code["panel"].shape == s["panel"].shape
                    np.testing.assert_array_equal(s_code["glass_quad"], s["glass_quad"])
                    # Only LCD content is counterfactual. Reuse the exact already
                    # rendered body/background before any common external film.
                    lcd = np.zeros_like(s["panel"])
                    cv2.fillConvexPoly(lcd, np.rint(s["glass_quad"]).astype(np.int32), 255)
                    s_code["panel"][lcd == 0] = s["panel"][lcd == 0]
                variants.append(("code", s_code["panel"]))
                variant_samples["code"] = s_code
            if s.get("neg_frame") is not None:
                variants.append(("neg", s["neg_frame"]))
            # GEN8 원경 음성 — 줌 하한을 일시적으로 낮춰 '너무 멀어서 못
            # 읽는' 사진을 만든다(사람 지시 2026-11-17). 정상 혈당 표시가
            # 있지만 거리가 멀어 숫자가 수 픽셀밖에 안 되는 상태.
            if far_p > 0 and grng.random() < far_p:
                rng_f = random.Random(seed_i)
                if target_mode == "experimental_v2":
                    far_options = {**scene_options, "zoom_range": (0.20, 0.35),
                                   "allow_clip_shot": False, "min_band_frac": 0.0}
                    s_far = render_panel(sample_value(rng_f), rng_f, scene=scene, profile=scene_profile,
                                         render_options=far_options)
                else:
                    _saved_zoom = CAM_ZOOM_RANGE
                    try:
                        CAM_ZOOM_RANGE = (0.20, 0.35)
                        s_far = render_panel(sample_value(rng_f), rng_f, scene=scene,
                                             profile=scene_profile, render_options=scene_options)
                    finally:
                        CAM_ZOOM_RANGE = _saved_zoom
                variants.append(("far", s_far["panel"]))
                variant_samples["far"] = s_far
            # ── 자가검사 — generate() 가 장마다 돌리는 것과 같은 자(리뷰 중-5)
            q = np.round(s["quad"], 2)
            assert q[:, 0].min() >= 0 and q[:, 0].max() <= s["W"] - 1, gid
            assert q[:, 1].min() >= 0 and q[:, 1].max() <= s["H"] - 1, gid
            assert s["label"].isdigit(), gid
            viol = _count_overlaps(s["rects"])
            viol_total += viol
            if scene != "panel":
                lo_, hi_ = s["quad"].min(0), s["quad"].max(0)
                dc = s["digit_box"]
                if not (dc is not None
                        and np.all(lo_ <= np.asarray(dc[:2]) + 1)
                        and np.all(hi_ >= np.asarray(dc[2:]) - 1)) \
                        and not s.get("clip_shot"):
                    raise AssertionError(f"digit containment: {gid}")
            applied_degrade = {}
            if degrade_spec is not None:
                # 세 변형이 같은 필름을 쓴다 — 같은 spec, 같은 시드(§1 표 4행).
                degraded = []
                for k, v in variants:
                    im, applied = degrade(v, random.Random(f"{seed_i}:d"), degrade_spec)
                    degraded.append((k, im))
                    applied_degrade[k] = applied
                variants = degraded
            for kind, im in variants:
                cv2.imwrite(str(out / "images" / f"{gid}_{kind}.png"), im)
                _write_diagnostic(out, f"{gid}_{kind}", variant_samples.get(kind),
                                  seed_i, applied_degrade.get(kind))
                if target_mode == "experimental_v2":
                    _write_targets_v2(out, f"{gid}_{kind}", kind,
                                      variant_samples.get(kind), seed_i)
            rec_pos = dict(
                id=f"{gid}_pos", scene_group_id=gid, scene_kind="positive",
                has_band=1, distractor_family=fam, seed=seed_i,
                profile=s["profile"], w=s["W"], h=s["H"], wh=round(s["wh"], 4),
                # 정답은 축정렬 사각형(2026-09-17 §9.5) — generate() 와 같은 자.
                box=[round(float(q[:, 0].min()), 1), round(float(q[:, 1].min()), 1),
                     round(float(q[:, 0].max()), 1), round(float(q[:, 1].max()), 1)],
                label=s["label"], inverted=s["inverted"],
                digit_box=(None if s["digit_box"] is None
                           else [round(float(v), 1) for v in s["digit_box"]]),
                glass_quad=np.round(s["glass_quad"], 2).tolist(),
                # 좌표 프레임 근거([[frame-provenance-binding]]) — generate()
                # 와 같은 규약. canvas_post_camera 의 크기는 이 행의 w×h 다.
                frames={"box": "canvas_post_camera",
                        "digit_box": "canvas_post_camera",
                        "glass_quad": "canvas_post_camera"},
                overlaps=int(viol),
                glyph_plane_check=s["glyph_plane_check"],
                density=s["density"], glare_cover=s.get("glare_cover", 0.0),
                margin=s["margin"], bezel=s["bezel"],
                dropped=s["dropped"], band_clip=s.get("band_clip", 0))
            if glass_highlight_p:
                rec_pos["glass_highlight"] = s["glass_highlight"]
            if "photo_scene" in s:
                rec_pos["photo_scene"] = s["photo_scene"]
                rec_pos["distractor_family"] = s["photo_scene"]["prop"]
            if scene == "lcd_photo":
                rec_pos.update(lcd_present=True, display_state="glucose")
                rec_pos["lcd_quad"] = np.round(s["lcd_quad"], 2).tolist()
                rec_pos["frames"]["lcd_quad"] = "canvas_post_camera"
            mf.write(json.dumps(rec_pos, ensure_ascii=False) + "\n")
            n_pos += 1
            for kind, reason in (("neg", "no_device"), ("off", "off_lcd"),
                                 ("code", "code_screen"),
                                 ("far", "too_far")):
                if not (out / "images" / f"{gid}_{kind}.png").exists():
                    continue
                record = dict(
                    id=f"{gid}_{kind}", scene_group_id=gid, scene_kind="negative",
                    has_band=0, distractor_family=rec_pos["distractor_family"], seed=seed_i,
                    neg_reason=reason,
                    w=int(next(im for k, im in variants if k == kind).shape[1]),
                    h=int(next(im for k, im in variants if k == kind).shape[0]),
                    label=None, box=None)
                if scene == "lcd_photo":
                    sample = variant_samples.get(kind)
                    record.update(lcd_present=sample is not None,
                                  display_state={"neg": "absent", "off": "blank",
                                                 "code": "code", "far": "glucose"}[kind])
                    if sample is not None:
                        record["glass_quad"] = np.round(sample["glass_quad"], 2).tolist()
                        record["frames"] = {"glass_quad": "canvas_post_camera"}
                        record["lcd_quad"] = np.round(sample["lcd_quad"], 2).tolist()
                        record["frames"]["lcd_quad"] = "canvas_post_camera"
                        record["profile"] = sample["profile"]
                        record["photo_scene"] = sample["photo_scene"]
                mf.write(json.dumps(record, ensure_ascii=False) + "\n")
                if kind == "neg":
                    n_neg += 1
                else:
                    n_off += 1
    finally:
        # 전역 플래그는 예외가 나도 돌려놓는다(리뷰 하-4) — 안 그러면 같은
        # 프로세스의 다음 굽기가 방해물 섞인 채로 조용히 나간다.
        PROCEDURAL_BG = False
        DISTRACT_LAYER = False
        DISTRACT_FAMILY = None
        CAM_ROLL_MAX, LOWC_GRAIN, WRINKLE_GLARE_P, CAM_ZOOM_RANGE = _saved
    mf.close()
    if sheet_n:
        _scene_group_sheet(out, sheet_n)
    scene_description = (f"{scene} · 절차적 표면과 주변 물건" if scene in ("photo_device", *PROFILED_SCENES)
                         else f"계열 {families} · 단색대조 {plain_p:.0%}")
    print(f"[scene-groups] {count}그룹 -> 양성 {n_pos} · 기기없음 {n_neg} · "
          f"꺼짐 {n_off} · 겹침 {viol_total} · {scene_description}")
    return n_pos + n_neg + n_off


def _scene_group_sheet(out, n):
    """검토 시트 — 그룹별 정상/기기없음/꺼짐을 한 줄로 나란히(설계 §1 완료
    기준: 세 계열을 미리보기에서 확인)."""
    rows = [json.loads(l) for l in
            (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    groups, seen = [], set()
    for r in rows:
        if r["scene_group_id"] not in seen:
            seen.add(r["scene_group_id"])
            groups.append(r["scene_group_id"])
    picks = []
    for fam in DISTRACTOR_FAMILIES + (None,):
        cand = [g for g in groups
                if next(r for r in rows
                        if r["scene_group_id"] == g)["distractor_family"] == fam]
        if cand:
            picks.append((fam, cand[:n]))
    tiles = []
    for fam, gs in picks:
        for g in gs:
            row = []
            for kind in ("pos", "neg", "off"):
                p = out / "images" / f"{g}_{kind}.png"
                im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if im is None:
                    continue
                h, w = im.shape
                s_ = 240 / max(h, w)
                row.append(cv2.resize(im, (int(w * s_), int(h * s_))))
            if row:
                tiles.append(np.hstack(row))
    if not tiles:
        return
    th = max(t.shape[0] for t in tiles)
    tw = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, tw - t.shape[1],
                                cv2.BORDER_CONSTANT, value=0) for t in tiles]
    cv2.imwrite(str(out / "scene_group_sheet.png"), np.vstack(tiles))


def _count_overlaps(rects):
    n = 0
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            a, b = rects[i], rects[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                n += 1
    return n


def montage(out_png, images_dir, manifest, n=12, with_quad=True, quad_key="box"):
    """정답 겹쳐 그리기. 기본 키는 **box**(축정렬 사각형)다 — 2026-09-17 에
    생성기의 정답이 쿼드에서 사각형으로 바뀌었다. 4점 쿼드를 주면 폴리라인,
    4수 사각형을 주면 직사각형으로 그린다."""
    """검증 몽타주. 오버레이 없는 판과 함께 남긴다(지시서 — 1판에서 오버레이
    때문에 글리프 품질 판정을 못 했다)."""
    rows = []
    picks = [manifest[i] for i in range(0, len(manifest),
                                        max(1, len(manifest) // n))][:n]
    for m in picks:
        img = cv2.imread(str(Path(images_dir) / f"{m['id']}.png"),
                         cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if with_quad and quad_key in m:
            _v = m[quad_key]
            if len(_v) == 4 and not isinstance(_v[0], (list, tuple)):
                x0, y0, x1, y1 = (int(t) for t in _v)
                _v = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            q = np.asarray(_v, np.int32)
            cv2.polylines(img, [q.reshape(-1, 1, 2)], True, 255, 3)
            cv2.polylines(img, [q.reshape(-1, 1, 2)], True, 0, 1)
        h = 224
        w = int(img.shape[1] * h / img.shape[0])
        rows.append(cv2.resize(img, (max(1, w), h)))
    wmax = max(r.shape[1] for r in rows)
    nrows = (len(rows) + 3) // 4
    canvas = np.zeros((224 * nrows + 8 * (nrows + 1), (wmax + 8) * 4 + 8),
                      np.uint8)
    for i, r in enumerate(rows):
        y, x = 8 + (i // 4) * (224 + 8), 8 + (i % 4) * (wmax + 8)
        canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
    cv2.imwrite(str(out_png), canvas)
    print(f"montage {len(rows)} -> {out_png}")


def _framing_sheet(seed):
    """구도 축 적용 샘플 시트(2026-09-21 카드 B4) — cam_zoom(배율) ×
    offcenter(위치) 스펙트럼. 두 축은 사람 선언값(2026-09-20)이 정본이고
    시트는 그 축이 실제로 닮는 모습을 눈으로 검수하는 재료다. 같은 시드로
    장을 고정하고 두 축만 잠깐 갈아끼운다(webtool 이 BAND_MARGIN 을
    갈아끼우는 것과 같은 관례 — 정본 상수는 안 건드린다)."""
    global CAM_ZOOM_RANGE, CAM_OFFCENTER
    zooms = (1.0, 0.6, 0.3, 0.15, 0.10)
    offs = (0.0, 0.4, 0.75)
    sz, so = CAM_ZOOM_RANGE, CAM_OFFCENTER
    tw = 300
    tiles = []
    try:
        for oz in zooms:
            for oo in offs:
                CAM_ZOOM_RANGE, CAM_OFFCENTER = (oz, oz), oo
                rng = random.Random(seed)
                s = render_panel(sample_value(rng), rng, scene="device")
                im = s["panel"]
                sc = tw / im.shape[1]
                t = cv2.resize(im, (tw, max(1, int(im.shape[0] * sc))),
                               interpolation=cv2.INTER_AREA)
                if t.ndim == 2:
                    t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
                cv2.putText(t, f"zoom {oz:.2f} off {oo:.2f}", (6, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(t)
    finally:
        CAM_ZOOM_RANGE, CAM_OFFCENTER = sz, so
    cols = 3
    h = max(t.shape[0] for t in tiles)
    grid = np.zeros((h * ((len(tiles) + cols - 1) // cols),
                     tw * cols, 3), np.uint8)
    for k, t in enumerate(tiles):
        grid[(k // cols) * h:(k // cols) * h + t.shape[0],
             (k % cols) * tw:(k % cols) * tw + tw] = t
    out_png = HERE / "_diag" / "framing_spectrum.png"
    out_png.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out_png), grid)
    print(f"saved {out_png} · 타일 {len(tiles)} · "
          f"(정본 상수 복원: zoom {sz} off {so})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "montage", "degrade-sheet",
                                     "framing-sheet"])
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--wide-share", type=float, default=None,
                    help="가로형(선언 family=column/row) 프로파일의 합계 비중. "
                         "생략하면 균등(2/15=13.3%%). 예: 0.40")
    ap.add_argument("--seed", type=int, default=22000)
    ap.add_argument("--bg", default="flat", choices=("flat", "procedural"),
                    help="기기 바깥. procedural 은 SPEC §9.7.2 의 개입군")
    ap.add_argument("--out", default=str(HERE / "synth_panels_v2"))
    ap.add_argument("--reader", action="store_true")
    ap.add_argument("--images")
    ap.add_argument("--manifest")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--quad-key", default="box")
    ap.add_argument("--degrade", default="off",
                    help="열화 사슬 — 'blur=0.3:1.2,noise=3:10,jpeg=70:95'. "
                         "off(기본)면 무변환(기존 코퍼스 바이트 동일 재현). "
                         "각 축 '축=off' 로 단일 토글.")
    args = ap.parse_args()
    if args.cmd == "gen":
        set_wide_share(args.wide_share)
        v = generate(args.count, args.seed, args.out, with_reader=args.reader,
                     bg=args.bg, degrade_spec=parse_degrade(args.degrade))
        if v:
            sys.exit(1)
    elif args.cmd == "degrade-sheet":
        # 세기 스펙트럼 시트(2026-09-21 카드 AC#3) — 각 축을 단독 세기 단계로
        # 걸어 눈으로 검수한다. 같은 패널에 걸어야 축 간 비교가 된다.
        rng = random.Random(args.seed)
        s = render_panel(sample_value(rng), rng)
        base = s["panel"]
        rows = [("원본(열화 없음)", base)]
        steps = {"blur": (0.3, 0.8, 1.5, 3.0),
                 "noise": (3, 8, 15, 25),
                 "jpeg": (90, 75, 55, 35)}
        for ax, ss in steps.items():
            for v_ in ss:
                im, _ = degrade(base, random.Random(1), {ax: (v_, v_)})
                rows.append((f"{ax}={v_}", im))
        for j, q in enumerate((85, 70, 50)):
            spec = {"blur": (0.3, 0.8), "noise": (3, 10), "jpeg": (q, q)}
            im, ap_ = degrade(base, random.Random(2), spec)
            rows.append((f"사슬{['ⅰ', 'ⅱ', 'ⅲ'][j]} " + " ".join(
                f"{k}={ap_[k]}" for k in ("blur", "noise", "jpeg")), im))
        tw = 300
        tiles = []
        for label, im in rows:
            sc = tw / im.shape[1]
            t = cv2.resize(im, (tw, max(1, int(im.shape[0] * sc))),
                           interpolation=cv2.INTER_AREA)
            if t.ndim == 2:
                t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
            cv2.putText(t, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        cols = 5
        h = max(t.shape[0] for t in tiles)
        grid = np.zeros((h * ((len(tiles) + cols - 1) // cols),
                         tw * cols, 3), np.uint8)
        for k, t in enumerate(tiles):
            grid[(k // cols) * h:(k // cols) * h + t.shape[0],
                 (k % cols) * tw:(k % cols) * tw + tw] = t
        out_png = HERE / "_diag" / "degrade_spectrum.png"
        out_png.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(out_png), grid)
        print(f"saved {out_png} · 타일 {len(tiles)}")
    elif args.cmd == "framing-sheet":
        _framing_sheet(args.seed)
    else:
        rows = [json.loads(l) for l in Path(args.manifest).read_text(
            encoding="utf-8").splitlines() if l.strip()]
        montage(args.out, args.images, rows, n=args.n, quad_key=args.quad_key)
