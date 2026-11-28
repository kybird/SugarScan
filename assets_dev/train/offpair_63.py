"""63차 — 같은 25차 train 장면의 "정상 표시 A / 완전히 꺼진 B" 오프 짝: 복원·생성·자동 검사·적격 판정·슬롯 봉인 (2026-11-27).

Codex 2026-11-27 11:43 RESUMED(원문은 카드): 같은 기기·배경에서 LCD 의 표시 상태을 달리한 합성 짝으로 숫자 검출의 음성 감독을 추가한다.
기존 생성기의 off_lcd 표현과 pair 옵션을 활용해 동일한 25차 train 장면의 정상 표시 A 와 완전히 꺼져 혈당·날짜·시간·LCD 보조 아이콘 획이
모두 없는 B 오프 짝을 만든다. off 상태의 유리 반사/기기 인쇄·버튼은 원래 뜻대로 남긴다. 생성기 기존 기본값을 유지한다. 먼저 동일 seed
장면을 복원해 25차 원본 픽셀/카메라/유리 쿼드 동치 확인. 오프 짝의 LCD 밖 픽셀을 원본에서 그대로 재사용, 유리 경계+안쪽 이음새를 자동
검사, 숫자/날짜/시간 레이어가 렌더되지 않는 경로의 소스·메타데이터를 확인한다. 모형·배경 차이나 시간만 남은 오프 짝은 제외. 인증 가능한
짝이 train 계획에 부족하면 검증된 비율과 원인만 인계하고 다른 음성으로 보충하지 않는다.

소스 사실(2026-11-27 11:50 대조, synth_panel.py ed29e1e4c53a8a88 — 풀 빌드 때의 해시와 같다. 파일은 고치지 않는다):
- 25차 풀 장면 = build_certified_pool.bake(seed) → certify_glyph_masks.render_cert(seed)(STROKE_IDS, SCENE="device") → gray = panel,
  416 입력 = train_band.letterbox(gray, 416). 해시 gray_sha256 = sha256(gray.tobytes()), frame_u8_sha256 = sha256(lb.tobytes()).
- 기존 off_lcd 표현 = render_panel(…, skip_digits=True)(synth_panel.py:2156 — 숫자·빈 슬롯 잔상만 그리기 전에 건너뛴다). 날짜·시간·단위·
  메모리·아이콘은 2250행 뒤 배치 코드가 계속 그린다 → 그대로면 '시간만 남은 음성'(§46 철회)이라 쓸 수 없다.
- LCD 안 보조 글자는 모두 synth_panel._lcd_text(506행, 네임스페이스 전역 조회), 아이콘은 synth_profiles._icon(synth_panel 이 import)으로
  그린다. 몸체 인쇄(브랜드·모델명)는 Hershey 폰트로 직접 그려 이 둘을 거치지 않는다. 드로우 함수는 rng 를 소비하지 않는다(2152행 주석).
- 그래서 B 는 같은 표현(skip_digits=True)에다 런타임에 _lcd_text·_icon 이 **스크래치 이미지에 그리도록** 바꿔 렌더한다(반환값·부수효과는
  그대로, 픽셀만 본 이미지에 안 남는다). 렌더 뒤 synth_panel 의 두 이름을 원복한다. 생성기 파일은 건드리지 않는다.
- LCD 밖 재사용·유리 마스크는 생성기 experimental_v2 경로(4438~4442행)와 같은 식: fillConvexPoly(glass_quad) → panel_B[mask==0] = panel_A[mask==0].

자동 검사(적격 판정 — 변형 전에 정한 규칙, 숫자를 보고 바꾸지 않는다):
  ① A 복원 동치: sha256(gray_A) = 풀 gray_sha256, sha256(letterbox) = frame_u8_sha256, 밴드 쿼드 AABB = gt_box_orig(1e-4), glass_quad = 60차 라벨(1e-5)
  ② 카메라·기기 동치: A·O·B 의 glass_quad·quad 가 같은 값, profile·distractor_family·camera_diagnostic 메타데이터가 같다
  ③ LCD 밖: 구조적 차이(|Δ|>16 이고 유리에서 3px 보다 먼 픽셀) 0 — 기기·배경이 다른 짝은 제외. 작은 차이(|Δ|≤16, 또는 유리 3px 이내)는
     보조 잉크 번짐·내용 의존 음영 변화로 보고 수치로 남기고 재사용(LCD 밖←원본)으로 지운다(정본 전 60장 진단: A 대 O 바깥 차이 0,
     O 대 B 는 6장에 번짐 |Δ|≤13·1px 와 음영 변화 |Δ|≤4·최대 21px)
  ④ 숫자 레이어: B(와 O) 의 stroke_plane 이 전부 0 — 숫자·빈 슬롯 잔상이 렌더되지 않았다(메타데이터)
  ⑤ 날짜·시간·보조 레이어(LCD 세그먼트 항목): 세그먼트 항목이 있는 장면은 O≠B 인 픽셀이 LCD 안에 있거나(보조 표기가 지워졌다) 스크래치에
     잉크가 있어야 한다 — 둘 다 0 이면 제거를 증명 못 함(aux_removal_unverified). 세그먼트 항목이 없는 장면은 O=B. 큰 차이(|Δ|>16) 픽셀로
     A≠O(숫자)·O≠B(보조) 를 분해했을 때 A≠B 와의 차이가 여유(max(64px, 2%)) 안(두 작은 차이가 겹쳐 문턱을 넘는 픽셀은 불가피).
     유리 안에 cv2.putText 로 그리는 고정 기기 인쇄(comp_print: GREEN 등)는 세그먼트가 아니라 그대로 둔다(보조 항목에서 뺀다).
  ⑥ 이음새: 유리 안쪽 2px 고리에서 내용이 아닌 작은 차이(|Δ|≤16)의 부호 있는 중앙값 |단계| ≤ 8 — 넘으면 seam_at_glass_boundary 로 제외.
     고리의 내용 비율(|Δ|>16)은 기록만 한다
  ⑦ 프레임: B 의 letterbox 파라미터가 A 와 같다.

사용(assets_dev/train, melotts python -B -u):
  offpair_63.py --selftest
  offpair_63.py --build --pool _diag/scale_pool_20261123 --labels _diag/lcd60_20261127/labels/lcd_labels.json --out <폴더> [--limit 24]
  offpair_63.py --seal --pool _diag/scale_pool_20261123 --rank _diag/rank_ab_20261125 --out <폴더> [--smoke]
"""
import argparse
import hashlib
import json
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SHARE = 0.10                                             # train plan 노출 중 오프 짝으로 바꾸는 비율 — 지시값
RING_PX = 2                                              # 유리 안쪽 고리 폭(이음새 기록용)
STRUCT_ABS, STRUCT_PX = 16, 3.0                          # LCD 밖 구조적 차이 판정: |Δ|>16 gray level 이고 유리에서 3px 보다 멀 — 봉인(정본 전 60장 진단: 번짐 |Δ|≤13·1px, 음영 변화 |Δ|≤4)
SEAM_MAX = 8.0                                           # 유리 경계 이음새: 고리의 작은 차이 중앙값 |단계| ≤ 8 — 봉인


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda o: f"<{type(o).__name__}>"), encoding="utf-8")


def h63(tag, text):
    return hashlib.sha256(f"63|{tag}|{text}".encode("utf-8")).hexdigest()


def quad_box(q):
    q = np.asarray(q, np.float64)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def glass_mask(quad, shape):
    """생성기 experimental_v2 경로와 같은 호출 — fillConvexPoly(rint(glass_quad))."""
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, np.rint(np.asarray(quad, np.float64)).astype(np.int32), 255)
    return m > 0


BODY_PRINT_NAMES = ("comp_print",)                           # 유리 안에 cv2.putText 로 그리는 고정 기기 인쇄(GREEN 등, synth_panel.py:2817) — 세그먼트가 아니라 그대로 둔다
DECOMP_TOL_ABS, DECOMP_TOL_FRAC = 64, 0.02               # 내용 분해 여유: 두 작은 차이가 겹쳐 문턱(16)을 넘는 픽셀 몇 개는 허용 — 봉인


def aux_names(rects):
    """O 의 배치 사각형 중 LCD 세그먼트 항목 이름 — band·기기 인쇄(comp_print) 제외. 날짜·시간·단위·메모리·식전식후·아이콘."""
    return [str(r[4]) for r in (rects or []) if len(r) >= 5 and str(r[4]) != "band" and str(r[4]) not in BODY_PRINT_NAMES]


def pair_checks(A, O, B, quads, planes, scratch_ink, exp):
    """한 짝의 ①~⑦ 검사 값. A·O·B = 회색 패널(u8), quads = dict(a=(quad, glass_quad), …), planes = dict(a=, o=, b=) 획 ID 평면,
    exp = 풀 행 기대값(gray_sha256·frame_u8_sha256·letterbox·gt_box_orig·glass_quad). 이미지를 보지 않는다.
    LCD 밖 차이는 두 가지로 가른다 — 구조적(기기·배경이 다름: |Δ|>STRUCT_ABS 이고 유리에서 STRUCT_PX 보다 멀다) / 작은 차이(보조 잉크 번짐·
    내용 의존 음영 변화: |Δ|≤STRUCT_ABS 어디든, 또는 유리 3px 이내). 작은 차이는 재사용(LCD 밖←원본)으로 사라지고 수치로만 남긴다."""
    ma = glass_mask(quads["a"][1], A.shape)
    d_ao, d_ob = A != O, O != B
    ring = ma & ~((cv2.erode(ma.astype(np.uint8), np.ones((2 * RING_PX + 1, 2 * RING_PX + 1), np.uint8)) > 0))
    dist_out = cv2.distanceTransform((~ma).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)   # 바깥 픽셀 → 유리까지 거리
    ab = np.abs(A.astype(np.int16) - B.astype(np.int16))
    out_small = (ab > 0) & (ab <= STRUCT_ABS) & ~ma
    out_struct = (ab > STRUCT_ABS) & (dist_out > STRUCT_PX)
    sb = (B.astype(np.int16) - A.astype(np.int16))[ring & (ab <= STRUCT_ABS)]
    # 내용 분해는 큰 차이(|Δ|>16)만으로 — 작은 음영 변화가 숫자·보조 픽셀 수에 섞이지 않게 한다
    big_ao = (np.abs(A.astype(np.int16) - O.astype(np.int16)) > STRUCT_ABS) & ma
    big_ob = (np.abs(O.astype(np.int16) - B.astype(np.int16)) > STRUCT_ABS) & ma
    big_ab = (ab > STRUCT_ABS) & ma
    names = aux_names(exp.get("o_rects") or [])
    return dict(
        a_gray_sha_ok=sha_bytes(np.ascontiguousarray(A).tobytes()) == exp["gray_sha256"],
        a_quad_ok=bool(np.allclose(quad_box(quads["a"][0]), exp["gt_box_orig"], atol=1e-4)),
        a_glass_quad_ok=bool(np.allclose(quads["a"][1], exp["glass_quad"], atol=1e-5)),
        quads_same=bool(np.array_equal(quads["a"][1], quads["b"][1]) and np.array_equal(quads["a"][0], quads["b"][0])
                        and np.array_equal(quads["a"][1], quads["o"][1]) and np.array_equal(quads["a"][0], quads["o"][0])),
        meta_same=bool(exp.get("meta_same", True)),
        outside_struct_px=int(out_struct.sum()), outside_small_px=int(out_small.sum()),
        outside_small_far_px=int((out_small & (dist_out > STRUCT_PX)).sum()), outside_absmax=int(ab[~ma].max()),
        outside_diff_px=int(((B != A) & ~ma).sum() + ((O != A) & ~ma).sum()), n_outside=int((~ma).sum()), n_glass=int(ma.sum()),
        strokes_px=dict(a=int((planes["a"] != 0).sum()), o=int((planes["o"] != 0).sum()), b=int((planes["b"] != 0).sum())),
        digits_removed_px=int(big_ao.sum()), aux_removed_px=int(big_ob.sum()), aux_any_px=int((d_ob & ma).sum()), aux_outside_px=int((d_ob & ~ma).sum()),
        overlap_px=int((big_ao & big_ob).sum()), a_vs_b_px=int(big_ab.sum()), a_vs_o_outside_px=int((d_ao & ~ma).sum()),
        n_aux=len(names), aux_names=names, body_print_names=[str(r[4]) for r in (exp.get("o_rects") or []) if len(r) >= 5 and str(r[4]) in BODY_PRINT_NAMES],
        scratch_ink_px=int(scratch_ink),
        ring_px=int(ring.sum()), ring_content_frac=(float((ab > STRUCT_ABS)[ring].mean()) if ring.any() else None),
        seam_shift_median=(float(np.median(sb)) if sb.size else 0.0), seam_n=int(sb.size),
        seam_shift_p90=(float(np.percentile(sb, 90)) if sb.size else 0.0), seam_small_max=(int(np.abs(sb).max()) if sb.size else 0),
        glass_std_a=float(A[ma].std()), glass_std_b=float(B[ma].std()))


def eligible(c):
    """①~⑦ 로 적격 판정. 돌아오는 것: (적격 여부, 사유 목록)."""
    why = []
    if not (c["a_gray_sha_ok"] and c["a_quad_ok"] and c["a_glass_quad_ok"]):
        why.append("a_restore_mismatch")
    if not c["quads_same"] or not c["meta_same"]:
        why.append("camera_or_model_differs")
    if c["outside_struct_px"] != 0:
        why.append("outside_lcd_differs")
    if c["seam_n"] and abs(c["seam_shift_median"]) > SEAM_MAX:
        why.append("seam_at_glass_boundary")
    if c["strokes_px"]["b"] != 0 or c["strokes_px"]["o"] != 0:
        why.append("digits_rendered_in_off")
    if c["n_aux"] > 0 and c["aux_any_px"] == 0 and c["scratch_ink_px"] == 0:
        why.append("aux_removal_unverified")               # 세그먼트 항목이 있는데 O 와 B 가 같고 스크래치에도 잉크가 없다 — 제거 경로를 증명할 수 없다
    if c["n_aux"] == 0 and (c["aux_any_px"] != 0 or c["scratch_ink_px"] != 0):
        why.append("unexpected_aux_change")
    excess = c["a_vs_b_px"] - (c["digits_removed_px"] + c["aux_removed_px"] - c["overlap_px"])
    if excess < 0 or excess > max(DECOMP_TOL_ABS, DECOMP_TOL_FRAC * c["a_vs_b_px"]):
        why.append("content_decomposition_mismatch")
    return not why, why


def select_slots(slots, n_total_slots, share=SHARE):
    """슬롯(적격 장면의 노출)을 sha256('63|slot|<step>|<pos>') 오름차순으로 늘어놓고 앞 floor(share×전체 슬롯)개 — 결과를 보기 전 결정적 봉인."""
    n = int(np.floor(share * n_total_slots))
    order = sorted(slots, key=lambda s: h63("slot", f"{s[0]}|{s[1]}"))
    return [(int(s[0]), int(s[1]), int(s[2])) for s in order[:n]], n


# ── 셀프테스트 ─────────────────────────────────────────────────────────────
def selftest():
    res = {}
    # (1) 유리 마스크 — 생성기 호출과 같다(사각형 채움, 경계 포함)
    m = glass_mask([[10, 10], [30, 10], [30, 20], [10, 20]], (40, 40))
    assert m.shape == (40, 40) and m[10:21, 10:31].all() and int(m.sum()) == 11 * 21 and not m[:10].any() and not m[21:].any() and not m[:, :10].any() and not m[:, 31:].any()
    res["mask"] = "ok"
    # (2) 짝 검사·적격 판정 — 작은 합성 배열(유리 안에 숫자 블록+보조 블록)
    quad = np.array([[8, 8], [36, 8], [36, 32], [8, 32]], np.float32)
    A = np.full((40, 40), 100, np.uint8)
    A[12:16, 12:20] = 60                               # 숫자
    A[17:19, 25:29] = 130                              # 보조 표기
    O = A.copy()
    O[12:16, 12:20] = 100                              # skip_digits 만
    B = O.copy()
    B[17:19, 25:29] = 100                              # 보조 표기까지 없음
    pl = np.zeros((40, 40), np.int32)
    pl[12:16, 12:20] = 1
    quads = dict(a=(quad, quad), o=(quad, quad), b=(quad, quad))
    exp = dict(gray_sha256=sha_bytes(A.tobytes()), gt_box_orig=quad_box(quad), glass_quad=quad,
               o_rects=[(0, 0, 1, 1, "band"), (25, 17, 29, 19, "wide:unit")])
    c = pair_checks(A, O, B, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, exp)
    assert c["digits_removed_px"] == 32 and c["aux_removed_px"] == 8 and c["outside_diff_px"] == 0 and c["overlap_px"] == 0 and c["a_vs_b_px"] == 40, c
    assert c["strokes_px"] == dict(a=32, o=0, b=0) and c["n_aux"] == 1 and c["aux_outside_px"] == 0 and c["a_gray_sha_ok"] and c["a_quad_ok"] and c["quads_same"]
    assert c["ring_content_frac"] == 0 and c["seam_shift_median"] == 0.0 and c["outside_struct_px"] == 0 and c["meta_same"]   # 내용이 가장자리에 닿지 않은 배열
    ok, why = eligible(c)
    assert ok and not why, (ok, why)
    # 세그먼트 항목이 있는데 O=B 이고 스크래치 잉크도 0 → 제거를 증명 못 함(시간만 남은 짝)
    c2 = pair_checks(A, O, O, quads, dict(a=pl, o=pl * 0, b=pl * 0), 0, exp)
    assert not eligible(c2)[0] and eligible(c2)[1] == ["aux_removal_unverified"], eligible(c2)
    # 세그먼트 항목이 없는데 보조가 바뀌면 → unexpected
    c3 = pair_checks(A, O, B, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, dict(exp, o_rects=[(0, 0, 1, 1, "band")]))
    assert eligible(c3)[1] == ["unexpected_aux_change"], eligible(c3)
    c4 = pair_checks(A, O, O, quads, dict(a=pl, o=pl * 0, b=pl * 0), 0, dict(exp, o_rects=[(0, 0, 1, 1, "band")]))
    assert eligible(c4)[0], eligible(c4)
    # 세그먼트 항목이 없고 기기 인쇄(comp_print)만 있는 장면 — O=B 여도 적격
    c5 = pair_checks(A, O, O, quads, dict(a=pl, o=pl * 0, b=pl * 0), 0, dict(exp, o_rects=[(0, 0, 1, 1, "band"), (5, 5, 9, 9, "comp_print")]))
    assert c5["n_aux"] == 0 and c5["body_print_names"] == ["comp_print"] and eligible(c5)[0], eligible(c5)
    # 저대비 아이콘(|Δ|≤16): O≠B 픽셀은 있으나 큰 차이는 0 → 적격(제거 증명은 O≠B 픽셀)
    Ow, Bw = O.copy(), O.copy()
    Ow[17:19, 25:29] = 108
    Bw[17:19, 25:29] = 100
    c6 = pair_checks(A, Ow, Bw, quads, dict(a=pl, o=pl * 0, b=pl * 0), 0, exp)
    assert c6["aux_removed_px"] == 0 and c6["aux_any_px"] == 8 and eligible(c6)[0], (c6["aux_any_px"], eligible(c6))
    # 분해 여유 — 큰 차이 몇 픽셀의 비가산성은 허용
    Bt = B.copy()
    Bt[20:22, 12:14] = 140                                             # 숫자도 보조도 아닌 큰 차이 4px
    c7 = pair_checks(A, O, Bt, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, exp)
    assert c7["a_vs_b_px"] == 44 and eligible(c7)[0], eligible(c7)
    Bt[20:26, 12:20] = 140                                             # 48px — 여유 64 안
    assert eligible(pair_checks(A, O, Bt, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, exp))[0]
    Aw, Ow2, Bw2 = A.copy(), O.copy(), B.copy()
    Aw[20:30, 12:24], Ow2[20:30, 12:24], Bw2[20:30, 12:24] = 120, 110, 100      # 비가산성: |A−O|=10·|O−B|=10 → |A−B|=20 (120px)
    assert eligible(pair_checks(Aw, Ow2, Bw2, quads, dict(a=pl, o=pl * 0, b=pl * 0), 0, dict(exp, gray_sha256=sha_bytes(Aw.tobytes()))))[1] == ["content_decomposition_mismatch"]
    # LCD 밖이 다르면·숫자 획이 남으면·A 복원이 어긋나면 → 제외
    Bx = B.copy()
    Bx[0, 39] = 7
    assert eligible(pair_checks(A, O, Bx, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, exp))[1] == ["outside_lcd_differs"]
    assert eligible(pair_checks(A, O, B, quads, dict(a=pl, o=pl * 0, b=pl), 20, exp))[1] == ["digits_rendered_in_off"]
    assert eligible(pair_checks(A, O, B, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, dict(exp, gray_sha256="0" * 64)))[1] == ["a_restore_mismatch"]
    # LCD 밖 작은 차이(번짐·음영 |Δ|≤16, 가까움)는 적격 유지 — 구조적 차이만 제외
    Bs = B.copy()
    Bs[7, 20] = 104
    cs_ = pair_checks(A, O, Bs, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, exp)
    assert cs_["outside_small_px"] == 1 and cs_["outside_struct_px"] == 0 and eligible(cs_)[0], eligible(cs_)
    Bf = B.copy()
    Bf[0, 39] = 104                                               # 작아도 유리에서 멀면(구조 판정은 |Δ|>16 만) 기록만 — 적격
    assert pair_checks(A, O, Bf, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, exp)["outside_small_far_px"] == 1 and eligible(pair_checks(A, O, Bf, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, exp))[0]
    # 이음새 — 안쪽 고리(유리 가장자리 2px: 행 8·9·31·32)의 작은 단계: 고리 절반 이상이 4 만큼이면 통과, 9 면 제외
    Bm = B.copy()
    Bm[[8, 9, 31, 32], 8:37] = 104
    assert pair_checks(A, O, Bm, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, exp)["seam_shift_median"] == 4.0 and eligible(pair_checks(A, O, Bm, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, exp))[0]
    Bm[[8, 9, 31, 32], 8:37] = 109
    assert eligible(pair_checks(A, O, Bm, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, exp))[1] == ["seam_at_glass_boundary"]
    assert "camera_or_model_differs" in eligible(pair_checks(A, O, B, quads, dict(a=pl, o=pl * 0, b=pl * 0), 20, dict(exp, meta_same=False)))[1]
    q2 = quad.copy()
    q2[0, 0] += 1
    assert "camera_or_model_differs" in eligible(pair_checks(A, O, B, dict(a=(quad, quad), o=(quad, quad), b=(q2, quad)), dict(a=pl, o=pl * 0, b=pl * 0), 20, exp))[1]
    res["pair_checks"] = "ok"
    # (3) 슬롯 봉인 — 결정적·정확히 floor(10%)·입력의 부분집합·중복 없음
    slots = [(s, p, 1000 + s) for s in range(1, 101) for p in range(8)]
    sel, n = select_slots(slots, len(slots))
    sel2, _ = select_slots(list(reversed(slots)), len(slots))
    assert n == 80 and len(sel) == 80 and sel == sel2 and len(set(sel)) == 80 and set(sel) <= set(slots)
    assert select_slots(slots[:3], len(slots))[0] == [(s, p, i) for s, p, i in sorted(slots[:3], key=lambda x: h63("slot", f"{x[0]}|{x[1]}"))[:3]]
    res["slots"] = "ok"
    print("selftest", json.dumps(res, ensure_ascii=False), flush=True)
    return res


# ── 오프 짝 한 장면 ────────────────────────────────────────────────────────
def _worker_init():
    cv2.setNumThreads(1)


def render_off(seed, patch):
    """certify_glyph_masks.render_cert 와 같은 난수 흐름으로 render_panel(…, skip_digits=True). patch=True 면 LCD 안 보조 글자·
    아이콘을 스크래치 이미지에 그린다(반환값·부수효과 그대로). 돌아오는 것: (render dict, scratch 이미지 또는 None)."""
    import synth_panel as synth
    import certify_glyph_masks as cgm
    synth.STROKE_IDS = True
    old = (synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY)
    orig = (synth._lcd_text, synth._icon)
    scratch = {}
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = cgm.SCENE == "device", cgm.SCENE == "device"
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(seed)
        value = synth.sample_value(rng)
        if patch:
            def _t(img, *a, **k):
                if "img" not in scratch or scratch["img"].shape != img.shape:
                    scratch["img"] = np.zeros_like(img)
                return orig[0](scratch["img"], *a, **k)

            def _i(img, *a, **k):
                if "img" not in scratch or scratch["img"].shape != img.shape:
                    scratch["img"] = np.zeros_like(img)
                return orig[1](scratch["img"], *a, **k)
            synth._lcd_text, synth._icon = _t, _i
        out = synth.render_panel(value, rng, scene=cgm.SCENE, skip_digits=True)
        return out, scratch.get("img")
    finally:
        synth._lcd_text, synth._icon = orig
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old
        synth.STROKE_IDS = False


def build_pair(job):
    """한 train 장면: A(render_cert)·O(skip_digits 만)·B(보조 글자·아이콘도 스크래치) 렌더 → ①~⑦ 검사 → LCD 밖 재사용 → 오프 프레임."""
    cv2.setNumThreads(1)
    import certify_glyph_masks as cgm
    from train_band import letterbox
    cgm.SCENE = "device"
    seed, exp = job["seed"], dict(job["exp"])
    a = cgm.render_cert(seed)
    o, _ = render_off(seed, False)
    b, scratch = render_off(seed, True)
    A, O, B = (np.ascontiguousarray(x["panel"]) for x in (a, o, b))
    quads = dict(a=(a["quad"], a["glass_quad"]), o=(o["quad"], o["glass_quad"]), b=(b["quad"], b["glass_quad"]))
    meta_same = bool(a["profile"] == o["profile"] == b["profile"] and a.get("distractor_family") == o.get("distractor_family") == b.get("distractor_family")
                     and a.get("camera_diagnostic") == o.get("camera_diagnostic") == b.get("camera_diagnostic") and a.get("scene") == b.get("scene"))
    c = pair_checks(A, O, B, quads, dict(a=a["stroke_plane"], o=o["stroke_plane"], b=b["stroke_plane"]),
                    int((scratch > 0).sum()) if scratch is not None else 0, dict(exp, o_rects=o.get("rects"), meta_same=meta_same))
    ma = glass_mask(a["glass_quad"], A.shape)
    B2 = B.copy()
    B2[~ma] = A[~ma]                                    # LCD 밖 픽셀은 원본에서 그대로(생성기 experimental_v2 와 같은 식)
    lb_b, r_b, dx_b, dy_b = letterbox(B2, 416)
    lb_a = letterbox(A, 416)[0]
    c.update(composite_changed_px=int((B2 != B).sum()), lb_same_params=bool(dict(r=r_b, dx=dx_b, dy=dy_b) == exp["letterbox"]),
             a_frame_sha_ok=sha_bytes(np.ascontiguousarray(lb_a).tobytes()) == exp["frame_u8_sha256"],
             b_gray_sha256=sha_bytes(np.ascontiguousarray(B2).tobytes()), b_frame_sha256=sha_bytes(np.ascontiguousarray(lb_b).tobytes()))
    ok, why = eligible(c)
    if not c["lb_same_params"]:
        why.append("letterbox_params_differ")
    if not c["a_frame_sha_ok"]:
        why.append("a_restore_mismatch")
    return dict(seed=seed, i=int(exp["i"]), value=exp["value"], ok=bool(ok and not why), why=why, checks=c, lb_b=np.ascontiguousarray(lb_b))


def build(args):
    """train 장면 전부에 대해 짝을 만들고 검사한다. 적격 짝의 오프 프레임을 off_frames.npz 에, 행·요약을 pairs63.json 에 남긴다."""
    for a in ("pool", "labels", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "pairs63.json").exists(), "이미 짝 검사 결과가 있는 폴더다 — 다른 폴더를 쓴다"
    t0 = time.perf_counter()
    import multiprocessing as mp
    pool_rows = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
    lab = json.loads(args.labels.read_text(encoding="utf-8"))
    lab_by = {r["i"]: r for r in lab["rows"]}
    tr = [r for r in pool_rows if r["split"] == "train"]
    if args.limit:
        tr = tr[:args.limit]
    jobs = [dict(seed=r["seed"], exp=dict(i=r["i"], value=r["value"], gray_sha256=r["gray_sha256"], frame_u8_sha256=r["frame_u8_sha256"],
                                          letterbox=r["letterbox"], gt_box_orig=[float(v) for v in r["gt_box_orig"]],
                                          glass_quad=lab_by[r["i"]]["glass_quad"])) for r in tr]
    assert all(lab_by[r["i"]]["verified"] and lab_by[r["i"]]["seed"] == r["seed"] for r in tr)
    rows, frames = [], {}
    with mp.Pool(args.workers, initializer=_worker_init) as mpp:
        for k, res in enumerate(mpp.imap_unordered(build_pair, jobs, chunksize=8), 1):
            frames[res["i"]] = res.pop("lb_b")
            rows.append(res)
            if k % 200 == 0 or k == len(jobs):
                print(f"  pairs {k}/{len(jobs)} {time.perf_counter() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["i"])
    ok_rows = [r for r in rows if r["ok"]]
    idx = [r["i"] for r in ok_rows]
    if idx:
        np.savez_compressed(out / "off_frames.npz", idx=np.array(idx, np.int32), seed=np.array([r["seed"] for r in ok_rows], np.int64),
                            frames=np.stack([frames[i] for i in idx]))
    med = lambda v: (float(np.median(v)) if len(v) else None)
    reasons = Counter(w for r in rows for w in r["why"])
    with_aux = [r["checks"] for r in rows if r["checks"]["n_aux"] > 0]
    summ = dict(n_train=len(rows), n_eligible=len(ok_rows), eligible_frac=(len(ok_rows) / len(rows) if rows else None),
                excluded=sorted(rows and [dict(i=r["i"], seed=r["seed"], why=r["why"]) for r in rows if not r["ok"]], key=lambda x: x["i"]),
                exclusion_reasons=dict(reasons),
                a_restore_all=all(r["checks"]["a_gray_sha_ok"] and r["checks"]["a_quad_ok"] and r["checks"]["a_glass_quad_ok"] and r["checks"]["a_frame_sha_ok"] for r in rows),
                outside_diff_px_total=int(sum(r["checks"]["outside_diff_px"] for r in rows)), composite_changed_px_total=int(sum(r["checks"]["composite_changed_px"] for r in rows)),
                strokes_b_px_total=int(sum(r["checks"]["strokes_px"]["b"] for r in rows)), strokes_a_px_median=med([r["checks"]["strokes_px"]["a"] for r in rows]),
                digits_removed_px_median=med([r["checks"]["digits_removed_px"] for r in rows]), aux_removed_px_median=med([r["checks"]["aux_removed_px"] for r in rows]),
                n_aux_hist=dict(sorted(Counter(r["checks"]["n_aux"] for r in rows).items())), n_with_aux=len(with_aux),
                scratch_ink_px_median=med([c["scratch_ink_px"] for c in with_aux]), n_weak_aux=int(sum(c["aux_removed_px"] == 0 for c in with_aux)),
                aux_unverified=int(sum("aux_removal_unverified" in r["why"] for r in rows)), n_comp_print_only=int(sum(1 for r in rows if r["checks"]["n_aux"] == 0 and any(n == "comp_print" for n in r["checks"]["body_print_names"]))),
                ring_content_frac_median=med([r["checks"]["ring_content_frac"] for r in rows if r["checks"]["ring_content_frac"] is not None]),
                seam_shift_absmax=(max((abs(r["checks"]["seam_shift_median"]) for r in rows if r["checks"]["seam_n"]), default=None)),
                seam_small_max=(max((r["checks"]["seam_small_max"] for r in rows), default=None)),
                seam_shift_p90_absmax=(max((abs(r["checks"]["seam_shift_p90"]) for r in rows), default=None)),
                outside_struct_px_total=int(sum(r["checks"]["outside_struct_px"] for r in rows)),
                outside_small_px_total=int(sum(r["checks"]["outside_small_px"] for r in rows)), n_with_outside_small=int(sum(r["checks"]["outside_small_px"] > 0 for r in rows)),
                outside_absmax=(max(r["checks"]["outside_absmax"] for r in rows) if rows else None), meta_same_all=all(r["checks"]["meta_same"] for r in rows),
                glass_std_a_median=med([r["checks"]["glass_std_a"] for r in rows]), glass_std_b_median=med([r["checks"]["glass_std_b"] for r in rows]),
                lb_same_params_all=all(r["checks"]["lb_same_params"] for r in rows))
    res = dict(scope="63차 오프 짝 생성·검사 — 25차 train 장면의 정상 표시 A / 완전히 꺼진 B(skip_digits + LCD 안 보조 글자·아이콘 스크래치), 학습 없음",
               smoke=bool(args.limit), seconds=round(time.perf_counter() - t0, 1), summary=summ, rows=rows,
               source=dict(synth_panel_sha256=sha_file(HERE / "synth_panel.py"), synth_profiles_sha256=sha_file(HERE / "synth_profiles.py"),
                           certify_glyph_masks_sha256=sha_file(HERE / "certify_glyph_masks.py"), build_certified_pool_sha256=sha_file(HERE / "build_certified_pool.py"),
                           files_edited=False, patch="런타임: synth_panel._lcd_text·_icon 이 스크래치 이미지에 그리도록 교체(반환값·부수효과 그대로) 뒤 원복",
                           off_expression="render_panel(value, rng, scene='device', skip_digits=True) — certify_glyph_masks.render_cert 와 같은 난수 흐름",
                           outside_reuse="panel_B[glass_mask==0] = panel_A[glass_mask==0] — synth_panel.py experimental_v2 경로와 같은 식"),
               files=dict(off_frames="off_frames.npz", n_frames=len(idx), frame_shape=[416, 416], off_frames_sha256=(sha_file(out / "off_frames.npz") if idx else None)),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), pool_json_sha256=sha_file(args.pool / "pool.json"), labels_json_sha256=sha_file(args.labels)),
               environment=dict(python=platform.python_version(), numpy=np.__version__, cv2=cv2.__version__))
    write_json(out / "pairs63.json", res)
    print(json.dumps(dict(n_train=summ["n_train"], n_eligible=summ["n_eligible"], reasons=summ["exclusion_reasons"], a_restore_all=summ["a_restore_all"],
                          outside_struct=summ["outside_struct_px_total"], outside_small=summ["outside_small_px_total"], n_with_outside_small=summ["n_with_outside_small"],
                          outside_absmax=summ["outside_absmax"], seam_shift_absmax=summ["seam_shift_absmax"], strokes_b=summ["strokes_b_px_total"], n_with_aux=summ["n_with_aux"],
                          patch_noop_with_aux=summ["aux_unverified"], n_weak_aux=summ["n_weak_aux"], n_comp_print_only=summ["n_comp_print_only"], n_aux_hist=summ["n_aux_hist"], seconds=res["seconds"]), ensure_ascii=False), flush=True)
    print("out", out / "pairs63.json", sha_file(out / "pairs63.json")[:16], flush=True)


# ── 봉인 ───────────────────────────────────────────────────────────────────
def seal(args):
    """적격 짝 가운데 train plan 노출 슬롯 10% 를 결정적 해시로 봉인한다 — 학습·평가 전, 결과를 보지 않는다."""
    for a in ("pool", "rank", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    sp = out / "prereg63.json"
    assert not sp.exists(), "이미 봉인이 있는 폴더다 — 다른 폴더를 쓴다"
    import compare_scale_2k as cs
    import diagnose_w_3seed as d3
    import train_rank_ab as tra
    pairs = json.loads((out / "pairs63.json").read_text(encoding="utf-8"))
    assert not pairs["smoke"] or args.smoke, "연기 검사 짝으로 정본 봉인을 하지 않는다"
    pool_rows = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
    assert sha_file(args.pool / "pool.json") == pairs["hash_bindings"]["pool_json_sha256"], "풀 파일이 짝 검사 때와 다르다"
    frames_ok = pairs["summary"]["n_eligible"] == 0 or sha_file(out / "off_frames.npz") == pairs["files"]["off_frames_sha256"]
    assert frames_ok, "오프 프레임 파일이 짝 검사 때와 다르다"
    tr_idx = [r["i"] for r in pool_rows if r["split"] == "train"]
    plan = d3.make_plan_seeded(tr_idx, tra.DECIDED, tra.SEED)
    assert plan == cs.make_plan(tr_idx, tra.DECIDED), "배치 계획이 cs.make_plan 과 다르다"
    ok_i = {r["i"] for r in pairs["rows"] if r["ok"]}
    slots_all = [(s, p, int(i)) for s, b in enumerate(plan, 1) for p, i in enumerate(b)]
    slots_elig = [x for x in slots_all if x[2] in ok_i]
    selected, n_target = select_slots(slots_elig, len(slots_all))
    per_scene = Counter(i for _, _, i in selected)
    expo = Counter(i for _, _, i in slots_all)
    pc = sorted(per_scene.values())
    seal_ = dict(
        round="63차", sealed_at=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=bool(args.smoke), training_done_before_seal=False,
        inputs=dict(pairs63_sha256=sha_file(out / "pairs63.json"), off_frames_sha256=sha_file(out / "off_frames.npz") if ok_i else None,
                    pool_json_sha256=sha_file(args.pool / "pool.json"), rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"),
                    plan_sha256=hashlib.sha256(json.dumps(plan).encode()).hexdigest(), n_eligible_pairs=len(ok_i)),
        training=dict(rule="25차 train plan(4,000×8)·초기화·배치·손실·하이퍼 그대로. 선택 슬롯의 입력만 그 장면의 오프 짝 프레임으로 바꾼다.",
                      label="선택 슬롯: 혈당 object target 전부 0(make_target 의 음성 경로). 크기 손실과 배경순위(aux) 손실은 양성 항목만으로 계산해 마스크.",
                      positive_exclusion_share=SHARE, positive_excluded_items=len(selected), total_items=len(slots_all),
                      note="동일 예산에서 꺼진 장면을 포함한 학습 배정의 효과이지 음성 추가만의 무조건 효과로 쓰지 않는다."),
        slots=dict(rule="적격 장면의 노출 슬롯 전부를 sha256('63|slot|<step>|<pos>') 오름차순, 앞 floor(10% × 전체 슬롯) — 점수·결과 미참조",
                   n_total=len(slots_all), n_eligible=len(slots_elig), n_target=n_target, n_selected=len(selected), enough_for_exact_share=len(slots_elig) >= n_target,
                   selected=[dict(step=s, pos=p, i=i) for s, p, i in selected], scenes_replaced=len(per_scene),
                   per_scene_min_median_max=[pc[0], pc[len(pc) // 2], pc[-1]] if pc else None, scenes_eligible_never_replaced=int(sum(1 for i in ok_i if per_scene[i] == 0)),
                   exposures_per_scene_min_median_max=[min(expo.values()), sorted(expo.values())[len(expo) // 2], max(expo.values())]),
        fixtures=dict(
            F1="양성 경로 비트 동일: 오프 슬롯 0개인 배치의 입력 텐서·target·크기 손실·aux 손실이 25차 함수(cs.frame_x·make_target·size_loss_at_gt_cell·aux_loss_batch) 결과와 비트 동일",
            F2="음성 두 항 마스크: 오프 항목이 섞인 배치의 크기·aux 손실이 그 배치의 양성 항목만으로 계산한 값과 비트 동일",
            F3="합성 label: 오프 항목의 target 은 전부 0, 양성 항목은 25차 make_target 과 같다",
            F4="제어 동치: 선택 슬롯 0개로 250 update → 25차 B 250 체크포인트와 텐서 단위 동치"),
        eval_criteria=dict(
            source="Codex 11:43 RESUMED: 위치 관문과 값 정답 순증 및 양성 오답 확정·함정 통과 증가 없음, 보호 합성 정답 비열화 금지. 운영 채택은 별도 판단.",
            c1="실촬 위치: 사람 밴드 553장 top1 IoU≥.50 게이트 통과 수 B > REF",
            c2="값 정답: Datumo 정답 확정 B > REF 이고 DC238 양성 정답 확정 B ≥ REF",
            c3="양성 오답 확정 증가 없음: Datumo 오답 확정 B ≤ REF, DC238 양성 오답 확정 B ≤ REF",
            c4="함정 통과 증가 없음: 보호 음성 288(no_meter·off_lcd·code) 검출 관문 통과 수 각각 B ≤ REF, 음성 확정 수 B ≤ REF",
            c5="보호 합성 정답 비열화: val280 정답 확정 B ≥ REF",
            rule="c1~c5 전부 참이면 채택 후보, 하나라도 거짓이면 미충족 — 조건을 스스로 완화하지 않는다. REF = 25차 B 4K×r5k 의 43차 저장 행."))
    txt = json.dumps(seal_, ensure_ascii=False, indent=2)
    for bad in ("final_exact", "top1:iou50", "\"correct\""):
        assert bad not in txt, f"봉인 파일에 결과 필드가 들어갔다: {bad}"
    write_json(sp, seal_)
    print("sealed", sp, sha_file(sp)[:16], "| smoke", bool(args.smoke), "|", seal_["sealed_at"], flush=True)
    print(f"  슬롯 전체 {len(slots_all)} | 적격 {len(slots_elig)} | 목표 {n_target} | 선택 {len(selected)} | 정확히 10% 가능 {seal_['slots']['enough_for_exact_share']} | 바뀐 장면 {len(per_scene)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="연기 검사 — train 장면 앞 N장만")
    ap.add_argument("--workers", type=int, default=16)
    for a in ("pool", "labels", "rank", "out"):
        ap.add_argument(f"--{a}", type=Path)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    assert int(bool(args.build)) + int(bool(args.seal)) == 1, "--build 또는 --seal 중 하나만"
    assert args.pool and args.out, "--pool --out 이 필요하다"
    (build if args.build else seal)(args)


if __name__ == "__main__":
    main()
