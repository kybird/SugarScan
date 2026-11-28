"""60차 — 2단계 추론 규칙(순수 함수)과 스모크 fixture (2026-11-27).

Codex 2026-11-27 00:43 RESUMED(원문): "B 추론: LCD 분기의 가장 높은 상자 하나가 .25 score와 프레임 기준 면적비 .02를 통과할 때만
사용한다. 복원한 LCD AABB를 각 방향에서 해당 가로/세로 길이의 10%만큼 늘리고 클립한다. 중심이 확장 LCD 안이고 박스 면적의 80% 이상이
그 안에 들어간 혈당 후보 중 최고점 하나를 기존 .25/.02 게이트로 판정한다. 크롭은 기존 원본 회색→r5k 144×96 그대로다. LCD 거절·
범위 밖·혈당 거절을 별도로 기록한다. LCD를 못 찾으면 전체 프레임 폴백하지 않는다. 추론에서 사람·합성 GT, 사용자 가이드, 실제 단위나
값 정답을 입력으로 쓰지 않는다. 같은 B 출력에서 LCD 제약을 빼고 A식으로 고른 참고 결과를 저장해 보조 감독 효과와 제약 효과를
나눈다(재추론 불필요, 별도 후보 없음)."
"스모크 관문: 정상 화면+혈당, LCD만 있고 값 없음, LCD 외부에 더 높은 숫자 후보, 좌표/EXIF/letterbox 오프셋, 첫 단계 불통과,
맨 가장자리 사례를 fixture로 통과."

상태(별도 기록): lcd_rejected(LCD 최고 상자가 .25/.02 미통과 — 사유 score/area/both) → out_of_range(LCD 는 통과했지만 확장 LCD 안
조건을 만족하는 혈당 후보 없음) → glucose_rejected(최고점 후보가 .25/.02 미통과 — 사유) → pass(크롭·리더로).
전체 프레임 폴백은 없다. GT·가이드·값은 입력으로 쓰지 않는다(채점은 호출자 몫).

사용(assets_dev/train): melotts python -B -u lcd_rule_60.py --selftest
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import compare_ab_real_path as car
from candidate_paths_smoke import GATE_AREA, GATE_SCORE, IN_SIZE

HERE = Path(__file__).resolve().parent
G_LCD = 26                     # 52 → 2×2 평균 풀링
LCD_EXPAND = 0.10              # 각 방향으로 해당 가로/세로 길이의 10%
AREA_IN = 0.80                 # 후보 상자 면적의 80% 이상이 확장 LCD 안
STATES = ("pass", "lcd_rejected", "out_of_range", "glucose_rejected")


def gate_reason(score, fraction):
    s, a = score >= GATE_SCORE, fraction >= GATE_AREA
    return ("pass" if s and a else "score_fail" if a else "area_fail" if s else "both_fail"), bool(s and a)


def lcd_predict(lcd_obj, lcd_size):
    """LCD 분기 → letterbox(416) 좌표의 최고 상자·점수·프레임 기준 면적비·최고점 셀 — car.predict_box 와 같은 산술(격자 26)."""
    heat = torch.sigmoid(lcd_obj[0, 0])
    yi, xi = divmod(int(heat.argmax()), heat.shape[1])
    wh = torch.sigmoid(lcd_size[0, :, yi, xi]) * IN_SIZE
    G = heat.shape[0]
    cx, cy = (xi + .5) / G * IN_SIZE, (yi + .5) / G * IN_SIZE
    lbx = [cx - wh[0] / 2, cy - wh[1] / 2, cx + wh[0] / 2, cy + wh[1] / 2]
    return dict(lbx=[float(v) for v in lbx], score=float(heat.max()),
                fraction=float((lbx[2] - lbx[0]) * (lbx[3] - lbx[1]) / (IN_SIZE * IN_SIZE)), cell=(xi, yi), grid=G)


def box_at(obj, size, xi, yi):
    """car.predict_box 의 산술을 고정한 혈당 셀에 그대로 적용 — 같은 셀·같은 float32 스케일(크롭 경로 불변)."""
    heat = torch.sigmoid(obj[0, 0])
    wh = torch.sigmoid(size[0, :, yi, xi]) * IN_SIZE
    G = heat.shape[0]
    cx, cy = (xi + .5) / G * IN_SIZE, (yi + .5) / G * IN_SIZE
    lbx = [cx - wh[0] / 2, cy - wh[1] / 2, cx + wh[0] / 2, cy + wh[1] / 2]
    return dict(lbx=[float(v) for v in lbx], score=float(heat[yi, xi]),
                fraction=float((lbx[2] - lbx[0]) * (lbx[3] - lbx[1]) / (IN_SIZE * IN_SIZE)), cell=(xi, yi), grid=G)


def expand_lcd(lbx, expand=LCD_EXPAND):
    """LCD AABB 를 각 방향으로 가로/세로 길이의 10% 만큼 늘리고 [0,416] 에 클립."""
    w, h = lbx[2] - lbx[0], lbx[3] - lbx[1]
    return [max(0.0, lbx[0] - expand * w), max(0.0, lbx[1] - expand * h), min(float(IN_SIZE), lbx[2] + expand * w), min(float(IN_SIZE), lbx[3] + expand * h)]


def candidate_mask(size, ex):
    """전체 혈당 셀 중 '중심이 확장 LCD 안이고 상자 면적의 80% 이상이 그 안에 든' 셀 마스크, 들어간 면적 비율, 중심-안 마스크.
    중심이 확장 경계에 정확히 닿으면 안으로 친다(포함). 프레임 밖으로 나간 상자 부분은 LCD 안이 아니다."""
    G = size.shape[-1]
    S_ = (torch.sigmoid(size[0]) * IN_SIZE).cpu().numpy().astype(np.float64)        # (2,G,G) px
    c = (np.arange(G) + .5) / G * IN_SIZE
    CX, CY = np.meshgrid(c, c)                                                       # [y, x]
    W, Hh = S_[0], S_[1]
    area = W * Hh
    ix = np.clip(np.minimum(CX + W / 2, ex[2]) - np.maximum(CX - W / 2, ex[0]), 0.0, None)
    iy = np.clip(np.minimum(CY + Hh / 2, ex[3]) - np.maximum(CY - Hh / 2, ex[1]), 0.0, None)
    frac_in = np.where(area > 0, ix * iy / np.where(area > 0, area, 1.0), 0.0)
    inside = (CX >= ex[0]) & (CX <= ex[2]) & (CY >= ex[1]) & (CY <= ex[3])
    ok = inside & (area > 0) & (frac_in >= AREA_IN)
    return ok, frac_in, inside


def select_two_stage(obj, size, lcd_obj, lcd_size):
    """2단계 선택 — ① LCD 최고 상자(.25/.02) ② 확장 LCD 안 혈당 후보 최고점 하나를 .25/.02 게이트. 폴백 없음."""
    lcd = lcd_predict(lcd_obj, lcd_size)
    reason, ok = gate_reason(lcd["score"], lcd["fraction"])
    out = dict(lcd=lcd, lcd_gate_reason=reason, state=None, pick=None, n_cands=0, inside_frac=None, expanded_lcd=None)
    if not ok:
        out["state"] = "lcd_rejected"
        return out
    ex = expand_lcd(lcd["lbx"])
    okm, frac_in, _inside = candidate_mask(size, ex)
    out.update(expanded_lcd=ex, n_cands=int(okm.sum()))
    if not okm.any():
        out["state"] = "out_of_range"
        return out
    heat = torch.sigmoid(obj[0, 0]).cpu().numpy().astype(np.float64)
    flat = int(np.argmax(np.where(okm, heat, -1.0)))                               # 행 우선 — predict_box 의 argmax 와 같은 순서
    yi, xi = divmod(flat, heat.shape[1])
    pick = box_at(obj, size, xi, yi)
    reason, ok = gate_reason(pick["score"], pick["fraction"])
    out.update(state="pass" if ok else "glucose_rejected", pick=pick, gate_reason=reason, inside_frac=float(frac_in[yi, xi]))
    return out


def read_out(pb, rdr):
    """통과한 후보 → 원본 상자 → crop_loader_path(144×96) → 리더. run_b 의 뒷부분과 같은 경로."""
    return pb["crop"], pb


def selftest():
    """fixture 6종 — 합성 텐서만(모델 없음)."""
    G, dev = 52, "cpu"
    res = {}

    def mk(peaks, sizes, lcd_peak=None, lcd_size=None, default=(0.416, 0.416)):
        """혈당 obj logit·size(정규화 w,h 의 logit)·LCD 최고 셀. default = 라벨 없는 혈당 셀의 기본 상자 px."""
        obj = torch.full((1, 1, G, G), -12.0)
        size = torch.full((1, 2, G, G), float(torch.logit(torch.tensor(default[0] / IN_SIZE))))
        size[:, 1] = float(torch.logit(torch.tensor(default[1] / IN_SIZE)))
        for (y, x), logit in peaks.items():
            obj[0, 0, y, x] = logit
        for (y, x), (w, h) in sizes.items():
            size[0, 0, y, x], size[0, 1, y, x] = torch.logit(torch.tensor(w / IN_SIZE)), torch.logit(torch.tensor(h / IN_SIZE))
        lo = torch.full((1, 1, G_LCD, G_LCD), -12.0)
        ls = torch.zeros(1, 2, G_LCD, G_LCD)
        ls[:] = torch.tensor(torch.log(torch.tensor(1e-3) / (1 - 1e-3)).item())
        if lcd_peak is not None:
            (ly, lx), wlhl = lcd_peak                                       # (LCD 최고 셀 (y,x), (가로 px, 세로 px))
            lo[0, 0, ly, lx] = 8.0
            ls[0, 0, ly, lx], ls[0, 1, ly, lx] = torch.logit(torch.tensor(wlhl[0] / IN_SIZE)), torch.logit(torch.tensor(wlhl[1] / IN_SIZE))
        return obj, size, lo, ls

    def inv(score):
        return float(np.log(score / (1 - score)))

    # (1) 정상 화면+혈당: LCD (셀 중앙 208,208, 200×160) 통과, 혈당 후보 그 안 → pass, pick 이 predict_box 와 같은 산술
    obj, size, lo, ls = mk({(26, 26): inv(0.6)}, {(26, 26): (120.0, 40.0)}, lcd_peak=((13, 13), (200.0, 160.0)))
    st = select_two_stage(obj, size, lo, ls)
    assert st["state"] == "pass" and st["pick"]["cell"] == (26, 26) and st["lcd_gate_reason"] == "pass", st
    assert st["pick"] == car.predict_box(obj, size), "선택 상자가 predict_box 산술과 다르다"
    res["normal"] = dict(state=st["state"], n_cands=st["n_cands"], inside=round(st["inside_frac"], 4))
    # (2) LCD만 있고 값 없음: LCD 통과, 확장 LCD 안 후보(면적은 통과)는 있으나 점수 미달 → glucose_rejected(score)
    obj, size, lo, ls = mk({}, {}, lcd_peak=((13, 13), (200.0, 160.0)), default=(120.0, 40.0))
    st = select_two_stage(obj, size, lo, ls)
    assert st["state"] == "glucose_rejected" and st["gate_reason"] == "score_fail", st
    res["lcd_only"] = dict(state=st["state"], reason=st["gate_reason"], n_cands=st["n_cands"])
    # (2b) LCD 는 통과했는데 안에 후보가 없을 때(모든 셀 상자가 300×300 으로 LCD 보다 커서 80% 미달) → out_of_range
    obj, size, lo, ls = mk({}, {}, lcd_peak=((13, 13), (60.0, 60.0)), default=(300.0, 300.0))
    st = select_two_stage(obj, size, lo, ls)
    assert st["state"] == "out_of_range" and st["n_cands"] == 0, st
    res["out_of_range"] = dict(state=st["state"], n_cands=st["n_cands"])
    # (3) LCD 외부에 더 높은 숫자 후보: 밖(0.9) 이 안(0.4) 보다 높아도 안 쪽이 선택된다
    obj, size, lo, ls = mk({(26, 26): inv(0.4), (3, 3): inv(0.9)}, {(26, 26): (120.0, 40.0), (3, 3): (120.0, 40.0)}, lcd_peak=((13, 13), (200.0, 160.0)))
    st = select_two_stage(obj, size, lo, ls)
    assert st["state"] == "pass" and st["pick"]["cell"] == (26, 26) and car.predict_box(obj, size)["cell"] == (3, 3), st
    res["outside_higher"] = dict(state=st["state"], pick=st["pick"]["cell"], a_style_top1=car.predict_box(obj, size)["cell"])
    # (4) 첫 단계 불통과: LCD 점수 미달 → lcd_rejected(score), 혈당 분기가 통과해도 폴백 없음
    lo2 = lo.clone()
    lo2[0, 0, 13, 13] = inv(0.2)
    st = select_two_stage(obj, size, lo2, ls)
    assert st["state"] == "lcd_rejected" and st["lcd_gate_reason"] == "score_fail" and st["pick"] is None, st
    # (4b) LCD 면적 미달 → area_fail
    obj2, size2, lo2, ls2 = mk({(26, 26): inv(0.9)}, {(26, 26): (120.0, 40.0)}, lcd_peak=((13, 13), (20.0, 20.0)))
    st = select_two_stage(obj2, size2, lo2, ls2)
    assert st["state"] == "lcd_rejected" and st["lcd_gate_reason"] == "area_fail", st
    res["lcd_fail"] = "score·area 둘 다 lcd_rejected, 폴백 없음"
    # (5) 좌표/EXIF/letterbox 오프셋: 선택 상자·LCD 상자의 원본 좌표 왕복 (세로·가로·dx/dy 패딩) — car.letterbox_to_original 의 역관계
    import train_band as tb
    for (H, W) in ((896, 502), (502, 896), (700, 700)):
        img = np.zeros((H, W), np.uint8)
        lb, r, dx, dy = tb.letterbox(img, IN_SIZE)
        for b in (st["lcd"]["lbx"], [100.0, 120.0, 300.0, 280.0]):
            o = car.letterbox_to_original(b, r, dx, dy)
            back = [o[0] * r + dx, o[1] * r + dy, o[2] * r + dx, o[3] * r + dy]
            assert max(abs(a_ - b_) for a_, b_ in zip(back, b)) < 1e-9, (H, W, b, back)
            assert -1e-9 <= o[0] and o[2] <= W + 1e-9, ("원본 좌표가 프레임 밖", o, W)
    res["letterbox"] = "세로·가로·정사각 왕복 오차 <1e-9"
    # (5b) EXIF 오프셋 — 방향 태그 6 JPEG 를 실제 로더로 읽어 모양이 바뀌고 두 로더(sw·cps)의 픽셀이 같은지, 밝은 픽셀이 모서리인지
    import tempfile
    from PIL import Image
    import score_w_real as sw
    import candidate_paths_smoke as cps
    arr = np.zeros((40, 80), np.uint8)
    arr[0:6, 0:6] = 255                                        # 좌상단 6×6 흰 블록 — JPEG 뒤에도 모서리에서 최댓값
    tmp = Path(tempfile.mkdtemp()) / "exif6.jpg"
    ex_ = Image.Exif()
    ex_[274] = 6
    Image.fromarray(arr).save(tmp, exif=ex_)
    back, meta = sw.load_display(str(tmp))
    pos = tuple(int(v) for v in np.unravel_index(int(np.asarray(back).argmax()), back.shape))     # JPEG 라 최댓값 위치로 본다
    assert back.shape == (80, 40) and meta["exif_orientation"] == 6 and pos[0] < 6 and 33 < pos[1] < 40 and back[pos] >= 240, (back.shape, meta, pos, back[pos])
    assert np.array_equal(np.asarray(back), cps.load_display(str(tmp)))
    tmp.unlink()
    res["exif"] = dict(shape=list(back.shape), orientation=6, brightest_pixel=[pos, int(back[pos])])
    # (6) 맨 가장자리: LCD 가 프레임 모서리에 걸림(확장 클립) · 중심이 확장 경계에 정확히 닿음(포함) · 80% 경계(이상 포함·미만 제외)
    lo = torch.full((1, 1, G_LCD, G_LCD), -12.0)
    ls = torch.full((1, 2, G_LCD, G_LCD), -7.0)
    lo[0, 0, 0, 0] = 8.0
    ls[0, 0, 0, 0], ls[0, 1, 0, 0] = float(torch.logit(torch.tensor(60.0 / IN_SIZE))), float(torch.logit(torch.tensor(60.0 / IN_SIZE)))
    lp = lcd_predict(lo, ls)                                   # 셀 (0,0) 중심 (8,8) → 상자 [-22,-22,38,38] → 확장 [-28,-28,44,44] → 클립
    near = lambda a, b, t=1e-3: max(abs(x - y) for x, y in zip(a, b)) < t
    assert near(lp["lbx"], [-22.0, -22.0, 38.0, 38.0]), lp                                     # float32 sigmoid 라 1e-6 오차
    ex = expand_lcd(lp["lbx"])
    assert near(ex, [0.0, 0.0, 44.0, 44.0]) and ex[0] == 0.0 and ex[1] == 0.0, ex
    ex2 = expand_lcd([356.0, 356.0, 416.0, 416.0])
    assert ex2 == [350.0, 350.0, 416.0, 416.0], ex2
    size_e = torch.full((1, 2, G, G), float(torch.logit(torch.tensor(60.0 / IN_SIZE))))      # 모든 혈당 셀 60×60
    _ok, _fr, ins = candidate_mask(size_e, [0.0, 0.0, 4.0, 4.0])
    assert ins[0, 0] and not ins[0, 1] and not ins[1, 0], "셀 (0,0) 중심 (4,4) 이 확장 LCD 오른쪽·아래 경계에 닿으면 안이다"
    okm, fr, ins = candidate_mask(size_e, [194.0 - 0.01, 0.0, 416.0, 416.0])                  # 셀 (26,26): 중심 212·상자 [182..242] → 48.01×60/3600 ≈ 0.8002 ≥ 0.8
    assert ins[26, 26] and okm[26, 26] and abs(fr[26, 26] - (48.01 * 60) / 3600) < 1e-5
    okm, fr, ins = candidate_mask(size_e, [194.0 + 0.01, 0.0, 416.0, 416.0])                  # 47.99×60/3600 ≈ 0.7998 < 0.8
    assert ins[26, 26] and not okm[26, 26] and abs(fr[26, 26] - (47.99 * 60) / 3600) < 1e-5
    res["edge"] = dict(expand_corner=[round(v, 3) for v in ex], expand_clipped=ex2, frac_in=[round(float(fr[26, 26]), 6), "0.8 기준 ≥ 포함"])
    # 전체 셀 중 선택이 '조건을 만족한 셀의 최고점'인지 — 무작위 텐서로 대조
    rng = np.random.default_rng(60)
    for _ in range(20):
        o_ = torch.tensor(rng.normal(0, 3, (1, 1, G, G)), dtype=torch.float32)
        s_ = torch.tensor(rng.uniform(-4, -1, (1, 2, G, G)), dtype=torch.float32)
        lo_ = torch.tensor(rng.normal(0, 3, (1, 1, G_LCD, G_LCD)), dtype=torch.float32)
        ls_ = torch.tensor(rng.uniform(-3, -1, (1, 2, G_LCD, G_LCD)), dtype=torch.float32)
        st = select_two_stage(o_, s_, lo_, ls_)
        assert st["state"] in STATES
        if st["pick"] is not None:
            heat = torch.sigmoid(o_[0, 0]).numpy()
            okm = candidate_mask(s_, st["expanded_lcd"])[0]
            flat = int(np.argmax(np.where(okm, heat, -1.0)))
            assert st["pick"]["cell"] == (flat % G, flat // G) and st["pick"]["score"] == float(heat.ravel()[flat])
    res["random_states"] = "20회 상태·선택 점수·선택 셀 일치"
    print("selftest", json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    ap.error("--selftest")


if __name__ == "__main__":
    main()
