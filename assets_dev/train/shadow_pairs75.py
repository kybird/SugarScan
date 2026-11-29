"""75차 공용 기하·그림자 함수 (카드 "혈당 숫자를 가로지르는 약한 그림자의 판독 영향을 분리한다").
그림자 = synth_lcd.add_shadow_streak 과 같은 알파 합성 경로(사각형 마스크 → GaussianBlur(ksz, σ=0) → im×(1−soft)).
모서리만 바로잡는다 — 기존 함수의 모서리식 (cx±ux∓vy, cy±uy∓vx) 은 폭 방향이 u 의 x축 반사라 평행사변형이고
0°·90° 에서는 면적 0 으로 퇴한다(75차 실측: 면적 L·w·|sin2θ|, ang=90° 최대 감쇠 0.0158 vs 45° 0.15). 카드가 허용한
'동일한 알파 합성 경로'를 쓴다. 합성기 코드는 건드리지 않는다.
판독값은 어디에도 쓰지 않는다 — 기하만 본다. 아래 상수는 prereg75.json 이 그대로 복사해 봉인한다.
"""
import cv2
import numpy as np

# ── 봉인 설정(카드: 강도 최대 휘도 감쇠 15%·폭 밴드 너비 18%·부드러운 경계 한 설정) ──
K_DEPTH = 0.15          # k — 최대 휘도 감쇠(곱셈, 0~k)
W_FRAC = 0.18           # 스트릭 폭 = 밴드 너비 × 0.18
ANG_DEG = 90.0          # 세로 스트릭(길이 방향 y축) — 혈당 줄을 위아래로 가로지른다
L_FRAC = 0.8            # 블러까지 합친 지지집합의 줄-수직 폭 = 밴드 높이 × 0.8 (혈당 줄 안에만 — 주변 문자에 닿지 않는다)
T_FRAC = 0.12           # 경계 부드러움 커널 = 밴드 너비 × 0.12 → 8~50px 클립, 홀수
T_MIN, T_MAX = 8, 50
MARGIN = 1              # 제외 구역 확장(px) — C 지지집합과 획/문자 사이 최소 간격
STEP = 2                # C 평행 이동 탐색 步(px)
CONTACT_MIN = 8         # B 핵(soft ≥ k/2) 안에 들어와야 하는 획 픽셀 수 — 가운데·끝자리 글리프 '각각'
CORE_FRAC = 0.5         # 핵 정의: soft ≥ CORE_FRAC×k
C_ORDER = ("below", "above", "right", "left")   # C 위치 탐색 순서(수정록 1: 법선 n 양·음 먼저 — 같은 시간 열, 그 다음 줄 방향 e 양·음)
C_CORE_IN_CROP = True   # C 의 핵(soft ≥ k/2)이 리더 입력 크롭 범위 안에 전부 들어와야 한다(입력에 그림자가 보인다 — 크롭 밖이면 C 입력 = A 입력)
K_TOL = 1e-4            # 최대 감쇠 0.15 검사 허용 오차(하한측)
K_HI_TOL = 1e-6         # 최대 감쇠가 0.15 를 넘지 못한다
AREA_REL_TOL = 1e-6     # B·C 마스크 면적 동치 허용 오차(상대)
MAX_ABS_TOL = 1e-7      # B·C 최대 감쇠 동치 허용 오차


def kernel_t(band_w):
    """경계 부드러움 커널 한 설정: round(T_FRAC×밴드 너비) 를 8~50px 로 클립한 뒤 홀수로(짝수면 1 줄인다)."""
    t = int(round(T_FRAC * float(band_w)))
    t = max(T_MIN, min(T_MAX, t))
    return t if t % 2 else t - 1


def rect_soft(shape, cx, cy, L, wdt, t, k=K_DEPTH, ang=ANG_DEG):
    """세로 회전 사각형 마스크 → GaussianBlur → ×k. 반환 soft(float32, 0~k).
    합성식·커널 규칙(ksz=max(3,t)|1, σ=0)·int32 모서리는 add_shadow_streak 과 같다 — 모서리 식만 c±u±v."""
    H, W = shape
    a = np.radians(ang)
    ux, uy = np.cos(a) * L / 2, np.sin(a) * L / 2
    vx, vy = -np.sin(a) * wdt / 2, np.cos(a) * wdt / 2
    quad = np.array([[cx - ux - vx, cy - uy - vy], [cx + ux - vx, cy + uy - vy],
                     [cx + ux + vx, cy + uy + vy], [cx - ux + vx, cy - uy + vy]], np.int32)
    mask = np.zeros((H, W), np.float32)
    cv2.fillConvexPoly(mask, quad, 1.0)
    ksz = max(3, int(t)) | 1
    return np.ascontiguousarray(cv2.GaussianBlur(mask, (ksz, ksz), 0) * k, np.float32)


def apply_soft(img, soft):
    """add_shadow_streak 의 합성식 그대로 — out = clip(im×(1−soft))."""
    return np.clip(img.astype(np.float32) * (1.0 - soft), 0, 255).astype(np.uint8)


def quad_bbox(q):
    q = np.asarray(q, np.float64)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def glass_mask(shape, glass_quad):
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(np.asarray(glass_quad, np.float64)).astype(np.int32), 1)
    return m.astype(bool)


def glyph_boxes(o):
    """획 ID 평면에서 글리프별 상자 — 중심 x 순. 반환 [{ch, ids, feat, xmin, xmax, ymin, ymax, xc, yc, npx}]"""
    sp = o["stroke_plane"]
    out = []
    for e in o["stroke_registry"]:
        m = np.isin(sp, e["ids"])
        ys, xs = np.nonzero(m)
        if not len(xs):
            continue
        out.append(dict(ch=e["ch"], ids=list(e["ids"]), feat=(e.get("feat") or {}).get("kind"), xmin=int(xs.min()), xmax=int(xs.max()),
                        ymin=int(ys.min()), ymax=int(ys.max()), npx=int(len(xs))))
        out[-1]["xc"] = (out[-1]["xmin"] + out[-1]["xmax"] + 1) / 2.0
        out[-1]["yc"] = (out[-1]["ymin"] + out[-1]["ymax"] + 1) / 2.0
    out.sort(key=lambda g: g["xc"])
    return out


def glyph_mask(o, g):
    return np.isin(o["stroke_plane"], g["ids"])


def glucose_stroke_mask(o):
    ids = [sid for e in o["stroke_registry"] for sid in e["ids"]]
    return np.isin(o["stroke_plane"], ids)


def homography_panel_to_frame(o):
    gr = o["glass_rect_panel"]
    return cv2.getPerspectiveTransform(np.float32([[gr[0], gr[1]], [gr[2], gr[1]], [gr[2], gr[3]], [gr[0], gr[3]]]),
                                       np.asarray(o["glass_quad"], np.float32))


def element_rects_frame(o):
    """밴드 외 요소 사각형(워프 전 패널 좌표)을 프레임으로 — [{kind, poly(4x2), bbox}]"""
    Hm = homography_panel_to_frame(o)
    out = []
    for r_ in o["rects"]:
        if r_[4] == "band":
            continue
        c = cv2.perspectiveTransform(np.float32([[[r_[0], r_[1]], [r_[2], r_[1]], [r_[2], r_[3]], [r_[0], r_[3]]]]), Hm)[0]
        out.append(dict(kind=r_[4], poly=c, bbox=quad_bbox(c)))
    return out


def rects_mask(shape, rects):
    m = np.zeros(shape, np.uint8)
    for r in rects:
        cv2.fillConvexPoly(m, np.round(np.asarray(r["poly"], np.float64)).astype(np.int32), 1)
    return m.astype(bool)


def band_frame(o):
    """워프 후 밴드 쿼드(TL-TR-BR-LB)에서 숫자 줄의 방향 e(왼쪽→오른쪽)·법선 n(위→아래)·밴드 너비(가로변)·높이(세로변)."""
    q = np.asarray(o["quad"], np.float64)
    top, left, right, bottom = q[1] - q[0], q[3] - q[0], q[2] - q[1], q[2] - q[3]
    bw = (np.linalg.norm(top) + np.linalg.norm(bottom)) / 2.0
    bh = (np.linalg.norm(left) + np.linalg.norm(right)) / 2.0
    return bw, bh, top / np.linalg.norm(top), left / np.linalg.norm(left)


def b_geometry(o):
    """B 스트릭의 봉인 기하 — 중심 = 가운데~끝자리(오른쪽 둘) 글리프 중심의 중점(숫자 줄 위), 방향 = 줄에 수직,
    폭 = 밴드 너비 18%, 커널 = 밴드 너비 12%(8~50 클립·홀수), 길이 = L_FRAC×밴드 높이 − 커널(블러까지 합친 지지집합 세로 폭 = L_FRAC×밴드 높이).
    글리프 2개 미만·밴드 퇴화면 None."""
    gl = glyph_boxes(o)
    if len(gl) < 2:
        return None
    bw, bh, e, n = band_frame(o)
    a, b = gl[-2], gl[-1]
    if not (bw > 0 and bh > 0 and b["xc"] > a["xc"]):
        return None
    t = kernel_t(bw)
    return dict(box=quad_bbox(o["quad"]), band_w=bw, band_h=bh, e=e, n=n, angle=float(np.degrees(np.arctan2(n[1], n[0]))),
                cx=(a["xc"] + b["xc"]) / 2.0, cy=(a["yc"] + b["yc"]) / 2.0,
                L=max(1.0, L_FRAC * bh - t), wdt=W_FRAC * bw, t=t, glyphs=gl, gap_px=b["xmin"] - a["xmax"] - 1)


def make_b(img, o, geo):
    soft = rect_soft(img.shape, geo["cx"], geo["cy"], geo["L"], geo["wdt"], geo["t"], ang=geo["angle"])
    return apply_soft(img, soft), soft


def shift_soft(soft, dx, dy):
    """soft 필드를 정수 (dx, dy) 만큼 평행 이동 — 빈자리 0. 모서리가 정수라 마스크는 장면 안에서 픽셀 단위로 같다."""
    H, W = soft.shape
    out = np.zeros_like(soft)
    xs0, xs1 = max(0, dx), min(W, W + dx)
    ys0, ys1 = max(0, dy), min(H, H + dy)
    if xs1 <= xs0 or ys1 <= ys0:
        return out
    out[ys0:ys1, xs0:xs1] = soft[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def exclusion_mask(o, rects):
    """C 가 닿으면 안 되는 구역 — 혈당 숫자 획 ∪ 주변 문자·아이콘 요소 사각형, MARGIN px 확장."""
    m = (glucose_stroke_mask(o) | rects_mask(o["panel"].shape, rects)).astype(np.uint8)
    return cv2.dilate(m, np.ones((2 * MARGIN + 1, 2 * MARGIN + 1), np.uint8)).astype(bool)


def place_c(soft_b, glass, excl, e, n, inbox=None):
    """대조 C 의 평행 이동 — 순서대로 각 방향 STEP px 씩 늘려, 지지집합(soft>0)이 유리 안에만 있고 제외 구역에 닿지 않는 첫 위치.
    inbox(크롭 범위 마스크)가 주어지고 C_CORE_IN_CROP 이면 핵(soft ≥ CORE_FRAC×k)도 inbox 안에 전부 들어와야 한다.
    이동량은 정수 픽셀(반올림)이라 마스크는 픽셀 단위로 같다. 반환 (dx, dy, zone) 또는 None."""
    H, W = soft_b.shape
    sup = (soft_b > 0).astype(np.uint8)
    core = (soft_b >= CORE_FRAC * K_DEPTH).astype(np.uint8) if (inbox is not None and C_CORE_IN_CROP) else None
    for name in C_ORDER:
        d = {"right": e, "left": -e, "below": n, "above": -n}[name]
        seen = set()
        for s in range(STEP, int(max(H, W) * 1.5) + STEP, STEP):
            dx, dy = int(round(s * d[0])), int(round(s * d[1]))
            if (dx, dy) in seen or (dx == 0 and dy == 0):
                continue
            seen.add((dx, dy))
            moved = shift_soft(sup, dx, dy).astype(bool)
            if not moved.any():
                continue
            if (moved & ~glass).any() or (moved & excl).any():
                continue
            if core is not None and (shift_soft(core, dx, dy) > 0)[np.newaxis][0].any() and                     ((shift_soft(core, dx, dy) > 0) & ~inbox).any():
                continue
            return dx, dy, name
    return None


def crop_support(sup_u8, rng, size):
    """원본 해상도 지지집합을 같은 픽셀 범위·같은 크기로 리사이즈(선형) — 0 보다 큰 셀. 크롭 변화가 이 안에만 있는지 본다."""
    PX0, PY0, PX1, PY1 = rng[:4]
    return cv2.resize(sup_u8[PY0:PY1, PX0:PX1].astype(np.float32), size) > 0


def changed_confined(chg_u8, sup_u8, rng, size):
    """변화 픽셀이 지지집합(리사이즈 뒤 1px 확장) 안에만 있는가. 반환 (ok, changed_px, outside_px)."""
    inside = cv2.dilate(crop_support(sup_u8, rng, size).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    PX0, PY0, PX1, PY1 = rng[:4]
    out = cv2.resize(chg_u8[PY0:PY1, PX0:PX1].astype(np.float32), size) > 0
    return bool(not (out & ~inside).any()), int(out.sum()), int((out & ~inside).sum())
