"""63차 설계용 프로브 — 합성 장면 한 장을 세 방식으로 렌더해 반환 dict 의 구조(키·자료형·rects 이름·획 평면 수)를 메타데이터로만 확인한다.
이미지는 보지 않는다. 사용(assets_dev/train): melotts python -B -u probe63.py <seed>"""
import hashlib
import random
import sys

import cv2
import numpy as np

import certify_glyph_masks as cgm
import synth_panel as synth
from train_band import letterbox

cv2.setNumThreads(1)
seed = int(sys.argv[1])
cgm.SCENE = "device"


def render_off(sd, patch):
    synth.STROKE_IDS = True
    old = (synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY)
    orig = (synth._lcd_text, synth._icon)
    scratch = {}
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = cgm.SCENE == "device", cgm.SCENE == "device"
        synth.DISTRACT_FAMILY = random.Random(f"{sd}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(sd)
        value = synth.sample_value(rng)
        if patch:
            def t(img, *a, **k):
                if "img" not in scratch or scratch["img"].shape != img.shape:
                    scratch["img"] = np.zeros_like(img)
                return orig[0](scratch["img"], *a, **k)

            def ic(img, *a, **k):
                if "img" not in scratch or scratch["img"].shape != img.shape:
                    scratch["img"] = np.zeros_like(img)
                return orig[1](scratch["img"], *a, **k)
            synth._lcd_text, synth._icon = t, ic
        out = synth.render_panel(value, rng, scene=cgm.SCENE, skip_digits=True)
        return out, scratch.get("img")
    finally:
        synth._lcd_text, synth._icon = orig
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old
        synth.STROKE_IDS = False


a = cgm.render_cert(seed)
o, _ = render_off(seed, False)
b, sc = render_off(seed, True)
print("keys", sorted(a.keys()))
for k in ("panel", "quad", "glass_quad", "stroke_plane", "label", "profile", "rects", "dropped", "stroke_registry"):
    v = a.get(k)
    print(" ", k, type(v).__name__, (getattr(v, "shape", None) or (len(v) if hasattr(v, "__len__") and not isinstance(v, (str, dict)) else v if isinstance(v, (str, dict)) else "")), getattr(v, "dtype", ""))
print("rects sample", a["rects"][:4] if a.get("rects") else None)
names = sorted({str(r[4]) if len(r) >= 5 else str(r) for r in (a.get("rects") or [])})
print("rect names", names)
print("profile", a["profile"], "| dropped", a.get("dropped"), "| text_heights", a.get("text_heights"))
print("A gray sha", hashlib.sha256(np.ascontiguousarray(a["panel"]).tobytes()).hexdigest()[:16], "| O", hashlib.sha256(np.ascontiguousarray(o["panel"]).tobytes()).hexdigest()[:16], "| B", hashlib.sha256(np.ascontiguousarray(b["panel"]).tobytes()).hexdigest()[:16])
print("stroke_plane nonzero A/O/B", int((a["stroke_plane"] != 0).sum()), int((o["stroke_plane"] != 0).sum()), int((b["stroke_plane"] != 0).sum()))
print("glass_quad same", np.allclose(a["glass_quad"], b["glass_quad"]), np.allclose(a["glass_quad"], o["glass_quad"]), "| quad same", np.allclose(a["quad"], b["quad"]))
m = np.zeros(a["panel"].shape, np.uint8)
cv2.fillConvexPoly(m, np.rint(np.asarray(a["glass_quad"], np.float64)).astype(np.int32), 255)   # 생성기 experimental_v2 경로(4441행)와 같은 호출
A_, O_, B_ = (x["panel"] for x in (a, o, b))
print("outside diff raw B", int((B_[m == 0] != A_[m == 0]).sum()), "| O", int((O_[m == 0] != A_[m == 0]).sum()), "| glass px", int((m > 0).sum()))
print("inside: A!=O", int((A_[m > 0] != O_[m > 0]).sum()), "| O!=B", int((O_[m > 0] != B_[m > 0]).sum()), "| A!=B", int((A_[m > 0] != B_[m > 0]).sum()), "| O!=B outside", int(((O_ != B_) & (m == 0)).sum()))
print("scratch ink", None if sc is None else int((sc > 0).sum()), "| scratch shape", None if sc is None else sc.shape, "| panel shape", A_.shape)
la, ra, dxa, dya = letterbox(A_, 416)
lb, rb, dxb, dyb = letterbox(B_, 416)
print("letterbox", (ra, dxa, dya), (rb, dxb, dyb), "| frames differ px", int((la != lb).sum()))
print("synth_panel sha", hashlib.sha256(open("synth_panel.py", "rb").read()).hexdigest()[:16])
