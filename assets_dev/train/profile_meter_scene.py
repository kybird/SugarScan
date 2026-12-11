"""Whole-meter front geometry, traced approximately from evidence and manuals."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from photo_meter_scene import _grid, _lcd_light, _round


@dataclass(frozen=True)
class Casing:
    # LCD (left, top, right, bottom), normalized to the visible front casing.
    lcd: tuple[float, float, float, float]
    face: int
    edge: int
    radius: float
    strip_edge: str | None
    controls: tuple[str, ...]
    controls_y: float
    bezel_lines: tuple[str, ...]
    style: str = "rounded"
    light_controls: bool = False


CASINGS = {
    "onetouch_ultramini": Casing(
        (.19, .22, .76, .78), 44, 159, .46, "left", ("up", "down"), .50, (),
    ),  # Datumo 1588/1590; LifeScan User Guide, getting to know your meter.
    "caresens_n_premier": Casing(
        (.13, .20, .87, .72), 40, 26, .19, "bottom", ("left", "S", "right"), .83,
        ("CareSens N", "Premier"),
    ),  # Datumo 1911/1903; i-SENS User Manual, meter components.
    "accuchek_instant": Casing(
        (.10, .28, .77, .74), 201, 154, .30, "bottom", (), .0, ("ACCU-CHEK", "Instant"),
    ),  # Datumo 267/270; Roche Instant quick start, side rockers and 9 dots.
    "sd_codefree": Casing(
        (.15, .15, .85, .55), 32, 22, .28, "bottom", ("left", "power", "right"), .73,
        ("SD CodeFree",), light_controls=True,
    ),  # DC238 20210828_23_42_34 and p1/p2; SD Biosensor quick guide.
    "gmate": Casing(
        (.13, .16, .87, .67), 202, 161, .25, None, ("power",), .79, ("Gmate",),
        "black_face",
    ),  # Datumo 842/843/731/727.
    "dorucos_premium": Casing(
        (.16, .20, .84, .58), 30, 21, .43, "bottom", ("M", "C"), .75, ("Premium",),
        "oval", True,
    ),  # Datumo 120/694/695.
    "green_doctor": Casing(
        (.18, .27, .82, .70), 202, 155, .35, "top", ("left", "right"), .82, ("Green Doctor",),
        "shoulder", True,
    ),  # Datumo 1781/2498, visible top port marker.
    "onetouch_ultra": Casing(
        (.18, .21, .82, .64), 57, 32, .45, "top", ("M", "C"), .80, ("OneTouch", "Ultra"),
        "notched_oval",
    ),  # Datumo 1058/2110, visible top notch.
    "gc_ms_one": Casing(
        (.17, .21, .83, .69), 192, 139, .28, None, ("left", "right"), .81, ("ONE",),
        "rounded", True,
    ),  # Datumo 228/373/800.
    "acura_plus": Casing(
        (.14, .22, .86, .65), 206, 170, .29, None, ("M", "power", "S"), .81, ("ACURA PLUS",),
        "waist",
    ),  # Datumo 475/477/2357.
    "performa_silver": Casing(
        (.22, .18, .78, .66), 154, 28, .39, "bottom", ("left", "right"), .81,
        ("ACCU-CHEK", "Performa"), "oval",
    ),  # Datumo 1186, dark lower aperture.
    "performa_nano": Casing(
        (.23, .18, .77, .73), 42, 29, .36, None, (), .0, ("ACCU-CHEK", "Performa Nano"),
        "black_face",
    ),  # Datumo 1019/1060/1073/1086.
    "accuchek_active": Casing(
        (.20, .20, .80, .56), 39, 25, .34, "bottom", ("M", "S"), .66, ("ACCU-CHEK", "Active"),
        "lower_recess",
    ),  # Datumo 1329/2502/2513/2519, strip visible in 2519.
    "gluneo_plus": Casing(
        (.15, .16, .85, .56), 48, 28, .38, None, ("up", "power", "down"), .69, ("GluNEO plus",),
        "lower_recess",
    ),  # Datumo 1435/1438/1440/1449. Bottom flap visible; port unverified.
    "wide_unknown": Casing(
        (.04, .24, .96, .76), 30, 13, .12, None, (), .0, (), "visible_bezel",
    ),  # Datumo 1091/1094/1815. Only the visible display surround is known.
}

LCD_PHOTO_PROFILES = tuple(pid for pid, casing in CASINGS.items()
                           if casing.style != "visible_bezel")

_SD_LAYOUT = dict(weight="Regular", ar=(.84,) * 3, bw=(.78,) * 3, bh=(.48,) * 3,
                  cx=(.50,) * 3, cy=(.49,) * 3)
SD_PROFILE = dict(
    id="sd_codefree", slots=3, align="right", italic=False, layout=_SD_LAYOUT,
    unit=dict(texts=["mg/dL"], pos="above-right", gap=(4, 10), hug=.05, p=1.0),
    dotrow_below=dict(fmts=["{h02}:{m02}    {M02}-{d02}"], p=.85),
    regions=dict(pad=(.06, .06, .07, .07), rows=(.19, .49, .18)),
)


def lcd_profile(pid):
    """Resolve only supported whole-meter profiles, without changing the legacy pool."""
    from synth_profiles import PROFILES

    if pid not in CASINGS:
        raise ValueError(f"profile_device does not support {pid!r}")
    source = SD_PROFILE if pid == "sd_codefree" else next(p for p in PROFILES if p["id"] == pid)
    profile = {**source, "layout": dict(source["layout"])}
    for axis in ("ar", "bw", "bh", "cx", "cy"):
        mid = profile["layout"][axis][1]
        profile["layout"][axis] = (mid, mid, mid)
    if pid in ("onetouch_ultramini", "caresens_n_premier"):
        profile["layout"]["weight"] = "Bold"
    # The physical renderer prints these marks once, on the casing rather than in the LCD cutout.
    profile.pop("bezel", None)
    if pid == "accuchek_instant":
        profile["arrow"] = {**profile["arrow"], "p": 1.0}
    elif pid == "gluneo_plus":
        profile["unit"] = {**profile["unit"], "pos": "below-right"}
    return profile


def _printed_text(image, text, center, size, tone):
    scale = max(.25, size / 23)
    thick = max(1, round(scale))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.putText(image, text, (round(center[0] - tw / 2), round(center[1] + th / 2)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, tone, thick, cv2.LINE_AA)


def _symbol(image, name, cx, cy, size, ink, thickness):
    center = (round(cx), round(cy))
    size = max(3, round(size))
    if name == "power":
        cv2.ellipse(image, center, (size, size), 0, -55, 235, ink, thickness, cv2.LINE_AA)
        cv2.line(image, (center[0], center[1] - size - 2), center, ink, thickness, cv2.LINE_AA)
    elif name in ("S", "M", "C"):
        _printed_text(image, name, center, size * 2, ink)
    elif name.startswith("chevron-"):
        direction = name.removeprefix("chevron-")
        points = np.float32([[-1, -.5], [0, .5], [1, -.5]]) * size
        for _ in range({"down": 0, "left": 1, "up": 2, "right": 3}[direction]):
            points = points[:, [1, 0]] * [-1, 1]
        cv2.polylines(image, [np.rint(points + center).astype(np.int32)], False,
                      ink, thickness, cv2.LINE_AA)
    else:
        points = np.float32([[-.55, -.31], [.55, -.31], [0, .60]]) * size * 2
        for _ in range({"down": 0, "left": 1, "up": 2, "right": 3}[name]):
            points = points[:, [1, 0]] * [-1, 1]
        cv2.fillConvexPoly(image, np.rint(points + center).astype(np.int32), ink, cv2.LINE_AA)


def _control(image, center, radii, name, light_face, force_round=False):
    x, y = center
    rx, ry = radii
    tone = 175 if light_face else 60
    shift = max(1, round(min(rx, ry) * .15))
    ellipse = force_round or name in ("power", "S")
    for offset, fill in ((shift, round(tone * .58)), (0, tone)):
        if ellipse:
            cv2.ellipse(image, (round(x), round(y + offset)), (round(rx), round(ry)), 0, 0, 360, fill, -1)
        else:
            _round(image, (x-rx, y-ry+offset, x+rx, y+ry+offset), min(rx, ry) * .34, fill)
    _symbol(image, name, x, y, min(rx, ry) * .49, 43 if light_face else 194,
            max(1, round(min(rx, ry) * .15)))


def _shell(image, box, radius, style, tone):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if style in ("oval", "notched_oval"):
        cv2.ellipse(image, (round((x0+x1)/2), round((y0+y1)/2)), (round(bw/2), round(bh/2)),
                    0, 0, 360, float(tone), -1, cv2.LINE_AA)
    elif style == "waist":
        outline = np.float32([[.13, .02], [.87, .02], [.91, .10], [.86, .42],
                              [.96, .74], [.97, .86], [.89, .95], [.72, .99],
                              [.28, .99], [.11, .95], [.03, .86], [.04, .74],
                              [.14, .42], [.09, .10]])
        cv2.fillPoly(image, [np.rint(outline * (bw, bh) + (x0, y0)).astype(np.int32)],
                     float(tone), cv2.LINE_AA)
    elif style == "shoulder":
        _round(image, (x0, y0 + .13 * bh, x1, y1), radius, tone)
        outline = np.float32([[.02, .35], [.13, .20], [.38, .04], [.42, 0],
                              [.58, 0], [.62, .04], [.87, .20], [.98, .35]])
        cv2.fillConvexPoly(image, np.rint(outline * (bw, bh) + (x0, y0)).astype(np.int32),
                           float(tone), cv2.LINE_AA)
    else:
        _round(image, box, radius, tone)


def _camera_frame(panel_shape, body, frame_rng):
    """Fit the casing into a portrait or landscape phone frame without stretching it."""
    frame_w, frame_h = frame_rng.choice(((3, 4), (3, 4), (4, 3)))
    x0, y0, x1, y1 = body
    panel_h, panel_w = panel_shape
    left = math.floor(min(0, x0))
    top = math.floor(min(0, y0))
    right = math.ceil(max(panel_w, x1))
    bottom = math.ceil(max(panel_h, y1))
    content_w, content_h = right - left, bottom - top
    occupancy = frame_rng.uniform(.60, .86)
    units = math.ceil(max(content_w / frame_w, content_h / frame_h) / occupancy)
    w, h = units * frame_w, units * frame_h
    ox = round((w - content_w) * frame_rng.uniform(.32, .68)) - left
    oy = round((h - content_h) * frame_rng.uniform(.32, .68)) - top
    return w, h, ox, oy


def compose_profile_meter(panel, glyph, glass, rng, pid, *, frame_rng=None):
    """Place a fixed casing around the LCD and return the original panel offset."""
    spec = CASINGS[pid]
    gx0, gy0, gx1, gy1 = map(round, glass)
    screen_width, screen_height = gx1 - gx0, gy1 - gy0
    lx, ly, rx, ry = spec.lcd
    body_w = screen_width / (rx - lx)
    body_h = screen_height / (ry - ly)
    x0, y0 = gx0 - lx * body_w, gy0 - ly * body_h
    x1, y1 = x0 + body_w, y0 + body_h
    aspect = rng.choice((.75, .75, 4 / 3))
    # Leave room for the device and its strip within a camera-shaped frame.
    occupancy = rng.uniform(.64, .86)
    h = math.ceil(max(body_h * 1.18, body_w * 1.18 / aspect) / occupancy)
    w = round(h * aspect)
    ox = round((w - body_w) * rng.uniform(.36, .64) - x0)
    oy = round((h - body_h) * rng.uniform(.36, .61) - y0)
    # The caller also translates whole-panel label and stroke coordinates by this offset.
    ox, oy = max(0, ox), max(0, oy)
    h, w = max(h, oy + panel.shape[0]), max(w, ox + panel.shape[1])
    if frame_rng is not None:
        # Leave the legacy draws above in place so the casing and lighting use
        # the same RNG state in a paired render with a different camera frame.
        w, h, ox, oy = _camera_frame(panel.shape, (x0, y0, x1, y1), frame_rng)
    x0, x1, y0, y1 = x0 + ox, x1 + ox, y0 + oy, y1 + oy
    scale = min(body_w, body_h)
    rim = max(2, round(scale * .025))
    radius = scale * spec.radius
    mask = np.zeros((h, w), np.uint8)
    plane = np.zeros((h, w), np.float32)
    box = (x0, y0, x1, y1)
    performa_keypad = frame_rng is not None and pid == "performa_silver"
    style = "rounded" if performa_keypad else spec.style
    _shell(mask, box, radius, style, 255)
    _shell(plane, box, radius, style, spec.edge)
    _shell(plane, (x0+rim, y0+rim, x1-rim, y1-rim), radius-rim, style, spec.face)
    angle = rng.uniform(.18, 1.37)
    light = (math.cos(angle), math.sin(angle))
    x, y = _grid(h, w)
    if frame_rng is None:
        plane += 27 * (1 - x * light[0] - y * light[1])
    else:
        # Shade in casing coordinates, so reframing the phone does not move
        # the highlight on the meter. The glass and controls are layered later.
        u = (x * (w - 1) - x0) / body_w - .5
        v = (y * (h - 1) - y0) / body_h - .5
        across = u * light[0] + v * light[1]
        highlight = np.exp(-.5 * ((across + .26) / .19) ** 2)
        plane += (33 if performa_keypad else 15) * highlight - 20 * across
    if spec.style == "black_face":
        _round(plane, (x0+.07*body_w, y0+.035*body_h, x1-.07*body_w, y1-.10*body_h),
               radius * .80, 24)
    elif spec.style == "shoulder":
        _round(plane, (x0+.08*body_w, y0+.13*body_h, x1-.08*body_w, y1-.07*body_h),
               radius * .72, 144)
    elif spec.style == "lower_recess":
        cx, cy = round((x0+x1)/2), round(y0 + .86*body_h)
        cv2.ellipse(plane, (cx, cy), (round(.22*body_w), round(.105*body_h)), 0, 0, 360, 21, -1)
    elif spec.style == "notched_oval":
        center = (round((x0+x1)/2), round(y0))
        cv2.circle(mask, center, max(3, round(body_w*.10)), 0, -1, cv2.LINE_AA)

    ix0, iy0, ix1, iy1 = gx0 + ox, gy0 + oy, gx1 + ox, gy1 + oy
    # The display, the meter case, and button faces are distinct materials.
    display_right = round(x0 + .94 * body_w) if pid == "accuchek_instant" else ix1 + rim
    _round(plane, (ix0-rim, iy0-rim, display_right, iy1+rim), rim * 1.8, 20)
    lcd, opacity = _lcd_light(panel, glass, rng, light=light if frame_rng is not None else None)
    plane[iy0:iy1, ix0:ix1] = lcd[gy0:gy1, gx0:gx1]
    mask[iy0:iy1, ix0:ix1] = 255
    if pid == "accuchek_instant":
        dot_x = round(x0 + .86 * body_w)
        for index, tone in enumerate((88, 101, 119, 131, 143, 132, 96, 82, 71)):
            dot_y = round(iy0 + screen_height * (.09 + .103 * index))
            cv2.circle(plane, (dot_x, dot_y), max(2, round(scale * .021)), tone, -1, cv2.LINE_AA)
        for at in (.25, .37):
            edge_y = y0 + at * body_h
            _round(plane, (x1-rim, edge_y, x1, edge_y+.06*body_h), rim * .38, 86)
    if pid == "onetouch_ultramini":
        for index, name in enumerate(spec.controls):
            _control(plane, (x0 + .88 * body_w, y0 + (.34 + .27 * index) * body_h),
                     (.047 * body_w, .095 * body_h), name, False)
    elif performa_keypad:
        # The two arrows sit in one dark recess below the Performa LCD.
        # The recess remains on the casing and never enters the glass label.
        kx0, kx1 = x0 + .19 * body_w, x0 + .81 * body_w
        ky0, ky1 = y0 + .72 * body_h, y0 + .88 * body_h
        _round(plane, (kx0, ky0, kx1, ky1), scale * .075, 28)
        _round(plane, (kx0 + rim, ky0 + rim, kx1 - rim, ky1 - rim),
               scale * .055, 35)
        mid_x, mid_y = (kx0 + kx1) / 2, (ky0 + ky1) / 2
        cv2.line(plane, (round(mid_x), round(ky0 + rim)),
                 (round(mid_x), round(ky1 - rim)), 54, max(1, rim // 3), cv2.LINE_AA)
        for index, name in enumerate(spec.controls):
            x = kx0 + (index + .5) * (kx1 - kx0) / len(spec.controls)
            _symbol(plane, name, x, mid_y, .059 * scale, 168, 1)
    elif spec.controls:
        positions = {1: (.50,), 2: (.34, .66), 3: (.27, .50, .73)}
        for index, name in enumerate(spec.controls):
            if pid in ("sd_codefree", "gluneo_plus") and name in ("left", "right", "up", "down"):
                name = f"chevron-{name}"
            x = x0 + positions[len(spec.controls)][index] * body_w
            center_drop = .042 if pid == "acura_plus" and name == "power" else 0.0
            _control(plane, (x, y0 + (spec.controls_y + center_drop) * body_h),
                     (.093 * body_w, .055 * body_h), name, spec.light_controls,
                     force_round=pid in ("acura_plus", "accuchek_active"))
    text_y = {"sd_codefree": .88, "dorucos_premium": .64, "green_doctor": .20}.get(pid, .10)
    ink = 76 if pid == "accuchek_instant" else 172
    for index, line in enumerate(spec.bezel_lines):
        _printed_text(plane, line, (x0 + body_w / 2, y0 + (text_y + index * .044) * body_h),
                      scale * (.068 if index == 0 else .057), ink)
    strip = spec.strip_edge is not None and rng.random() < .50
    if spec.strip_edge is not None:
        port_box = (x0, y0 + body_w*.10, x1, y1) if spec.style == "notched_oval" else box
        _draw_port_and_strip(plane, mask, port_box, spec.strip_edge, strip)
    glyph_out = np.zeros_like(mask)
    glyph_out[oy:oy+glyph.shape[0], ox:ox+glyph.shape[1]] = glyph
    meta = {"body": pid, "buttons": len(spec.controls), "light": light, "strip_edge": spec.strip_edge,
            "test_strip": strip, "lcd_reflection": round(opacity, 4), "body_profile": pid}
    if performa_keypad:
        meta["control_layout"] = "shared_recess"
    if frame_rng is not None:
        meta["lcd_border_rect"] = [ix0 - rim, iy0 - rim, ix1 + rim, iy1 + rim]
    if spec.style == "visible_bezel":
        meta["reference_scope"] = "display_and_visible_bezel"
    return np.clip(plane, 0, 255).astype(np.uint8), mask, glyph_out, (ox, oy), meta


def _draw_port_and_strip(plane, mask, box, edge, strip):
    x0, y0, x1, y1 = box
    size = min(x1 - x0, y1 - y0)
    lip, half = max(2, round(size * .022)), max(3, round(size * .065))
    if edge == "left":
        x, mid = round(x0), round((y0+y1)/2)
        opening = (x, mid-half, x+lip, mid+half)
        length = min(x, round((x1-x0)*.16))
        insert = (x-length, mid-half+1, x, mid+half-1)
        mark = ((x-length*2//3, mid-half+1), (x-length*2//3, mid+half-1))
    elif edge == "top":
        y, mid = round(y0), round((x0+x1)/2)
        opening = (mid-half, y, mid+half, y+lip)
        length = min(y, round((y1-y0)*.15))
        insert = (mid-half+1, y-length, mid+half-1, y)
        mark = ((mid-half+1, y-length*2//3), (mid+half-1, y-length*2//3))
    else:
        y, mid = round(y1), round((x0+x1)/2)
        opening = (mid-half, y-lip, mid+half, y)
        length = min(len(plane)-1-y, round((y1-y0)*.15))
        insert = (mid-half+1, y, mid+half-1, y+length)
        mark = ((mid-half+1, y+length*2//3), (mid+half-1, y+length*2//3))
    cv2.rectangle(plane, opening[:2], opening[2:], 15, -1)
    if strip and length > 0:
        cv2.rectangle(mask, insert[:2], insert[2:], 255, -1)
        cv2.rectangle(plane, insert[:2], insert[2:], 186, -1)
        cv2.line(plane, *mark, 75, lip, cv2.LINE_AA)
