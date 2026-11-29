"""Procedural whole-meter scenes with no pixels sourced from real photos."""

import math

import cv2
import numpy as np

from device_scene import rounded_rect


def _grid(height, width):
    y, x = np.ogrid[:height, :width]
    return x.astype(np.float32) / max(width - 1, 1), y.astype(np.float32) / max(height - 1, 1)


def _round(canvas, box, radius, value):
    rounded_rect(canvas, tuple(round(v) for v in box), radius, float(value))


def _lcd_light(image, glass, rng):
    x0, y0, x1, y1 = map(round, glass)
    height, width = image.shape
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if x1 <= x0 or y1 <= y0:
        return image, 0.0
    out = image.copy()
    lcd = image[y0:y1, x0:x1].astype(np.float32)
    x, y = _grid(*lcd.shape)
    angle = rng.uniform(-math.pi, math.pi)
    distance = (x - .5) * math.cos(angle) + (y - .5) * math.sin(angle)
    opacity = rng.uniform(.10, .33)
    reflection = opacity * np.exp(-((distance - rng.uniform(-.28, .28)) / rng.uniform(.26, .57)) ** 2)
    shade = np.clip(.88 + rng.uniform(-.25, .22) * distance, .65, 1.10)
    ambient = rng.uniform(99, 173)
    transformed = lcd * shade * (1 - reflection) + ambient * reflection
    # Feather at the geometric glass boundary rather than drawing a new edge over it.
    feather = np.clip(np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y)) * 58, 0, 1)
    out[y0:y1, x0:x1] = np.clip(lcd + (transformed - lcd) * feather, 0, 255).astype(np.uint8)
    return out, opacity


def _buttons(face, area, count, horizontal, rng, light, tone):
    x0, y0, x1, y1 = area
    for index in range(count):
        position = (index + .5) / count
        cx = x0 + (x1 - x0) * (position if horizontal else .5)
        cy = y0 + (y1 - y0) * (.5 if horizontal else position)
        pitch = (x1 - x0 if horizontal else y1 - y0) / count
        rx = int(max(3, min((x1 - x0) * .27, pitch * .32)))
        ry = int(max(3, min((y1 - y0) * .27, pitch * .32, rx * .83)))
        shadow = max(2, round(min(rx, ry) * .18))
        button = float(np.clip(tone + rng.uniform(17, 115), 28, 235))
        oval = (index == count // 2 and count == 3) or rng.random() < .35
        for delta, value in ((shadow, button * .48), (0, button), (-shadow, button + 10)):
            dx, dy = light[0] * delta, light[1] * delta
            if oval:
                cv2.ellipse(face, (round(cx + dx), round(cy + dy)), (rx, ry), 0, 0, 360, value, -1)
            else:
                _round(face, (cx - rx + dx, cy - ry + dy, cx + rx + dx, cy + ry + dy), ry * .4, value)
        scale = max(.32, min(rx, ry) / 27)
        ink = 38 if button > 125 else min(222, button + 110)
        center = (round(cx), round(cy))
        thickness = max(1, round(scale * 1.5))
        if count == 3 and index == 1:
            radius = max(2, round(min(rx, ry) * .36))
            cv2.ellipse(face, center, (radius, radius), 0, -54, 234, ink, thickness, cv2.LINE_AA)
            cv2.line(face, (center[0], center[1] - radius - 1), (center[0], center[1]), ink, thickness, cv2.LINE_AA)
        else:
            labels = ("<", "", ">") if count == 3 else ("M", "S")
            label = labels[index]
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            cv2.putText(face, label, (round(cx - tw / 2), round(cy + th / 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, ink, thickness, cv2.LINE_AA)


def compose_photo_meter(panel, coverage, glyph, glass, rng, tone):
    """Render the casing in LCD-plane coordinates, preserving the panel offset."""
    h, w = panel.shape
    family = rng.choice(("compact", "rounded", "side_controls")) if w > h else rng.choice(("compact", "rounded"))
    side_controls = family == "side_controls"
    left = round(w * rng.uniform(.12, .25))
    right = round(w * (rng.uniform(.36, .63) if side_controls else rng.uniform(.12, .25)))
    top = round(h * rng.uniform(.17, .34))
    bottom = round(h * (rng.uniform(.20, .38) if side_controls else rng.uniform(.57, 1.05)))
    height, width = h + top + bottom, w + left + right
    angle = rng.uniform(.18, 1.37)
    light = (math.cos(angle), math.sin(angle))
    scale = min(height, width)
    rim = max(4, round(scale * .020))
    radius = scale * (.34 if family == "rounded" else .14)
    mask = np.zeros((height, width), np.uint8)
    _round(mask, (1, 1, width - 2, height - 2), radius, 255)
    mask[top:top + h, left:left + w] = 255

    body = np.zeros(mask.shape, np.float32)
    base = float(np.clip(tone, 31, 171))
    _round(body, (1, 1, width - 2, height - 2), radius, base * .58)
    _round(body, (rim, rim, width - rim - 2, height - rim * 2 - 2), radius * .90, base + 12)
    _round(body, (rim * 2, rim * 2, width - rim * 2 - 2, height - rim * 3 - 2), radius * .80, base)
    x, y = _grid(height, width)
    body += 20 * (1 - x * light[0] - y * light[1]) + 6 * np.exp(-((x - .18) / .33) ** 2)
    count = rng.choice((1, 2, 3, 3))
    if side_controls:
        area = (left + w + rim, top, width - 2 * rim, top + h)
    else:
        area = (left, top + h + rim, left + w, height - 3 * rim)
    _buttons(body, area, count, not side_controls, rng, light, base)

    bezel = max(3, round(rim * 1.1))
    _round(body, (left - bezel, top - bezel, left + w + bezel, top + h + bezel),
           bezel * 2, base * .66)
    lcd, opacity = _lcd_light(panel, glass, rng)
    alpha = coverage.astype(np.float32) / 255
    patch = body[top:top + h, left:left + w]
    patch[:] += (lcd - patch) * alpha
    glyph_out = np.zeros_like(mask)
    glyph_out[top:top + h, left:left + w] = glyph

    aspect = rng.choice((.75, .75, .75, 4 / 3))
    occupancy = rng.uniform(.60, .87)
    frame_h = math.ceil(max(height, width / aspect) / occupancy)
    frame_w = round(frame_h * aspect)
    pad_x, pad_y = frame_w - width, frame_h - height
    before_x = round(pad_x * rng.uniform(.32, .68))
    before_y = round(pad_y * rng.uniform(.32, .68))
    padding = ((before_y, pad_y - before_y), (before_x, pad_x - before_x))
    body = np.pad(body, padding)
    mask = np.pad(mask, padding)
    glyph_out = np.pad(glyph_out, padding)
    strip = rng.random() < .43
    strip_edge = None
    if strip:
        # Wide meters have the port on the short edge, away from side controls.
        wide = width > height
        strip_edge = "left" if wide else "top"
        breadth, length = (height, width) if wide else (width, height)
        strip_w = max(6, round(breadth * rng.uniform(.075, .12)))
        strip_len = min(before_x if wide else before_y, round(length * rng.uniform(.10, .22)))
        along = round(breadth * rng.choice((.43, .50, .57)))
        half = strip_w // 2
        if wide:
            center = before_y + along
            tip = before_x - strip_len
            box = (tip, center - half, before_x + rim, center + half)
            mark = ((tip + strip_len // 3, box[1]), (tip + strip_len // 3, box[3]))
        else:
            center = before_x + along
            tip = before_y - strip_len
            box = (center - half, tip, center + half, before_y + rim)
            mark = ((box[0], tip + strip_len // 3), (box[2], tip + strip_len // 3))
        cv2.rectangle(mask, box[:2], box[2:], 255, -1)
        _round(body, box, strip_w * .16, rng.uniform(153, 207))
        cv2.line(body, *mark, 92, max(1, round(strip_w * .12)), cv2.LINE_AA)
    meta = {"body": family, "buttons": count, "light": light,
            "lcd_reflection": round(opacity, 4), "test_strip": strip, "strip_edge": strip_edge}
    return (np.clip(body, 0, 255).astype(np.uint8), mask, glyph_out,
            (left + before_x, top + before_y), meta)


def _surface(shape, rng, light):
    height, width = shape
    x, y = _grid(height, width)
    angle = rng.uniform(-.90, .90)
    u = x * math.cos(angle) + y * math.sin(angle)
    v = -x * math.sin(angle) + y * math.cos(angle)
    material = rng.choice(("paper", "laminate", "woven_check"))
    base = rng.uniform(126, 205)
    fine = np.random.default_rng(rng.getrandbits(64)).normal(0, 1.8, shape).astype(np.float32)
    field = base + 23 * (1 - x * light[0] - y * light[1]) + fine
    if material == "woven_check":
        repeat = rng.uniform(3.0, 7.0)
        fold = np.sin(2 * math.pi * (v * 1.9 + u * .5))
        warp = np.cos((u * repeat + rng.random() + .062 * fold) * 2 * math.pi)
        weft = np.cos((v * repeat + rng.random() + .035 * fold) * 2 * math.pi)
        field -= np.clip((-.42 - warp) * 12, 0, 21) + np.clip((-.54 - weft) * 13, 0, 18)
        field += np.clip((warp - .91) * 163, 0, 14) + np.clip((weft - .91) * 138, 0, 12)
        field += fold * 7
        field += 3 * np.sin(2 * math.pi * u * 170) + 2 * np.sin(2 * math.pi * v * 135)
    elif material == "laminate":
        field += 11 * np.sin(2 * math.pi * (u * 13 + .10 * np.sin(v * 17)))
        field += 7 * np.sin(2 * math.pi * (u * 37 + .23 * np.sin(v * 12)))
    else:
        field += 7 * np.sin(2 * math.pi * (v * 1.8 + .3 * u))
    return np.clip(field, 0, 255).astype(np.float32), material


def composite_scene(foreground, cover, rng, meta):
    """Composite camera-space surface, props, and contact shadow."""
    height, width = cover.shape
    scale = min(height, width)
    under, material = _surface(cover.shape, rng, meta["light"])
    dx, dy = meta["light"]
    prop = rng.choice(("none", "paper_edge", "supply_case"))
    if prop != "none":
        # Place the prop in the less occupied side. The meter always stays in front.
        left_clear = cover[:, :width // 2].sum() < cover[:, width // 2:].sum()
        cx = width * (.14 if left_clear else .86)
        cy = height * rng.uniform(.17, .80)
        pw, ph = width * rng.uniform(.21, .45), height * rng.uniform(.15, .34)
        angle = rng.uniform(-33, 33)
        if prop == "supply_case":
            # Unlike a sheet of paper entering from an edge, a case can be
            # completely in the frame beside a meter photographed at a distance.
            slots = [(width * x, height * y)
                     for x, y in ((.27, .25), (.73, .25), (.27, .69), (.73, .69))]
            rng.shuffle(slots)
            pw, ph = min(pw, width * .30), min(ph, height * .24)
            def covered(center):
                x, y = center
                return cover[max(0, round(y - ph)):round(y + ph),
                             max(0, round(x - pw)):round(x + pw)].sum()
            cx, cy = min(slots, key=covered)
        corners = cv2.boxPoints(((cx, cy), (pw, ph), angle)).round().astype(np.int32)
        shadow_mask = np.zeros_like(cover)
        shift = np.array((dx * scale * .018, dy * scale * .018)).round().astype(np.int32)
        cv2.fillConvexPoly(shadow_mask, corners + shift, 255, cv2.LINE_AA)
        under -= cv2.GaussianBlur(shadow_mask, (0, 0), max(1, scale * .012)).astype(np.float32) * .12
        cv2.fillConvexPoly(under, corners, rng.uniform(176, 228), cv2.LINE_AA)
        if prop == "supply_case":
            # Draw the attached lid, inner wall, and a small supplies carton in
            # the same local frame so they stay aligned with the case.
            near = (corners[0] + corners[3]) * .5
            hinge = (corners[1] + corners[2]) * .5
            away = (hinge - near) * .54
            lid = np.array([corners[1], corners[1] + away,
                            corners[2] + away, corners[2]]).round().astype(np.int32)
            cv2.fillConvexPoly(under, lid, 190, cv2.LINE_AA)
            cv2.polylines(under, [lid], True, 216, max(1, round(scale * .010)), cv2.LINE_AA)
            inside = ((corners - (cx, cy)) * .77 + (cx, cy)).round().astype(np.int32)
            cv2.fillConvexPoly(under, inside, rng.uniform(112, 159), cv2.LINE_AA)
            cv2.polylines(under, [inside], True, 185, max(1, round(scale * .006)), cv2.LINE_AA)
            carton = ((corners - (cx, cy)) * .31 + (cx, cy) + away * .15).round().astype(np.int32)
            cv2.fillConvexPoly(under, carton, 199, cv2.LINE_AA)
            edge = (carton[0] + carton[3]) // 2
            opposite = (carton[1] + carton[2]) // 2
            cv2.line(under, tuple(edge), tuple(opposite), 146, max(1, round(scale * .012)), cv2.LINE_AA)
        else:
            for fraction in (.24, .36, .47):
                start = corners[1] + (corners[0] - corners[1]) * fraction
                end = corners[2] + (corners[3] - corners[2]) * fraction
                start, end = start * .86 + end * .14, end * .82 + start * .18
                cv2.line(under, tuple(start.astype(int)), tuple(end.astype(int)), 153,
                         max(1, round(scale * .004)), cv2.LINE_AA)
    shift = np.float32([[1, 0, dx * scale * .025], [0, 1, dy * scale * .025]])
    soft = cv2.warpAffine(cover, shift, (width, height))
    offset_shadow = cv2.GaussianBlur(soft, (0, 0), max(1, scale * .019)).astype(np.float32)
    contact_shadow = cv2.GaussianBlur(cover, (0, 0), max(1, scale * .004)).astype(np.float32)
    shaded = under * (1 - (offset_shadow * .21 + contact_shadow * .18) / 255)
    alpha = cover.astype(np.float32) / 255
    sigma = rng.uniform(.24, .91)
    noise = np.random.default_rng(rng.getrandbits(64)).normal(0, rng.uniform(.4, 1.65), cover.shape)
    neg = np.clip(cv2.GaussianBlur(under, (0, 0), sigma) + noise, 0, 255).astype(np.uint8)
    full = foreground + shaded * (1 - alpha)
    scene = np.clip(cv2.GaussianBlur(full, (0, 0), sigma) + noise, 0, 255).astype(np.uint8)
    return scene, neg, {**meta, "surface": material, "prop": prop}
