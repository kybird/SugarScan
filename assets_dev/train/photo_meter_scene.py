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


def _lcd_light(image, glass, rng, *, light=None):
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
    dx, dy = light if light is not None else (math.cos(angle), math.sin(angle))
    distance = (x - .5) * dx + (y - .5) * dy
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


def composite_scene(foreground, cover, rng, meta, *, texture_rng=None):
    """Composite camera-space surface, props, and contact shadow."""
    height, width = cover.shape
    scale = min(height, width)
    under, material = _surface(cover.shape, rng, meta["light"])
    if texture_rng is not None:
        # Break up periodic weave and laminate bands with irregular structure
        # at two scales. Keep the same surface in the device-free sibling.
        coarse = texture_rng.normal(0, 1, (11, 15)).astype(np.float32)
        field = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
        grain = texture_rng.normal(0, 1, (86, 113)).astype(np.float32)
        if material == "laminate":
            grain = cv2.GaussianBlur(grain, (0, 0), sigmaX=.6, sigmaY=3)
        fine = cv2.resize(grain, (width, height), interpolation=cv2.INTER_LINEAR)
        baseline = cv2.GaussianBlur(under, (0, 0), max(2, scale * .028))
        under = baseline + .28 * (under - baseline) + 1.8 * field + 2.4 * fine
        if material == "laminate":
            # A seam belongs to the background plane, not to the meter or its LCD.
            yy, xx = np.ogrid[:height, :width]
            seam_center = height * texture_rng.uniform(.12, .88)
            distance = yy - seam_center - (xx - width / 2) * texture_rng.uniform(-.3, .3)
            under -= 12 * np.exp(-.5 * (distance / max(.8, scale * .002)) ** 2)
        under = cv2.GaussianBlur(under, (0, 0), max(.7, scale * .0025))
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


def lcd_closeup_matrix(glass, width, height, rng, profile):
    """Reframe the capture around the glass, allowing the casing to exit the frame."""
    low, high = (.76, .90) if profile == "onetouch_ultramini" else (.58, .73)
    left, top = glass.min(axis=0)
    right, bottom = glass.max(axis=0)
    span = np.array([right - left, bottom - top], dtype=np.float64)
    frame = np.array([width - 1, height - 1], dtype=np.float64)
    if (span <= 0).any():
        return None
    zoom = min(rng.uniform(low, high) / float((span / frame).max()),
               float((frame * .93 / span).min()))
    if zoom <= 1:
        return None
    center = (glass.min(axis=0) + glass.max(axis=0)) / 2
    margin = (frame - span * zoom) / 2
    bias = rng.uniform(-.45, .45) if profile == "onetouch_ultramini" else rng.uniform(-.27, .27)
    shift = frame / 2 + margin * [bias, rng.uniform(-.35, .35)] - center * zoom
    return np.array([[zoom, 0, shift[0]], [0, zoom, shift[1]], [0, 0, 1]], dtype=np.float64)


def add_lcd_photo_reflection(image, glass, rng, profile, *, surroundings=None):
    """Reflect a broad light source on Performa and a curved edge sheen on UltraMini."""
    h, w = image.shape
    x0, y0 = np.maximum(np.floor(glass.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(glass.max(axis=0)).astype(int) + 1, [w, h])
    if x0 >= x1 or y0 >= y1:
        return image, None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    points = np.stack((xx, yy), axis=-1).reshape(1, -1, 2).astype(np.float32)
    transform = cv2.getPerspectiveTransform(glass, np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))
    u, v = cv2.perspectiveTransform(points, transform).reshape(*xx.shape, 2).transpose(2, 0, 1)
    inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    tilt = rng.uniform(-.19, .19)
    strength = rng.uniform(.10, .30)
    if profile == "onetouch_ultramini":
        style = "edge_sheen"
        edge = v if rng.random() < .5 else 1 - v
        distance = edge - (.055 + .14 * (u - .5) ** 2) - tilt * (u - .5)
        envelope = np.exp(-.5 * ((u - rng.uniform(.16, .84)) / .30) ** 2)
        light = strength * np.exp(-.5 * (distance / rng.uniform(.030, .075)) ** 2) * envelope
        reflected = np.zeros_like(light)
    else:
        side_window = rng.random() < .30
        style = "side_window" if side_window else "window_band"
        along, across = (v, u) if side_window else (u, v)
        center = rng.uniform(.29, .66)
        distance = across - center - tilt * (along - .5)
        width = rng.uniform(.073, .145)
        light = strength * np.exp(-.5 * (distance / width) ** 4)
        position = rng.uniform(.22, .78)
        extent = rng.uniform(.18, .38)
        light *= np.exp(-.5 * ((along - position) / extent) ** 4)
        if profile in ("accuchek_instant", "performa_nano"):
            # Preserve the dark field and lit digits seen on these displays.
            light *= .36
        reflected = rng.uniform(.08, .29) * np.exp(-.5 * ((distance - .30) / .19) ** 4)
        reflected *= np.exp(-.5 * ((along - rng.uniform(.24, .76)) / .35) ** 4)
        # A dim reflected object can interrupt the window across only part of
        # the glass. Its soft silhouette lowers contrast without painting over
        # the display with a scene-wide stripe.
        object_u = rng.uniform(.22, .78)
        object_v = rng.uniform(.44, .83)
        oblique = u - object_u + rng.uniform(-.45, .45) * (v - object_v)
        shape = (oblique / rng.uniform(.14, .30)) ** 2 + ((v - object_v) / .29) ** 2
        silhouette = np.clip((1.12 - shape) / .46, 0, 1)
        reflected = np.maximum(reflected, silhouette * rng.uniform(.12, .30))
        light *= 1 - .38 * silhouette
    projected = None
    if surroundings is not None:
        source_h, source_w = surroundings.shape
        ratio = float(np.linalg.norm(glass[1] - glass[0])
                      / max(1, np.linalg.norm(glass[3] - glass[0])))
        crop_w = rng.uniform(.28, .82) * min(source_w - 1, (source_h - 1) * ratio)
        crop_h = crop_w / ratio
        x = rng.uniform(0, source_w - 1 - crop_w)
        y = rng.uniform(0, source_h - 1 - crop_h)
        blurred = cv2.GaussianBlur(surroundings, (0, 0), max(1.0, crop_h * rng.uniform(.016, .038)))
        sample = cv2.remap(blurred, (x + (1 - u) * crop_w).astype(np.float32),
                           (y + v * crop_h).astype(np.float32), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)
        # Project the scene in linear light, with a spatially varying reflection
        # strength. Dark structures attenuate the display instead of brightening it.
        srgb_scene = sample.astype(np.float32) / 255
        projected = np.where(srgb_scene <= .04045, srgb_scene / 12.92,
                             ((srgb_scene + .055) / 1.055) ** 2.4)
        reflected = np.maximum(reflected, .15 * np.exp(-((u - .5) ** 2 + (v - .5) ** 2)))
        light *= .47
    active = inside & ((light > .002) | (reflected > .002))
    if not active.any():
        return image, None
    panel = image[y0:y1, x0:x1]
    srgb = panel[active].astype(np.float32) / 255
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    transmitted = linear * (1 - reflected[active])
    scene_light = 0 if projected is None else projected[active] * reflected[active]
    linear = np.clip(transmitted + scene_light + light[active], 0, 1)
    srgb = np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - .055)
    out = image.copy()
    output_panel = out[y0:y1, x0:x1]
    output_panel[active] = np.rint(srgb * 255).astype(np.uint8)
    return out, {"style": style, "projected_surroundings": projected is not None,
                 "changed_pixels": int(np.count_nonzero(output_panel != panel))}


def camera_grip(cover, glass, rng, light, *, wrap_side=False):
    """Lay a tapered, shaded fingertip over the visible side of the casing."""
    ys, xs = np.nonzero(cover > 127)
    if not xs.size:
        return None
    h, w = cover.shape
    top, bottom = int(ys.min()), int(ys.max())
    left, right = int(xs.min()), int(xs.max())
    radius = float(np.clip(min(right - left, bottom - top) * .115, 7, 35))
    y = int(round(top + (bottom - top) * rng.uniform(.49, .76)))
    row = np.flatnonzero(cover[y] > 127)
    if not row.size:
        return None
    on_left = rng.random() < .5
    if on_left and row[0] < radius and w - 1 - row[-1] >= radius:
        on_left = False
    elif not on_left and w - 1 - row[-1] < radius and row[0] >= radius:
        on_left = True
    direction = 1 if on_left else -1
    edge = float(row[0] if on_left else row[-1])
    tip = np.array([edge - direction * radius * .34, y], dtype=np.float32)
    reach = rng.uniform(1.5, 2.6) * radius
    bend = tip + np.array([-direction * reach, radius * .56])
    start = bend + np.array([-direction * max(3 * radius, edge if on_left else w - 1 - edge),
                             radius * rng.uniform(2.5, 5.0)])
    mask = np.zeros_like(cover)
    for t in np.linspace(0, 1, 54):
        point = (1 - t) ** 2 * start + 2 * t * (1 - t) * bend + t ** 2 * tip
        thickness = radius * (1 + 1.7 * (1 - t) ** 2 - .18 * t ** 4)
        cv2.circle(mask, tuple(np.rint(point).astype(int)), max(1, round(thickness)), 255, -1, cv2.LINE_AA)
    if wrap_side:
        # The palm follows the projected casing edge while the thumb meets it
        # from below. Keep the palm outside the glass even on a tight crop.
        center_y = top + .56 * (bottom - top)
        half_span = max(1, .43 * (bottom - top))
        inside_edge, outside_edge = [], []
        glass_edge = float(glass[:, 0].min() if on_left else glass[:, 0].max())
        for yy in np.linspace(max(top, center_y - half_span),
                              min(bottom, center_y + half_span), 48):
            iy = round(yy)
            pixels = np.flatnonzero(cover[iy] > 127)
            if not pixels.size:
                continue
            side_x = float(pixels[0] if on_left else pixels[-1])
            taper = math.sqrt(max(0, 1 - ((yy - center_y) / half_span) ** 2))
            inner = side_x + direction * radius * .28 * taper
            if glass[:, 1].min() <= yy <= glass[:, 1].max():
                inner = min(inner, glass_edge - 2) if on_left else max(inner, glass_edge + 2)
            inside_edge.append((inner, iy))
            outside_edge.append((inner - direction * radius * 2.4 * taper, iy))
        if len(inside_edge) >= 3:
            outline = np.rint(inside_edge + outside_edge[::-1]).astype(np.int32)
            cv2.fillPoly(mask, [outline], 255, cv2.LINE_AA)
    opaque = mask > 127
    if not np.any(opaque & (cover > 127)):
        return None
    alpha = cv2.GaussianBlur(mask, (0, 0), .72).astype(np.float32) / 255
    depth = cv2.distanceTransform(opaque.astype(np.uint8), cv2.DIST_L2, 3)
    body_tone = rng.uniform(112, 174)
    skin = body_tone + 26 * np.clip(depth / radius, 0, 1) ** .65
    skin += np.random.default_rng(rng.getrandbits(64)).normal(0, 1.3, cover.shape).astype(np.float32)
    # A small directional cast shadow plus a weaker, tight contact shadow.
    dx, dy = light
    transform = np.float32([[1, 0, dx * radius * .20], [0, 1, dy * radius * .20]])
    cast = cv2.warpAffine(alpha, transform, (w, h))
    shadow = (cv2.GaussianBlur(cast, (0, 0), max(1, radius * .32)) * .10
              + cv2.GaussianBlur(alpha, (0, 0), max(1, radius * .12)) * .05)
    if wrap_side:
        contact = cv2.GaussianBlur(alpha, (0, 0), max(1, radius * .15))
        shadow += contact * (cover.astype(np.float32) / 255) * .13
    lcd = np.zeros_like(cover)
    cv2.fillConvexPoly(lcd, np.rint(glass).astype(np.int32), 1)
    info = {"side": "left" if on_left else "right", "wrap_side": wrap_side,
            "body_pixels_covered": int(np.count_nonzero(opaque & (cover > 127))),
            "glass_pixels_covered": int(np.count_nonzero(opaque & (lcd > 0)))}
    return alpha, skin, shadow, info


def composite_grip(image, grip):
    alpha, skin, shadow, _ = grip
    return np.clip(image * (1 - shadow) * (1 - alpha) + skin * alpha, 0, 255).astype(np.uint8)
