"""Certify the independent construction of the v2 digit-slot layout."""
import cv2
import numpy as np

from controlled_reference_check import BITS, digest, pixel_crop_box, regions


def certify(plan, image, crop, box):
    if plan["recipe"] != "controlled_reference_v2" or plan["thickness"] != 14:
        raise ValueError("unsupported v2 recipe")
    value = plan["value"]
    if value not in {str(number) for number in range(30, 600)}:
        raise ValueError("unsupported v2 value")
    slots = [[406 - (len(value) * 80 + (len(value) - 1) * 25) + 105 * j, 235, 80, 150]
             for j in range(len(value))]
    if slots != plan["slots"]:
        raise ValueError("slot plan differs from the declared geometry")
    palette = {"dark_on_light": (255, 0), "light_on_dark": (0, 255)}
    if plan["polarity"] not in palette:
        raise ValueError("unsupported v2 polarity")
    bg, ink = palette[plan["polarity"]]
    expected = np.full((896, 516), 230, np.uint8)
    expected[44:852, 36:480] = 170
    expected[152:503, 64:452] = 55
    expected[160:495, 72:444] = bg
    for cx in (142, 258, 374):
        expected[635:681, cx-30:cx+30] = 205
    for slot, char in zip(slots, value):
        for segment, on in zip("ABCDEFG", BITS[char]):
            if on == "1":
                sx0, sy0, sx1, sy1 = regions(slot, 14)[segment]
                expected[sy0:sy1, sx0:sx1] = ink
    if not np.array_equal(image, expected):
        raise ValueError("actual raster differs from the independently reconstructed v2 recipe")
    x0, y0, x1, y1 = pixel_crop_box(box, 516, 896)
    if not all(x0 <= x and y0 <= y and x+w <= x1 and y+h <= y1 for x, y, w, h in slots):
        raise ValueError("actual detector crop loses digit-field support")
    if not np.array_equal(crop, cv2.resize(expected[y0:y1, x0:x1], (144, 96))):
        raise ValueError("reader pixels are not the bound actual detector crop")
    witnesses = []
    for slot, char in zip(slots, value):
        observed = []
        counts = []
        for sx0, sy0, sx1, sy1 in regions(slot, 14).values():
            support = np.zeros_like(expected)
            support[sy0:sy1, sx0:sx1] = 255
            resized = cv2.resize(support[y0:y1, x0:x1], (144, 96))
            core = cv2.erode((resized == 255).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            if not core.any():
                raise ValueError("segment has no interior witness after actual resize")
            pixels = crop[core]
            if np.all(pixels == ink):
                observed.append("1")
            elif np.all(pixels == bg):
                observed.append("0")
            else:
                raise ValueError("segment core lost declared on/off separation")
            counts.append(int(core.sum()))
        bits = "".join(observed)
        if bits != BITS[char]:
            raise ValueError("observed segment bits differ from declared digit")
        alternatives = {}
        for other, other_bits in BITS.items():
            if other != char:
                # A pure core in an independently rendered, disjoint segment
                # changes ink/bkg under linear resampling when its bit flips.
                alternatives[other] = sum(n for a, b, n in zip(bits, other_bits, counts) if a != b)
                if alternatives[other] == 0:
                    raise ValueError("alternative digit loses all terminal witnesses")
        witnesses.append(dict(char=char, observed_bits=bits, independent_core_pixels=counts,
                              alternative_minimum_different_pixels=alternatives))
    tensor = (crop.astype(np.float32) / 255.0 - 0.5)[None, None]
    return dict(pixel_crop_box=[x0, y0, x1, y1], image_pixel_sha256=digest(image),
                crop_pixel_sha256=digest(crop), tensor_sha256=digest(tensor), digits=witnesses)
