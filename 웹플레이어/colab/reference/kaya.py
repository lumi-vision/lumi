"""Kaya et al. general, red and mixed flash reference processing."""
from collections import deque
import math
import re

import cv2
import numpy as np

from .kaya_area import area_averages_max


SRGB = np.arange(256) / 255.
LINEAR = np.where(SRGB > .03928, ((SRGB + .055) / 1.055) ** 2.4, SRGB / 12.92)


class Kaya:
    def __init__(self, fps):
        self.previous = None
        self.events = [deque(maxlen=max(1, int(fps) - 1)) for _ in range(2)]

    def count(self, history, change, condition, threshold):
        up, down = (area_averages_max(condition & (sign * change >= threshold),
                                      (1/3, 1/3), .25) for sign in (1, -1))
        history.append("X" if up and down else "1" if up else "2" if down else "")
        return len(re.sub(r"1+|2+", lambda m: m[0][0], "".join(history))) / 2

    def frame(self, bgr):
        # The authors' 1024x768 virtual monitor is analyzed at 1/10 scale.
        h, w = bgr.shape[:2]
        if w * 76 >= h * 102:
            size = (102, max(1, int(h / w * 102)))
        else:
            size = (max(1, int(w / h * 76)), 76)
        small = np.zeros((76, 102, 3), dtype=np.uint8)
        x, y = (102 - size[0]) // 2, (76 - size[1]) // 2
        small[y:y+size[1], x:x+size[0]] = cv2.resize(bgr, size)
        b, g, r = cv2.split(LINEAR[small])
        lum = .2126*r + .7152*g + .0722*b
        saturation = 320 * np.maximum(r-g-b, 0)
        total = r + g + b
        ratio = np.divide(r, total, out=np.zeros_like(r), where=total > 0)
        prior = self.previous
        self.previous = lum, saturation, ratio
        if prior is None:
            return 0., 0.
        return (self.count(self.events[0], lum-prior[0], np.minimum(lum, prior[0]) <= .8, .1),
                self.count(self.events[1], saturation-prior[1], np.maximum(ratio, prior[2]) >= .8, 20))


def coefficients(brightness, redness):
    # A channel whose mean is zero is already black; leave it unchanged.
    brightness_factor = .8999 - .108 * math.log(brightness) if brightness > 0 else 1.
    red_factor = 1.0505 - .142 * math.log(redness) if redness > 0 else 1.
    return brightness_factor, red_factor


def correct(frame, window, kind, factors):
    brightness, red = factors
    if kind in ("general", "both"):
        frame = np.mean(window, axis=0, dtype=np.float32).astype(np.uint8)
    else:
        frame = frame.copy()
    if kind in ("red", "both"):
        frame[:, :, 2] = np.clip(frame[:, :, 2] * red, 0, 255).astype(np.uint8)
    if kind in ("general", "both"):
        frame = np.clip(frame * brightness, 0, 255).astype(np.uint8)
    return frame
