"""Local temporal exposure from a bounded look-ahead, never from blended video."""
from collections import deque

import cv2
import numpy as np


def ramp(active, fps, hold, fade):
    """Smoothly extend the detected spans in both directions."""
    if not np.any(active):
        return np.zeros(len(active), np.float32)
    ids = np.arange(len(active))
    left = np.maximum.accumulate(np.where(active, ids, -len(ids)-10000))
    right = np.minimum.accumulate(np.where(active, ids, len(ids)+10000)[::-1])[::-1]
    distance = np.minimum(ids-left, right-ids) / fps
    z = np.clip((fade+hold-distance)/fade, 0, 1)
    return (z*z*(3-2*z)).astype(np.float32)


def coverage(source, flags, fps, size):
    """Estimate flickering cells in a sliding window at 96 px width."""
    if not np.any(flags):
        yield from (None for _ in flags)
        return
    radius = max(2, round(fps*.34))
    window = np.lib.stride_tricks.sliding_window_view(np.pad(flags, radius), 2*radius+1)
    profile = np.clip((radius-np.abs(np.arange(-radius, radius+1)))/(.72*radius), 0, 1)
    levels = (window * profile).max(1)
    w, h = size
    preview = (96, max(1, round(96*h/w)))
    cap = cv2.VideoCapture(str(source))
    samples = deque()
    left = end = 0
    try:
        for i, level in enumerate(levels):
            while left < i-radius:
                samples.popleft()
                left += 1
            while end < min(len(flags), i+radius+1):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("감광 구간의 원본 프레임을 읽지 못했습니다.")
                thumb = cv2.resize(frame, preview, interpolation=cv2.INTER_AREA)
                samples.append(cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY))
                end += 1
            if not level:
                yield None
                continue
            win = np.stack(samples)
            delta = np.diff(win.astype(np.int16), axis=0)
            cycles = np.minimum((delta>12).sum(0), (delta < -12).sum(0))
            span = win.max(0).astype(np.float32) - win.min(0)
            dynamic = np.clip((span-22)/48, 0, 1) * np.minimum(cycles*.65, 1)
            field = cv2.dilate(dynamic.astype(np.float32), np.ones((5, 5), np.uint8))
            yield cv2.GaussianBlur(field, (7, 7), 1.3) * float(level)
    finally:
        cap.release()
