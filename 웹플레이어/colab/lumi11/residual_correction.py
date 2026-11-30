"""Suppress signals left by partial dimming, within rechecked risk windows."""
from collections import deque

import cv2
import numpy as np

from .vdcoreps.config import (
    LABEL_DYNAMIC_PATTERN,
    LABEL_INTERSECTION,
    LABEL_LUM_EXTENDED,
    LABEL_LUM_FLASH,
    LABEL_RED_EXTENDED,
    LABEL_RED_FLASH,
    LABEL_SCENE_TRANSITION,
    LABEL_STATIC_PATTERN,
)

LABELS_BY_EFFECT = {
    "red_chroma": (LABEL_RED_FLASH, LABEL_RED_EXTENDED),
    "temporal": (LABEL_LUM_FLASH, LABEL_LUM_EXTENDED, LABEL_SCENE_TRANSITION, LABEL_INTERSECTION),
    "pattern": (LABEL_STATIC_PATTERN, LABEL_DYNAMIC_PATTERN),
}
EFFECT_COST = {"red_chroma": 0.35, "temporal": 1.0, "pattern": 1.4}

VALUES = np.arange(256, dtype=np.float32) / 255
LINEAR = np.where(VALUES <= .04045, VALUES / 12.92, ((VALUES + .055) / 1.055) ** 2.4)


def correction_profiles(checked, fps):
    """Build smooth corrections around all residual runs, including frame-only detections."""
    profiles = {}
    for effect, labels in LABELS_BY_EFFECT.items():
        active = np.zeros(checked.total_frames, dtype=bool)
        for label in labels:
            active |= checked.frame_masks[label]
        for interval in checked.intervals:
            if interval.label in labels:
                active[interval.start_frame:interval.end_frame + 1] = True
        if not active.any():
            continue

        support, fade = (.85, .40) if effect == "red_chroma" else (.55, .30)
        profile = np.zeros(checked.total_frames, dtype=np.float32)
        edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
        for start, stop in zip(edges[::2], edges[1::2]):
            left = max(0, start - int(np.ceil(support * fps)))
            right = min(len(active), stop + int(np.ceil(support * fps)))
            time = np.arange(left, right) / fps
            progress = np.minimum(time - start / fps + support, stop / fps + support - time)
            ramp = np.clip(progress / fade, 0, 1)
            np.maximum(profile[left:right], ramp * ramp * (3 - 2 * ramp), out=profile[left:right])
        profiles[effect] = profile
    return profiles


def correction_cost(profiles):
    return sum(EFFECT_COST[effect] * float(profile.mean()) for effect, profile in profiles.items())


def neutralize_red(frame, amount, strong):
    """Reduce saturated red in linear light while retaining per-pixel luminance."""
    pixels = LINEAR[frame]
    red = pixels[..., 2]
    ratio = red / np.maximum(pixels.sum(axis=2), 1e-8)
    low, high = (.48, .70) if strong else (.58, .76)
    weight = (np.clip((ratio - low) / (high - low), 0, 1) * amount)[..., None]
    y = pixels @ np.array([.0722, .7152, .2126], dtype=np.float32)
    corrected = pixels + (y[..., None] - pixels) * weight
    encoded = np.where(corrected <= .0031308, corrected * 12.92,
                       1.055 * corrected ** (1 / 2.4) - .055)
    return np.rint(np.clip(encoded, 0, 1) * 255).astype(np.uint8)


def preview_size(width, height, limit):
    scale = min(1, limit / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def soften_pattern(frame, amount, strong):
    # Area downsampling removes the repeating structure before smooth reconstruction.
    height, width = frame.shape[:2]
    small = cv2.resize(frame, preview_size(width, height, 14 if strong else 40),
                       interpolation=cv2.INTER_AREA)
    low_pass = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(frame, 1 - amount, low_pass, amount, 0)


def temporal_frames(cap, lookahead, count, profile, fps, width, height, strong):
    """Stream frames with a bounded centered temporal average for flashing windows."""
    if profile is None:
        for _ in range(count):
            yield read_frame(cap)
        return

    radius = min(24, max(1, round(fps * (.52 if strong else .24))))
    size = preview_size(width, height, 420)
    total = np.zeros((size[1], size[0], 3), dtype=np.float32)
    thumbnails = deque()
    first = next_index = 0
    for index in range(count):
        left, right = max(0, index - radius), min(count, index + radius + 1)
        while first < left:
            total -= thumbnails.popleft()
            first += 1
        while next_index < right:
            thumbnail = cv2.resize(read_frame(lookahead), size, interpolation=cv2.INTER_AREA)
            thumbnails.append(thumbnail)
            total += thumbnail
            next_index += 1
        frame = read_frame(cap)
        if amount := float(profile[index]) * (.98 if strong else .78):
            mean = cv2.resize(total / len(thumbnails), (width, height), interpolation=cv2.INTER_LINEAR)
            frame = cv2.addWeighted(frame, 1 - amount, mean, amount, 0, dtype=cv2.CV_8U)
        yield frame


def read_frame(cap):
    ok, frame = cap.read()
    if not ok:
        raise ValueError("추가 보정 중 후보 영상의 프레임을 읽을 수 없습니다.")
    return frame


def render_residual(source, count, fps, profiles, write_frame, *, strong):
    cap = cv2.VideoCapture(str(source))
    temporal = profiles.get("temporal")
    lookahead = cv2.VideoCapture(str(source)) if temporal is not None else None
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not width or not height:
            raise ValueError("추가 보정할 후보 영상의 크기를 확인할 수 없습니다.")
        red, pattern = profiles.get("red_chroma"), profiles.get("pattern")
        frames = temporal_frames(cap, lookahead, count, temporal, fps, width, height, strong)
        for index, frame in enumerate(frames):
            if pattern is not None and pattern[index] > 0:
                frame = soften_pattern(frame, float(pattern[index]) * (.995 if strong else .80), strong)
            if red is not None and red[index] > 0:
                frame = neutralize_red(frame, float(red[index]) * (.98 if strong else .85), strong)
            write_frame(frame)
    finally:
        cap.release()
        if lookahead is not None:
            lookahead.release()
