"""R2 file correction using the live player's local luminance reference."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .residual_correction import LINEAR, neutralize_red, read_frame

# Same 20 x 12 field as the tab renderer. A file can use both sides of a flash.
GRID = (20, 12)
WINDOW_SEC = 0.32
LUMA_BGR = np.array([[0.0722, 0.7152, 0.2126]], np.float32)
_LEVELS = np.linspace(0, 1, 4096, dtype=np.float32)
_SRGB = np.rint(255 * np.where(
    _LEVELS <= 0.0031308, 12.92 * _LEVELS, 1.055 * _LEVELS ** (1 / 2.4) - 0.055
)).astype(np.uint8)


def measure(source, analysis, on_frame, clock):
    """Keep only tile statistics, never a buffer of full-size video frames."""
    n = analysis.total_frames
    shape = (n, GRID[1], GRID[0])
    energy = np.zeros(shape, np.float32)
    span = np.zeros_like(energy)
    coverage = np.zeros_like(energy)
    packed = analysis.packed_hazards.confirmed_core_packed
    # Only fields with nonempty masks use tile statistics. Include every
    # neighbouring frame in their exact time windows, including VFR input.
    active = np.any(packed, axis=(1, 2))
    centers = clock[:-1] + 0.5 * np.diff(clock)
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    needed = np.zeros(n, dtype=bool)
    for first, stop in zip(edges[::2], edges[1::2]):
        lo, hi = np.searchsorted(centers, [centers[first] - WINDOW_SEC, centers[stop - 1] + WINDOW_SEC])
        needed[lo:hi] = True
    last = int(np.flatnonzero(needed)[-1]) if needed.any() else -1
    cap = cv2.VideoCapture(str(source))
    try:
        for i in range(last + 1):
            if not needed[i]:
                # Preserve decoder position without converting unused frames to BGR.
                if not cap.grab():
                    raise ValueError("밝기 측정 중 영상을 끝까지 읽지 못했습니다.")
                if on_frame:
                    on_frame(i + 1)
                continue
            frame = read_frame(cap)
            # Linearize before reducing resolution to retain bright, narrow stripes.
            y = cv2.transform(cv2.LUT(frame, LINEAR), LUMA_BGR)
            energy[i] = cv2.resize(y, GRID, interpolation=cv2.INTER_AREA)
            # Use a fixed number of samples per tile at every source resolution.
            sample = cv2.resize(y, (GRID[0] * 16, GRID[1] * 16), interpolation=cv2.INTER_NEAREST)
            span[i] = np.ptp(sample.reshape(GRID[1], 16, GRID[0], 16), axis=(1, 3))
            if active[i]:
                mask = np.unpackbits(packed[i], axis=-1)[:, :analysis.analysis_width]
                coverage[i] = cv2.resize(mask.astype(np.float32), GRID, interpolation=cv2.INTER_AREA)
            if on_frame:
                on_frame(i + 1)
    finally:
        cap.release()
    if on_frame and last + 1 < n:
        on_frame(n)
    return energy, span, coverage


def fields(stats, clock, profiles, strong=False):
    """Yield local targets and reductions with duration weighting for VFR."""
    energy, span, coverage = stats
    duration = np.diff(clock)
    centers = clock[:-1] + 0.5 * duration
    temporal = profiles.get("temporal")
    pattern = profiles.get("pattern")
    for i, t in enumerate(centers):
        amount = max(temporal[i] if temporal is not None else 0,
                     pattern[i] if pattern is not None else 0)
        if not amount or not coverage[i].any():
            yield None
            continue
        lo, hi = np.searchsorted(centers, [t - WINDOW_SEC, t + WINDOW_SEC])
        window = energy[lo:hi]
        weights = duration[lo:hi] * (1 - np.abs(centers[lo:hi] - t) / WINDOW_SEC)
        mean = np.average(window, axis=0, weights=weights).astype(np.float32)
        # A smooth reference preserves local brightness without copying edges
        # from earlier or later frames. Only the current frame supplies detail.
        target = cv2.blur(mean, (5, 5), borderType=cv2.BORDER_REPLICATE)
        swing = np.ptp(window, axis=0)
        texture = span[lo:hi].max(axis=0)
        amplitude = np.maximum(swing, texture)
        reversals = np.abs(np.diff(window, axis=0)).sum(axis=0)
        frequency = np.minimum(1, reversals / np.maximum(0.1, 7 * swing))
        impact = min(1.0, float(coverage[i].mean()) / 0.65)
        risk = 0.5 * amplitude + 0.3 * frequency + 0.2 * impact
        # Work in linear light. Stay below the 20/200 luminance step with
        # headroom for video encoding and a stricter second pass if needed.
        margin = (0.094 - 0.020 * risk) * (0.65 if strong else 1.0)
        reduction = 1 - np.minimum(1, margin / np.maximum(0.1, amplitude))
        support = np.minimum(1, coverage[i] / 0.125)
        yield target, reduction * support * amount


def correct(frame, field):
    if field is None:
        return frame
    size = frame.shape[1], frame.shape[0]
    target, reduction = field
    alpha = cv2.resize(reduction, size)
    base = cv2.resize(target, size) * alpha
    keep = 1 - alpha
    # A single gain for all three linear channels, with no temporal image blend.
    for channel in range(3):
        plane = frame[:, :, channel]
        value = cv2.LUT(plane, LINEAR) * keep + base
        index = np.rint(np.clip(value, 0, 1) * (len(_SRGB) - 1)).astype(np.uint16)
        plane[:] = _SRGB[index]
    return frame


def render(source, stats, clock, profiles, write_frame, *, strong=False):
    cap = cv2.VideoCapture(str(source))
    red = profiles.get("red_chroma")
    try:
        with ThreadPoolExecutor(max_workers=1) as decoder:
            pending = decoder.submit(read_frame, cap)
            for i, field in enumerate(fields(stats, clock, profiles, strong)):
                frame = pending.result()
                if i + 1 < len(clock) - 1:
                    pending = decoder.submit(read_frame, cap)
                if red is not None and red[i]:
                    frame = neutralize_red(frame, float(red[i]), strong)
                write_frame(correct(frame, field))
    finally:
        cap.release()
