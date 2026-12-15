"""Last contrast pass for wide, achromatic patterns surviving local correction."""
import cv2
import numpy as np


def residual_envelope(detected, fps, previous=None):
    """Bridge consecutive cycles instead of pulsing the exposure every cycle."""
    active = np.asarray(detected, dtype=bool).copy()
    positions = np.flatnonzero(active)
    # Encoding can shift a borderline response inside an already detected
    # run. Keep only prior detections within one cycle of the current ones.
    if previous is not None and positions.size:
        radius = round(.65 * fps)
        prior = np.asarray(previous, dtype=bool)
        for i in positions:
            window = slice(max(0, i-radius), i+radius+1)
            active[window] |= prior[window]
        positions = np.flatnonzero(active)
    for left, right in zip(positions, positions[1:]):
        if right - left <= round(.65 * fps):
            active[left:right] = True
    return active.astype(np.float32)


def compress_field(source, corrected, amount):
    """Retain current-frame contours with a limited black-to-white range.

    The global mapping is only applicable when repeated, near-monochrome
    bars actually span the picture. Other images retain local correction.
    """
    if amount <= 0.:
        return corrected
    h, w = source.shape[:2]
    preview = cv2.resize(source, (256, max(16, round(256*h/w))), interpolation=cv2.INTER_AREA)
    color = preview.max(axis=2) - preview.min(axis=2)
    if np.mean(color > 30) > .04:
        return corrected
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    # Require both edge directions and wide coverage, including broad bars.
    kernel = np.ones((35, 35), np.uint8)
    span = cv2.dilate(gray, kernel) - cv2.erode(gray, kernel)
    if np.mean(span > 90) < .72:
        return corrected
    edges = 0.
    for x, y in ((1, 0), (0, 1)):
        slope = cv2.Sobel(gray, cv2.CV_16S, x, y)
        edges = max(edges, min(np.mean(slope > 100), np.mean(slope < -100)))
    if edges < .018:
        return corrected
    # Keep the previous pass's mean, avoid bleeding between bars and retain
    # a small, visible contrast rather than replacing the frame with a flat tone.
    avg = cv2.mean(corrected)
    src = cv2.mean(source)
    gain = .055
    curve = np.arange(256, dtype=np.float32)[:, None] * gain
    offset = np.asarray(avg[:3]) - gain * np.asarray(src[:3])
    table = np.clip(np.rint(curve + offset), 0, 255).astype(np.uint8)
    limited = cv2.LUT(source, table.reshape(256, 1, 3))
    return cv2.addWeighted(corrected, 1. - float(amount), limited, float(amount), 0.)

