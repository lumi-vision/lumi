"""Protect foreground detail without restoring a suppressed flash or grid."""
import cv2
import numpy as np


def preserve_detail(before, corrected, person, pattern, strength):
    """Blend this frame's pre-pattern pixels only where repetition is unlikely.

    'before' already includes flash and red corrections. No video history or
    sharpening filter is used, so motion cannot drag a previous face forward.
    """
    if person is None or strength <= 0 or not person.any():
        return corrected
    size = person.shape[::-1]
    confidence = person.astype(np.float32) / 255.
    near = cv2.dilate(confidence, np.ones((13, 13), np.uint8))
    # A soft collar recovers hair and hands just outside the coarse silhouette.
    collar = cv2.GaussianBlur(near, (11, 11), 2.)
    image = cv2.resize(before, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    seed = cv2.resize(pattern, size, interpolation=cv2.INTER_AREA)

    # An isolated contour has a different signature from alternating bars.
    repetition = np.zeros_like(confidence)
    for dx, dy in ((1, 0), (0, 1)):
        edge = cv2.Sobel(gray, cv2.CV_16S, dx, dy)
        up = cv2.blur((edge > 115).astype(np.float32), (17, 17))
        down = cv2.blur((edge < -115).astype(np.float32), (17, 17))
        repetition = np.maximum(repetition, np.minimum(up, down))
    ridges = np.clip((repetition - .035) / .09, 0., 1.)
    # In a high-contrast pattern, do not let the collar fill the spaces
    # between bright and dark strokes, especially on striped clothing.
    bright = cv2.blur((gray > 155).astype(np.float32), (17, 17))
    dark = cv2.blur((gray < 85).astype(np.float32), (17, 17))
    alternating = np.clip(np.minimum(bright, dark) / .12, 0., 1.)
    chroma = (image.max(2) - image.min(2)).astype(np.float32)
    color = np.clip((cv2.blur(chroma, (7, 7)) - 14.) / 29., 0., 1.)
    uncertain = np.clip(1. - seed * 1.35, 0., 1.)
    foreground = np.maximum(confidence, collar * (.65 + .35 * color) * uncertain)
    keep = np.maximum(uncertain, color * (1. - .6 * seed))
    keep *= 1. - ridges * np.maximum(alternating, .6) * (1. - .32 * color)
    weight = cv2.GaussianBlur(foreground * keep, (5, 5), .9)
    # Respect the fine edge rather than the full dilated neighbourhood.
    weight = cv2.resize(weight, before.shape[1::-1]) * np.float32(strength)
    return cv2.blendLinear(corrected, before, 1. - weight, weight)

