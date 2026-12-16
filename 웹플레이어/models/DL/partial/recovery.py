"""Recover tone only in videos dominated by full-screen neutral patterns."""
from time import monotonic
import logging

import cv2
import numpy as np

from .temporal import ramp

log = logging.getLogger(__name__)
# A verified encode is the input, so limit additional quantisation on the second pass.
RECOVERY_CODEC = ("-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-threads", "3")


def field_candidate(source, flags):
    """Restrict global tone adjustment to dominant black-and-white gratings."""
    if flags.mean() < .55:
        return False
    indices = np.flatnonzero(flags)
    sample = indices[np.linspace(0, len(indices)-1, min(len(indices), 12), dtype=int)]
    cap = cv2.VideoCapture(str(source))
    full = 0
    try:
        for index in sample:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                return False
            ok, frame = cap.read()
            if not ok:
                return False
            tile = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            if np.mean(tile.max(2) - tile.min(2) > 14) >= .005:
                return False
            gray = tile[:, :, 1]
            kernel = np.ones((25, 25), np.uint8)
            span = cv2.dilate(gray, kernel) - cv2.erode(gray, kernel)
            if np.mean(span > 100) > .75 and gray.std() > 45:
                full += 1
        return full >= .75 * len(sample)
    finally:
        cap.release()


def _pulse(frame, level, spread, dark, mix):
    """Keep alternate phases near the same gray while restoring line contrast."""
    low_detail = np.clip((12. - spread) / 6., 0., 1.)
    target = 120 + .08 * (level - 50)
    broad = np.clip((spread - 25.) / 10., 0., 1.)
    gain = 1. + (.19 + .35 * low_detail - .57 * broad) * dark
    lift = max(0., target - level) * dark * (1. - .30 * broad)
    slope = 1 + (gain - 1) * mix
    return cv2.addWeighted(frame, slope, frame, 0., level * (1. - slope) + mix * lift)


def _shading(frame, tile, dark, mix):
    """Restore broad light areas without copying the source's fine stripes."""
    # Keep the illumination map well below the detector's full sampling resolution.
    field = cv2.resize(tile[:, :, 1], (40, 22), interpolation=cv2.INTER_AREA).astype(np.float32)
    field = cv2.resize(field, (160, 90), interpolation=cv2.INTER_LINEAR)
    offset = np.clip((field - 70) * .70, 0., 98.) * (dark * mix)
    delta = cv2.resize(offset.astype(np.uint8), frame.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    return cv2.add(frame, cv2.cvtColor(delta, cv2.COLOR_GRAY2BGR))


def restore(source, verified, frames, fps, write, residual=None, *, pulsating=False):
    # Include adjoining cycles so exposure does not pulse at an interval boundary.
    limit = ramp(residual, fps, .42, .32) if residual is not None else np.zeros(frames)
    raw = cv2.VideoCapture(str(source))
    base = cv2.VideoCapture(str(verified))
    try:
        for i in range(frames):
            a, b = raw.read()[1], base.read()[1]
            if a is None or b is None:
                raise ValueError("밝기 복원 중 프레임을 읽지 못했습니다.")
            tile = cv2.resize(a, (160, 90), interpolation=cv2.INTER_AREA)
            old = cv2.resize(b, (160, 90), interpolation=cv2.INTER_AREA)
            mean, std = cv2.meanStdDev(old[:, :, 1])
            level, spread = mean[0, 0].item(), std[0, 0].item()
            lost = cv2.mean(tile)[1] - level
            mix = np.clip((lost - 5.) / 22., 0., 1.)
            neutral = np.mean(tile.max(2) - tile.min(2) > 14) < .005
            if not neutral or not (mix or limit[i]):
                write(b)
                continue
            dark = np.clip((120. - level) / 50., 0., 1.)
            if pulsating:
                adjusted = _pulse(b, level, spread, dark, mix)
            else:
                adjusted = _shading(b, tile, dark, mix)
            if limit[i]:
                # Crossfade only between corresponding frames. There is no temporal blur.
                adjusted = cv2.addWeighted(adjusted, 1. - limit[i], b, limit[i], 0.)
            write(adjusted)
    finally:
        raw.release()
        base.release()


def recover_verified(source, verified, work, plan, timing, ffmpeg, encoder,
                     check, passes, progress, deadline, estimate, pulsating):
    """Never replace a passing file with an unchecked or rejected variant."""
    count = len(plan.flags)
    residual = None
    for attempt in range(2):
        started = monotonic()
        if deadline - started < estimate + 10:
            break
        path = work / f"recovered-{attempt}.mp4"
        start = 84 + attempt * 6
        try:
            step = progress.frames(count, start, start + 3, "보정본 밝기 복원 중")
            with encoder(source, path, *plan.size, plan.fps, ffmpeg, timing,
                         codec=RECOVERY_CODEC, on_frame=step) as write:
                restore(source, verified, count, plan.fps, write, residual, pulsating=pulsating)
            result = check(path, progress.frames(count, start + 3, start + 6, "밝기 복원본 재검사 중"))
        except (OSError, ValueError, cv2.error):
            log.warning("밝기 복원 실패로 기존 검증본을 유지합니다.", exc_info=True)
            break
        if passes(result):
            return path, result
        # Retry from the same verified file, never from a rejected encode.
        residual = np.zeros(count, dtype=bool)
        for detected in result.frame_masks.values():
            residual |= detected.astype(bool)
        if not residual.any():
            break
        estimate = monotonic() - started
    return None
