"""DL pattern correction. Re-render from the source for each encoded recheck."""
from time import monotonic

import numpy as np

from .student import StudentSegmenter
from .person import PersonMasks
from .natural import render
from .recovery import field_candidate, recover_verified
from .full_field import residual_envelope
from .temporal import ramp

PATTERN = "공간 패턴"
FLASH = ("휘도 플래시", "휘도 연장", "교집합", "빠른 장면 전환")
RED = ("적색 플래시", "적색 연장")
CODEC = ("-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-threads", "6")
# Maximum reduction of peak 8-bit channel values inside a fully active mask.
REDUCTIONS = (0.40, 0.65, 0.80, 0.90, 0.95)


def flags(result, labels):
    active = np.zeros(result.total_frames, bool)
    for name in labels:
        if name in result.frame_masks:
            active |= result.frame_masks[name]
    return active


class Plan:
    def __init__(self, original, fps):
        self.size = original.orig_width, original.orig_height
        self.fps = fps
        self.flags = flags(original, (PATTERN,))
        self.remaining = self.flags.copy()
        self.flash = flags(original, FLASH)
        self.red = flags(original, RED)
        self.flash_retries = np.zeros(original.total_frames, np.uint8)
        self.red_retry = np.zeros_like(self.red)
        self.repeats = np.zeros_like(self.flash_retries)
        self.uniform = False
        self.field_retry = None
        self.sparse = self.flags.mean() < .05
        pattern_frames = np.flatnonzero(self.flags)
        self.brief_pattern = bool(self.sparse and pattern_frames.size and
                                  pattern_frames[-1] - pattern_frames[0] + 1 <= .5 * fps)
        self.short_pattern = not self.sparse and self.flags.mean() < .5
        self.sustained = self.flash.mean() > .7 and self.flags.mean() < .55
        self.long_pattern = self.flags.mean() > .55 and np.count_nonzero(self.flags) > 1024

    def incorporate(self, checked):
        remaining = flags(checked, (PATTERN,))
        self.remaining = remaining
        self.repeats += remaining & self.flags
        self.flags |= remaining
        flash = flags(checked, FLASH)
        self.flash_retries += flash
        self.flash |= flash
        red = flags(checked, RED)
        self.red_retry |= red
        self.red |= red

    def reductions(self):
        # Raise the gain reduction only near a residual, tapering across time.
        amount = np.full(len(self.flags), REDUCTIONS[0], np.float32)
        for i in range(1, len(REDUCTIONS)):
            amount += (REDUCTIONS[i] - REDUCTIONS[i-1]) * ramp(
                self.repeats >= i, self.fps, .08, .18)
        if self.uniform and self.sparse:
            amount[self.flags] = REDUCTIONS[-1]
        return amount * ramp(self.flags, self.fps, 0., .14)


def correct(source, work, original, fps, timing, ffmpeg, encoder, check, passes,
            progress, device, deadline):
    plan = Plan(original, fps)
    recover = (plan.flash.any() and not plan.red.any() and field_candidate(source, plan.flags))
    pulsating = plan.flash.mean() > .85
    span = 62 if recover else 72
    model = StudentSegmenter(device=device)
    people = PersonMasks(device)
    count = original.total_frames
    elapsed = 0.
    attempts = len(REDUCTIONS) + 1 + int(plan.long_pattern)
    for i in range(attempts):
        plan.uniform = i >= len(REDUCTIONS)
        started = monotonic()
        if i and deadline - started < elapsed + 10:
            break
        path = work / f"dim-{i}.mp4"
        start = 22 + span * i // attempts
        stop = 22 + span * (i+1) // attempts
        mid = (start+stop)//2
        step = progress.frames(count, start, mid, f"부분 감광 {i+1}차")
        with encoder(source, path, *plan.size, fps, ffmpeg, timing, codec=CODEC, on_frame=step) as write:
            render(plan, source, model, people, write)
        checked = check(path, progress.frames(count, mid, stop, f"감광본 재검사 {i+1}차"))
        if passes(checked):
            effects = ["pattern"]
            if plan.flash.any():
                effects.append("temporal")
            if plan.red.any():
                effects.append("red_chroma")
            if recover:
                improved = recover_verified(
                    source, path, work, plan, timing, ffmpeg, encoder, check, passes,
                    progress, deadline, monotonic() - started, pulsating)
                if improved is not None:
                    path, checked = improved
            return path, effects, checked
        path.unlink(missing_ok=True)
        if i == len(REDUCTIONS) and plan.long_pattern:
            # Repeat the same source-based render. Only the new residual
            # windows can receive a field-wide correction on this extra pass.
            pending = flags(checked, (PATTERN,))
            if not pending.any() or flags(checked, FLASH + RED).any():
                break
            plan.field_retry = residual_envelope(pending, fps, plan.remaining)
        elif i+1 < attempts:
            plan.incorporate(checked)
        elapsed = monotonic() - started
    return None
