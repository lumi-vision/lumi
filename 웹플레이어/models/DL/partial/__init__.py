"""DL pattern correction. Re-render from the source for each encoded recheck."""
from time import monotonic

import numpy as np

from .student import StudentSegmenter
from .person import PersonMasks
from .natural import render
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
        self.flash = flags(original, FLASH)
        self.red = flags(original, RED)
        self.flash_retries = np.zeros(original.total_frames, np.uint8)
        self.red_retry = np.zeros_like(self.red)
        self.repeats = np.zeros_like(self.flash_retries)
        self.uniform = False
        self.sparse = self.flags.mean() < .05
        self.sustained = self.flash.mean() > .7 and self.flags.mean() < .55
        self.long_pattern = self.flags.mean() > .55 and np.count_nonzero(self.flags) > 1024

    def incorporate(self, checked):
        remaining = flags(checked, (PATTERN,))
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
        if self.uniform:
            amount[self.flags] = REDUCTIONS[-1]
        return amount * ramp(self.flags, self.fps, 0., .14)


def correct(source, work, original, fps, timing, ffmpeg, encoder, check, passes,
            progress, device, deadline):
    plan = Plan(original, fps)
    model = StudentSegmenter(device=device)
    people = PersonMasks(device)
    count = original.total_frames
    elapsed = 0.
    for i in range(len(REDUCTIONS) + 1):
        plan.uniform = i == len(REDUCTIONS)
        started = monotonic()
        if i and deadline - started < elapsed + 10:
            break
        path = work / f"dim-{i}.mp4"
        start = 22 + 12 * i
        step = progress.frames(count, start, start+6, f"DL 부분 감광 {i+1}차")
        with encoder(source, path, *plan.size, fps, ffmpeg, timing, codec=CODEC, on_frame=step) as write:
            render(plan, source, model, people, write)
        checked = check(path, progress.frames(count, start+6, start+12, f"DL 감광본 재검사 {i+1}차"))
        if passes(checked):
            effects = ["pattern"]
            if plan.flash.any():
                effects.append("temporal")
            if plan.red.any():
                effects.append("red_chroma")
            return path, effects, checked
        path.unlink(missing_ok=True)
        plan.incorporate(checked)
        elapsed = monotonic() - started
    return None
