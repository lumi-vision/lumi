"""Local highlight attenuation. Only masks are filtered, never image pixels."""
from collections import deque
from contextlib import closing

import cv2
import numpy as np

from .foreground import preserve_detail
from .full_field import compress_field
from .stabilize import StableMask
from .stripes import correct_stripes, fabric_contrast
from .temporal import coverage, ramp
from ..residual_correction import neutralize_red


def envelope(stream, fps):
    """Symmetric smoothing of gain maps. Never mix video pixels between frames."""
    radius = max(1, min(8, round(fps * .13)))
    q = deque([None] * radius)
    weights = np.hanning(2 * radius + 3)[1:-1].astype(np.float32)
    weights /= weights.sum()
    from itertools import chain
    for cell in chain(stream, [None] * radius):
        q.append(cell)
        if len(q) < len(weights):
            continue
        total = None
        for field, w in zip(q, weights):
            if field is not None:
                if total is None:
                    total = field * w
                else:
                    total += field * w
        q.popleft()
        yield total


X = np.arange(256, dtype=np.float32)
# Progressively compress hot highlights. Keep more of the midtone slope
# than a uniform gain, and keep dark colors separated.
CURVES = np.stack([209*np.tanh(X/198),
                   9 + 135*np.tanh(X/146),
                   7 + 95*np.tanh(X/121),
                   3 + 80*np.tanh(X/106),
                   2 + 66*np.tanh(X/96)])


def uniform_exposure(fields, levels, fps):
    """Feather broad flash transitions after the gain limiter.

    When most cells are affected, spatial gaps in the first/last few frames
    can look like patches. Smooth the exposure map, not the video. The temporal
    window is bounded and the output length matches the source.
    """
    from itertools import chain
    radius = max(2, min(18, round(.36*fps)))
    window = deque([None] * radius)
    def scaled():
        for field, level in zip(fields,levels):
            if field is None:
                yield None
                continue
            mix = np.clip(field*(1.14+.42*level),0,1)
            # Soften the spatial boundaries only when activity fills a wide area.
            broad = np.clip((float(np.mean(mix>.025))-.34)/.35,0.,1.)
            if broad:
                mix = np.maximum(mix, np.float32(mix.max()*broad))
            yield mix
    for m in chain(scaled(),[None]*radius):
        window.append(m)
        if len(window)<2*radius+1:
            continue
        peak=None
        for j,x in enumerate(window):
            if x is not None:
                amount=1.-abs(j-radius)/(radius+1.)
                weighted=x*amount
                peak=weighted if peak is None else np.maximum(peak,weighted)
        window.popleft()
        yield peak
def tone(frame, field, severity, prepared=False):
    if field is None or not np.any(field):
        return frame
    strength = min(float(severity), len(CURVES)-1.)
    lo = int(strength)
    table = CURVES[lo] + (strength-lo)*(CURVES[min(lo+1,len(CURVES)-1)]-CURVES[lo])
    if prepared:
        # A soft toe raises dark midtones during extended rapid flicker.
        # Keep the upper shoulder bounded on the strongest retries.
        bounded = np.interp(X, [0, 25, 75, 128, 200, 255], [22, 38, 64, 76, 83, 85])
        blend = min(1., max(0., strength - 1.8))
        table = table*(1.-blend) + bounded*blend
        if strength > 3:
            table = table*(1-.12*(strength-3))
    mapped = cv2.LUT(frame, np.minimum(X, np.rint(table)).astype(np.uint8))
    # Apply a continuous shoulder, avoiding the old binary jump on a static cell.
    mix = field if prepared else np.clip(field * (1.14 + .42 * strength), 0, 1)
    mix = cv2.resize(mix, frame.shape[1::-1])
    return cv2.blendLinear(frame, mapped, 1-mix, mix)


def texture_alpha(frame, prob):
    """Recover fine stripes using nearby opposing gradients. Output weights only."""
    h, w = prob.shape
    size = min(416,w), max(1,round(h*min(416,w)/w))
    gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),size,interpolation=cv2.INTER_AREA)
    density = np.zeros_like(gray,dtype=np.float32)
    for dx,dy in ((1,0),(0,1)):
        slope = cv2.Sobel(gray,cv2.CV_16S,dx,dy,ksize=3)
        rising = cv2.boxFilter((slope>42).astype(np.float32),-1,(17,17))
        falling = cv2.boxFilter((slope<-42).astype(np.float32),-1,(17,17))
        density = np.maximum(density,np.minimum(rising,falling))
    return cv2.resize(density,(w,h))


def recover_texture(frame, prob):
    """Additional support for thin stripes missed in sparse pattern segments."""
    density = texture_alpha(frame,prob)
    return np.clip((density-.05)/.05,0,1)


def pattern_alpha(prob, stable, person, extra=None):
    """Use only the segmentation maps to determine where attenuation is allowed."""
    weight = np.clip((prob - .20) / .40, 0, 1)
    weight[stable] = 1.
    if extra is not None:
        weight = np.maximum(weight, extra)
    if person is not None:
        protection = cv2.resize(person, prob.shape[::-1]).astype(np.float32) / 255
        weight *= 1 - protection
    return weight


def dim(frame, alpha, amount, *, highlights=True):
    """Scale each pixel in place in color space. Never mix neighboring pixels."""
    if amount <= 0 or not alpha.any():
        return frame
    if highlights:
        # A smooth shoulder maps 255 to the requested ceiling, sparing shadows.
        peak = cv2.max(cv2.max(frame[:, :, 0], frame[:, :, 1]), frame[:, :, 2])
        levels = np.arange(256, dtype=np.float32) / 255
        ceiling = max(.05, 1. - float(amount))
        curve = (1. + (ceiling ** -4 - 1.) * levels**4) ** -.25
        gain = 1. - alpha * (1. - cv2.LUT(peak, curve))
    else:
        gain = 1. - alpha * amount
    return np.rint(frame * gain[..., None]).astype(np.uint8)


def compress_stripes(frame, alpha, strength):
    """Dim bright ridges toward the local dark level, preserving hue and shadows."""
    # A uniform multiplier leaves the same contrast ratio in a regular grating.
    # Estimate the ceiling from a local low envelope. Never blur the image or
    # lift a dark pixel. Only the scalar gain varies inside the pattern mask.
    peak = np.max(frame, axis=2)
    radius = max(7, min(24, round(frame.shape[1] / 60)))
    size = 2 * radius + 1
    floor = cv2.erode(peak, np.ones((size, size), np.uint8))
    ceiling = cv2.boxFilter(floor, cv2.CV_32F, (size, size))
    # A black trough must never become the target for the whole image.
    # The strongest standard highlight curve sets the lower bound on gain.
    levels = np.arange(256, dtype=np.float32) / 255
    min_gain = (1. + (.05 ** -4 - 1.) * levels**4) ** -.25
    scale = np.minimum(1., ceiling / np.maximum(peak, 1))
    scale = np.maximum(scale, cv2.LUT(peak, min_gain))
    gain = 1. - strength * alpha * (1. - scale)
    return np.rint(frame * gain[..., None]).astype(np.uint8)


def render(plan, source, model, people, write):
    fps = plan.fps
    strength = np.zeros(len(plan.flags), np.float32)
    for level in range(1, 5):
        strength += ramp(plan.flash_retries >= level, fps, .12, .29)
    if plan.long_pattern:
        strength = np.minimum(4., 1.45 * strength + .85)
    if plan.sustained:
        strength = np.minimum(4., 1.45 * strength + 1.30)
    red = ramp(plan.red, fps, .18, .32)
    deeper = ramp(plan.red_retry, fps, .18, .32)
    amounts = plan.reductions()
    # Only recover additional support after two failed local corrections.
    recovery = ramp(plan.repeats >= 2, fps, 0., .10) if plan.sparse else None
    # Use the encoded recheck as the trigger, never a new detector threshold.
    residual = ramp((plan.repeats >= 2) & (plan.repeats <= 3), fps, 0., .14)
    # For persistent flashes, escalate the shoulder locally after a failed encode.
    if not plan.sustained and not plan.long_pattern:
        strength = np.minimum(4., strength + ramp(plan.flash_retries >= 1, fps, .12, .29))
    recurring = plan.repeats > 0
    # A residual can move into a fade frame after encoding. Include it in
    # the contrast pass immediately instead of starting a new dimming ramp.
    if plan.brief_pattern and recurring.any():
        recurring = recurring | plan.remaining
    retry = ramp(recurring, fps, .08, .14)
    stronger = sum(ramp(plan.repeats >= n, fps, .08, .14) for n in (2, 3, 4))
    # Avoid reverting all successful local corrections on the last attempt.
    final_mask = ramp(plan.remaining, fps, .04, .16) if plan.uniform and not plan.sparse else None
    uniform = plan.uniform and plan.sparse
    stable = StableMask()
    cap = cv2.VideoCapture(str(source))
    try:
        with closing(coverage(source, plan.flash, fps, plan.size)) as cells:
            fields = envelope(cells, fps)
            if plan.sustained:
                fields = uniform_exposure(fields, strength, fps)
            for start in range(0, len(amounts), 8):
                active = amounts[start:start+8] > 0
                frames = [cap.read()[1] for _ in active]
                if any(f is None for f in frames):
                    raise ValueError("원본 프레임을 읽지 못했습니다.")
                selected = [f for f, use in zip(frames, active) if use]
                probs = model.predict(selected)
                persons = people(start + np.flatnonzero(active), selected, probs)
                predictions = iter(probs)
                for i, (frame, use) in enumerate(zip(frames, active), start):
                    current = tone(frame, next(fields), strength[i], prepared=plan.sustained)
                    if red[i]:
                        current = neutralize_red(current, float(red[i]*(.41+.59*deeper[i])), bool(deeper[i]))
                    if use:
                        p = next(predictions)
                        extra = None
                        if recovery is not None and recovery[i] > 0:
                            extra = recover_texture(frame, p) * recovery[i]
                        alpha = pattern_alpha(p, stable.update(frame, p), persons.get(i), extra)
                        before = current
                        # Avoid stacking the extra stripe correction on flash dimming.
                        corrected = None
                        if retry[i] and not uniform:
                            corrected = correct_stripes(
                                current, alpha, persons.get(i), 1., stronger[i], sparse=plan.sparse)
                        if corrected is not None:
                            # Cross-fade from the ordinary correction, not from an
                            # unmodified frame, at the edges of a retry interval.
                            blend = float(retry[i])
                            # A brief grating needs a single contrast envelope.
                            # Mixing through ordinary dimming first creates a dip
                            # in the frames leading into and out of the texture.
                            if plan.brief_pattern:
                                retain = .36 * max(0., 1. - float(stronger[i]))
                                blend *= 1. - retain
                            elif plan.short_pattern:
                                # Restore the current frame's lines after flash
                                # correction. Each unsuccessful retry tapers this.
                                retain = .132 * max(0., 1. - float(stronger[i]))
                                corrected = cv2.addWeighted(before, retain, corrected, 1.-retain, 0)
                            if blend < 1.:
                                regular = before if plan.brief_pattern else dim(current, alpha, amounts[i])
                                corrected = cv2.addWeighted(regular, 1.-blend, corrected, blend, 0)
                            current = corrected
                        elif residual[i] and not uniform and not plan.flash[i]:
                            # Do not apply a second global attenuation to dark stripes.
                            # Recover alternating edges where the student missed a ridge.
                            edges = recover_texture(frame, p)
                            support = pattern_alpha(p, alpha >= .999, persons.get(i), edges)
                            mix = residual[i]
                            capped = compress_stripes(current, support, mix)
                            current = dim(capped, alpha, amounts[i] * (1. - mix))
                        else:
                            current = dim(current, alpha, amounts[i], highlights=not uniform)
                        if final_mask is not None and final_mask[i]:
                            current = fabric_contrast(before, current, alpha, final_mask[i])
                        if retry[i] and not uniform:
                            # Retain foreground texture on every contrast pass.
                            # Reduce recovery locally after repeated failures.
                            detail = float(retry[i] * (1. - .12 * stronger[i]))
                            current = preserve_detail(before, current, persons.get(i), p, detail)
                    else:
                        stable.reset()
                    if plan.field_retry is not None and plan.field_retry[i]:
                        current = compress_field(frame, current, plan.field_retry[i])
                    write(current)
            if cap.read()[0]:
                raise ValueError("감광 중 원본 프레임 수가 달라졌습니다.")
    finally:
        cap.release()
