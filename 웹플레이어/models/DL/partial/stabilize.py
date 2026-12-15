"""Align confidence between nearby frames without ever copying image pixels."""
import cv2
import numpy as np


class StableMask:
    def __init__(self):
        self.reset()

    def reset(self):
        self.gray = None
        self.confidence = None
        self.shape = None

    def update(self, frame, prob, enabled=True):
        if not enabled:
            self.reset()
            return np.zeros(frame.shape[:2], dtype=bool)
        h, w = frame.shape[:2]
        if prob.shape != (h, w):
            raise ValueError('Frame / mask size mismatch')
        if self.shape != (h, w):
            self.reset()
        size = (min(192, w), max(1, round(h*min(192, w)/w)))
        gray = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        low = cv2.resize(prob, size, interpolation=cv2.INTER_AREA)
        result = prob
        if self.gray is not None and min(size) >= 16:
            delta = cv2.absdiff(gray, self.gray)
            # Scene cut or large exposure shift: discard history.
            if delta.mean() < 44 and (delta > 60).mean() < .32:
                flow = cv2.calcOpticalFlowFarneback(gray, self.gray, None,
                                                    .5, 3, 13, 2, 5, 1.1, 0)
                y, x = np.indices(gray.shape, np.float32)
                coords = (x+flow[:,:,0], y+flow[:,:,1])
                old = cv2.remap(self.gray, *coords, cv2.INTER_LINEAR)
                aligned = cv2.remap(self.confidence, *coords, cv2.INTER_LINEAR)
                valid = cv2.remap(np.ones_like(gray), *coords, cv2.INTER_NEAREST)
                residual = cv2.blur(cv2.absdiff(gray,old).astype(np.float32),(3,3))
                trust = .62 * np.clip(1-residual/40, 0, 1) * valid
                low = low + trust * (aligned-low)
                # Only change uncertain boundary pixels, never revive a missing region.
                ambiguous = (prob > .20) & (prob < .80)
                if ambiguous.any():
                    result = prob.copy()
                    history = cv2.resize(aligned, (w,h))
                    blend = cv2.resize(trust, (w,h))
                    result[ambiguous] += blend[ambiguous]*(history[ambiguous]-prob[ambiguous])
        self.gray, self.confidence, self.shape = gray, low, (h,w)
        return result >= .5
