"""Full-frame port of Apple's MATLAB Video Flashing Reduction reference."""
import math
from pathlib import Path

import cv2
import numpy as np


LEVELS = np.log10([0.2, 1, 10, 150, 500])
RATES = (24, 25, 30, 50, 60, 90, 120)
LINEAR = (np.arange(256) / 255) ** 2.2


def transfer(strength, adaptation):
    factor = 1 - strength
    light = factor * (factor * (LINEAR - adaptation) + adaptation)
    return np.rint(255 * np.clip(light, 0, 1) ** (1 / 2.2)).astype(np.uint8)


class Apple:
    def __init__(self, fps):
        rate = math.floor(fps + 0.5)
        if rate < 1:
            raise ValueError("APPLE 참조 필터가 지원하는 프레임률 범위를 벗어났습니다.")
        bank_rate = min(RATES, key=lambda v: abs(v - rate))
        with np.load(Path(__file__).with_name("apple-kernels.npz")) as bank:
            self.kernels = [bank[f"fps{bank_rate}_{i}"] for i in range(5)]
        # GammaKernelFunction.m stops at 99% of continuous mass. Bound the
        # search for low frame rates where the discrete sum never reaches it.
        t = np.arange(1, 10 * rate + 1) / rate
        weights = np.exp(-t / .15) * t / .15**2
        crossing = np.flatnonzero(np.cumsum(weights) > .99 * rate)
        if not len(crossing):
            raise ValueError("이 프레임률에서는 APPLE 참조 에너지 필터를 구성할 수 없습니다.")
        self.pool = weights[:crossing[0] + 1]
        self.history = np.zeros(max(map(len, self.kernels)))
        self.squares = np.zeros((6, len(self.pool)))
        self.kernel_norm = [k @ k for k in self.kernels]
        self.response_scale = 1 / math.sqrt(rate)
        self.adapt_weight = -math.expm1(-1 / rate)
        self.fade_weight = -math.expm1(-1 / (2 * rate))
        self.adaptation = None
        self.strength = 0.

    def frame(self, bgr):
        # An 8-bit histogram gives the exact average linear light without
        # allocating a full-resolution floating-point RGB image.
        light = 0.
        for channel, weight in enumerate((.114, .587, .299)):
            histogram = cv2.calcHist([bgr], [channel], None, [256], [0, 256])
            light += weight * (histogram.ravel() @ LINEAR)
        light /= bgr.shape[0] * bgr.shape[1]
        previous = (self.strength, self.adaptation) if self.strength else None
        if self.adaptation is None:
            self.adaptation = light
        else:
            self.adaptation += self.adapt_weight * (light - self.adaptation)
        self.history[1:] = self.history[:-1]
        self.history[0] = light / self.adaptation - 1 if self.adaptation > 0 else 0
        self.squares[:, 1:] = self.squares[:, :-1]
        for i, kernel in enumerate(self.kernels):
            h = self.history[:len(kernel)]
            self.squares[i, 0] = (h @ kernel) ** 2
        # Pass2 explicitly takes normalized energy from the fifth kernel.
        self.squares[5, 0] = (h @ kernel[::-1]) ** 2 / ((h @ h) * self.kernel_norm[4] + 1e-7)
        energy = np.sqrt(self.squares @ self.pool)
        nits = math.log10(max(1e-12, 100 * self.adaptation))
        adjusted = np.interp(nits, LEVELS, energy[:5]) * self.response_scale
        score = 0.
        if energy[5] > 1.8 and adjusted > 33:
            score = -100 * math.expm1(-((adjusted - 33) / 200) ** 3)
        target = min(1., .5 * math.log10(score)) if score > 1 else 0.
        if target < self.strength:
            target = self.strength + self.fade_weight * (target - self.strength)
            if target < .01:
                target = 0.
        self.strength = target
        return score, previous
