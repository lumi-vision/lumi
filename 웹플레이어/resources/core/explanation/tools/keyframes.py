"""select_keyframes: 위험 구간에서 밝기 포화가 아니고 선명한 키프레임 K장을 고른다.

- 구간 직전 baseline_window_ms와 구간 안을 sample_fps 격자 시각으로 샘플링한다.
- 밝기 ≥ saturation_level인 픽셀 비율이 max_saturated_ratio를 넘는 프레임(섬광으로 날아간 프레임)은 후보에서 뺀다.
- 후보 순위 = 직전 평균 밝기와의 차이 순위 + 라플라시안 분산(선명도) 내림차순 순위. 가중치 숫자 없이 순위만 더한다.
- 구간을 K칸으로 나눠 칸마다 최상위 후보를 고르고, 빈 칸은 남은 후보를 순위대로 채운다(장면이 고르게 담기도록).
- 포화되지 않은 후보가 하나도 없으면 가장 덜 포화된 프레임 1장을 고르고 fallback으로 표시한다.
  품질 기록(saturated_ratio)이 남으므로 게이트의 VLM_LOW_INFO가 이 경우를 잡는다.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median
from typing import Sequence

import cv2
import numpy as np
from pydantic import Field

from core.explanation.hazard_subtitles.contracts import Contract

from ..config import KeyframesConfig
from ..contracts import DetectedSegment, KeyframeQuality, Millis, Probability
from . import EvidenceError

ANALYSIS_MAX_SIDE = 320  # 밝기·선명도 계산용 축소 크기. 같은 영상 안의 프레임끼리만 비교한다.


@dataclass(frozen=True)
class FrameStat:
    ms: int
    luma_mean: float
    saturated_ratio: float
    sharpness: float


class KeyframeSelection(Contract):
    keyframes_ms: list[Millis] = Field(min_length=1)
    keyframe_quality: list[KeyframeQuality] = Field(min_length=1)
    baseline_luma: Probability
    fallback: bool  # 포화되지 않은 후보가 없어 가장 덜 포화된 프레임을 골랐다


def frame_stats(bgr: np.ndarray, saturation_level: float) -> tuple[float, float, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    scale = ANALYSIS_MAX_SIDE / max(height, width)
    if scale < 1:
        gray = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv2.INTER_AREA)
    luma = gray.astype(np.float32) / 255.0
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(luma.mean()), float((luma >= saturation_level).mean()), sharpness


def read_frame_stats(path: Path, start_ms: int, end_ms: int, sample_fps: float,
                     saturation_level: float) -> list[FrameStat]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise EvidenceError("영상을 열 수 없습니다.")
    stats: list[FrameStat] = []
    try:
        if start_ms > 0:
            capture.set(cv2.CAP_PROP_POS_MSEC, start_ms)
        step_ms = 1000.0 / sample_fps
        next_ms, last_ms = float(start_ms), None
        while capture.grab():
            ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if ms >= end_ms:
                break
            if last_ms is not None and ms <= last_ms:   # 역행·중복 시각은 건너뛴다
                continue
            last_ms = ms
            if ms + 1e-6 < next_ms:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                continue
            stats.append(FrameStat(min(end_ms - 1, max(0, int(round(ms)))), *frame_stats(frame, saturation_level)))
            while next_ms <= ms + 1e-6:
                next_ms += step_ms
    finally:
        capture.release()
    return stats


def choose_keyframes(stats: Sequence[FrameStat], start_ms: int, end_ms: int, *, count: int,
                     max_saturated_ratio: float) -> KeyframeSelection:
    inside = [s for s in stats if start_ms <= s.ms < end_ms]
    if not inside:
        raise EvidenceError("위험 구간 안에서 읽은 프레임이 없습니다.")
    baseline = [s for s in stats if s.ms < start_ms]
    base_luma = fmean(s.luma_mean for s in baseline) if baseline else median(s.luma_mean for s in inside)
    candidates = [s for s in inside if s.saturated_ratio <= max_saturated_ratio]
    if not candidates:
        chosen = [min(inside, key=lambda s: (s.saturated_ratio, -s.sharpness, s.ms))]
    else:
        by_diff = {s.ms: i for i, s in enumerate(sorted(candidates, key=lambda s: (abs(s.luma_mean - base_luma), s.ms)))}
        by_sharp = {s.ms: i for i, s in enumerate(sorted(candidates, key=lambda s: (-s.sharpness, s.ms)))}
        ordered = sorted(candidates, key=lambda s: (by_diff[s.ms] + by_sharp[s.ms], s.ms))
        width = (end_ms - start_ms) / count
        chosen = []
        for slot in range(count):
            low, high = start_ms + slot * width, start_ms + (slot + 1) * width
            best = next((s for s in ordered if low <= s.ms < high and s not in chosen), None)
            if best is not None:
                chosen.append(best)
        chosen += [s for s in ordered if s not in chosen][:count - len(chosen)]
    chosen.sort(key=lambda s: s.ms)
    return KeyframeSelection(
        keyframes_ms=[s.ms for s in chosen],
        keyframe_quality=[KeyframeQuality(ms=s.ms, luma_mean=round(s.luma_mean, 4),
                                          saturated_ratio=round(s.saturated_ratio, 4),
                                          sharpness=round(s.sharpness, 1)) for s in chosen],
        baseline_luma=round(min(1.0, max(0.0, base_luma)), 4),
        fallback=not candidates,
    )


async def select_keyframes(video_path: Path, segment: DetectedSegment, config: KeyframesConfig) -> KeyframeSelection:
    window_start = max(0, segment.start_ms - config.baseline_window_ms)
    stats = await asyncio.to_thread(read_frame_stats, Path(video_path), window_start, segment.end_ms,
                                    config.sample_fps, config.saturation_level)
    return choose_keyframes(stats, segment.start_ms, segment.end_ms, count=config.count,
                            max_saturated_ratio=config.max_saturated_ratio)
