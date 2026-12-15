"""Provider boundary for future local or remote VLM inference."""

from __future__ import annotations

import asyncio
import math
from abc import ABC, abstractmethod

from shared.schemas import AnalysisOptions, CaptionSegment, FrameSample, MediaMetadata


class SceneCaptionProvider(ABC):
    model_version: str

    @abstractmethod
    async def generate(
        self,
        metadata: MediaMetadata,
        frames: list[FrameSample],
        options: AnalysisOptions,
    ) -> list[CaptionSegment]:
        """Return descriptions on the original media's millisecond timeline.

        A future implementation may upload representative frames to a VLM or
        call a local model. Keep that work outside the desktop process.
        """
        raise NotImplementedError


class MockCaptionProvider(SceneCaptionProvider):
    """Generate visibly synthetic timing fixtures, without visual inference."""

    model_version = "mock-v1"
    provider_name = "mock"
    is_mock = True
    MAX_SEGMENTS = 10_000

    async def generate(
        self,
        metadata: MediaMetadata,
        frames: list[FrameSample],
        options: AnalysisOptions,
    ) -> list[CaptionSegment]:
        # Keep long videos bounded while retaining coverage of the full timeline.
        tagged = [frame for frame in frames if frame.scene_start_ms is not None]
        if tagged:
            return [CaptionSegment(start_ms=frame.scene_start_ms, end_ms=frame.scene_end_ms,
                                   text=f"[MOCK · 테스트 데이터] 구간 {index} — 실제 장면을 분석한 설명이 아닙니다.")
                    for index, frame in enumerate(tagged, start=1)]
        interval = max(options.segment_ms, math.ceil(metadata.duration_ms / self.MAX_SEGMENTS))
        results = []
        for index, start in enumerate(range(0, metadata.duration_ms, interval), start=1):
            results.append(
                CaptionSegment(
                    start_ms=start,
                    end_ms=min(start + interval, metadata.duration_ms),
                    text=f"[MOCK · 테스트 데이터] 구간 {index} — 실제 장면을 분석한 설명이 아닙니다.",
                )
            )
            if index % 100 == 0:
                await asyncio.sleep(0)
        return results
