"""get_adjacent_scenes: 위험 구간 직전·직후 n개 장면의 한 줄 캡션.

장면 경계는 기존 shared/scenes.py의 detect_scenes를 영상당 한 번 돌려 얻고(scan_scenes),
장면마다 대표 프레임 1장만 VLM 캡션으로 바꾼다.
- 직전 장면: 위험 구간 시작 전에 시작한 장면을 구간 시작에서 자른 부분(가장 가까운 n개)
- 직후 장면: 위험 구간 끝 뒤에 끝나는 장면을 구간 끝에서 자른 부분(가장 가까운 n개)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from shared.media import VideoProcessingError
from shared.scenes import detect_scenes
from shared.schemas import AnalysisOptions, MediaMetadata, SceneInterval

from ..contracts import AdjacentScenes, DetectedSegment
from ..vlm.base import SceneDescriber, VlmError
from . import DescriberError, EvidenceError
from .frames import keyframe_jpeg

# 장면 인접 정보에는 긴 장면을 인위로 나누지 않고(max_scene_ms 최대), 장면 수 상한도 최대로 둔다.
SCENE_OPTIONS = AnalysisOptions(scene_detection=True, max_frames=2000, max_scene_ms=60000)


async def scan_scenes(video_path: Path, metadata: MediaMetadata, ffmpeg_path: str | None = None) -> list[SceneInterval]:
    try:
        return await detect_scenes(Path(video_path), metadata, SCENE_OPTIONS, ffmpeg_path)
    except VideoProcessingError as exc:
        raise EvidenceError(str(exc)) from exc


def neighbor_spans(scenes: Sequence[SceneInterval], segment: DetectedSegment,
                   count: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    before = [(s.start_ms, min(s.end_ms, segment.start_ms)) for s in scenes if s.start_ms < segment.start_ms]
    after = [(max(s.start_ms, segment.end_ms), s.end_ms) for s in scenes if s.end_ms > segment.end_ms]
    return before[-count:] if count else [], after[:count]


async def get_adjacent_scenes(video_path: Path, segment: DetectedSegment, scenes: Sequence[SceneInterval],
                              describer: SceneDescriber, count: int, *, image_max_side: int,
                              ffmpeg_path: str | None = None) -> AdjacentScenes | None:
    if count == 0:
        return None
    before, after = neighbor_spans(scenes, segment, count)

    async def caption(span: tuple[int, int]) -> str:
        image = await keyframe_jpeg(Path(video_path), (span[0] + span[1]) // 2, image_max_side, ffmpeg_path)
        try:
            return await describer.caption(image)
        except VlmError as exc:
            raise DescriberError(str(exc)) from exc

    return AdjacentScenes(prev=[await caption(span) for span in before], next=[await caption(span) for span in after])
