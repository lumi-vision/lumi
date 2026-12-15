"""Phase 8 에이전트 보강용 프레임 도구 (파이프라인 tools/와 같은 계층, 판정에 쓰지 않음).

- corrected_keyframes: 선택된 키프레임의 밝기·대비를 CLAHE로 보정한 JPEG.
  영상 보정본 파일은 아직 없으므로 프레임 단위 밝기 보정으로 대신한다.
  보정본 영상이 생기면 이 함수가 그 영상의 같은 시각 프레임을 읽게 바꾼다.
- median_composite: 구간 안에서 고르게 고른 프레임의 화소별 시간 중앙값 JPEG 한 장.
  섬광처럼 짧게 바뀐 화면은 지워지고 오래 남아 있는 장면 내용이 남는다.
- describe_images: 위 이미지를 같은 장면 설명 프롬프트(판정하지 말 것)로 VLM에 보내고, 이미지 출처를 맥락에 적는다.

외부 API에는 이렇게 만든 JPEG와 텍스트만 보낸다. 원본 영상은 복사·업로드하지 않는다.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..config import AgentConfig, VlmConfig
from ..contracts import DetectedSegment, PatternMeasurement, SceneDescription
from ..vlm.base import SCENE_PROMPT_VERSION, SceneDescriber, VlmError
from . import EvidenceError
from .frames import JPEG_QUALITY, keyframe_jpeg
from .scene import SCENE_NOTES, pick_evenly

CORRECTED_NOTE = "밝기·대비를 보정한 키프레임입니다(원본 영상의 보정본이 아님)."
COMPOSITE_NOTE = "구간 프레임의 화소별 시간 중앙값으로 만든 합성 이미지입니다. 짧게 바뀐 섬광은 지워져 있습니다."


def _encode(frame: np.ndarray, label: str) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise EvidenceError(f"{label} 이미지를 만들지 못했습니다.")
    return encoded.tobytes()


def correct_exposure(image: bytes, clip_limit: float, tiles: int) -> bytes:
    frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise EvidenceError("보정할 키프레임 이미지를 읽지 못했습니다.")
    lightness, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    corrected = cv2.cvtColor(cv2.merge((clahe.apply(lightness), a, b)), cv2.COLOR_LAB2BGR)
    return _encode(corrected, "밝기 보정")


def composite_times(start_ms: int, end_ms: int, count: int) -> list[int]:
    """[start_ms, end_ms) 안에서 고르게: 각 칸의 가운데 시각."""
    span = end_ms - start_ms
    return sorted({start_ms + int(span * (index + 0.5) / count) for index in range(count)})


def read_composite(path: Path, start_ms: int, end_ms: int, count: int, max_side: int) -> bytes:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise EvidenceError("영상을 열 수 없습니다.")
    frames: list[np.ndarray] = []
    size: tuple[int, int] | None = None
    try:
        for ms in composite_times(start_ms, end_ms, count):
            capture.set(cv2.CAP_PROP_POS_MSEC, ms)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            if size is None:
                height, width = frame.shape[:2]
                scale = min(1.0, max_side / max(height, width))
                size = (max(1, round(width * scale)), max(1, round(height * scale)))
            frames.append(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    finally:
        capture.release()
    if len(frames) < 2:
        raise EvidenceError("시간 중앙값 합성에 쓸 프레임을 두 장 이상 읽지 못했습니다.")
    composite = np.median(np.stack(frames), axis=0).round().astype(np.uint8)
    return _encode(composite, "시간 중앙값 합성")


async def corrected_keyframes(video_path: Path, keyframes_ms: Sequence[int], vlm: VlmConfig, agent: AgentConfig,
                              ffmpeg_path: str | None = None) -> list[bytes]:
    if not keyframes_ms:
        raise EvidenceError("밝기 보정에 쓸 키프레임이 없습니다.")
    images = [await keyframe_jpeg(Path(video_path), ms, vlm.image_max_side, ffmpeg_path)
              for ms in pick_evenly(list(keyframes_ms), vlm.max_keyframes)]
    return [await asyncio.to_thread(correct_exposure, image, agent.clahe_clip_limit, agent.clahe_tiles)
            for image in images]


async def median_composite(video_path: Path, segment: DetectedSegment, vlm: VlmConfig, agent: AgentConfig) -> bytes:
    return await asyncio.to_thread(read_composite, Path(video_path), segment.start_ms, segment.end_ms,
                                   agent.composite_frames, vlm.image_max_side)


async def describe_images(describer: SceneDescriber, segment: DetectedSegment, images: Sequence[bytes],
                          image_source: str, *, measurement: PatternMeasurement | None = None) -> SceneDescription:
    context = {
        "prompt_version": SCENE_PROMPT_VERSION,
        "hazard_type": segment.hazard_type,
        "segment_duration_ms": segment.end_ms - segment.start_ms,
        "image_source": image_source,
        "measurement": (None if measurement is None else
                        {"area_pct": measurement.area_pct, "pairs": measurement.pairs, "cpd": measurement.cpd}),
        "notes": SCENE_NOTES,
    }
    try:
        output = await describer.describe_scene(list(images), context)
    except VlmError as exc:
        raise EvidenceError(str(exc)) from exc
    return SceneDescription(text=output.text, backend=describer.backend, model=describer.model,
                            low_info=output.low_info)
