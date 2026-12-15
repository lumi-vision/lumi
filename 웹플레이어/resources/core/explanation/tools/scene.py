"""analyze_scene: 키프레임 여러 장과 측정 요약을 VLM에 보내 위험 구간의 장면 내용을 설명한다.

프롬프트(vlm/base.py)는 "섬광·패턴이 장면 속 사건일 수 있음"과 "판정하지 말 것"을 포함하고,
맥락에는 위험 유형·키프레임 밝기 품질·측정 요약을 넣는다. VLM 실패는 실패로 올린다(대체 문구 없음).
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Protocol, Sequence

from ..config import VlmConfig
from ..contracts import (
    DetectedSegment, KeyframeQuality, PatternMeasurement, SceneDescription, SegmentRecord, StoredPatternObservation,
)
from ..vlm.base import (
    OBSERVATION_PROMPT_VERSION, SCENE_PROMPT_VERSION, PatternSceneOutput, SceneDescriber, VlmError,
)
from . import DescriberError, EvidenceError
from .frames import keyframe_jpeg
from .pattern_observation import SceneRange

SCENE_NOTES = [
    "섬광이나 반복 무늬는 장면 속 사건일 수 있습니다.",
    "측정값은 참고용이며 위험 판정에 쓰지 않습니다.",
]


class KeyframeSource(Protocol):
    """KeyframeSelection(방금 고른 키프레임) 또는 캐시된 SegmentEvidence."""

    keyframes_ms: list[int] | None
    keyframe_quality: list[KeyframeQuality] | None


def pick_evenly(values: Sequence[int], count: int) -> list[int]:
    if len(values) <= count:
        return list(values)
    if count == 1:
        return [values[len(values) // 2]]
    return [values[round(i * (len(values) - 1) / (count - 1))] for i in range(count)]


class PatternObserver(Protocol):
    backend: str
    model: str

    async def observe_pattern(self, images: list[bytes], context: dict[str, Any]) -> PatternSceneOutput: ...


@dataclass(frozen=True)
class SceneObservation:
    scene: SceneRange
    frames_ms: tuple[int, ...]
    backend: str
    model: str
    output: PatternSceneOutput
    prompt_version: str = OBSERVATION_PROMPT_VERSION


def _scene_key(scope: SceneRange, scene: SceneDescription, frames_ms, prompt_version: str) -> str:
    # Bind optional metadata to the existing record without persisting copies of IDs, timestamps or model names.
    identity = [scope.media_id, scope.segment_id, scope.start_ms, scope.end_ms, scene.backend, scene.model,
                scene.text, scene.low_info, frames_ms, prompt_version]
    return sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()


def scene_range(media_id: str, segment: DetectedSegment) -> SceneRange:
    return SceneRange(media_id, segment.segment_id, segment.start_ms, segment.end_ms)


def stored_scene_evidence(observation: SceneObservation) -> dict:
    output = observation.output
    description = SceneDescription(text=output.text, backend=observation.backend, model=observation.model,
                                   low_info=output.low_info)
    fields = output.model_dump(exclude_unset=True, include={"confirmed_feature_ids"})
    stored = StoredPatternObservation(**fields, frames_ms=observation.frames_ms,
                                      prompt_version=observation.prompt_version,
                                      scene_key=_scene_key(observation.scene, description, observation.frames_ms,
                                                           observation.prompt_version))
    return {"scene": description, "pattern_observation": stored}


def restore_pattern_observation(record: SegmentRecord) -> SceneObservation | None:
    stored, description = record.evidence.pattern_observation, record.evidence.scene
    if stored is None or description is None or stored.prompt_version != OBSERVATION_PROMPT_VERSION:
        return None
    if record.agent and record.agent.scene is not None and "VLM_LOW_INFO" in record.agent.resolved:
        return None
    scope = scene_range(record.media_id, record.segment)
    if not set(stored.frames_ms) <= set(record.evidence.keyframes_ms or ()):
        return None
    if stored.scene_key != _scene_key(scope, description, stored.frames_ms, stored.prompt_version):
        return None
    fields = stored.model_dump(exclude_unset=True, include={"confirmed_feature_ids"})
    output = PatternSceneOutput(text=description.text, low_info=description.low_info, **fields)
    return SceneObservation(scope, stored.frames_ms, description.backend, description.model, output,
                            stored.prompt_version)


async def observe_pattern_scene(video_path: Path, scene: SceneRange, selection: KeyframeSource,
                                observer: PatternObserver, config: VlmConfig, *,
                                ffmpeg_path: str | None = None) -> SceneObservation:
    """Alternative to a plain scene call, for the caller-verified original scene."""
    times = sorted(set(selection.keyframes_ms or ()))
    if not times or any(not scene.start_ms <= ms < scene.end_ms for ms in times):
        raise EvidenceError("관찰용 키프레임의 원본 시간 범위를 확인할 수 없습니다.")
    used = pick_evenly(times, config.max_keyframes)
    images = [await keyframe_jpeg(Path(video_path), ms, config.image_max_side, ffmpeg_path) for ms in used]
    # Prompt context contains only relative positions of the supplied frames.
    context = {"prompt_version": OBSERVATION_PROMPT_VERSION,
               "frames": [{"offset_ms": ms - scene.start_ms} for ms in used]}
    try:
        output = await observer.observe_pattern(images, context)
    except VlmError as exc:
        raise DescriberError(str(exc)) from exc
    return SceneObservation(scene, tuple(used), observer.backend, observer.model, output)


def scene_context(segment: DetectedSegment, selection: KeyframeSource, used_ms: Sequence[int],
                  measurement: PatternMeasurement | None) -> dict[str, Any]:
    quality = {q.ms: q for q in selection.keyframe_quality}
    context: dict[str, Any] = {
        "prompt_version": SCENE_PROMPT_VERSION,
        "hazard_type": segment.hazard_type,
        "segment_duration_ms": segment.end_ms - segment.start_ms,
        "frames": [{"offset_ms": ms - segment.start_ms, "luma_mean": quality[ms].luma_mean,
                    "saturated_ratio": quality[ms].saturated_ratio} for ms in used_ms],
        "measurement": (None if measurement is None else
                        {"area_pct": measurement.area_pct, "pairs": measurement.pairs, "cpd": measurement.cpd}),
        "notes": SCENE_NOTES,
    }
    if segment.source == "vendor" and segment.extra.get("measurements"):
        context["detector_measurements"] = segment.extra["measurements"]
    return context


async def analyze_scene(video_path: Path, segment: DetectedSegment, selection: KeyframeSource,
                        describer: SceneDescriber, config: VlmConfig, *,
                        measurement: PatternMeasurement | None = None,
                        ffmpeg_path: str | None = None) -> SceneDescription:
    if not selection.keyframes_ms or not selection.keyframe_quality:
        raise EvidenceError("장면 설명에 쓸 키프레임이 없습니다.")
    used = pick_evenly(selection.keyframes_ms, config.max_keyframes)
    images = [await keyframe_jpeg(Path(video_path), ms, config.image_max_side, ffmpeg_path) for ms in used]
    try:
        output = await describer.describe_scene(images, scene_context(segment, selection, used, measurement))
    except VlmError as exc:
        raise DescriberError(str(exc)) from exc
    return SceneDescription(text=output.text, backend=describer.backend, model=describer.model,
                            low_info=output.low_info)
