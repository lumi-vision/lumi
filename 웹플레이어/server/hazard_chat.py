"""Adapt the player's saved analysis to the hazard MCP playback contract."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, ValidationError

from server.contracts import DangerSegment


class HazardQuestion(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]
    video_id: str | None = Field(default=None, max_length=80)
    model_id: str | None = Field(default=None, max_length=80)
    analysis_job_id: str | None = Field(default=None, max_length=80)
    at_seconds: float | None = Field(default=None, ge=0, le=1e8, allow_inf_nan=False)
    view: Literal["original", "result", "compare"] = "original"
    previous_topic: str | None = Field(default=None, max_length=80)


def playback_event(result, at_seconds, view):
    key = "processed_danger_segments" if view == "result" else "danger_segments"
    segments = (result or {}).get(key)
    if not isinstance(segments, list):
        return None, "선택한 영상과 모델에 이 재생 화면의 위험 구간 정보가 아직 없어요."
    matches = []
    for value in segments:
        try:
            segment = DangerSegment.model_validate(value)
        except ValidationError:
            continue
        if segment.start <= at_seconds < segment.end:
            matches.append(segment)
    if not matches:
        return None, "선택한 재생 시각에 기록된 위험 구간이 없어요."
    start = round(max(segment.start for segment in matches) * 1000)
    end = round(min(segment.end for segment in matches) * 1000)
    return {
        "start_ms": start,
        "end_ms": max(start + 1, end),
        "risk_types": list(dict.fromkeys(segment.risk for segment in matches))[:20],
        "scenes": list(dict.fromkeys(segment.scene for segment in matches if segment.scene))[:20],
        "view": "result" if view == "result" else "original",
    }, None
