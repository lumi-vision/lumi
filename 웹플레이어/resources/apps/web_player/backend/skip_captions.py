"""Find the saved danger segments of a skipped range.

The caption itself comes from the explanation pipeline (`pipeline_adapter.PipelineLink.describe_skip`).
"""

import math
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from apps.web_player.backend.contracts import DangerSegment


class SkipSceneRequest(BaseModel):
    view: Literal["original", "result", "compare"]
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    strength: int = Field(default=0, ge=0, le=9)  # kept for older clients; captions no longer depend on it

    @model_validator(mode="after")
    def valid_range(self):
        if self.end <= self.start:
            raise ValueError("건너뛰기 구간 종료가 시작보다 늦어야 합니다.")
        return self


def matching_segments(result, selection):
    fields = {
        "original": ("danger_segments",),
        "result": ("danger_segments", "processed_danger_segments"),   # 보정본도 원본 구간을 같은 시각에 건너뛴다(백로그 19)
        "compare": ("danger_segments", "processed_danger_segments"),
    }
    intervals = []
    for field in fields[selection.view]:
        for value in result.get(field) or []:
            try:
                segment = DangerSegment.model_validate(value)
            except ValidationError:
                continue
            intervals.append((segment, field == "danger_segments"))
    for start, end, entries in interval_groups(intervals):
        if math.isclose(start, selection.start, rel_tol=0, abs_tol=1e-6) and math.isclose(
            end, selection.end, rel_tol=0, abs_tol=1e-6
        ):
            original = any(flag for _, flag in entries)
            return original, [segment for segment, flag in entries if flag == original]
    return None


def interval_groups(intervals):
    groups = []
    for segment, tag in sorted(intervals, key=lambda pair: pair[0].start):
        if groups and segment.start <= groups[-1][1]:
            start, end, entries = groups[-1]
            entries.append((segment, tag))
            groups[-1] = start, max(end, segment.end), entries
        else:
            groups.append((segment.start, segment.end, [(segment, tag)]))
    return groups
