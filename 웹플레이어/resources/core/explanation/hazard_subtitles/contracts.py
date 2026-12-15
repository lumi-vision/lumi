"""Original-video millisecond contracts and non-overlapping display cues."""

from __future__ import annotations

import math
import unicodedata
from typing import Literal

from shared.schemas import MediaMetadata

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


# 모든 모델과 과거 분석 기록에서 사용하는 유형의 합집합.
# 순서는 웹플레이어 apps/web_player/backend/contracts.py HazardType과 같다.
HAZARD_LABELS: tuple[str, ...] = (
    "휘도 플래시", "교집합", "빠른 장면 전환", "적색 플래시",
    "휘도 연장", "적색 연장", "정적 공간 패턴", "동적 공간 패턴", "공간 패턴",
)


class Hazard(Contract):
    start_ms: int = Field(ge=0, strict=True)
    end_ms: int = Field(gt=0, strict=True)
    risk_types: list[str] = Field(min_length=1, max_length=len(HAZARD_LABELS))

    @model_validator(mode="after")
    def validate_hazard(self) -> Hazard:
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        if any(label not in HAZARD_LABELS for label in self.risk_types):
            raise ValueError("risk_types must use a known LUMI hazard label")
        self.risk_types = sorted(set(self.risk_types))
        return self


class DescribedHazard(Hazard):
    measurements: dict[str, list[dict]] = Field(default_factory=dict)
    event_id: str
    warning_start_ms: int = Field(ge=0)
    representative_ms: int = Field(ge=0)
    description: str = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def validate_times(self) -> DescribedHazard:
        if self.warning_start_ms != max(0, self.start_ms - 3000):
            raise ValueError("warning_start_ms must be exactly 3 seconds before the hazard, clipped to zero")
        if not self.start_ms <= self.representative_ms < self.end_ms:
            raise ValueError("representative_ms must lie inside the hazard interval")
        return self


class Cue(Contract):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    text: str

    @model_validator(mode="after")
    def validate_interval(self) -> Cue:
        if self.start_ms >= self.end_ms:
            raise ValueError("Cue start_ms must be less than end_ms")
        return self


class SubtitleResult(Contract):
    media_id: str
    model: str
    time_unit: Literal["ms"] = "ms"
    lead_ms: Literal[3000] = 3000
    duration_ms: int = Field(gt=0)
    metadata: MediaMetadata
    events: list[DescribedHazard]
    subtitles: list[Cue]

    @model_validator(mode="after")
    def validate_timeline(self) -> SubtitleResult:
        if self.metadata.duration_ms != self.duration_ms:
            raise ValueError("Metadata and result duration must match")
        if any(event.end_ms > self.duration_ms for event in self.events):
            raise ValueError("Hazard exceeds media duration")
        previous_end = 0
        for cue in self.subtitles:
            if cue.start_ms < previous_end or cue.end_ms > self.duration_ms:
                raise ValueError("Cues must be ordered, non-overlapping and within the media duration")
            previous_end = cue.end_ms
        if self.subtitles != build_cues(self.events):
            raise ValueError("Cues must match the hazard descriptions and warning times")
        return self


def clean_description(text: str) -> str:
    text = " ".join(unicodedata.normalize("NFC", text).split()).strip()
    if not text or len(text) > 30:
        raise ValueError("장면 설명은 공백 포함 1~30자여야 합니다.")
    return text


def build_cues(events: list[DescribedHazard]) -> list[Cue]:
    """Split at countdown/event boundaries and combine simultaneous warnings."""
    boundaries = set()
    for event in events:
        boundaries.update((event.warning_start_ms, event.start_ms, event.end_ms))
        boundaries.update(max(0, event.start_ms - offset) for offset in (1000, 2000))
    ordered = sorted(boundaries)
    cues: list[Cue] = []
    for start, end in zip(ordered, ordered[1:]):
        lines = []
        for event in events:
            if event.warning_start_ms <= start < event.end_ms:
                phase = (f"{math.ceil((event.start_ms - start) / 1000)}초 뒤"
                         if start < event.start_ms else "현재")
                line = f"[{' · '.join(event.risk_types)} · {phase}] {event.description}"
                if line not in lines:
                    lines.append(line)
        if not lines:
            continue
        text = "\n".join(lines)
        if cues and cues[-1].end_ms == start and cues[-1].text == text:
            cues[-1].end_ms = end
        else:
            cues.append(Cue(start_ms=start, end_ms=end, text=text))
    return cues


def to_srt(cues: list[Cue]) -> str:
    def timestamp(ms: int) -> str:
        seconds, millis = divmod(ms, 1000)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"

    return "\n\n".join(
        f"{index}\n{timestamp(cue.start_ms)} --> {timestamp(cue.end_ms)}\n{cue.text}"
        for index, cue in enumerate(cues, 1)
    ) + ("\n" if cues else "")
