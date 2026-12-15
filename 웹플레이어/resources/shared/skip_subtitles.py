"""게이트형 파이프라인 결과에서 건너뛰기 자막만 꺼내 재생 위치에 맞춰 보여준다.

기존 경고 자막(CaptionTimeline) 흐름과 별개다. 서버가 만든 문장을 바꾸지 않고 그대로 표시하며,
자막 생성에 실패한 구간은 지어내지 않고 실패 사실을 그대로 보여준다.
시간은 원본 영상 기준 정수 ms, 구간은 시작 포함·종료 제외.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_SEGMENTS = 100
MISSING_LINE = "장면 설명을 만들지 못했어요"   # core.explanation.subtitles.MISSING_SCENE_LINE과 같은 문구


@dataclass(frozen=True)
class SkipCue:
    start_ms: int
    end_ms: int
    hazard_type: str
    text: str
    uncertain: bool


@dataclass(frozen=True)
class SkipSubtitleResult:
    media_id: str
    cues: tuple[SkipCue, ...]

    @property
    def uncertain_count(self) -> int:
        return sum(cue.uncertain for cue in self.cues)


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("자막 문장이 비어 있습니다.")
    return value.strip()


def _ms(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("시간은 0 이상의 정수 ms여야 합니다.")
    return value


def parse_pipeline_result(payload: Any) -> SkipSubtitleResult:
    """get_pipeline_result(json) 응답을 검증해 표시용 큐로 바꾼다. 형식이 틀리면 ValueError."""
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise ValueError("파이프라인 결과 형식이 올바르지 않습니다.")
    media_id = _text(payload.get("media_id"))
    records = payload["segments"]
    if len(records) > MAX_SEGMENTS:
        raise ValueError("파이프라인 결과의 구간이 너무 많습니다.")
    cues = []
    for record in records:
        segment, gate, subtitle = record["segment"], record["gate"], record.get("subtitle")
        start, end = _ms(segment["start_ms"]), _ms(segment["end_ms"])
        if end <= start:
            raise ValueError("구간의 종료 시간이 시작 시간보다 커야 합니다.")
        hazard = _text(segment["hazard_type"])
        if subtitle is None:
            text = f"[{hazard}] {MISSING_LINE}"
        else:
            text = f"{_text(subtitle['scene_line'])}\n{_text(subtitle['reason_line'])}"
        if not isinstance(gate.get("uncertain"), bool):
            raise ValueError("게이트 판정 형식이 올바르지 않습니다.")
        cues.append(SkipCue(start, end, hazard, text, gate["uncertain"]))
    cues.sort(key=lambda cue: (cue.start_ms, cue.end_ms, cue.hazard_type))
    return SkipSubtitleResult(media_id, tuple(cues))


class SkipTimeline:
    def __init__(self) -> None:
        self.result: SkipSubtitleResult | None = None

    def load(self, result: SkipSubtitleResult) -> None:
        self.result = result

    def clear(self) -> None:
        self.result = None

    def text_at(self, position_ms: int, media_id: str | None) -> str:
        if self.result is None or media_id != self.result.media_id:
            return ""
        lines: list[str] = []
        for cue in self.result.cues:
            if cue.start_ms <= position_ms < cue.end_ms and cue.text not in lines:
                lines.append(cue.text)
        return "\n".join(lines)
