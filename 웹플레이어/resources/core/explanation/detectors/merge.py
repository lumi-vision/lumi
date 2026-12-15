"""detector_sources 설정에 따라 유형별 판정 소스를 고르고, 표시용 Hazard 묶음으로 바꾼다.

- 유형마다 설정된 소스의 구간만 남긴다(예: 정적 공간 패턴은 cnn, 나머지는 vendor).
- 설정이 참조하는 소스의 결과가 빠져 있으면 위험을 놓치지 않도록 오류로 멈춘다.
- 표시용 Hazard는 기존 detector_worker와 같이 시작·끝이 같은 구간의 유형을 묶는다.
  시간이 일부만 겹치는 구간은 따로 두고, 동시에 울리는 경고는 기존 build_cues가 한 자막으로 합친다.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from core.explanation.hazard_subtitles.contracts import Hazard

from ..contracts import HAZARD_TYPES, DetectedSegment
from .base import segment_id


def merge_detections(detections: Mapping[str, Sequence[DetectedSegment]], detector_sources: Mapping[str, str],
                     media_id: str) -> list[DetectedSegment]:
    missing = sorted(set(detector_sources.values()) - set(detections))
    if missing:
        raise ValueError(f"설정에서 판정 소스로 지정했지만 탐지 결과가 없습니다: {missing}")
    chosen = []
    for source, segments in detections.items():
        for segment in segments:
            if segment.source != source:
                raise ValueError(f"{source} 결과에 {segment.source} 구간이 섞여 있습니다.")
            if not segment.segment_id.startswith(f"{media_id[:12]}-"):
                raise ValueError("다른 영상의 구간이 섞여 있습니다.")
            if detector_sources.get(segment.hazard_type) == source:
                chosen.append(segment)
    chosen.sort(key=lambda s: (s.start_ms, s.end_ms, HAZARD_TYPES.index(s.hazard_type), s.source))
    return [s.model_copy(update={"segment_id": segment_id(media_id, i)}) for i, s in enumerate(chosen, 1)]


def to_hazards(segments: Sequence[DetectedSegment]) -> list[Hazard]:
    groups: dict[tuple[int, int], set[str]] = {}
    for segment in segments:
        groups.setdefault((segment.start_ms, segment.end_ms), set()).add(segment.hazard_type)
    return [Hazard(start_ms=start, end_ms=end, risk_types=sorted(types))
            for (start, end), types in sorted(groups.items())]
