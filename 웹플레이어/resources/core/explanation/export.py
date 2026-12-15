"""웹플레이어(lumi-lab-kim-gwanuk) danger_segments 형식으로 내보내기.

형식(docs/specifications/pipeline_schema.md): {"start": 초, "end": 초, "risk": 위험 유형, "scene": scene_line(240자 이내)}.
구간마다 한 항목이다. 자막 생성에 실패한 구간도 빠뜨리지 않고, scene에 실패 사실을 그대로 적는다.
"""

from __future__ import annotations

from typing import Any

from .contracts import PipelineResult
from .subtitles import MISSING_SCENE_LINE


def to_danger_segments(result: PipelineResult) -> list[dict[str, Any]]:
    return [{
        "start": record.segment.start_ms / 1000,
        "end": record.segment.end_ms / 1000,
        "risk": record.segment.hazard_type,
        "scene": record.subtitle.scene_line if record.subtitle is not None else MISSING_SCENE_LINE,
    } for record in result.segments]
