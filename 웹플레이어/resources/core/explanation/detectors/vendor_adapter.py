"""규칙 엔진(vendor LUMI) 판정을 DetectedSegment로 바꾼다.

두 경로가 있다.
- VendorDetector: hamsungdo에 내장된 A1 엔진(core.explanation.hazard_subtitles.detector.detect_hazards)을 실행한다
  (detections 없이 부른 경우, PySide6 호환). 측정값은 유형별로 model_extra.measurements에 그대로 보관한다.
- DetectionsInput: 웹 백엔드가 이미 실행한 규칙 기반 탐지 모델과 딥러닝 기반 탐지 모델 판정 결과(detections, docs/spec 02 §4)를 그대로 쓴다.
  엔진을 다시 돌리지 않는다. model은 그 엔진의 이름·버전이고, 구간 프레임 측정·기준값·시청 조건·위험 지표는
  model_extra에 둔다(frame_measurements, criteria, viewing, peak_risk).

- EngineRequest(명세 12 P3): MCP 서버의 기본 경로. detections 없이 model_id만 받으면 작업 안에서 core.engine
  결과(웹과 같은 엔진 결과 캐시)로 detections를 만들어 DetectionsInput으로 바꾼다. 내장 A1 엔진은 쓰지 않는다.

규칙 엔진에는 점수가 없으므로 두 경로 모두 score·score_max·threshold는 null이다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Awaitable, Callable

from core.explanation.hazard_subtitles.contracts import Hazard
from core.explanation.hazard_subtitles.detector import REVISION, DetectorError, detect_hazards

from ..contracts import STATIC_PATTERN, DetectedSegment, Detections, ModelInfo
from .base import segment_id

VENDOR_ENGINE = "lumi-lab-rockrovks/vdcorefs"

# The current DL engine emits one RegNetY label. Older static/dynamic records
# use the same engine name, but must retain their original attribution.
DL_ID = "lumi-partial-1-1"
REGNET_Y = "regnet_y_1_6gf_b2_trunc"


def uses_regnet(detections: Detections) -> bool:
    return (detections.engine.model_id == DL_ID
            and "공간 패턴" in detections.engine.hazard_types_supported
            and "공간 패턴" in detections.hazard_types_checked)


DetectFn = Callable[[Path], Awaitable[tuple[list[Hazard], dict]]]


def segments_from_vendor(media_id: str, hazards: list[Hazard], info: dict) -> list[DetectedSegment]:
    model = ModelInfo(name=info.get("engine", VENDOR_ENGINE), version=info.get("revision", REVISION))
    measurements = info.get("measurements", {})
    segments: list[DetectedSegment] = []
    for hazard in sorted(hazards, key=lambda h: (h.start_ms, h.end_ms, h.risk_types)):
        per_interval = measurements.get(f"{hazard.start_ms}-{hazard.end_ms}", {})
        for hazard_type in hazard.risk_types:
            segments.append(DetectedSegment(
                segment_id=segment_id(media_id, len(segments) + 1),
                start_ms=hazard.start_ms, end_ms=hazard.end_ms, hazard_type=hazard_type,
                source="vendor", model=model,
                extra={"measurements": per_interval.get(hazard_type, [])},
            ))
    return segments


def segments_from_detections(media_id: str, detections: Detections) -> list[DetectedSegment]:
    """웹 백엔드가 넘긴 판정 구간을 그대로 DetectedSegment(source=vendor)로 바꾼다(구간은 이미 시간·유형 순)."""
    engine = detections.engine
    model = ModelInfo(name=engine.name, version=engine.version)
    segments: list[DetectedSegment] = []
    for item in detections.segments:
        if item.hazard_type == "공간 패턴" and uses_regnet(detections):
            # Keep the exact classifier interval. A1 measures the image independently.
            segments.append(DetectedSegment(
                segment_id=segment_id(media_id, len(segments) + 1),
                start_ms=item.start_ms, end_ms=item.end_ms, hazard_type=STATIC_PATTERN,
                source="vendor", model=model, extra={"pattern_model": REGNET_Y},
            ))
            continue
        extra: dict = {}
        if detections.measurements is not None:
            extra["frame_measurements"] = detections.measurements.window(item.start_ms, item.end_ms)
        if detections.criteria is not None:
            extra["criteria"] = dict(detections.criteria)
        if engine.viewing is not None:
            extra["viewing"] = dict(engine.viewing)
        if item.peak_risk is not None:
            extra["peak_risk"] = dict(item.peak_risk)
        segments.append(DetectedSegment(
            segment_id=segment_id(media_id, len(segments) + 1),
            start_ms=item.start_ms, end_ms=item.end_ms, hazard_type=item.hazard_type,
            source="vendor", model=model, extra=extra,
        ))
    return segments


class VendorDetector:
    source = "vendor"

    def __init__(self, detect: DetectFn = detect_hazards) -> None:
        self._detect = detect

    async def detect(self, video_path: Path, media_id: str) -> list[DetectedSegment]:
        hazards, info = await self._detect(Path(video_path))
        return segments_from_vendor(media_id, hazards, info)


class EngineRequest:
    """아직 실행하지 않은 core.engine 판정(model_id). 작업이 시작되면 detections로 바뀐다(직접 탐지하지 않는다).

    캐시 키용 버전은 "<엔진 이름>@lumi_engine"이다. 엔진 결과는 영상 내용·model_id로 정해진다(엔진 결과 캐시와 같은 기준).
    """

    source = "vendor"

    def __init__(self, model_id: str, engine_name: str) -> None:
        self.model_id = model_id
        self.version = f"{engine_name}@lumi_engine"
        if model_id == DL_ID:
            self.version += f";static={REGNET_Y}"

    async def detect(self, video_path: Path, media_id: str) -> list[DetectedSegment]:
        raise DetectorError("lumi_engine 판정을 아직 받지 못했습니다.")


class DetectionsInput:
    """detections 입력으로 만든 vendor 탐지기. 엔진을 실행하지 않고 입력 구간만 돌려준다."""

    source = "vendor"

    def __init__(self, detections: Detections) -> None:
        self.detections = detections
        self.digest = detections.digest()
        # 캐시 키용 버전: 엔진 이름·버전 + 입력 해시(검사 유형·구간·측정·기준까지). 다르면 다른 작업이다.
        self.version = f"{detections.engine.name}@{detections.engine.version};detections={self.digest}"
        if uses_regnet(detections):
            self.version += f";static={REGNET_Y}"

    async def detect(self, video_path: Path, media_id: str) -> list[DetectedSegment]:
        return segments_from_detections(media_id, self.detections)
