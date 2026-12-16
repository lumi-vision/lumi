"""measure_pattern: 위험 구간의 정적 패턴 수치(면적 비율·줄무늬 쌍 수·cpd).

측정 출처의 우선순위(docs/spec 06 §2.2):
1. 판정 엔진의 프레임 측정: detections.measurements로 받은 값(model_extra.frame_measurements)이 있으면 그것만 쓴다.
   판정한 루미 버전이 계산한 값이라 엔진을 다시 돌리지 않는다. source = "<엔진 이름>@<엔진 버전>".
2. 없을 때만 hamsungdo vendor A1 엔진(pattern_worker)으로 잰다. source = "vendor-vdcorefs@<커밋>".

설명 근거로만 쓰고 판정에 쓰지 않는다. 요약 방식(두 출처 같음):
- area_pct: 프레임 전체의 pattern_area 중앙값(%) — 구간에서 보통 화면의 얼마나 덮였는지
- pairs: 프레임 전체의 pattern_pairs 중앙값
- cpd: 무늬가 잡힌 프레임(pairs > 0)의 pattern_cpd 중앙값, 없으면 0

판정한 엔진과 다른 엔진으로 잰 측정(예: 루미 DL이 판정했는데 detections.measurements가 없어 A1로 잰 값)은
not_comparable이다(02 §4, V04): source에 측정 엔진을 남기고, 기준 비교(NEAR_CRITERIA)와 자막에 쓰지 않는다.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from statistics import median
from typing import Sequence

from core.explanation.hazard_subtitles.detector import REVISION

from ..config import MeasurementConfig
from ..contracts import PATTERN_SERIES, DetectedSegment, PatternMeasurement
from ..detectors.base import DetectorError, run_detector_worker
from ..detectors.vendor_adapter import VENDOR_ENGINE
from . import EvidenceError

PATTERN_WORKER = "core.explanation.tools.pattern_worker"
WORKER_TIMEOUT_S = 600


def _summary(rows: Sequence[tuple[float, int, float | None]], source: str) -> PatternMeasurement:
    """(면적 비율, 쌍 수, cpd) 프레임 목록을 구간 요약으로 만든다."""
    if not rows:
        raise EvidenceError("정적 패턴을 잴 프레임이 없습니다.")
    cpds = [cpd for _, pairs, cpd in rows if pairs > 0 and cpd is not None]
    return PatternMeasurement(
        area_pct=round(100 * median(area for area, _, _ in rows), 2),
        pairs=int(round(median(pairs for _, pairs, _ in rows))),
        cpd=round(median(cpds), 3) if cpds else 0.0,
        source=source,
    )


def a1_source(revision: str) -> str:
    """hamsungdo vendor A1 엔진(pattern_worker)으로 잰 측정의 source."""
    return f"vendor-vdcorefs@{revision[:12]}"


def engine_source(segment: DetectedSegment) -> str:
    """판정 엔진의 프레임 측정(detections.measurements)을 요약한 측정의 source: "<엔진 이름>@<엔진 버전>"."""
    return f"{segment.model.name}@{segment.model.version}"


def same_engine(segment: DetectedSegment, measurement: PatternMeasurement) -> bool:
    """측정이 그 구간을 판정한 규칙 엔진의 것인지. 아니면 not_comparable(기준 비교·자막에 쓰지 않음).

    detections 입력 구간(규칙 기반 탐지 모델과 딥러닝 기반 탐지 모델)은 그 엔진의 프레임 측정만, 내장 A1 엔진이 판정한 구간(detections 없이 부른
    PySide6 경로)은 같은 A1 엔진·같은 리비전의 측정만 같은 엔진이다. CNN 구간은 규칙 엔진 판정이 아니므로 False.
    """
    if segment.source != "vendor":
        return False
    if measurement.source == engine_source(segment):
        return True
    return segment.model.name == VENDOR_ENGINE and measurement.source == a1_source(segment.model.version)


def summarize_pattern(frames: Sequence[dict], revision: str) -> PatternMeasurement:
    return _summary([(float(f["area"]), int(f["pairs"]), float(f["cpd"])) for f in frames], a1_source(revision))


def engine_measurement(segment: DetectedSegment) -> PatternMeasurement | None:
    """detections.measurements로 받은 판정 엔진의 구간 프레임 측정을 요약한다. 받은 측정이 없으면 None.

    측정은 받았는데 이 구간에 값이 있는 프레임이 없으면 다른 엔진으로 대신 재지 않고 실패로 남긴다(버전을 섞지 않음).
    """
    frames = segment.extra.get("frame_measurements")
    if frames is None:
        return None
    try:
        rows = [(float(area), int(pairs), None if cpd is None else float(cpd))
                for area, pairs, cpd in zip(*(frames[name] for name in PATTERN_SERIES), strict=True)
                if area is not None and pairs is not None]
    except (KeyError, TypeError, ValueError) as exc:
        raise EvidenceError("판정 엔진의 프레임 측정 형식이 올바르지 않습니다.") from exc
    if not rows:
        raise EvidenceError("판정 엔진의 프레임 측정에 이 구간의 정적 패턴 값이 없습니다.")
    return _summary(rows, engine_source(segment))


async def measure_pattern(video_path: Path, segment: DetectedSegment, config: MeasurementConfig) -> PatternMeasurement:
    given = engine_measurement(segment)
    if given is not None:
        return given
    try:
        return summarize_pattern(await pattern_frames(video_path, segment.start_ms, segment.end_ms, config), REVISION)
    except (ValueError, KeyError, TypeError) as exc:
        if isinstance(exc, EvidenceError):
            raise
        raise EvidenceError("정적 패턴 측정 결과 형식이 올바르지 않습니다.") from exc


async def pattern_frames(video_path: Path, start_ms: int, end_ms: int, config: MeasurementConfig) -> list[dict]:
    """Read frame measurements from the active worker, independently of detection output."""
    try:
        stdout = await run_detector_worker(PATTERN_WORKER, [
            "--video", str(video_path), "--start-ms", str(start_ms), "--end-ms", str(end_ms),
            "--sample-fps", repr(config.sample_fps), "--device", os.getenv("LUMI_DETECTOR_DEVICE", "cpu"),
        ], timeout_s=WORKER_TIMEOUT_S, name="정적 패턴 측정")
        payload = json.loads(stdout)
        if payload["revision"] != REVISION:
            raise EvidenceError("정적 패턴 측정 엔진 버전이 탐지 엔진과 다릅니다.")
        return payload["frames"]
    except DetectorError as exc:
        raise EvidenceError(str(exc)) from exc
    except (ValueError, KeyError, TypeError) as exc:
        if isinstance(exc, EvidenceError):
            raise
        raise EvidenceError("정적 패턴 측정 결과 형식이 올바르지 않습니다.") from exc
