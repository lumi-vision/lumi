"""Independent evidence for a caller-verified video and original time range."""

from dataclasses import dataclass
from enum import StrEnum
import math
from pathlib import Path
from statistics import median

from ..config import MeasurementConfig
from . import EvidenceError
from .measure import REVISION, a1_source, pattern_frames
from .pattern_worker import ANALYSIS_MAX_WIDTH, VIEW_PROFILE


@dataclass(frozen=True)
class SceneRange:
    media_id: str
    segment_id: str
    start_ms: int
    end_ms: int

    def __post_init__(self):
        if not self.media_id or not self.segment_id or not 0 <= self.start_ms < self.end_ms:
            raise ValueError("영상 ID, 구간 ID와 유효한 원본 시간 범위가 필요합니다.")


class MeasurementStatus(StrEnum):
    VALID = "valid"
    ZERO = "zero"
    PATTERN_UNCONFIRMED = "pattern_unconfirmed"
    MISSING = "missing"
    FAILED = "failed"
    NOT_RUN = "not_run"
    UNSUPPORTED = "unsupported"
    NOT_COMPARABLE = "not_comparable"


@dataclass(frozen=True)
class MetricObservation:
    status: MeasurementStatus
    value: float | None
    unit: str
    aggregation: str
    samples: int = 0


@dataclass(frozen=True)
class PatternObservation:
    scene: SceneRange
    status: MeasurementStatus
    metrics: dict[str, MetricObservation]
    sample_fps: float | None = None
    sampled_ms: tuple[int, ...] = ()
    source: str = a1_source(REVISION)
    revision: str = REVISION
    viewing_profile: str = VIEW_PROFILE
    analysis_max_width: int = ANALYSIS_MAX_WIDTH
    comparison: MeasurementStatus = MeasurementStatus.NOT_COMPARABLE
    limitation: str = ("기존 알고리즘과 시청 설정으로 표본 프레임을 별도 측정한 값입니다. "
                       "시야 면적·노출 시간·다른 엔진 기준 충족 여부를 확인할 수 없습니다.")


def finite_number(value, upper=math.inf):
    if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= upper:
        return value
    return None


def summarize_observation(scene: SceneRange, frames: list[dict], sample_fps: float) -> PatternObservation:
    if not isinstance(frames, list) or any(not isinstance(frame, dict) for frame in frames):
        raise EvidenceError("정적 패턴 프레임 형식을 확인할 수 없습니다.")
    areas, pairs, frequencies, sampled_ms = [], [], [], []
    has_pattern = False
    for frame in frames:
        ms = frame.get("ms")
        if (type(ms) is not int or not scene.start_ms <= ms < scene.end_ms
                or sampled_ms and ms < sampled_ms[-1]):
            raise EvidenceError("측정 프레임의 원본 시간 범위를 확인할 수 없습니다.")
        sampled_ms.append(ms)
        area = finite_number(frame.get("area"), 1.0)
        pair_count = frame.get("pairs")
        if area is not None:
            areas.append(100 * area)
        if type(pair_count) is int and pair_count >= 0:
            pairs.append(pair_count)
            if pair_count > 0:
                has_pattern = True
                frequency = finite_number(frame.get("cpd"))
                # The active worker estimates cpd only for a qualified pattern.
                if frequency is not None and frequency > 0:
                    frequencies.append(frequency)

    def summary(values, unit, aggregation, precision, *, cpd=False):
        if not values:
            return MetricObservation(status if cpd and status == MeasurementStatus.PATTERN_UNCONFIRMED
                                     else MeasurementStatus.MISSING, None, unit, aggregation)
        value = median(values)
        shown = value if precision is None else round(value, precision)
        # Preserve a positive measured value if rounding would represent it as zero.
        return MetricObservation(MeasurementStatus.VALID if value else MeasurementStatus.ZERO,
                                 shown or value, unit, aggregation, len(values))

    if has_pattern:
        status = MeasurementStatus.VALID
    elif pairs:
        status = MeasurementStatus.PATTERN_UNCONFIRMED
    else:
        status = MeasurementStatus.MISSING
    metrics = {
        "pattern_area": summary(areas, "% of screen", "median of sampled frame areas", 2),
        "pattern_pairs": summary(pairs, "pairs", "median of sampled frame pair counts", None),
        "pattern_cpd": summary(frequencies, "cycles/degree", "median of sampled frames with valid cpd", 3, cpd=True),
    }
    return PatternObservation(scene, status, metrics, sample_fps, tuple(sampled_ms))


async def measure_independent_pattern(video_path: Path, scene: SceneRange, config: MeasurementConfig | None,
                                      *, supported: bool = True) -> PatternObservation:
    """Use this only after resolving video_path to the supplied scene's media identity."""
    if not supported:
        return PatternObservation(scene, MeasurementStatus.UNSUPPORTED, {})
    if config is None:
        return PatternObservation(scene, MeasurementStatus.NOT_RUN, {})
    try:
        frames = await pattern_frames(video_path, scene.start_ms, scene.end_ms, config)
        return summarize_observation(scene, frames, config.sample_fps)
    except (EvidenceError, OSError):
        return PatternObservation(scene, MeasurementStatus.FAILED, {}, config.sample_fps)
