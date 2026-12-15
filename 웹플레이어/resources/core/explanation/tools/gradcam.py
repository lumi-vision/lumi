"""get_gradcam: 키프레임마다 CNN 대상 클래스(score_class)의 Grad-CAM 요약을 구한다.

계산은 cnn_worker(검출 전용 Python)에서 하고, 원본 특징 맵·히트맵은 밖으로 내보내지 않는다.
결과는 판정에 쓰지 않고 설명 근거(EXPLANATION_MISMATCH 비교 등)로만 쓴다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from ..config import PipelineConfig
from ..contracts import DetectedSegment, GradcamRegion
from ..detectors.base import DetectorError
from ..detectors.cnn_adapter import CnnDetector
from . import EvidenceError


async def get_gradcam(video_path: Path, segment: DetectedSegment, keyframes_ms: Sequence[int],
                      config: PipelineConfig, *, detector: CnnDetector | None = None) -> list[GradcamRegion]:
    if config.cnn is None or config.evidence.gradcam is None:
        # 기본 설정에는 CNN이 없다. 예전 CNN 작업 기록을 조회하더라도 워커를 띄우지 않고 실패로 알린다.
        raise EvidenceError("CNN 확장 프로필(pipeline.cnn.yaml)이 꺼져 있어 Grad-CAM을 계산할 수 없습니다.")
    keyframes = sorted(set(int(ms) for ms in keyframes_ms))
    if not keyframes:
        raise EvidenceError("Grad-CAM을 계산할 키프레임이 없습니다.")
    if any(not segment.start_ms <= ms < segment.end_ms for ms in keyframes):
        raise EvidenceError("키프레임은 위험 구간 안에 있어야 합니다.")
    try:
        items = await (detector or CnnDetector(config)).gradcam(Path(video_path), keyframes)
        regions = [GradcamRegion(ms=item["ms"], bbox=item["bbox"], concentration=item["concentration"])
                   for item in items]
    except DetectorError as exc:
        raise EvidenceError(str(exc)) from exc
    except (KeyError, TypeError, ValidationError) as exc:
        raise EvidenceError("Grad-CAM 결과 형식이 올바르지 않습니다.") from exc
    if sorted(region.ms for region in regions) != keyframes:
        raise EvidenceError("Grad-CAM 결과가 요청한 키프레임과 맞지 않습니다.")
    return sorted(regions, key=lambda region: region.ms)
