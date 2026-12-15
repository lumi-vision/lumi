"""8클래스 CNN 탐지 어댑터 (메인 환경, torch 없음).

cnn_worker를 검출 전용 Python에서 실행해 프레임별 클래스 확률을 받고, pipeline.yaml의 cnn 설정으로 구간을 만든다.
- 점수는 argmax가 아니라 score_class(기본: 정적 공간 패턴)의 softmax 확률이다(PLAN 부록 A 주의점 1).
- 프레임 i는 [t_i, t_i + 1000/sample_fps) 구간을 대표한다(영상 끝에서 자름).
- 확률 ≥ threshold인 연속 프레임을 묶고, 간격 ≤ merge_gap_ms면 합친 뒤, 길이 < min_duration_ms는 버린다.
- 구간 점수 = 구간 안 모든 샘플(병합으로 들어온 간격 프레임 포함)의 segment_score 요약값, score_max = 최댓값.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Sequence

from ..config import PipelineConfig
from ..contracts import DetectedSegment, ModelInfo
from .base import DetectorError, run_detector_worker, segment_id

WORKER_MODULE = "core.explanation.detectors.cnn_worker"
WORKER_TIMEOUT_S = 900
WORKER_BATCH_SIZE = 16
PROB_TOLERANCE = 1e-3  # 워커가 확률을 소수점 6자리로 반올림한다


@dataclass(frozen=True)
class FrameProbabilities:
    """영상 전체의 프레임별 클래스 확률(시간 불안정 트리거·캘리브레이션에도 쓴다)."""

    model: ModelInfo
    class_names: tuple[str, ...]
    sample_fps: float
    duration_ms: int
    times_ms: tuple[int, ...]
    probs: tuple[tuple[float, ...], ...]
    device: str

    @classmethod
    def from_worker(cls, payload: dict, expected_classes: Sequence[str]) -> FrameProbabilities:
        try:
            frames = cls(
                model=ModelInfo.model_validate(payload["model"]),
                class_names=tuple(payload["class_names"]), sample_fps=float(payload["sample_fps"]),
                duration_ms=payload["duration_ms"], times_ms=tuple(payload["times_ms"]),
                probs=tuple(tuple(float(p) for p in row) for row in payload["probs"]),
                device=str(payload["device"]),
            )
            frames._validate(tuple(expected_classes))
        except (KeyError, TypeError, ValueError) as exc:
            raise DetectorError(f"CNN 검출 결과 형식이 올바르지 않습니다: {exc}") from exc
        return frames

    def _validate(self, expected_classes: tuple[str, ...]) -> None:
        if self.class_names != expected_classes:
            raise ValueError(f"클래스 순서가 설정과 다릅니다: {list(self.class_names)}")
        if not self.times_ms or len(self.times_ms) != len(self.probs):
            raise ValueError("프레임 시각과 확률 개수가 맞지 않습니다.")
        if any(type(t) is not int for t in (*self.times_ms, self.duration_ms)):
            raise ValueError("시각은 정수 ms여야 합니다.")
        if self.times_ms[0] < 0 or any(b <= a for a, b in zip(self.times_ms, self.times_ms[1:])):
            raise ValueError("프레임 시각은 0 이상이고 증가해야 합니다.")
        if self.duration_ms <= self.times_ms[-1]:
            raise ValueError("영상 길이가 마지막 프레임 시각보다 짧습니다.")
        for row in self.probs:
            if len(row) != len(self.class_names):
                raise ValueError("확률 개수가 클래스 수와 다릅니다.")
            if any(not -PROB_TOLERANCE <= p <= 1 + PROB_TOLERANCE for p in row) or \
                    abs(sum(row) - 1) > PROB_TOLERANCE:
                raise ValueError("softmax 확률이 아닙니다.")

    def series(self, class_name: str) -> list[float]:
        index = self.class_names.index(class_name)
        return [min(1.0, max(0.0, row[index])) for row in self.probs]


def summarize(values: Sequence[float], method: str) -> float:
    if not values:
        raise ValueError("요약할 확률이 없습니다.")
    if method == "mean":
        return fmean(values)
    quantile = {"median": 0.5, "p75": 0.75}[method]
    ordered = sorted(values)
    position = quantile * (len(ordered) - 1)
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def group_frames(times_ms: Sequence[int], values: Sequence[float], *, threshold: float, min_duration_ms: int,
                 merge_gap_ms: int, frame_ms: int, end_ms: int) -> list[tuple[int, int, int, int]]:
    """확률 시계열을 구간으로 묶는다. 반환: (start_ms, end_ms, 첫 프레임 index, 끝 index(제외))."""
    runs: list[tuple[int, int, int, int]] = []
    for index, (time_ms, value) in enumerate(zip(times_ms, values)):
        if value < threshold:
            continue
        frame_end = min(time_ms + frame_ms, end_ms)
        if runs and runs[-1][3] == index:
            runs[-1] = (runs[-1][0], frame_end, runs[-1][2], index + 1)
        else:
            runs.append((time_ms, frame_end, index, index + 1))
    merged: list[tuple[int, int, int, int]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] <= merge_gap_ms:
            merged[-1] = (merged[-1][0], run[1], merged[-1][2], run[3])
        else:
            merged.append(run)
    return [run for run in merged if run[1] - run[0] >= min_duration_ms]


def segments_from_probabilities(media_id: str, frames: FrameProbabilities,
                                config: PipelineConfig) -> list[DetectedSegment]:
    if not config.cnn_hazard_types():
        return []
    cnn = config.cnn
    if not math.isclose(frames.sample_fps, cnn.sample_fps):
        raise DetectorError("CNN 샘플링 간격이 설정과 다릅니다.")
    class_id = frames.class_names.index(cnn.score_class)
    values = frames.series(cnn.score_class)
    groups = group_frames(frames.times_ms, values, threshold=cnn.threshold, min_duration_ms=cnn.min_duration_ms,
                          merge_gap_ms=cnn.merge_gap_ms, frame_ms=round(1000 / frames.sample_fps),
                          end_ms=frames.duration_ms)
    segments = []
    for start_ms, end_ms, first, stop in groups:
        span, rows = values[first:stop], frames.probs[first:stop]
        segments.append(DetectedSegment(
            segment_id=segment_id(media_id, len(segments) + 1), start_ms=start_ms, end_ms=end_ms,
            hazard_type=cnn.score_class, source="cnn", model=frames.model,
            score=summarize(span, cnn.segment_score), score_max=max(span), threshold=cnn.threshold,
            extra={
                "class_id": class_id, "segment_score": cnn.segment_score,
                "frame_probs": {"fps": frames.sample_fps, "start_ms": frames.times_ms[first], "values": span},
                "frame_times_ms": list(frames.times_ms[first:stop]),
                "class_means": {name: round(fmean(row[k] for row in rows), 6)
                                for k, name in enumerate(frames.class_names)},
            },
        ))
    return segments


class CnnDetector:
    source = "cnn"

    def __init__(self, config: PipelineConfig, *, timeout_s: float = WORKER_TIMEOUT_S) -> None:
        if config.cnn is None or config.evidence.gradcam is None:
            raise DetectorError("CNN 설정이 없습니다. CNN 확장 프로필(pipeline.cnn.yaml)을 함께 읽은 설정으로 만드세요.")
        self.config = config
        self.timeout_s = timeout_s

    def weights_path(self) -> Path:
        name = self.config.cnn.weights_env
        value = os.getenv(name, "").strip()
        if not value:
            raise DetectorError(f"CNN 가중치 경로를 환경변수 {name}에 설정하세요.")
        path = Path(value).expanduser()
        if not path.is_file():
            raise DetectorError(f"{name}가 가리키는 CNN 가중치 파일이 없습니다.")
        return path

    def model_info(self) -> ModelInfo:
        """캐시 키용 모델 정보. version = 가중치 파일 sha256 앞 12자."""
        version = hashlib.sha256(self.weights_path().read_bytes()).hexdigest()[:12]
        return ModelInfo(name=self.config.cnn.model, version=version)

    async def _run_worker(self, video_path: Path, mode: str, extra_args: list[str]) -> dict:
        cnn = self.config.cnn
        expected = self.model_info()
        stdout = await run_detector_worker(WORKER_MODULE, [
            "--mode", mode, "--video", str(video_path), "--weights", str(self.weights_path()),
            "--model", cnn.model, "--image-size", str(cnn.image_size), "--pad", str(cnn.letterbox_pad),
            "--device", os.getenv("LUMI_DETECTOR_DEVICE", "cpu"), *extra_args,
        ], timeout_s=self.timeout_s, name="CNN")
        try:
            payload = json.loads(stdout)
            model = ModelInfo.model_validate(payload["model"])
        except (ValueError, KeyError, TypeError) as exc:
            raise DetectorError("CNN 검출 결과 형식이 올바르지 않습니다.") from exc
        if model != expected:
            raise DetectorError("CNN 워커가 설정과 다른 모델·가중치를 사용했습니다.")
        return payload

    async def infer(self, video_path: Path) -> FrameProbabilities:
        payload = await self._run_worker(video_path, "probs", [
            "--sample-fps", repr(self.config.cnn.sample_fps), "--batch-size", str(WORKER_BATCH_SIZE)])
        return FrameProbabilities.from_worker(payload, self.config.cnn.class_names)

    async def gradcam(self, video_path: Path, keyframes_ms: Sequence[int]) -> list[dict]:
        """score_class의 Grad-CAM 요약(키프레임별 bbox·concentration). 히트맵은 워커 밖으로 나오지 않는다."""
        cnn = self.config.cnn
        payload = await self._run_worker(video_path, "gradcam", [
            "--keyframes-ms", ",".join(str(int(ms)) for ms in keyframes_ms),
            "--target-index", str(cnn.class_names.index(cnn.score_class)),
            "--gradcam-layer", cnn.gradcam_layer,
            "--region-threshold", repr(self.config.evidence.gradcam.region_threshold),
        ])
        try:
            return list(payload["gradcam"])
        except (KeyError, TypeError) as exc:
            raise DetectorError("Grad-CAM 결과 형식이 올바르지 않습니다.") from exc

    async def detect(self, video_path: Path, media_id: str) -> list[DetectedSegment]:
        return segments_from_probabilities(media_id, await self.infer(video_path), self.config)
