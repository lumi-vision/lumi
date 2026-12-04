"""Run a published reference model and validate its final encoded candidate."""
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .apple import Apple, transfer
from .kaya import Kaya, coefficients, correct


GENERAL = "휘도 플래시"
RED = "적색 플래시"
LABELS = {"general": GENERAL, "red": RED, "both": "일반·적색 혼합 점멸"}


@contextmanager
def frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("선행모델에서 영상 스트림을 열 수 없습니다.")
        def decode():
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield frame
        yield decode()
    finally:
        cap.release()


@dataclass
class Scan:
    kinds: list
    points: list
    parameters: list
    levels: list
    size: tuple


def scan(path, model, fps, count, selected, on_frame, *, collect):
    apple = model == "apple"
    detector = Apple(fps) if apple else Kaya(fps)
    kinds, points, parameters, levels = [], [], [], []
    size = None
    with frames(path) as video:
        for i, frame in enumerate(video):
            size = frame.shape[1], frame.shape[0]
            if apple:
                score, previous = detector.frame(frame)
                kind = "general" if score > 1 else None
                if collect:
                    parameters.append(previous)
            else:
                general, red = detector.frame(frame)
                g, r = general > 3 and GENERAL in selected, red > 3 and RED in selected
                kind = "both" if g and r else "general" if g else "red" if r else None
                # D&C returns event counts, not a calibrated percentage.
                score = 100 if kind else 0
                if collect:
                    levels.append((cv2.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))[0],
                                   cv2.mean(frame)[2]))
            kinds.append(kind)
            points.append(score)
            if on_frame:
                on_frame(i + 1)
    if len(kinds) != count or size is None:
        raise ValueError("원본 시간축과 디코딩한 프레임 수가 일치하지 않습니다.")
    return Scan(kinds, points, parameters, levels, size)


def runs(kinds):
    start = 0
    for kind, group in groupby(kinds):
        end = start + sum(1 for _ in group)
        if kind:
            yield start, end, kind
        start = end


def render_kaya(stream, original, write):
    groups = iter(runs(original.kinds))
    group = next(groups, None)
    factors = None
    window = deque()
    left = 0
    count = len(original.kinds)
    for i in range(count):
        while left + len(window) < min(count, i + 2):
            frame = next(stream, None)
            if frame is None:
                raise ValueError("보정 중 영상 디코딩이 조기에 끝났습니다.")
            window.append(frame)
        if group and i == group[0]:
            start, end, kind = group
            # The reference includes two context frames on either side in the
            # segment statistics for general and mixed correction.
            pad = 0 if kind == "red" else 2
            levels = original.levels[max(0,start-pad):min(count,end+pad)]
            factors = coefficients(*np.mean(levels, axis=0))
        frame = window[i-left]
        if group and group[0] <= i < group[1]:
            write(correct(frame, list(window), group[2], factors))
            if i + 1 == group[1]:
                group = next(groups, None)
        else:
            write(frame)
        if i >= 2:
            window.popleft()
            left += 1


def process(source, destination, model, mode, hazard_types, *, report, helpers):
    probe, source_timing, encoder, progress_cls, publish, thin = helpers
    source, destination = Path(source), Path(destination)
    supported = (GENERAL,) if model == "apple" else (GENERAL, RED)
    if hazard_types is not None and (not hazard_types or set(hazard_types) - set(supported)):
        raise ValueError("선택한 유형은 이 선행모델에서 지원하지 않습니다.")
    selected = set(hazard_types or supported)
    verify = mode == "verify"
    progress = progress_cls(report)
    progress.update(1, "영상 시간축 확인 중")
    count, fps, bounds = probe(source, allow_vfr=True)
    timing = replace(source_timing(source), boundaries=bounds)
    # Timestamp rounding is common even for nominally constant-rate streams.
    # A truly variable cadence needs a separate, validated sampling policy.
    if bounds is not None and any(abs(t-bounds[0]-i/fps) > max(.0015,.02/fps)
                                  for i,t in enumerate(bounds)):
        raise ValueError("이 선행모델은 SDR 고정 프레임률 영상을 지원합니다. 가변 프레임률 변환 방식은 아직 설정되지 않았습니다.")
    times = ([t - bounds[0] + timing.video_delay for t in bounds] if bounds is not None
             else [i / fps + timing.video_delay for i in range(count+1)])
    original = scan(source, model, fps, count, selected,
                    progress.frames(count, 2, 35 if verify else 96, "원본 검사 중"), collect=verify)
    segments = [{"start": times[a], "end": times[b], "risk": LABELS[kind]}
                for a,b,kind in runs(original.kinds)]
    publish(destination, segments)
    result = {"kind": "detection", "danger_segments": segments,
              "risk_curve": thin(list(zip(times, original.points)))}
    if hazard_types is not None:
        result["hazard_types"] = hazard_types
    if not verify:
        return result
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("선행모델 보정본을 저장하려면 FFmpeg가 필요합니다.")
    with TemporaryDirectory(prefix="reference-", dir=destination.parent) as tmp:
        candidate = Path(tmp) / "candidate.mp4"
        callback = progress.frames(count, 36, 68, "전체 화면 보정 및 인코딩 중")
        with encoder(source, candidate, *original.size, fps, ffmpeg, timing, on_frame=callback) as write:
            with frames(source) as stream:
                if model == "apple":
                    for frame, params in zip(stream, original.parameters, strict=True):
                        write(frame if params is None else cv2.LUT(frame, transfer(*params)))
                else:
                    render_kaya(stream, original, write)
        n, encoded_fps, encoded_bounds = probe(candidate, allow_vfr=True)
        if n != count or abs(encoded_fps / fps - 1) > .001:
            raise ValueError("보정본 재검사에서 영상 시간축이 달라졌습니다.")
        encoded_times = (np.asarray(encoded_bounds) - encoded_bounds[0] if encoded_bounds is not None
                         else np.arange(n+1) / encoded_fps)
        if np.max(np.abs(encoded_times - (np.asarray(times) - times[0]))) > .002:
            raise ValueError("보정본의 프레임 표시 시각이 원본과 다릅니다.")
        checked = scan(candidate, model, encoded_fps, count, selected,
                       progress.frames(count, 69, 97, "인코딩된 보정본 재검사 중"), collect=False)
        if any(checked.kinds):
            return result
        candidate.replace(destination)
        result.update(kind="video", output_path=str(destination), processed_danger_segments=[],
                      processed_risk_curve=thin(list(zip(times, checked.points))))
    return result
