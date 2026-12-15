"""Local scene cuts and bounded, scene-aligned representative frames.

FFmpeg's frame-difference ``scene`` score detects visual cuts. Long shots are
also divided to bound caption dwell time; neither operation infers semantics.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from shared.media import VideoProcessingError, _run, resolve_ffmpeg
from shared.schemas import AnalysisOptions, FrameSample, MediaMetadata, SceneInterval


SCAN_TIMEOUT_SECONDS = 300


def _intervals_from_cuts(
    duration_ms: int, cuts_ms: list[int], options: AnalysisOptions,
) -> list[SceneInterval]:
    """Merge very close cuts, then split long shots without dropping the tail."""
    boundaries = [0]
    for timestamp in sorted(set(cuts_ms)):
        if timestamp <= 0 or timestamp >= duration_ms:
            continue
        if timestamp - boundaries[-1] >= options.min_scene_ms:
            boundaries.append(timestamp)
    if len(boundaries) > 1 and duration_ms - boundaries[-1] < options.min_scene_ms:
        boundaries.pop()
    boundaries.append(duration_ms)
    result = []
    for start, end in zip(boundaries, boundaries[1:]):
        pieces = max(1, math.ceil((end - start) / options.max_scene_ms))
        # Distribute duration so a long shot does not leave an avoidable tiny tail.
        for index in range(pieces):
            result.append(SceneInterval(
                start_ms=start + (end - start) * index // pieces,
                end_ms=start + (end - start) * (index + 1) // pieces,
            ))
            if len(result) > options.max_frames:
                raise VideoProcessingError(
                    f"장면 수가 분석 프레임 한도({options.max_frames}개)를 초과했습니다. "
                    "max_frames를 늘리거나 max_scene_ms를 늘려 다시 분석하세요. "
                    "영상 뒷부분을 생략하지 않습니다."
                )
    return result


async def detect_scenes(
    path: Path, metadata: MediaMetadata, options: AnalysisOptions,
    ffmpeg_path: str | None = None,
) -> list[SceneInterval]:
    """Detect hard visual cuts on every decoded frame, on the original timeline.

    Scaling reduces processing cost without decimating short cuts. FFmpeg PTS is
    rebased to zero to match QMediaPlayer's timeline for nonzero-start containers.
    Cancellation and scan timeout terminate/reap the child through ``_run``.
    """
    if metadata.duration_ms <= 0:
        raise VideoProcessingError("영상 길이가 유효하지 않습니다.")
    if not options.scene_detection:
        return _intervals_from_cuts(metadata.duration_ms, [], options)
    binary = resolve_ffmpeg(ffmpeg_path)
    filters = (
        "scale=w='min(320,iw)':h=-2,setpts=PTS-STARTPTS,"
        f"select='gt(scene,{options.scene_threshold:.6f})',showinfo"
    )
    code, _, stderr = await _run([
        binary, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info",
        "-i", str(path), "-map", "0:V:0", "-an", "-sn", "-dn",
        "-vf", filters, "-fps_mode", "passthrough", "-f", "null", "-",
    ], timeout=SCAN_TIMEOUT_SECONDS)
    if code:
        raise VideoProcessingError(f"장면 전환 감지에 실패했습니다: {stderr[-1500:]}")
    cuts = []
    for value in re.findall(r"\bpts_time:([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)", stderr):
        timestamp = float(value)
        if math.isfinite(timestamp):
            cuts.append(round(timestamp * 1000))
    return _intervals_from_cuts(metadata.duration_ms, cuts, options)


async def extract_scene_frames(
    path: Path, metadata: MediaMetadata, output_dir: Path,
    options: AnalysisOptions, scenes: list[SceneInterval],
    ffmpeg_path: str | None = None,
) -> list[FrameSample]:
    """Extract one JPEG in every scene, with no fallback into a different scene.

    A midpoint seek is attempted first, then the scene's start. The output time
    limit prevents borrowing a later scene's frame when no PTS lies in a short
    interval. ``timestamp_ms`` records the requested position, as in media.py.
    """
    if not options.extract_frames:
        return []
    if len(scenes) > options.max_frames:
        raise VideoProcessingError("장면 수가 max_frames 한도를 초과했습니다.")
    output_dir.mkdir(parents=True, exist_ok=True)
    binary = resolve_ffmpeg(ffmpeg_path)
    samples = []
    previous_end = 0
    for index, scene in enumerate(scenes):
        if scene.start_ms < previous_end or scene.end_ms > metadata.duration_ms:
            raise VideoProcessingError("대표 프레임을 추출할 장면 시간축이 유효하지 않습니다.")
        previous_end = scene.end_ms
        midpoint = (scene.start_ms + scene.end_ms) // 2
        if metadata.fps > 0:
            midpoint = max(scene.start_ms, int(math.floor(midpoint * metadata.fps / 1000) * 1000 / metadata.fps))
        midpoint = min(scene.end_ms - 1, midpoint)
        candidates = list(dict.fromkeys([midpoint, scene.start_ms]))
        target = output_dir / f"scene_{index:04d}_{scene.start_ms:012d}.jpg"
        last_error = ""
        for timestamp in candidates:
            # Never accidentally accept a previous attempt's partial JPEG.
            target.unlink(missing_ok=True)
            code, _, stderr = await _run([
                binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-ss", f"{timestamp / 1000:.6f}", "-i", str(path),
                "-map", "0:V:0", "-t", f"{(scene.end_ms - timestamp) / 1000:.6f}",
                "-frames:v", "1", "-an", "-sn", "-dn",
                "-vf", "scale=w='min(640,iw)':h=-2", "-pix_fmt", "yuvj420p",
                "-q:v", "3", str(target),
            ], timeout=60)
            if not code and target.is_file() and target.stat().st_size > 0:
                samples.append(FrameSample(
                    timestamp_ms=timestamp, path=str(target.resolve()),
                    scene_start_ms=scene.start_ms, scene_end_ms=scene.end_ms,
                ))
                break
            last_error = stderr[-1500:] or "이 장면 안에 디코딩 가능한 프레임이 없습니다."
        else:
            target.unlink(missing_ok=True)
            raise VideoProcessingError(
                f"장면 {index + 1} ({scene.start_ms}~{scene.end_ms}ms)의 프레임 추출 실패: {last_error}"
            )
    return samples
