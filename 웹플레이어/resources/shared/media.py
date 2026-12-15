"""Cancellable local FFmpeg preprocessing; timestamps are always milliseconds."""

from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

from shared.schemas import AnalysisOptions, FrameSample, MediaMetadata


class VideoProcessingError(RuntimeError):
    """The media cannot be inspected or decoded with the configured tools."""


def resolve_ffmpeg(configured: str | None = None) -> str:
    if configured:
        return configured
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise VideoProcessingError(
            "FFmpeg를 찾을 수 없습니다. imageio-ffmpeg를 설치하거나 LUMI_FFMPEG를 설정하세요."
        ) from exc


async def _run(command: list[str], *, timeout: float = 30) -> tuple[int, str, str]:
    """Never use a shell; kill and reap children on cancellation and timeout."""
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        raise VideoProcessingError(f"영상 처리 프로그램을 실행하지 못했습니다: {exc}") from exc
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
    except (asyncio.CancelledError, TimeoutError) as exc:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.communicate()
        if isinstance(exc, TimeoutError):
            raise VideoProcessingError(f"영상 처리 제한 시간({timeout:g}초)을 초과했습니다.") from exc
        raise
    return (
        process.returncode or 0,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


def _fps(value: str | float | int | None) -> float:
    try:
        numerator, _, denominator = str(value).partition("/")
        result = float(numerator) / float(denominator or 1)
        return result if math.isfinite(result) and result >= 0 else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def _metadata_from_probe(payload: dict) -> MediaMetadata:
    videos = [s for s in payload.get("streams", []) if s.get("codec_type") == "video"]
    # Attached artwork is not a playable video stream.
    videos = [s for s in videos if not s.get("disposition", {}).get("attached_pic")]
    if not videos:
        raise VideoProcessingError("재생 가능한 비디오 스트림이 없습니다.")
    stream = videos[0]
    duration = payload.get("format", {}).get("duration") or stream.get("duration")
    try:
        seconds = float(duration)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid duration")
        return MediaMetadata(
            duration_ms=max(1, round(seconds * 1000)),
            width=int(stream["width"]),
            height=int(stream["height"]),
            fps=_fps(stream.get("avg_frame_rate") or stream.get("r_frame_rate")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise VideoProcessingError("영상의 길이 또는 해상도를 확인할 수 없습니다.") from exc


def _metadata_from_ffmpeg(stderr: str) -> MediaMetadata:
    duration = re.search(r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)", stderr)
    video_lines = [line for line in stderr.splitlines() if "Video:" in line and "attached pic" not in line]
    if not duration or not video_lines:
        raise VideoProcessingError("영상의 길이 또는 비디오 스트림을 확인할 수 없습니다.")
    line = video_lines[0].split("Video:", 1)[1]
    # A stream ID such as [0x1] and codec FourCC such as 0x7634706D are
    # hexadecimal identifiers, not width/height pairs.
    dimensions = re.search(r"(?<![\w.])([1-9]\d{0,5})x([1-9]\d{0,5})(?![\w.])", line)
    rate = re.search(r"([\d.]+)\s+fps\b", line)
    if not dimensions:
        raise VideoProcessingError("영상 해상도를 확인할 수 없습니다.")
    hours, minutes, seconds = (float(part) for part in duration.groups())
    total_ms = round((hours * 3600 + minutes * 60 + seconds) * 1000)
    if total_ms <= 0:
        raise VideoProcessingError("길이가 0인 영상은 분석할 수 없습니다.")
    return MediaMetadata(
        duration_ms=total_ms,
        width=int(dimensions[1]),
        height=int(dimensions[2]),
        fps=_fps(rate[1]) if rate else 0.0,
    )


async def probe_video(
    path: Path,
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
) -> MediaMetadata:
    """Prefer ffprobe JSON; use bundled FFmpeg metadata when ffprobe is absent."""
    probe = ffprobe_path or shutil.which("ffprobe")
    if probe:
        code, stdout, stderr = await _run(
            [probe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]
        )
        if code:
            raise VideoProcessingError(f"FFprobe가 영상을 읽지 못했습니다: {stderr[-1500:]}")
        try:
            return _metadata_from_probe(json.loads(stdout))
        except json.JSONDecodeError as exc:
            raise VideoProcessingError("FFprobe가 유효한 JSON을 반환하지 않았습니다.") from exc
    binary = resolve_ffmpeg(ffmpeg_path)
    code, _, stderr = await _run([binary, "-hide_banner", "-nostdin", "-i", str(path)])
    # FFmpeg exits with 1 when invoked to inspect input without an output file.
    if code not in (0, 1):
        raise VideoProcessingError(f"FFmpeg가 영상을 읽지 못했습니다: {stderr[-1500:]}")
    return _metadata_from_ffmpeg(stderr)


async def extract_frames(
    path: Path,
    metadata: MediaMetadata,
    output_dir: Path,
    options: AnalysisOptions,
    ffmpeg_path: str | None = None,
) -> list[FrameSample]:
    """Sample across the whole original timeline, capped by max_frames.

    These are uniform representative frames, not semantic scene boundaries.
    """
    if not options.extract_frames:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    binary = resolve_ffmpeg(ffmpeg_path)
    count = min(options.max_frames, max(1, math.ceil(metadata.duration_ms / options.segment_ms)))
    timestamps = []
    for index in range(count):
        midpoint = (index + 0.5) * metadata.duration_ms / count
        # Seeking after the final PTS yields no frame, even when the container
        # duration has not ended yet (notably a one-frame, 1fps video).
        if metadata.fps > 0:
            midpoint = math.floor(midpoint * metadata.fps / 1000) * 1000 / metadata.fps
        timestamps.append(min(metadata.duration_ms - 1, int(midpoint)))
    samples: list[FrameSample] = []
    sampled: set[int] = set()
    for index, desired in enumerate(sorted(set(timestamps))):
        # Variable frame rate metadata may overestimate the final frame's PTS.
        # Keep retries bounded, then fall back to the first frame if necessary.
        frame_step = max(1, math.ceil(1000 / metadata.fps)) if metadata.fps > 0 else max(1, desired // 2)
        candidates = list(dict.fromkeys([desired, max(0, desired - frame_step), 0]))
        last_error = ""
        for timestamp in candidates:
            if timestamp in sampled:
                break
            target = output_dir / f"frame_{index:04d}_{timestamp:012d}.jpg"
            code, _, stderr = await _run(
                [
                    binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-ss", f"{timestamp / 1000:.3f}", "-i", str(path),
                    "-map", "0:V:0", "-frames:v", "1", "-an",
                    "-vf", "scale=w='min(640,iw)':h=-2", "-pix_fmt", "yuvj420p",
                    "-q:v", "3", str(target),
                ],
                timeout=60,
            )
            if code:
                last_error = f"{timestamp}ms, 종료 코드 {code}: {stderr[-1500:]}"
                continue
            if target.is_file() and target.stat().st_size > 0:
                samples.append(FrameSample(timestamp_ms=timestamp, path=str(target.resolve())))
                sampled.add(timestamp)
                break
            last_error = f"{timestamp}ms: 프레임이 생성되지 않았습니다. {stderr[-1500:]}"
        else:
            raise VideoProcessingError(
                f"영상에서 디코딩 가능한 대표 프레임을 찾지 못했습니다. {last_error}"
            )
    return sorted(samples, key=lambda sample: sample.timestamp_ms)
