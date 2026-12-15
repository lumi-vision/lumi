"""Cancellable representative still extraction from an approved local video."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

from shared.media import VideoProcessingError, resolve_ffmpeg


class MediaError(ValueError):
    pass


async def extract_jpeg(path: Path, timestamp_ms: int, ffmpeg_path: str | None = None) -> bytes:
    try:
        process = await asyncio.create_subprocess_exec(
            resolve_ffmpeg(ffmpeg_path), "-v", "error", "-nostdin",
            "-protocol_whitelist", "file,pipe", "-ss", f"{timestamp_ms / 1000:.3f}",
            "-i", str(path), "-map", "0:V:0", "-frames:v", "1", "-an", "-sn", "-dn",
            "-vf", "scale=w='min(640,iw)':h='min(360,ih)':force_original_aspect_ratio=decrease", "-q:v", "3",
            "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, VideoProcessingError) as exc:
        raise MediaError("대표 이미지 추출 프로그램을 실행하지 못했습니다.") from exc
    try:
        image, _ = await asyncio.wait_for(process.communicate(), 30)
    except (asyncio.CancelledError, TimeoutError) as exc:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.communicate()
        if isinstance(exc, TimeoutError):
            raise MediaError("대표 이미지 추출 제한 시간을 초과했습니다.") from exc
        raise
    if process.returncode or not image.startswith(b"\xff\xd8"):
        raise MediaError("위험 구간에서 대표 이미지를 추출하지 못했습니다.")
    if len(image) > 2 * 1024 * 1024:
        raise MediaError("대표 이미지가 크기 제한을 초과했습니다.")
    return image
