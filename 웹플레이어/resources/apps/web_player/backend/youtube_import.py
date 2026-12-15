"""Import a single YouTube video into the normal local media library."""

import asyncio
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from fastapi import HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field


class YouTubeImport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    video_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{11}$")


def _too_large(limit):
    return HTTPException(413, f"영상은 {limit // 1048576} MB까지 가져올 수 있습니다.")


def _download(video_id, folder, limit, cancelled):
    try:
        from yt_dlp import YoutubeDL
        from yt_dlp.utils import DownloadError
    except ImportError:
        raise HTTPException(503, "YouTube 가져오기 모듈이 없습니다. 루미 서버 설치를 확인해 주세요.")

    def check_video(info, *, incomplete=False):
        if cancelled.is_set():
            raise HTTPException(408, "가져오기를 취소했습니다.")
        if info.get("is_live") or info.get("live_status") in {"is_live", "is_upcoming", "post_live"}:
            raise HTTPException(422, "실시간 방송과 공개 예정 영상은 가져올 수 없습니다.")
        if info.get("availability") in {"private", "premium_only", "subscriber_only", "needs_auth"}:
            raise HTTPException(403, "로그인이나 별도 권한이 필요한 영상은 가져올 수 없습니다.")
        if info.get("has_drm") is True:
            raise HTTPException(403, "복사 방지된 영상은 가져올 수 없습니다.")

    def check_size(status):
        if cancelled.is_set():
            raise HTTPException(408, "가져오기를 취소했습니다.")
        if (status.get("total_bytes") or 0) > limit or (status.get("downloaded_bytes") or 0) > limit:
            raise _too_large(limit)
        # Count both streams when audio and video are delivered separately.
        if status.get("status") == "finished" and sum(p.stat().st_size for p in folder.glob("clip.*")) > limit:
            raise _too_large(limit)

    # No caller-supplied URLs, cookies, output paths or downloader options.
    options = {
        "allowed_extractors": [r"(?i:youtube)$"],
        "noplaylist": True,
        "geo_bypass": False,
        "cachedir": False,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "socket_timeout": 15,
        "retries": 1,
        "extractor_retries": 1,
        "fragment_retries": 1,
        "match_filter": check_video,
        "progress_hooks": [check_size],
        "outtmpl": str(folder / "clip.%(ext)s"),
        "format": (
            "bv[ext=mp4][vcodec^=avc1][height<=1080]+ba[ext=m4a]/"
            "b[ext=mp4][vcodec^=avc1][height<=1080]/b[ext=webm][height<=1080]"
        ),
        "merge_output_format": "mp4",
    }
    if shutil.which("node"):
        options["js_runtimes"] = {"node": {}}
    ffmpeg = os.getenv("LUMI_B2_FFMPEG_DIR")
    if ffmpeg and Path(ffmpeg).is_dir():
        options["ffmpeg_location"] = ffmpeg
    try:
        with YoutubeDL(options) as client:
            info = client.extract_info("https://www.youtube.com/watch?v=" + video_id, download=True)
    except DownloadError as exc:
        reason = str(exc).lower()
        if "sign in" in reason or "private video" in reason or "members-only" in reason:
            raise HTTPException(403, "YouTube에서 로그인 또는 본인 확인을 요청해 가져오지 못했습니다.") from None
        raise HTTPException(502, "YouTube에서 영상을 받을 수 없습니다. 공개 상태와 지원 형식을 확인해 주세요.") from None

    path = next((p for p in (folder / "clip.mp4", folder / "clip.webm") if p.is_file()), None)
    if not info or info.get("id") != video_id or not path or not path.stat().st_size:
        raise HTTPException(502, "가져온 영상이 비어 있거나 형식이 올바르지 않습니다.")
    if path.stat().st_size > limit:
        raise _too_large(limit)
    title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", info.get("title") or "").strip(" .")[:150]
    return path, (title or video_id) + path.suffix


async def import_video(request: Request, video_id, limit, save):
    cancelled = Event()
    with TemporaryDirectory(prefix="lumi-youtube-") as temp:
        task = asyncio.create_task(asyncio.to_thread(_download, video_id, Path(temp), limit, cancelled))
        try:
            async with asyncio.timeout(15 * 60):
                while not task.done():
                    if await request.is_disconnected():
                        raise HTTPException(408, "가져오기를 취소했습니다.")
                    await asyncio.wait({task}, timeout=0.4)
                path, name = task.result()
                if await request.is_disconnected():
                    raise HTTPException(408, "가져오기를 취소했습니다.")
                with path.open("rb") as stream:
                    return await save(UploadFile(file=stream, filename=name))
        except TimeoutError:
            raise HTTPException(504, "YouTube 영상 가져오기 시간이 초과되었습니다.") from None
        finally:
            cancelled.set()
            # The worker must release the file before TemporaryDirectory cleans it up on Windows.
            if not task.done():
                await asyncio.gather(task, return_exceptions=True)
