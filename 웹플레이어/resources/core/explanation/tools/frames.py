"""VLM에 보낼 키프레임 JPEG. 기존 extract_jpeg로 추출한 뒤 vlm.image_max_side로 줄인다.

외부 API에는 이렇게 선택된 JPEG만 보낸다(원본 영상은 복사·업로드하지 않는다).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import cv2
import numpy as np

from core.explanation.hazard_subtitles.media import MediaError, extract_jpeg

from . import EvidenceError

JPEG_QUALITY = 90


def shrink_jpeg(image: bytes, max_side: int) -> bytes:
    frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise EvidenceError("키프레임 이미지를 읽지 못했습니다.")
    height, width = frame.shape[:2]
    if max(height, width) <= max_side:
        return image
    scale = max_side / max(height, width)
    resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise EvidenceError("키프레임 이미지를 줄이지 못했습니다.")
    return encoded.tobytes()


async def keyframe_jpeg(video_path: Path, timestamp_ms: int, max_side: int, ffmpeg_path: str | None = None) -> bytes:
    try:
        image = await extract_jpeg(Path(video_path), timestamp_ms, ffmpeg_path)
    except MediaError as exc:
        raise EvidenceError(str(exc)) from exc
    return await asyncio.to_thread(shrink_jpeg, image, max_side)
