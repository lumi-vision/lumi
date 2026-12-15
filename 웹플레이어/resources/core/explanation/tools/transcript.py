"""get_transcript: 위험 구간의 대사(선택 기능, 기본 꺼짐 — evidence.transcript: false).

- 꺼져 있으면 null(수집하지 않음).
- 켜져 있으면 구간 [start_ms, end_ms)의 소리만 16 kHz 모노 WAV로 잘라 faster-whisper(stt_worker.py)로 인식한다.
  원본 영상은 복사하지 않고, 잘라 낸 WAV는 임시 폴더에서 지운다. 외부로 보내지 않는다(로컬 모델).
- 소리 트랙이 없거나 말소리가 없으면 null(대사 없음)이다. 지어내지 않는다.
- 인식 환경: LUMI_STT_PYTHON이 있으면 그 Python에서 별도 프로세스로, 없으면 이 프로세스에서(faster-whisper 설치 필요,
  requirements-optional.txt). 모델·장치는 LUMI_STT_MODEL(기본 large-v3-turbo)·LUMI_STT_DEVICE(기본 cpu)·
  LUMI_STT_COMPUTE, 언어는 LUMI_STT_LANGUAGE(기본 ko, und면 자동).
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
from pathlib import Path

from shared.media import VideoProcessingError, resolve_ffmpeg

from ..contracts import DetectedSegment
from . import EvidenceError, stt_worker

MAX_CHARS = 500          # 자막 문장 근거로 넘기는 대사 길이 상한
TIMEOUT_SECONDS = 600
NO_AUDIO = "does not contain any stream"


async def get_transcript(video_path: Path, segment: DetectedSegment, enabled: bool, *,
                         ffmpeg_path: str | None = None) -> str | None:
    if not enabled:
        return None
    with tempfile.TemporaryDirectory(prefix="lumi-stt-") as folder:
        audio = Path(folder) / "segment.wav"
        if not await extract_audio(video_path, segment.start_ms, segment.end_ms, audio, ffmpeg_path):
            return None
        cues = await recognize_speech(audio, os.getenv("LUMI_STT_LANGUAGE", "ko").strip() or "ko")
    text = " ".join(str(cue.get("text", "")).strip() for cue in cues if isinstance(cue, dict)).strip()
    return " ".join(text.split())[:MAX_CHARS] or None


async def extract_audio(video_path: Path, start_ms: int, end_ms: int, target: Path,
                        ffmpeg_path: str | None = None) -> bool:
    """구간 소리를 WAV로 자른다. 소리 트랙이 없으면 False."""
    try:
        process = await asyncio.create_subprocess_exec(
            resolve_ffmpeg(ffmpeg_path), "-v", "error", "-nostdin", "-y",
            "-ss", f"{start_ms / 1000:.3f}", "-t", f"{(end_ms - start_ms) / 1000:.3f}", "-i", str(video_path),
            "-map", "0:a:0?", "-vn", "-sn", "-dn", "-ac", "1", "-ar", "16000", "-f", "wav", str(target),
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        _, stderr = await asyncio.wait_for(process.communicate(), TIMEOUT_SECONDS)
    except (OSError, VideoProcessingError, asyncio.TimeoutError) as exc:
        raise EvidenceError(f"구간 소리를 추출하지 못했습니다: {exc}") from None
    message = stderr.decode("utf-8", errors="replace")
    if process.returncode:
        if NO_AUDIO in message:
            return False
        raise EvidenceError("구간 소리를 추출하지 못했습니다.")
    return target.is_file() and target.stat().st_size > 44   # WAV 머리(44바이트)만 있으면 소리가 없다


async def recognize_speech(audio: Path, language: str) -> list[dict]:
    interpreter = os.getenv("LUMI_STT_PYTHON", "").strip()
    if not interpreter:
        try:
            return await asyncio.to_thread(stt_worker.recognize, str(audio), language)
        except ImportError:
            raise EvidenceError("대사 추출에 faster-whisper가 필요합니다(requirements-optional.txt). "
                                "설치하거나 evidence.transcript를 false로 두세요.") from None
        except Exception as exc:   # 모델 내려받기·디코딩 실패 등은 실패로 기록한다
            raise EvidenceError(f"대사 추출에 실패했습니다: {type(exc).__name__}") from None
    try:
        process = await asyncio.create_subprocess_exec(
            interpreter, "-X", "utf8", str(Path(stt_worker.__file__).resolve()), str(audio), language,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        stdout, _ = await asyncio.wait_for(process.communicate(), TIMEOUT_SECONDS)
    except (OSError, asyncio.TimeoutError):
        raise EvidenceError("대사 추출 환경(LUMI_STT_PYTHON)을 실행하지 못했습니다.") from None
    if process.returncode:
        raise EvidenceError("대사 추출에 실패했습니다. 전사 환경(LUMI_STT_PYTHON)과 모델 경로를 확인해 주세요.")
    try:
        cues = json.loads(stdout.decode("utf-8"))
    except ValueError:
        raise EvidenceError("대사 추출 결과 형식이 올바르지 않습니다.") from None
    if not isinstance(cues, list):
        raise EvidenceError("대사 추출 결과 형식이 올바르지 않습니다.")
    return cues

