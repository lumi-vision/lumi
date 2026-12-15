"""탐지기 공통 인터페이스와 검출 전용 Python 실행 도우미."""

from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path
from typing import Protocol, runtime_checkable

from core.explanation.hazard_subtitles.detector import DetectorError, detector_python
from shared.config import PROJECT_ROOT

from ..contracts import DetectedSegment, DetectorSource

__all__ = ["Detector", "DetectorError", "run_detector_worker", "segment_id"]


@runtime_checkable
class Detector(Protocol):
    """검증된 로컬 영상 경로를 받아 유형별 DetectedSegment를 돌려준다."""

    source: DetectorSource

    async def detect(self, video_path: Path, media_id: str) -> list[DetectedSegment]: ...


def segment_id(media_id: str, index: int) -> str:
    return f"{media_id[:12]}-s{index:03d}"


async def run_detector_worker(module: str, args: list[str], *, timeout_s: float, name: str) -> bytes:
    """기존 vendor 검출과 같은 방식으로 검출 전용 Python에서 모듈을 실행하고 stdout을 돌려준다.

    취소·시간 초과 시 프로세스를 종료하고 회수한다. 실패하면 stderr 마지막 줄을 붙여 DetectorError를 낸다.
    """
    python = detector_python()
    if not python.is_file():
        raise DetectorError(f"{name} 검출 환경이 없습니다. LUMI_B2_PYTHON(또는 LUMI_DETECTOR_PYTHON) 설정을 확인하세요.")
    process = await asyncio.create_subprocess_exec(
        str(python), "-B", "-m", module, *args, cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_s)
    except (asyncio.CancelledError, TimeoutError) as exc:
        if process.returncode is None:
            process.kill()
        await process.communicate()
        if isinstance(exc, TimeoutError):
            raise DetectorError(f"{name} 검출 제한 시간을 초과했습니다.") from exc
        raise
    if process.returncode:
        lines = stderr.decode("utf-8", "replace").strip().splitlines()
        detail = f" ({lines[-1][:200]})" if lines else ""
        raise DetectorError(f"{name} 검출 실행에 실패했습니다{detail}.")
    return stdout
