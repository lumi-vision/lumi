"""Cancel/reap the pinned local LUMI worker before any image description."""

import asyncio
import json
import os
import subprocess
from pathlib import Path

from shared.config import PROJECT_ROOT
from .contracts import Hazard

REVISION = "8f70d413b7cece00bf310158c836dff6dc46359f"


class DetectorError(ValueError):
    pass


ENGINE_VENV = "lumi-engine-venv"   # 루미 엔진 환경(requirements-engine.txt, setup.cmd가 만든다)


def engine_env_python() -> Path:
    """루미 엔진 환경의 python: LUMI_B2_PYTHON, 비우면 %USERPROFILE%/lumi-engine-venv."""
    configured = os.getenv("LUMI_B2_PYTHON", "").strip()
    return Path(configured) if configured else Path.home() / ENGINE_VENV / "Scripts" / "python.exe"


def detector_python() -> Path:
    """검출 워커(옛 위험 자막 기능의 vendor 검출, 파이프라인의 정적 패턴 측정·CNN 실험 워커)용 python.

    기본은 루미 엔진 환경과 같다. LUMI_DETECTOR_PYTHON은 옛 위험 자막 기능(PySide6 플레이어)·CNN 실험 워커에
    다른 환경(torchvision 등)을 쓸 때만 넣는다.
    """
    configured = os.getenv("LUMI_DETECTOR_PYTHON", "").strip()
    return Path(configured) if configured else engine_env_python()


def detector_ready() -> bool:
    return detector_python().is_file() and (PROJECT_ROOT / "vendor/lumi/vdcorefs/pipeline.py").is_file()


async def detect_hazards(path: Path) -> tuple[list[Hazard], dict]:
    if not detector_ready():
        raise DetectorError("로컬 루미 검출 환경이 없습니다. LUMI_B2_PYTHON(루미 엔진 환경) 설정을 확인하세요.")
    process = await asyncio.create_subprocess_exec(
        str(detector_python()), "-B", "-m", "core.explanation.hazard_subtitles.detector_worker",
        "--video", str(path), "--device", os.getenv("LUMI_DETECTOR_DEVICE", "cpu"),
        "--max-width", "640", cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), 900)
    except (asyncio.CancelledError, TimeoutError) as exc:
        if process.returncode is None:
            process.kill()
        await process.communicate()
        if isinstance(exc, TimeoutError):
            raise DetectorError("로컬 루미 검출 제한 시간을 초과했습니다.") from exc
        raise
    if process.returncode:
        raise DetectorError("로컬 루미 검출 실행에 실패했습니다. 검출 환경과 영상 형식을 확인하세요.")
    try:
        payload = json.loads(stdout)
        if payload["revision"] != REVISION:
            raise ValueError("Unexpected engine")
        hazards = [Hazard.model_validate(item) for item in payload.pop("hazards")]
        return hazards, payload
    except (ValueError, KeyError, TypeError) as exc:
        raise DetectorError("루미 검출 결과 형식이 올바르지 않습니다.") from exc
