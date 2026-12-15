"""루미 실행부: 엔진 환경(LUMI_B2_PYTHON)의 별도 프로세스로 runner/b2_video.py를 돌린다.

kim-gwanuk 웹플레이어 `server/b2_runtime.py`의 실행부를 옮겼다(명세 12 §2.1). 웹 백엔드와 MCP 서버가 함께 쓴다.
엔진 환경에 torch·OpenMP가 있으므로 웹·메인 환경에서 엔진을 import하지 않는다.
"""
import asyncio
from collections import deque
import json
import logging
import os
from pathlib import Path
import signal
import subprocess

from .cache import default_cache_dir
from .catalog import check_request, model_info
from .lock import WAITING, EngineLock
from .result import EngineResult, read_measurements

PACKAGE = Path(__file__).resolve().parent
RUNNER = PACKAGE.parents[2] / "models" / "b2_video.py"
FAILED = "B2 실행에 실패했습니다. 영상 형식과 로컬 실행 환경을 확인해 주세요."
NOT_CONNECTED = "루미 실행 환경이 아직 연결되지 않았습니다."
logger = logging.getLogger(__name__)


class EngineError(RuntimeError):
    """루미 실행 실패. 메시지는 사용자에게 그대로 보여 줄 수 있다."""


def engine_python():
    """엔진 환경의 python 경로(LUMI_B2_PYTHON). 없거나 실행기가 없으면 None."""
    value = os.getenv("LUMI_B2_PYTHON", "").strip()
    return value if value and Path(value).is_file() and RUNNER.is_file() else None


def available():
    return engine_python() is not None


async def stop(process):
    if process.returncode is not None:
        return
    try:
        if os.name == "nt":
            await asyncio.to_thread(subprocess.run, ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            if process.returncode is None:
                process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await process.wait()


async def read_analysis_stderr(stream, on_progress):
    prefix = b"LUMI_PROGRESS "
    diagnostics = deque(maxlen=32)
    while line := await stream.readline():
        if line.startswith(prefix):
            try:
                event = json.loads(line[len(prefix):])
            except (ValueError, UnicodeError):
                continue
            if isinstance(event, dict):
                percent, stage = event.get("percent"), event.get("stage")
                if type(percent) is int and 0 <= percent < 100 and isinstance(stage, str) and 0 < len(stage) <= 120:
                    on_progress(percent, stage)
        else:
            diagnostics.append(line)
    return b"".join(diagnostics)


def job_timeout(model_id=None, analysis_mode="detect"):
    # Long patterns may require seven complete encodes and full rechecks.
    extended = model_id == "lumi-partial-1-1" and analysis_mode == "verify"
    default_seconds = 4 * 3600 if extended else 30 * 60
    return float(os.getenv("LUMI_JOB_TIMEOUT", str(default_seconds)))


def runner_environment(model_id, progress):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env["LUMI_ANALYSIS_PROGRESS"] = "1" if progress is not None else "0"
    if deps := env.get("LUMI_B2_DEPS"):
        env["PYTHONPATH"] = deps + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if bin_dir := env.get("LUMI_B2_FFMPEG_DIR"):
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    return env


async def run_runner(python, video_path, output_path, model_id, *, analysis_mode="verify", hazard_types=None,
                     progress=None) -> dict:
    """실행기를 한 번 돌리고 출력(JSON)을 돌려준다. 실패하면 EngineError."""
    cuda = os.getenv("LUMI_CUDA_PYTHON")
    status = os.getenv("LUMI_DEVICE_STATUS")
    if cuda and status and Path(cuda).is_file():
        for _ in range(120):
            state = Path(status).read_text(encoding="utf8").strip()
            if state != "checking":
                break
            await asyncio.sleep(0.5)
        if state == "cuda":
            try:
                return await run_worker(cuda, video_path, output_path, model_id, analysis_mode,
                                        hazard_types, progress, "cuda")
            except (EngineError, OSError):
                logger.warning("GPU 분석 실패, CPU로 다시 검사합니다.", exc_info=True)
                if progress is not None:
                    progress(0, "GPU를 사용할 수 없어 CPU로 다시 검사 중")
    return await run_worker(python, video_path, output_path, model_id, analysis_mode,
                            hazard_types, progress, None)


async def run_worker(python, video_path, output_path, model_id, analysis_mode,
                     hazard_types, progress, device):
    env = runner_environment(model_id, progress)
    env["LUMI_JOB_TIMEOUT"] = str(job_timeout(model_id, analysis_mode))
    if device:
        env["LUMI_B2_DEVICE"] = device
    logger.info("LUMI engine %s (%s)", model_id, device or "cpu")
    arguments = [python, str(RUNNER), str(video_path), str(output_path), model_info(model_id).runner_version,
                 analysis_mode]
    if hazard_types is not None:
        arguments.append(json.dumps(hazard_types))
    process = await asyncio.create_subprocess_exec(
        *arguments,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env,
        **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}),
    )
    try:
        if progress is None:
            stdout, stderr = await process.communicate()
        else:
            stdout, stderr = await asyncio.gather(
                process.stdout.read(), read_analysis_stderr(process.stderr, progress),
            )
            await process.wait()
    except (Exception, asyncio.CancelledError):
        await stop(process)
        raise
    if process.returncode:
        logger.warning("LUMI subprocess failed: %s", stderr.decode("utf-8", errors="replace")[-2000:])
        try:
            message = json.loads(stdout).get("error")
        except (ValueError, AttributeError):
            message = None
        raise EngineError(message or FAILED)
    try:
        payload = json.loads(stdout)
    except ValueError:
        payload = None
    if not isinstance(payload, dict) or not isinstance(payload.get("kind"), str):
        raise EngineError(FAILED)
    return payload


def check_payload(payload, output_path: Path, hazard_types):
    """실행기 출력이 요청과 맞는지, 보정본 파일이 약속한 자리에 있는지 확인한다."""
    if hazard_types is not None and payload.get("hazard_types") != hazard_types:
        raise EngineError("선택한 위험 유형과 루미 검사 결과의 범위가 일치하지 않아요.")
    strengths = payload.get("verified_strengths") or []
    for index, choice in enumerate(strengths):
        expected = output_path if index == 0 else output_path.with_name(f"strength-{choice.get('reduction_percent')}.mp4")
        candidate = Path(str(choice.get("output_path", ""))).resolve()
        if candidate != expected.resolve() or not candidate.is_file():
            raise EngineError("검증된 감광 후보 파일을 찾을 수 없습니다.")


async def run_engine(video_path, model_id, analysis_mode="detect", hazard_types=None, progress=None, *,
                     output_path, python=None, cache=None) -> EngineResult:
    """루미를 실행한다(명세 12 §2.1).

    output_path: 보정본을 쓸 자리. 그 폴더에 측정 기록(lumi-measurements.json)과 다른 보정 후보도 생긴다.
    progress(percent, stage): 진행 알림(0~99).
    cache: EngineCache면 같은 요청(영상 내용·모델·검사 유형·모드)에 엔진을 한 번만 돌린다(P2).
      캐시를 쓰면 웹·MCP 서버가 함께 쓰는 엔진 작업 잠금도 쓴다(동시에 하나만, P3).
    """
    model = check_request(model_id, analysis_mode, hazard_types)
    python = python or engine_python()
    if not python:
        raise EngineError(NOT_CONNECTED)
    output_path = Path(output_path)

    async def execute(target):
        payload = await run_runner(python, video_path, target, model_id, analysis_mode=analysis_mode,
                                   hazard_types=hazard_types, progress=progress)
        check_payload(payload, target, hazard_types)
        return payload

    if cache is None:
        wait = (lambda: progress(0, WAITING)) if progress is not None else None
        async with EngineLock(default_cache_dir() / "engine.lock").hold(on_wait=wait):
            payload, cached = await execute(output_path), False
    else:
        payload, cached = await cache.run(video_path, model, analysis_mode, hazard_types, output_path, execute,
                                          progress=progress)
        check_payload(payload, output_path, hazard_types)
    return EngineResult(model=model, analysis_mode=analysis_mode, hazard_types=hazard_types, payload=payload,
                        output_dir=output_path.parent, measurements=read_measurements(output_path.parent),
                        cached=cached)
