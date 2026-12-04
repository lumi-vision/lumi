"""Run the built-in B2 model using the configured local scientific Python."""
import asyncio
from collections import deque
import json
import logging
import os
from pathlib import Path
import signal
import subprocess

from server.contracts import B2_ID, RUNNER_VERSIONS, LUMI20_ID, Prediction

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "colab" / "b2_video.py"
LUMI20_LOCAL_DEPS = ROOT / ".venv" / "lumi20-deps"
logger = logging.getLogger(__name__)


def local_python():
    value = os.getenv("LUMI_B2_PYTHON", "").strip()
    return value if value and Path(value).is_file() and RUNNER.is_file() else None


def available():
    return bool(local_python() or (os.getenv("LUMI_B2_REMOTE") == "1" and os.getenv("COLAB_API_URL")))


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


async def run_prediction(python, source, destination, model_id, *, analysis_mode="verify", hazard_types=None,
                         on_progress=None):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env["LUMI_ANALYSIS_PROGRESS"] = "1" if on_progress is not None else "0"
    env["LUMI_SCENE_PREPASS"] = "1" if all(
        Path(env.get(name, "")).expanduser().is_file()
        for name in ("LUMI_SCENE_SERVER", "LUMI_SCENE_MODEL", "LUMI_SCENE_PROJECTOR")
    ) else "0"
    if deps := env.get("LUMI_B2_DEPS"):
        env["PYTHONPATH"] = deps + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if model_id == LUMI20_ID:
        for deps_dir in (LUMI20_LOCAL_DEPS, ROOT / ".venv" / "lumi12-deps"):
            if deps_dir.is_dir():
                paths = [env.get("PYTHONPATH"), str(deps_dir)]
                env["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
                break
    if bin_dir := env.get("LUMI_B2_FFMPEG_DIR"):
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    arguments = [python, str(RUNNER), str(source), str(destination), RUNNER_VERSIONS[model_id], analysis_mode]
    if hazard_types is not None:
        arguments.append(json.dumps(hazard_types))
    process = await asyncio.create_subprocess_exec(
        *arguments,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env,
        **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}),
    )
    try:
        if on_progress is None:
            stdout, stderr = await process.communicate()
        else:
            stdout, stderr = await asyncio.gather(
                process.stdout.read(), read_analysis_stderr(process.stderr, on_progress),
            )
            await process.wait()
    except (Exception, asyncio.CancelledError):
        await stop(process)
        raise
    if process.returncode:
        logger.warning("B2 subprocess failed: %s", stderr.decode("utf-8", errors="replace")[-2000:])
        try:
            message = json.loads(stdout).get("error")
        except (ValueError, AttributeError):
            message = None
        raise RuntimeError(message or "B2 실행에 실패했습니다. 영상 형식과 로컬 실행 환경을 확인해 주세요.")
    result = Prediction.model_validate_json(stdout)
    if hazard_types is not None and result.hazard_types != hazard_types:
        raise RuntimeError("선택한 위험 유형과 루미 검사 결과의 범위가 일치하지 않아요.")
    return result


async def infer(source, destination, model_id=B2_ID, *, analysis_mode="verify", hazard_types=None, on_progress=None):
    python = local_python()
    if not python:
        raise RuntimeError("루미 실행 환경이 아직 연결되지 않았습니다.")
    result = await run_prediction(
        python, source, destination, model_id, analysis_mode=analysis_mode, hazard_types=hazard_types,
        on_progress=on_progress,
    )
    strengths = []
    for choice in result.verified_strengths or []:
        candidate = Path(choice.output_path).resolve()
        expected = destination if not strengths else destination.with_name(f"strength-{choice.reduction_percent}.mp4")
        if candidate != expected.resolve() or not candidate.is_file():
            raise RuntimeError("검증된 감광 후보 파일을 찾을 수 없습니다.")
        strengths.append(choice.metadata(candidate.name))
    data = {"kind": result.kind, "danger_segments": [segment.model_dump() for segment in result.danger_segments or []],
            "verified_strengths": strengths}
    if result.risk_curve is not None:
        data["risk_curve"] = result.risk_curve
    if result.kind == "video":
        if result.processed_risk_curve is not None:
            data["processed_risk_curve"] = result.processed_risk_curve
        data["filename"] = destination.name
        data["processed_danger_segments"] = []
    return data
