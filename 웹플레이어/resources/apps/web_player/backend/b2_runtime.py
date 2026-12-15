"""웹 백엔드의 루미 실행 어댑터. 실행은 저장소 최상위 `core.engine`이 한다(명세 12 §2.1 P1).

이 파일은 엔진 결과를 웹 계약(`Prediction`, 작업 결과 dict)으로 바꾸는 일만 한다.
"""
import asyncio  # noqa: F401  (테스트가 하위 프로세스 생성을 이 이름으로 바꾼다)
from pathlib import Path

from apps.web_player.backend.contracts import B2_ID, PIPELINE_FIELDS, Prediction
from apps.web_player.backend.engine_link import lumi_engine
from core.engine import run as engine_run


def local_python():
    return engine_run.engine_python()


def available():
    import os
    return bool(local_python() or (os.getenv("LUMI_B2_REMOTE") == "1" and os.getenv("COLAB_API_URL")))


async def run_prediction(python, source, destination, model_id, *, analysis_mode="verify", hazard_types=None,
                         on_progress=None):
    """실행기를 한 번 돌려 웹 `Prediction`으로 돌려준다(Colab 워커가 쓴다)."""
    payload = await engine_run.run_runner(python, source, destination, model_id, analysis_mode=analysis_mode,
                                          hazard_types=hazard_types, progress=on_progress)
    result = Prediction.model_validate(payload)
    if hazard_types is not None and result.hazard_types != hazard_types:
        raise RuntimeError("선택한 위험 유형과 루미 검사 결과의 범위가 일치하지 않아요.")
    return result


def web_result(engine_result, destination):
    """EngineResult → 웹 작업 결과(구간은 초, 보정본은 파일 이름)."""
    result = Prediction.model_validate(engine_result.prediction())
    strengths = [choice.metadata(Path(choice.output_path).name) for choice in result.verified_strengths or []]
    segments = [segment.model_dump(exclude=set(PIPELINE_FIELDS)) for segment in result.danger_segments or []]
    data = {"kind": result.kind, "danger_segments": segments, "verified_strengths": strengths}
    if result.risk_curve is not None:
        data["risk_curve"] = result.risk_curve
    if result.kind == "video":
        if result.processed_risk_curve is not None:
            data["processed_risk_curve"] = result.processed_risk_curve
        data["filename"] = destination.name
        data["processed_danger_segments"] = []
    return data


async def infer(source, destination, model_id=B2_ID, *, analysis_mode="verify", hazard_types=None, on_progress=None,
                cache=None):
    python = local_python()
    if not python:
        raise RuntimeError(engine_run.NOT_CONNECTED)
    engine_result = await lumi_engine.run_engine(
        source, model_id, analysis_mode, hazard_types, on_progress, output_path=destination, python=python, cache=cache,
    )
    return web_result(engine_result, destination)
