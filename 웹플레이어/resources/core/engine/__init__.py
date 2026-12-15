"""LUMI 엔진 공용 모듈(명세 12 §2.1).

웹 백엔드와 MCP 서버가 같은 루미 엔진·같은 버전·같은 결과를 쓰도록 실행부를 한곳에 둔다.

    run_engine(video_path, model_id, analysis_mode, hazard_types, progress, *, output_path) -> EngineResult
    list_models() -> list[ModelInfo]

모델별 기반 커밋과 변경 사항은 SOURCE.md에 기록한다.
이 패키지는 표준 라이브러리만 쓴다. 엔진은 엔진 환경(LUMI_B2_PYTHON)의 별도 프로세스에서 돈다.
"""
from .catalog import ANALYSIS_MODES, HAZARD_TYPES, MODELS, ModelInfo, list_models, model_info
from .result import (
    MEASUREMENTS_FILE, MEASUREMENTS_FORMAT, EngineResult, EngineResultError, detections_from_measurements,
)
from .run import EngineError, available, engine_python, run_engine
from .cache import EngineCache, default_cache_dir
from .lock import EngineLock
from .digest import DigestMemo

__all__ = [
    "ANALYSIS_MODES", "HAZARD_TYPES", "MODELS", "ModelInfo", "list_models", "model_info",
    "MEASUREMENTS_FILE", "MEASUREMENTS_FORMAT", "EngineResult", "EngineResultError", "detections_from_measurements",
    "EngineError", "available", "engine_python", "run_engine", "EngineCache", "DigestMemo", "EngineLock", "default_cache_dir",
]
