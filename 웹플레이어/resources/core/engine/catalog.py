"""플레이어와 MCP 서버가 함께 쓰는 탐지 모델 목록."""
import re
from dataclasses import dataclass

HAZARD_TYPES = (
    "휘도 플래시", "교집합", "빠른 장면 전환", "적색 플래시",
    "휘도 연장", "적색 연장", "정적 공간 패턴", "동적 공간 패턴", "공간 패턴",
)
ANALYSIS_MODES = ("detect", "verify")  # detect: 원본만 검사(기본), verify: 보정본까지 만든다


@dataclass(frozen=True)
class ModelInfo:
    model_id: str             # 저장된 작업과 API가 쓰는 영구 식별자
    name: str                 # 화면 이름
    engine: str               # 엔진 이름(02 §4 detections.engine.name)
    runner_version: str      # runner/b2_video.py에 넘기는 버전
    hazard_types: tuple[str, ...]
    decision_authority: bool  # 판정 권한: 규칙 기반·딥러닝 기반 모두 판정 결과를 설명 서버에 전달한다.


R2_ID = "lumi-stft-1-1"
DL_ID = "lumi-partial-1-1"
MODELS = {model.model_id: model for model in (
    ModelInfo(R2_ID, "규칙 기반 탐지 모델", "lumi-r2", "r2", HAZARD_TYPES[:8], True),
    ModelInfo(DL_ID, "딥러닝 기반 탐지 모델", "lumi-1.1", "1.1", (*HAZARD_TYPES[:6], "공간 패턴"), True),
)}


ENGINE_LABELS = {model.engine: model.name for model in MODELS.values()}


# Explicit model names only. Values such as 1.1 seconds are measurements.
_ENGINE_MENTIONS = {
    "lumi-r2": re.compile(r"(?<![a-z0-9])(?:r2|lumi-r2)(?![a-z0-9])|규칙\s*기반(?:\s*탐지)?\s*모델", re.I),
    "lumi-1.1": re.compile(r"(?<![a-z0-9])dl(?![a-z0-9])|딥러닝\s*기반(?:\s*탐지)?\s*모델|(?:루미|lumi)[ -]*1\.1(?![.\d])", re.I),
}
_RETIRED = re.compile(r"(?<![a-z0-9])r1(?![a-z0-9])|(?:루미|lumi)[ -]*1\.0(?![.\d])", re.I)


def mentions_other_engine(text, engine):
    return bool(_RETIRED.search(text) or any(
        pattern.search(text) for name, pattern in _ENGINE_MENTIONS.items() if name != engine
    ))


def list_models(*, include_experimental: bool = False) -> list[ModelInfo]:
    """판정 권한이 있는 모델(규칙 기반·딥러닝 기반). 실험 모델은 include_experimental=True일 때만."""
    return [model for model in MODELS.values() if include_experimental or model.decision_authority]


def model_info(model_id: str) -> ModelInfo:
    try:
        return MODELS[model_id]
    except (KeyError, TypeError):
        raise ValueError("알 수 없는 루미 모델입니다.") from None


def check_request(model_id: str, analysis_mode: str, hazard_types) -> ModelInfo:
    """실행 전에 요청을 확인한다. 엔진을 띄우기 전에 거절할 것은 여기서 거절한다."""
    model = model_info(model_id)
    if analysis_mode not in ANALYSIS_MODES:
        raise ValueError("지원하지 않는 루미 분석 모드입니다.")
    if hazard_types is not None:
        if (not isinstance(hazard_types, list) or not hazard_types or len(set(hazard_types)) != len(hazard_types)
                or any(item not in model.hazard_types for item in hazard_types)):
            raise ValueError(f"{model.name}이 검사하는 위험 유형만 고를 수 있어요.")
    return model
