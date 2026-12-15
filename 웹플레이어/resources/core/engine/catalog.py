"""루미 엔진 모델 목록(명세 12 §2.1 `list_models`).

웹의 `server/contracts.py`(B2_VERSIONS 등)와 같은 값이어야 한다. 웹 테스트가 둘이 같은지 확인한다.
"""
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
    decision_authority: bool  # 판정 권한: R1·R2·DL 모두 판정 결과를 설명 서버에 전달한다.


MODELS = {model.model_id: model for model in (
    ModelInfo("lumi-partial-b2", "루미 R1", "lumi-1.0", "1.0", HAZARD_TYPES[:7], True),
    ModelInfo("lumi-stft-1-1", "루미 R2", "lumi-r2", "r2", HAZARD_TYPES[:8], True),
    ModelInfo("lumi-partial-1-1", "루미 DL", "lumi-1.1", "1.1", (*HAZARD_TYPES[:6], "공간 패턴"), True),
)}


def list_models(*, include_experimental: bool = False) -> list[ModelInfo]:
    """판정 권한이 있는 모델(R1·R2·DL). 실험 모델은 include_experimental=True일 때만."""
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
