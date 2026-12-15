"""config/pipeline.yaml 로드·검증.

잘못된 값·오타 키·중복 키는 시작 시 ``ConfigError``로 멈춘다. 숫자를 코드에 두지 않고 이 설정에서 읽는다.
``config_hash``(파일 sha256 앞 12자)는 캐시 키에 들어간다. Windows 체크아웃(CRLF)과 다른 OS(LF)에서
같은 값이 나오도록 줄바꿈을 LF로 맞춘 뒤 계산한다.

기본 설정(pipeline.yaml)에는 CNN 관련 값이 없다. CNN 확장(V3)은 프로필 파일 pipeline.cnn.yaml을
기본 설정 위에 덮어써서 켠다: ``load_config(profiles=[CNN_PROFILE_PATH])``.
덮어쓰기 규칙: 매핑은 키별로 합치고, 목록·값은 프로필의 것으로 바꾼다. 프로필을 쓰면 해시에도 들어간다.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    AfterValidator, BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator, model_validator,
)

from core.explanation.hazard_subtitles.contracts import DescribedHazard
from shared.paths import CONFIG_DIR
from .contracts import (
    HAZARD_TYPES, NEAR_CRITERIA_MEASURES, AgentTool, DetectorSource, HazardType, ReasonCode, Text, VlmBackend,
)

DEFAULT_CONFIG_PATH = CONFIG_DIR / "pipeline.yaml"
CNN_PROFILE_PATH = DEFAULT_CONFIG_PATH.with_name("pipeline.cnn.yaml")   # CNN 확장(V3) 프로필
CNN_TRIGGERS = ("SCORE_MARGIN", "TEMPORAL_FLIP", "EXPLANATION_MISMATCH", "OOD")
SAFE_CLASS = "안전"  # CNN의 안전 클래스는 구간을 만들지 않는다.
WEBPLAYER_SCENE_MAX_CHARS = 240  # 웹플레이어 danger_segments의 scene 상한(docs/specifications/pipeline_schema.md)
WARNING_MAX_CHARS = next(m.max_length for m in DescribedHazard.model_fields["description"].metadata
                         if getattr(m, "max_length", None) is not None)


class ConfigError(ValueError):
    pass


def _unique(values: list) -> list:
    if len(set(values)) != len(values):
        raise ValueError("목록에 중복된 값이 있습니다.")
    return values


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class CnnConfig(Section):
    model: Text
    weights_env: str = Field(pattern=r"^[A-Z_][A-Z0-9_]*$")
    image_size: int = Field(gt=0)
    letterbox_pad: int = Field(ge=0, le=255)
    class_names: Annotated[list[Text], AfterValidator(_unique)] = Field(min_length=2)
    sample_fps: float = Field(gt=0, allow_inf_nan=False)
    threshold: float = Field(gt=0, lt=1)
    min_duration_ms: int = Field(ge=0)
    merge_gap_ms: int = Field(ge=0)
    segment_score: Literal["median", "p75", "mean"]
    gradcam_layer: Text
    score_class: HazardType

    @model_validator(mode="after")
    def validate_classes(self) -> CnnConfig:
        unknown = [name for name in self.class_names if name != SAFE_CLASS and name not in HAZARD_TYPES]
        if unknown:
            raise ValueError(f"class_names에 LUMI 위험 유형이 아닌 이름이 있습니다: {unknown}")
        if self.score_class not in self.class_names:
            raise ValueError("score_class는 class_names 안에 있어야 합니다.")
        return self


class KeyframesConfig(Section):
    count: int = Field(ge=1)
    sample_fps: float = Field(gt=0, allow_inf_nan=False)
    baseline_window_ms: int = Field(ge=0)
    saturation_level: float = Field(gt=0, le=1)
    max_saturated_ratio: float = Field(ge=0, le=1)


class MeasurementConfig(Section):
    sample_fps: float = Field(gt=0, allow_inf_nan=False)


class GradcamConfig(Section):
    region_threshold: float = Field(gt=0, le=1)


class EvidenceConfig(Section):
    keyframes: KeyframesConfig
    measurement: MeasurementConfig
    gradcam: GradcamConfig | None = None    # CNN 확장 프로필에만 있다
    adjacent_scenes: int = Field(ge=0)
    transcript: bool


class VlmConfig(Section):
    backend: VlmBackend
    # openai 백엔드 설정(M7). 모델은 .env의 LUMI_OPENAI_MODEL이 있으면 그 값이 이긴다. gemini는 LUMI_GEMINI_MODEL.
    openai_model: Text = Field(max_length=100)
    timeout_seconds: float = Field(ge=5, le=300, allow_inf_nan=False)
    image_detail: Literal["low", "high", "auto"]
    max_keyframes: int = Field(ge=1)
    image_max_side: int = Field(gt=0)


class ScoreMarginConfig(Section):
    margin: float = Field(ge=0, le=1)


class VlmLowInfoConfig(Section):
    luma_saturated_ratio: float = Field(ge=0, le=1)
    keywords: list[Text] = Field(min_length=1)


class TemporalFlipConfig(Section):
    min_crossings: int = Field(ge=1)


class ExplanationMismatchConfig(Section):
    min_bbox_overlap: float = Field(ge=0, le=1)


class OodConfig(Section):
    percentile: float = Field(gt=0, le=100)


class NearCriteriaConfig(Section):
    """NEAR_CRITERIA(08 §1.1). 기준값 자체는 엔진 PSEConfig(detections.criteria)이고, 여기는 "근처"의 폭만 정한다."""

    relative_margin: float = Field(ge=0, le=1, allow_inf_nan=False)   # 기준값의 ±비율 (정수 측정은 기준값 + 1까지)
    types: Annotated[list[HazardType], AfterValidator(_unique)] = Field(min_length=1)

    @field_validator("types")
    @classmethod
    def validate_types(cls, types: list[str]) -> list[str]:
        unknown = [name for name in types if name not in NEAR_CRITERIA_MEASURES]
        if unknown:
            raise ValueError(f"측정값·기준값 이름이 정해지지 않은 유형입니다: {unknown}. "
                             f"지금은 {', '.join(NEAR_CRITERIA_MEASURES)}만 비교할 수 있습니다.")
        return types


class GateConfig(Section):
    """트리거 이름은 사유 코드와 같다(``getattr(gate, code)``).

    VLM_LOW_INFO는 항상 둔다. CNN 트리거(CNN_TRIGGERS)의 설정은 CNN 확장 프로필에만 있고,
    enabled에 넣은 트리거는 설정이 있어야 한다.
    """

    enabled: Annotated[list[ReasonCode], AfterValidator(_unique)]
    VLM_LOW_INFO: VlmLowInfoConfig
    NEAR_CRITERIA: NearCriteriaConfig | None = None
    SCORE_MARGIN: ScoreMarginConfig | None = None
    TEMPORAL_FLIP: TemporalFlipConfig | None = None
    EXPLANATION_MISMATCH: ExplanationMismatchConfig | None = None
    OOD: OodConfig | None = None

    @model_validator(mode="after")
    def validate_enabled(self) -> GateConfig:
        missing = [code for code in self.enabled if getattr(self, code) is None]
        if missing:
            hint = (f" CNN 트리거는 CNN 확장 프로필({CNN_PROFILE_PATH.name})에 있습니다."
                    if set(missing) & set(CNN_TRIGGERS) else "")
            raise ValueError(f"enabled에 넣은 트리거의 설정이 없습니다: {missing}.{hint}")
        return self


class AreaPhrase(Section):
    min_pct: float = Field(ge=0, le=100, allow_inf_nan=False)
    text: Text


class SubtitlesConfig(Section):
    warning_max_chars: int = Field(ge=1, le=WARNING_MAX_CHARS)  # 기존 경고 자막 계약보다 길 수 없다
    scene_line_max_chars: int = Field(ge=1, le=WEBPLAYER_SCENE_MAX_CHARS)
    reason_line_max_chars: int = Field(ge=1)
    banned_phrases: list[Text]
    area_phrases: list[AreaPhrase] = Field(min_length=1)

    @field_validator("area_phrases")
    @classmethod
    def validate_area_phrases(cls, phrases: list[AreaPhrase]) -> list[AreaPhrase]:
        bounds = [phrase.min_pct for phrase in phrases]
        if any(high <= low for high, low in zip(bounds, bounds[1:])):
            raise ValueError("area_phrases는 min_pct가 큰 것부터 겹치지 않게 적어야 합니다.")
        if bounds[-1] != 0:
            raise ValueError("area_phrases의 마지막 min_pct는 0이어야 모든 면적을 덮습니다.")
        return phrases


class AgentConfig(Section):
    enabled: bool                    # true면 파이프라인 작업 안에서 불확실 구간마다 자동으로 보강
    max_tool_calls: int = Field(ge=1)
    adjacent_scenes: int = Field(ge=1)
    composite_frames: int = Field(ge=2)
    clahe_clip_limit: float = Field(gt=0, allow_inf_nan=False)
    clahe_tiles: int = Field(ge=1)
    priorities: dict[ReasonCode, list[AgentTool]]

    @field_validator("priorities")
    @classmethod
    def validate_priorities(cls, priorities: dict[str, list[str]]) -> dict[str, list[str]]:
        for reason, tools in priorities.items():
            if not tools or len(set(tools)) != len(tools):
                raise ValueError(f"agent.priorities.{reason}에는 도구를 하나 이상, 중복 없이 적어야 합니다.")
        return priorities


class PipelineConfig(Section):
    pipeline_version: Text
    detector_sources: dict[HazardType, DetectorSource]
    cnn: CnnConfig | None = None            # CNN 확장 프로필에만 있다
    evidence: EvidenceConfig
    vlm: VlmConfig
    uncertainty_gate: GateConfig
    subtitles: SubtitlesConfig
    agent: AgentConfig
    _config_hash: str = PrivateAttr(default="")

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @model_validator(mode="after")
    def validate_sources(self) -> PipelineConfig:
        missing = [name for name in HAZARD_TYPES if name not in self.detector_sources]
        if missing:
            raise ValueError(f"detector_sources에 판정 소스가 없는 유형이 있습니다: {missing}")
        if not self.cnn_hazard_types():
            return self
        if self.cnn is None or self.evidence.gradcam is None:
            raise ValueError(f"cnn으로 판정하는 유형이 있으면 cnn·evidence.gradcam 설정이 필요합니다: "
                             f"{self.cnn_hazard_types()}. CNN 확장 프로필({CNN_PROFILE_PATH.name})을 함께 읽으세요.")
        # CNN 임계값·점수 설정은 score_class 하나에 대한 것이다. 다른 유형까지 CNN으로 판정하려면
        # 유형별 설정을 먼저 추가해야 하므로, 같은 임계값을 조용히 재사용하지 않고 멈춘다.
        unsupported = [name for name in self.cnn_hazard_types() if name != self.cnn.score_class]
        if unsupported:
            raise ValueError(f"cnn으로 판정할 수 있는 유형은 cnn.score_class({self.cnn.score_class})뿐입니다: {unsupported}")
        return self

    def cnn_hazard_types(self) -> list[str]:
        return [name for name in HAZARD_TYPES if self.detector_sources.get(name) == "cnn"]


class _UniqueKeyLoader(yaml.SafeLoader):
    """PyYAML은 중복 키를 조용히 덮어쓰므로 직접 거부한다."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(None, None, f"중복된 키: {key!r}", key_node.start_mark)
            seen.add(key)
        return super().construct_mapping(node, deep)


def config_hash_of(raw: bytes, *profiles: bytes) -> str:
    """기본 설정 하나면 그 파일의 해시. 프로필을 덮어쓰면 프로필 내용까지 해시에 넣는다."""
    digest = hashlib.sha256(raw.replace(b"\r\n", b"\n"))
    for profile in profiles:
        digest.update(b"\n--- profile ---\n" + profile.replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]


def apply_profile(base: Mapping, profile: Mapping) -> dict:
    """프로필을 기본 설정 위에 덮어쓴다. 매핑은 키별로 합치고, 목록·값은 프로필의 것으로 바꾼다."""
    merged = dict(base)
    for key, value in profile.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = apply_profile(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_mapping(path: Path, kind: str) -> tuple[bytes, dict]:
    try:
        raw = path.read_bytes()
        data = yaml.load(raw.decode("utf-8-sig"), Loader=_UniqueKeyLoader)
    except OSError as exc:
        raise ConfigError(f"파이프라인 {kind} 파일을 읽을 수 없습니다: {path}") from exc
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"파이프라인 {kind} 파일 형식이 올바르지 않습니다 ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"파이프라인 {kind}의 최상위는 키-값 매핑이어야 합니다: {path}")
    return raw, data


def load_config(path: str | Path | None = None, *, profiles: Sequence[str | Path] = ()) -> PipelineConfig:
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw, data = _read_mapping(path, "설정")
    profile_raws = []
    for profile in map(Path, profiles):
        profile_raw, profile_data = _read_mapping(profile, "프로필")
        data = apply_profile(data, profile_data)
        profile_raws.append(profile_raw)
    try:
        config = PipelineConfig.model_validate(data)
    except ValidationError as exc:
        details = "\n".join(f"- {'.'.join(map(str, error['loc'])) or '(최상위)'}: {error['msg']}"
                            for error in exc.errors())
        names = " + ".join(str(p) for p in (path, *profiles))
        raise ConfigError(f"파이프라인 설정 값이 올바르지 않습니다 ({names}):\n{details}") from exc
    config._config_hash = config_hash_of(raw, *profile_raws)
    return config
