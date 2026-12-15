"""게이트형 파이프라인 데이터 계약 (docs/specifications/pipeline_schema.md).

- 시간은 원본 영상 기준 정수 ms, 구간은 [start_ms, end_ms).
- 상위 계층(게이트·자막·에이전트)은 공통 필드만 읽고, 모델 전용 정보는 JSON의 ``model_extra``에 둔다.
  pydantic의 ``BaseModel.model_extra`` 속성과 이름이 겹치므로 파이썬 속성 이름은 ``extra``다.
- 수집하지 못한 근거는 null로 둔다. 빈 문자열·빈 목록으로 채우지 않는다.
- 기존 ``core.explanation.hazard_subtitles.contracts``는 포함(``SubtitleResult``)·변환(``Hazard``)만 한다.
  위험 유형 8종은 그쪽 ``HAZARD_LABELS``와 같아야 한다(M1, 테스트로 확인).
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, get_args

from pydantic import AfterValidator, ConfigDict, Field, ValidationError, field_validator, model_validator

from core.explanation.hazard_subtitles.contracts import Contract, Hazard, SubtitleResult
from knowledge.graph.features import normalize_visual_feature_ids

HazardType = Literal[
    "휘도 플래시", "교집합", "빠른 장면 전환", "적색 플래시",
    "휘도 연장", "적색 연장", "정적 공간 패턴", "동적 공간 패턴", "공간 패턴",
]
HAZARD_TYPES: tuple[str, ...] = get_args(HazardType)

DetectorSource = Literal["cnn", "vendor"]
# NEAR_CRITERIA(M5, docs/spec 08 §1.1): 규칙 엔진 구간의 측정값이 같은 버전 기준값에 가까움. 판정 쪽 경계 표시다.
ReasonCode = Literal["SCORE_MARGIN", "VLM_LOW_INFO", "TEMPORAL_FLIP", "EXPLANATION_MISMATCH", "OOD", "NEAR_CRITERIA"]
REASON_CODES: tuple[str, ...] = get_args(ReasonCode)
# NEAR_CRITERIA 기준 비교 상태. compared가 아니면 판단하지 않은 것(미확보)이다.
# not_comparable: 판정한 엔진이 아닌 다른 엔진으로 잰 측정뿐이라 기준 비교·자막에 쓰지 않음(02 §4, V04).
CriteriaStatus = Literal["compared", "no_measurement", "no_criteria", "not_comparable"]
VlmBackend = Literal["openai", "gemini", "qwen_llama", "fake"]
SubtitleSource = Literal["pipeline", "agent"]
# 실패 사유를 기록하는 단계 이름(SegmentRecord.errors 키).
EvidenceStep = Literal["keyframes", "measurement", "gradcam", "scene", "adjacent", "transcript", "subtitle"]
# Phase 8 에이전트가 쓸 수 있는 도구. 모두 근거 수집용이고, 위험 판정·게이트 사유를 바꾸는 도구는 없다.
AgentTool = Literal["corrected_frames", "median_composite", "adjacent_scenes", "transcript",
                    "measure_pattern", "get_gradcam"]
AGENT_TOOLS: tuple[str, ...] = get_args(AgentTool)
AgentStepStatus = Literal["ok", "failed", "skipped"]

MEDIA_ID_PATTERN = r"^[0-9a-f]{64}$"   # shared.media_identity: sha256 hex
HASH12_PATTERN = r"^[0-9a-f]{12}$"     # 가중치·설정 sha256 앞 12자
SEGMENT_ID_PATTERN = r"^[0-9a-f]{12}-s[0-9]{3,}$"


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("빈 문자열 대신 null을 사용하세요.")
    return value


Text = Annotated[str, AfterValidator(_not_blank)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Millis = Annotated[int, Field(ge=0, strict=True)]
IDENTIFIER_PATTERN = r"^[a-z][a-z0-9_]*$"
Identifier = Annotated[str, Field(pattern=IDENTIFIER_PATTERN)]
Finite = Annotated[float, Field(allow_inf_nan=False)]


class ModelInfo(Contract):
    name: Text
    version: Text


class DetectedSegment(Contract):
    """탐지기 공통 출력. 같은 시간대의 여러 유형은 유형별로 따로 만든다."""

    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True, serialize_by_alias=True)

    segment_id: str = Field(pattern=SEGMENT_ID_PATTERN)
    start_ms: Millis
    end_ms: int = Field(gt=0, strict=True)
    hazard_type: HazardType
    source: DetectorSource
    model: ModelInfo
    score: Probability | None = None
    score_max: Probability | None = None
    threshold: Probability | None = None
    extra: dict[str, Any] = Field(default_factory=dict, alias="model_extra")

    @model_validator(mode="after")
    def validate_segment(self) -> DetectedSegment:
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        scores = (self.score, self.score_max, self.threshold)
        if self.source == "vendor" and any(value is not None for value in scores):
            raise ValueError("vendor 구간은 점수가 없습니다. score·score_max·threshold는 null이어야 합니다.")
        if self.source == "cnn":
            if any(value is None for value in scores):
                raise ValueError("cnn 구간에는 score·score_max·threshold가 모두 필요합니다.")
            if self.score > self.score_max:
                raise ValueError("score는 score_max보다 클 수 없습니다.")
        return self

    def to_hazard(self) -> Hazard:
        """기존 경고 자막 계약으로 변환한다. 여러 유형 묶음은 탐지 결과 병합 단계에서 만든다."""
        return Hazard(start_ms=self.start_ms, end_ms=self.end_ms, risk_types=[self.hazard_type])


class KeyframeQuality(Contract):
    ms: Millis
    luma_mean: Probability
    saturated_ratio: Probability
    sharpness: float = Field(ge=0, allow_inf_nan=False)


class PatternMeasurement(Contract):
    """정적 패턴 측정 요약. 설명 근거로만 쓰고 판정에 쓰지 않는다."""

    area_pct: float = Field(ge=0, le=100, allow_inf_nan=False)
    pairs: int = Field(ge=0)
    cpd: float = Field(ge=0, allow_inf_nan=False)
    source: Text


class GradcamRegion(Contract):
    ms: Millis
    bbox: tuple[Probability, Probability, Probability, Probability]  # 원본 프레임 대비 [x, y, width, height]
    concentration: Probability

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x, y, width, height = bbox
        if width <= 0 or height <= 0:
            raise ValueError("bbox의 width·height는 0보다 커야 합니다.")
        if x + width > 1 + 1e-6 or y + height > 1 + 1e-6:
            raise ValueError("bbox가 프레임 밖으로 나갑니다.")
        return bbox


class SceneDescription(Contract):
    text: Text
    backend: VlmBackend
    model: Text
    low_info: bool


class StoredPatternObservation(Contract):
    """Qualitative observation attached to one analyzed scene. Identity and model live on the parent record."""

    confirmed_feature_ids: tuple[str, ...] | None = None
    frames_ms: tuple[Millis, ...] = Field(min_length=1)
    prompt_version: Text
    scene_key: str = Field(pattern=MEDIA_ID_PATTERN)

    @field_validator("confirmed_feature_ids", mode="before")
    @classmethod
    def filter_features(cls, ids):
        return normalize_visual_feature_ids(ids)

    @property
    def status(self) -> Literal["missing", "unavailable", "unconfirmed", "confirmed"]:
        if "confirmed_feature_ids" not in self.model_fields_set:
            return "missing"
        if self.confirmed_feature_ids is None:
            return "unavailable"
        return "confirmed" if self.confirmed_feature_ids else "unconfirmed"


class AdjacentScenes(Contract):
    prev: list[Text]   # 빈 목록 = 앞(뒤)에 장면이 없음. 수집 실패는 AdjacentScenes 자체를 null로 둔다.
    next: list[Text]


class SegmentEvidence(Contract):
    keyframes_ms: list[Millis] | None = Field(default=None, min_length=1)
    keyframe_quality: list[KeyframeQuality] | None = Field(default=None, min_length=1)
    measurement: PatternMeasurement | None = None
    gradcam: list[GradcamRegion] | None = Field(default=None, min_length=1)
    scene: SceneDescription | None = None
    pattern_observation: StoredPatternObservation | None = Field(default=None, exclude=True)
    adjacent: AdjacentScenes | None = None
    transcript: Text | None = None

    @field_validator("pattern_observation", mode="before")
    @classmethod
    def parse_optional_observation(cls, value):
        if value is None:
            return None
        try:
            return StoredPatternObservation.model_validate(value)
        except ValidationError:
            # An unusable optional observation does not invalidate the recorded decision or scene.
            return None

    @model_validator(mode="after")
    def validate_keyframes(self) -> SegmentEvidence:
        keyframes = self.keyframes_ms or []
        if len(set(keyframes)) != len(keyframes):
            raise ValueError("keyframes_ms에 중복된 시각이 있습니다.")
        if self.keyframes_ms is not None:
            self.keyframes_ms = sorted(self.keyframes_ms)
        chosen = set(keyframes)
        for name in ("keyframe_quality", "gradcam"):
            items = getattr(self, name) or []
            if any(item.ms not in chosen for item in items):
                raise ValueError(f"{name}의 ms는 keyframes_ms에 있는 키프레임이어야 합니다.")
        return self


class CriteriaCheck(Contract):
    """NEAR_CRITERIA가 비교한 값 하나: 구간 프레임 측정의 중앙값과 같은 엔진 버전의 기준값(PSEConfig)."""

    measure: Identifier        # 프레임 측정 열 (pattern_area, pattern_pairs)
    criterion: Identifier      # 기준값 이름 (pattern_area_min, pattern_min_pairs, dynamic_pattern_area_min)
    value: Finite              # 구간 대표값(프레임 측정 중앙값)
    threshold: Finite          # 기준값
    near: bool                 # 기준값 근처인지(uncertainty_gate.NEAR_CRITERIA.relative_margin)


class CriteriaComparison(Contract):
    """NEAR_CRITERIA의 기준 비교 기록(08 §1.1). 판정을 바꾸지 않고, 자막·답변이 기준에 가깝다고 밝힐 때 쓴다.

    status가 compared일 때만 checks가 있다. 그 밖(no_measurement·no_criteria·not_comparable)은 판단하지 않은 것이다.
    """

    status: CriteriaStatus
    checks: list[CriteriaCheck] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_checks(self) -> CriteriaComparison:
        if (self.status == "compared") != bool(self.checks):
            raise ValueError("기준 비교 값(checks)은 status가 compared일 때만, 하나 이상 있어야 합니다.")
        return self

    def near_checks(self) -> list[CriteriaCheck]:
        return [check for check in self.checks if check.near]


class GateDecision(Contract):
    uncertain: bool
    reasons: list[ReasonCode] = Field(default_factory=list)
    config_hash: str = Field(pattern=HASH12_PATTERN)
    # NEAR_CRITERIA가 켜져 있고 그 대상(규칙 엔진이 판정한 대상 유형) 구간일 때만 있다. 그 밖은 null.
    criteria: CriteriaComparison | None = None

    @model_validator(mode="after")
    def validate_reasons(self) -> GateDecision:
        self.reasons = [code for code in REASON_CODES if code in set(self.reasons)]
        if self.uncertain != bool(self.reasons):
            raise ValueError("uncertain은 사유 코드가 있을 때만 true입니다.")
        return self


class SkipSubtitle(Contract):
    """구간 자막 한 벌. 길이 제한·금지 표현은 pipeline.yaml의 subtitles 설정으로 자막 생성 단계에서 검사한다.

    - scene_line·reason_line: 건너뛰기 자막(건너뛴 뒤에 보여 줌). scene_line만 LLM이 쓰고, reason_line은 템플릿.
    - warning_line: 기존 경고 자막(위험 3초 전 예고)의 설명. 위험 유형만으로 만드는 템플릿
      (subtitles.WARNING_TEMPLATES)이며 장면 내용을 담지 않는다. 위험보다 먼저 나오므로 장면을 미리 알려 주면 안 된다.
      정보 부족(low_info)이나 보강 에이전트(source=agent)여도 같은 유형이면 같은 문구다.
    """

    scene_line: Text
    reason_line: Text
    warning_line: Text
    source: SubtitleSource
    low_info: bool


class AgentAction(Contract):
    """에이전트가 사유 코드 하나를 위해 도구 하나를 시도한 기록. skipped는 예산을 쓰지 않는다."""

    reason: ReasonCode
    tool: AgentTool
    status: AgentStepStatus
    detail: Text


class AgentRun(Contract):
    """불확실 구간 보강 결과(Phase 8). 판정·게이트 사유는 바꾸지 않고, 보강한 근거와 자막만 남긴다.

    - scene·adjacent·transcript: 에이전트가 새로 모은 근거. 파이프라인 근거(evidence)는 덮어쓰지 않는다.
      (비어 있던 measurement·gradcam은 근거 조회형 도구와 같은 규칙으로 evidence에 채운다.)
    - pipeline_subtitle: 비교 실험용으로 남긴 보강 전 파이프라인 자막. 보강 후 자막은 SegmentRecord.subtitle(source=agent).
    - error: 보강 후 자막을 만들지 못한 사유. 이때 SegmentRecord.subtitle은 파이프라인 자막을 그대로 둔다.
    """

    actions: list[AgentAction] = Field(default_factory=list)
    tool_calls: int = Field(ge=0)
    budget: int = Field(ge=1)
    exhausted: bool                       # 예산을 다 써서 멈췄다
    resolved: list[ReasonCode] = Field(default_factory=list)   # 보강으로 정보가 충분해진 사유 (VLM_LOW_INFO)
    scene: SceneDescription | None = None
    adjacent: AdjacentScenes | None = None
    transcript: Text | None = None
    pipeline_subtitle: SkipSubtitle | None = None
    error: Text | None = None

    @model_validator(mode="after")
    def validate_run(self) -> AgentRun:
        used = sum(action.status != "skipped" for action in self.actions)
        if used != self.tool_calls or self.tool_calls > self.budget:
            raise ValueError("tool_calls는 건너뛰지 않은 시도 수와 같고 예산을 넘을 수 없습니다.")
        return self


class SegmentRecord(Contract):
    """구간 캐시 1행. subtitle이 null이면 아직 생성하지 않았거나 생성에 실패한 구간이다."""

    media_id: str = Field(pattern=MEDIA_ID_PATTERN)
    segment: DetectedSegment
    evidence: SegmentEvidence = Field(default_factory=SegmentEvidence)
    gate: GateDecision
    subtitle: SkipSubtitle | None = None
    errors: dict[EvidenceStep, Text] = Field(default_factory=dict)  # 수집·생성에 실패한 단계와 사유
    agent: AgentRun | None = None   # 불확실 구간을 에이전트가 보강했을 때만 (Phase 8)
    pipeline_version: Text
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def validate_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("created_at에는 시간대(UTC)가 필요합니다.")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_record(self) -> SegmentRecord:
        if not self.segment.segment_id.startswith(f"{self.media_id[:12]}-"):
            raise ValueError("segment_id는 media_id 앞 12자로 시작해야 합니다.")
        start, end = self.segment.start_ms, self.segment.end_ms
        if any(not start <= ms < end for ms in self.evidence.keyframes_ms or []):
            raise ValueError("키프레임은 위험 구간 [start_ms, end_ms) 안에 있어야 합니다.")
        return self


def uncertain_ratio(records: list[SegmentRecord]) -> float:
    return sum(record.gate.uncertain for record in records) / len(records) if records else 0.0


class PipelineResult(Contract):
    media_id: str = Field(pattern=MEDIA_ID_PATTERN)
    warning: SubtitleResult
    segments: list[SegmentRecord]
    uncertain_ratio: Probability

    @classmethod
    def assemble(cls, warning: SubtitleResult, segments: list[SegmentRecord]) -> PipelineResult:
        return cls(media_id=warning.media_id, warning=warning, segments=segments,
                   uncertain_ratio=uncertain_ratio(segments))

    @model_validator(mode="after")
    def validate_result(self) -> PipelineResult:
        if self.warning.media_id != self.media_id or any(r.media_id != self.media_id for r in self.segments):
            raise ValueError("경고 자막과 모든 구간의 media_id가 같아야 합니다.")
        ids = [record.segment.segment_id for record in self.segments]
        if len(set(ids)) != len(ids):
            raise ValueError("segment_id가 중복되었습니다.")
        if any(record.segment.end_ms > self.warning.duration_ms for record in self.segments):
            raise ValueError("위험 구간이 원본 영상 길이를 넘습니다.")
        if len({record.pipeline_version for record in self.segments}) > 1:
            raise ValueError("한 결과 안의 구간은 같은 pipeline_version이어야 합니다.")
        if not math.isclose(self.uncertain_ratio, uncertain_ratio(self.segments), abs_tol=1e-6):
            raise ValueError("uncertain_ratio가 구간의 게이트 판정과 맞지 않습니다.")
        self.segments = sorted(self.segments, key=lambda r: (r.segment.start_ms, r.segment.end_ms,
                                                            r.segment.hazard_type, r.segment.segment_id))
        return self


# --- 탐지 결과 입력 detections (M2, docs/spec 02 §4) ------------------------------------------------------
# 웹 백엔드가 이미 실행한 루미 R1/R2/DL 판정 결과. 이걸 받으면 파이프라인은 vendor 엔진을 다시 돌리지 않는다.

# 판정 권한이 있는 엔진만 받는다. 실험 모델(ROI 1.2, 업로드 모델)은 받지 않는다(02 §2).
EngineModelId = Literal["lumi-partial-b2", "lumi-stft-1-1", "lumi-partial-1-1"]
EngineName = Literal["lumi-1.0", "lumi-r2", "lumi-1.1"]
ENGINE_NAMES: dict[str, str] = {"lumi-partial-b2": "lumi-1.0", "lumi-stft-1-1": "lumi-r2", "lumi-partial-1-1": "lumi-1.1"}
STATIC_PATTERN = "정적 공간 패턴"
DYNAMIC_PATTERN = "동적 공간 패턴"
PATTERN_SERIES = ("pattern_area", "pattern_pairs", "pattern_cpd")   # 정적 패턴 측정에 쓰는 프레임 측정 열
# NEAR_CRITERIA가 유형마다 비교하는 (프레임 측정 열, 기준값 이름)(08 §1.1). 이름만 정하고 기준 숫자는 코드에 두지 않는다:
# 값은 그 구간을 판정한 엔진 버전의 detections.criteria(PSEConfig)에서 읽는다. 1.1은 정적·동적 패턴이 같은
# pattern_area 열을 쓰고 기준값만 다르다. 플래시·연장 유형은 엔진 측정값 이름이 확인되면 넓힌다(02 §6, 07 R3).
NEAR_CRITERIA_MEASURES: dict[str, tuple[tuple[str, str], ...]] = {
    STATIC_PATTERN: (("pattern_area", "pattern_area_min"), ("pattern_pairs", "pattern_min_pairs")),
    DYNAMIC_PATTERN: (("pattern_area", "dynamic_pattern_area_min"),),
}
INTEGER_MEASURES = ("pattern_pairs",)   # 정수 측정: 기준값 이상 ~ 기준값 + 1까지를 근처로 본다(08 §1.1 "6 → 6~7")
MAX_INPUT_SEGMENTS = 10000          # 웹플레이어 Prediction.danger_segments 상한과 같다
MAX_MEASUREMENT_FRAMES = 1_000_000


def engine_hazard_types(engine: str) -> tuple[str, ...]:
    """엔진 버전이 검사하는 위험 유형. 목록은 코드에 두지 않고 지식그래프(엔진 config.py의 LABEL_*)에서 읽는다(K-4).

    R1과 DL은 각각 7종, R2는 8종이며 공간 패턴 분류가 다르다. 순서는 계약의 HazardType 순서다. 그래프의 유형이 계약에
    없으면(새 버전에서 유형이 생기거나 합쳐짐) 계약부터 고쳐야 하므로 오류로 알린다.
    """
    from knowledge.graph.graph import load_knowledge_graph   # 계약 모듈을 불러올 때 그래프를 읽지 않게

    names = load_knowledge_graph().engine_hazard_types(engine)
    unknown = [name for name in names if name not in HAZARD_TYPES]
    if unknown:
        raise ValueError(f"지식그래프의 {engine} 유형이 계약(HazardType)에 없습니다: {unknown}")
    return tuple(sorted(names, key=HAZARD_TYPES.index))


class DetectionEngine(Contract):
    """판정한 엔진. name·version은 DetectedSegment.model로, viewing은 model_extra.viewing으로 남는다."""

    model_id: EngineModelId
    name: EngineName
    version: Text                                    # 엔진 기준 커밋 또는 버전 문자열
    hazard_types_supported: list[HazardType]
    viewing: dict[Identifier, Text | Finite] | None = None   # 시청 조건(cpd 등 측정의 가정)

    @model_validator(mode="after")
    def validate_engine(self) -> DetectionEngine:
        if ENGINE_NAMES[self.model_id] != self.name:
            raise ValueError(f"model_id {self.model_id}의 엔진 이름은 {ENGINE_NAMES[self.model_id]}입니다.")
        expected = engine_hazard_types(self.name)
        supported = self.hazard_types_supported
        if self.model_id == "lumi-partial-1-1" and set(supported) == set(HAZARD_TYPES[:8]):
            expected = HAZARD_TYPES[:8]  # Previously saved static/dynamic detector measurements.
        if len(set(supported)) != len(supported) or set(supported) != set(expected):
            raise ValueError(f"{self.name}이 검사하는 유형은 {len(expected)}종({', '.join(expected)})입니다.")
        self.hazard_types_supported = list(expected)
        return self


class FrameMeasurements(Contract):
    """판정 엔진이 계산한 프레임 측정(frame_metrics_df). 열마다 frame_ms와 같은 길이이고, 값이 없는 프레임은 null.

    정적 패턴 열(PATTERN_SERIES)은 필수다. 엔진이 내보내는 다른 숫자 열은 그대로 받아 보관한다.
    pattern_area는 화면 대비 비율(0~1)이다.
    """

    model_config = ConfigDict(extra="allow")

    frame_ms: list[Millis] = Field(min_length=1, max_length=MAX_MEASUREMENT_FRAMES)
    pattern_area: list[Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None]
    pattern_pairs: list[Annotated[int, Field(ge=0)] | None]
    pattern_cpd: list[Annotated[float, Field(ge=0, allow_inf_nan=False)] | None]

    @model_validator(mode="after")
    def validate_columns(self) -> FrameMeasurements:
        frames = self.frame_ms
        if any(later <= earlier for earlier, later in zip(frames, frames[1:])):
            raise ValueError("frame_ms는 중복 없이 오름차순이어야 합니다.")
        for name, values in (self.model_extra or {}).items():
            numbers = isinstance(values, list) and all(
                value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value))
                for value in values)
            if not re.fullmatch(IDENTIFIER_PATTERN, name) or not numbers:
                raise ValueError(f"측정 열 {name}은 영문 소문자 이름의 숫자(또는 null) 목록이어야 합니다.")
        wrong = [name for name, values in self.columns().items() if len(values) != len(frames)]
        if wrong:
            raise ValueError(f"측정 열의 길이가 frame_ms와 다릅니다: {wrong}")
        return self

    def columns(self) -> dict[str, list]:
        return {"frame_ms": self.frame_ms, **{name: getattr(self, name) for name in PATTERN_SERIES},
                **(self.model_extra or {})}

    def window(self, start_ms: int, end_ms: int) -> dict[str, list]:
        """구간 [start_ms, end_ms) 안의 프레임만 잘라 낸다."""
        low, high = bisect.bisect_left(self.frame_ms, start_ms), bisect.bisect_left(self.frame_ms, end_ms)
        return {name: list(values[low:high]) for name, values in self.columns().items()}


class InputSegment(Contract):
    """엔진 판정 구간 하나(원본 영상 기준 정수 ms, [start_ms, end_ms)). 초 → ms 변환은 웹 백엔드 어댑터가 한다."""

    start_ms: Millis
    end_ms: int = Field(gt=0, strict=True)
    hazard_type: HazardType
    peak_risk: dict[Identifier, Finite] | None = None   # 1.1 IntervalRecord의 위험 지표. 발작 확률이 아니다

    @model_validator(mode="after")
    def validate_interval(self) -> InputSegment:
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        return self


class Detections(Contract):
    """start_pipeline_analysis의 detections 입력. 한 작업의 판정·측정·기준은 모두 같은 엔진 버전이다(02 §2.1)."""

    engine: DetectionEngine
    hazard_types_checked: list[HazardType] = Field(min_length=1)
    segments: list[InputSegment] = Field(max_length=MAX_INPUT_SEGMENTS)
    measurements: FrameMeasurements | None = None
    criteria: dict[Identifier, Finite] | None = None     # 같은 버전 PSEConfig 기준값

    @model_validator(mode="after")
    def validate_detections(self) -> Detections:
        checked = self.hazard_types_checked
        if len(set(checked)) != len(checked):
            raise ValueError("hazard_types_checked에 중복된 유형이 있습니다.")
        unsupported = [name for name in checked if name not in self.engine.hazard_types_supported]
        if unsupported:
            raise ValueError(f"{self.engine.name}이 검사하지 않는 유형입니다: {unsupported}")
        unchecked = sorted({item.hazard_type for item in self.segments if item.hazard_type not in checked},
                           key=HAZARD_TYPES.index)
        if unchecked:
            raise ValueError(f"검사하지 않은 유형의 구간이 있습니다: {unchecked}")
        keys = [(item.start_ms, item.end_ms, item.hazard_type) for item in self.segments]
        if len(set(keys)) != len(keys):
            raise ValueError("같은 시간·유형의 구간이 중복되었습니다.")
        # 같은 입력이면 순서가 달라도 같은 캐시 키가 되도록 정렬한다.
        self.hazard_types_checked = [name for name in HAZARD_TYPES if name in checked]
        self.segments = sorted(self.segments,
                               key=lambda item: (item.start_ms, item.end_ms, HAZARD_TYPES.index(item.hazard_type)))
        return self

    def digest(self) -> str:
        """캐시 키에 넣는 입력 해시(엔진 버전·검사 유형·구간·측정·기준 전체)."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
