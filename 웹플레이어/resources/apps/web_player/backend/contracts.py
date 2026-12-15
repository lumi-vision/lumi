from typing import Annotated, Literal, get_args

from pydantic import BaseModel, Field, StrictBool, StringConstraints, model_validator


B2_ID = "lumi-partial-b2"
B2_MODEL = {"id": B2_ID, "name": "루미 R1", "format": "b2", "input_range": "0_1", "builtin": True}
LUMI11_ID = "lumi-partial-1-1"
LUMI11_MODEL = {**B2_MODEL, "id": LUMI11_ID, "name": "루미 DL"}
R2_ID = "lumi-stft-1-1"
R2_MODEL = {**B2_MODEL, "id": R2_ID, "name": "루미 R2"}
# 저장된 영상과 설명 기록은 기존 ID로 계속 조회한다.
B2_MODELS = {B2_ID: B2_MODEL, R2_ID: R2_MODEL, LUMI11_ID: LUMI11_MODEL}
B2_VERSIONS = {B2_ID: "1.0", R2_ID: "r2", LUMI11_ID: "1.1"}
RUNNER_MODELS = B2_MODELS
RUNNER_VERSIONS = dict(B2_VERSIONS)
PIPELINE_MODELS = B2_MODELS
HazardType = Literal[
    "휘도 플래시", "교집합", "빠른 장면 전환", "적색 플래시",
    "휘도 연장", "적색 연장", "정적 공간 패턴", "동적 공간 패턴", "공간 패턴",
]
HAZARD_TYPES = get_args(HazardType)
B2_HAZARD_TYPES = {B2_ID: HAZARD_TYPES[:7], LUMI11_ID: (*HAZARD_TYPES[:6], "공간 패턴"), R2_ID: HAZARD_TYPES[:8]}
RUNNER_HAZARD_TYPES = dict(B2_HAZARD_TYPES)
HazardSelection = Annotated[list[HazardType], Field(min_length=1, max_length=len(HAZARD_TYPES))]
B2_ENGINE_NAMES = {model_id: f"lumi-{version}" for model_id, version in B2_VERSIONS.items()}  # engine names
SEGMENT_ID_PATTERN = r"^[0-9a-f]{12}-s[0-9]{3,}$"  # pipeline segment ids: media id prefix + index
PIPELINE_FIELDS = frozenset({"reason", "low_info", "segment_id"})  # never part of a LUMI engine result
ROI_ID = "lumi-spectral-roi-1-2"
ROI_MODEL = {"id": ROI_ID, "name": "루미 부분 감광 · ROI", "format": "roi", "input_range": "0_1", "builtin": True}


class Region(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(gt=0, le=1)
    height: float = Field(gt=0, le=1)
    opacity: float = Field(default=0.45, ge=0, le=1)

    @model_validator(mode="after")
    def bounds(self):
        if self.end <= self.start or self.x + self.width > 1.00001 or self.y + self.height > 1.00001:
            raise ValueError("영역의 시간 또는 좌표가 올바르지 않습니다.")
        return self


SCENE_MAX_CHARS = 240
REASON_MAX_CHARS = 60


class DangerSegment(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    risk: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    # M4 (spec 04 §2.1): set only from the explanation pipeline's saved subtitle of this segment. This copy is
    # shown only while the MCP server is off or silent; otherwise the live record wins (pipeline_adapter).
    # The pipeline's warning_line (hazard-type template for the 3-second warning) is not kept here.
    scene: Annotated[str, StringConstraints(strip_whitespace=True, max_length=SCENE_MAX_CHARS)] = ""  # scene_line
    reason: Annotated[str, StringConstraints(strip_whitespace=True, max_length=REASON_MAX_CHARS)] = ""  # reason_line
    low_info: bool = False
    segment_id: Annotated[str, StringConstraints(pattern=SEGMENT_ID_PATTERN)] | None = None

    @model_validator(mode="after")
    def validate_time_range(self):
        if self.end <= self.start:
            raise ValueError("위험 구간의 종료 시각은 시작 시각보다 커야 합니다.")
        return self


class SavedSubtitle(BaseModel):
    """A pipeline `SkipSubtitle` as the web keeps it: `scene_line` → `scene`, `reason_line` → `reason`."""
    scene: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=SCENE_MAX_CHARS)]
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=REASON_MAX_CHARS)]
    low_info: StrictBool
RiskCurve = Annotated[list[tuple[Annotated[float, Field(allow_inf_nan=False)],
                                 Annotated[float, Field(ge=0, le=100)]]], Field(max_length=1024)]


class VerifiedStrength(BaseModel):
    risk_curve: RiskCurve | None = None
    reduction_percent: int = Field(ge=0, le=90)
    output_path: str
    corrections: list[Literal["red_chroma", "temporal", "pattern"]] = Field(default_factory=list, max_length=3)

    def metadata(self, filename: str):
        payload = {"reduction_percent": self.reduction_percent, "filename": filename}
        if self.risk_curve is not None:
            payload["risk_curve"] = self.risk_curve
        if self.corrections:
            payload["corrections"] = self.corrections
        return payload


class Prediction(BaseModel):
    processed_risk_curve: RiskCurve | None = None
    risk_curve: RiskCurve | None = None
    kind: Literal["regions", "video", "detection"]
    regions: list[Region] = Field(default_factory=list, max_length=100000)
    output_path: str | None = None
    danger_segments: list[DangerSegment] | None = Field(default=None, max_length=10000)
    processed_danger_segments: list[DangerSegment] | None = Field(default=None, max_length=10000)
    verified_strengths: list[VerifiedStrength] | None = Field(default=None, max_length=10)
    hazard_types: HazardSelection | None = None

    @model_validator(mode="after")
    def content(self):
        values = [choice.reduction_percent for choice in self.verified_strengths or []]
        if values != sorted(set(values)) or (values and self.kind != "video"):
            raise ValueError("검증 강도는 처리 영상에만 오름차순으로 포함할 수 있습니다.")
        if self.kind == "video" and not self.output_path:
            raise ValueError("처리된 영상 경로가 없습니다.")
        return self


CorrectionStatus = Literal["not_requested", "running", "completed", "no_verified_candidate", "failed", "cancelled"]
CORRECTION_CHECKED = ("completed", "no_verified_candidate")  # the re-check ran to the end: segments have a status


class CorrectionEngine(BaseModel):
    model_id: Literal[B2_ID, R2_ID, LUMI11_ID]
    name: Literal[tuple(B2_ENGINE_NAMES.values())]

    @model_validator(mode="after")
    def same_engine(self):
        if B2_ENGINE_NAMES[self.model_id] != self.name:
            raise ValueError("보정 기록의 엔진 이름이 모델과 맞지 않습니다.")
        return self


class CorrectionStrength(BaseModel):
    reduction_percent: int = Field(ge=0, le=90)
    filename: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._-]{1,120}$")]
    corrections: list[Literal["red_chroma", "temporal", "pattern"]] = Field(default_factory=list, max_length=3)


class CorrectionSegment(BaseModel):
    segment_id: Annotated[str, StringConstraints(pattern=SEGMENT_ID_PATTERN)]
    status: Literal["verified", "failed"]  # V3 may add values (spec 11); never a pass without the same engine


class Correction(BaseModel):
    """`correction` of a LUMI analysis job (spec 02 §5): the dimming re-check of the same engine version.

    Kept on the web job record, since it has a state before the analysis result exists and after it failed.
    `segments` name the explanation pipeline's segment ids, so they appear once the pipeline is attached.
    """
    status: CorrectionStatus
    engine: CorrectionEngine
    verified_strengths: list[CorrectionStrength] = Field(default_factory=list, max_length=10)
    segments: list[CorrectionSegment] = Field(default_factory=list, max_length=10000)

    @model_validator(mode="after")
    def consistent(self):
        if bool(self.verified_strengths) != (self.status == "completed"):
            raise ValueError("검증 통과 후보는 보정 완료 상태에만 있습니다.")
        if self.segments and self.status not in CORRECTION_CHECKED:
            raise ValueError("재검사가 끝난 보정 기록에만 구간 상태가 있습니다.")
        if self.status == "no_verified_candidate" and any(item.status == "verified" for item in self.segments):
            raise ValueError("통과 후보가 없으면 재검사를 통과한 구간도 없습니다.")
        return self


AnalysisMode = Literal["detect", "verify"]


class JobRequest(BaseModel):
    video_id: str
    model_id: str | None = None
    kind: Literal["analysis", "subtitles"]
    analysis_mode: AnalysisMode = "verify"
    hazard_types: HazardSelection | None = None
    language: str = Field(default="ko", pattern=r"^[a-z]{2,3}(-[A-Za-z]{2,4})?$")


class PredictRequest(BaseModel):
    source_url: str
    weights_url: str | None = None
    model_id: str
    format: str = ""
    input_range: Literal["0_1", "minus1_1"] = "0_1"
    job_id: str
    analysis_mode: AnalysisMode = "verify"
    hazard_types: HazardSelection | None = None
