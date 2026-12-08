from typing import Annotated, Literal, get_args

from pydantic import BaseModel, Field, StringConstraints, model_validator


B2_ID = "lumi-partial-b2"
B2_MODEL = {"id": B2_ID, "name": "루미 1.0", "format": "b2", "input_range": "0_1", "builtin": True}
LUMI11_ID = "lumi-partial-1-1"
LUMI11_MODEL = {**B2_MODEL, "id": LUMI11_ID, "name": "루미 1.1"}
# 저장된 작업과 기존 API 클라이언트가 사용하는 영구 식별자.
LUMI12_ID = "lumi-grid-1-2"
LUMI12_MODEL = {**B2_MODEL, "id": LUMI12_ID, "name": "루미 1.2"}
B2_MODELS = {B2_ID: B2_MODEL, LUMI11_ID: LUMI11_MODEL, LUMI12_ID: LUMI12_MODEL}
B2_VERSIONS = {B2_ID: "1.0", LUMI11_ID: "1.1", LUMI12_ID: "1.2"}
APPLE_ID = "reference-apple"
DC_ID = "reference-dc"
REFERENCE_MODELS = {
    APPLE_ID: {**B2_MODEL, "id": APPLE_ID, "name": "선행모델(APPLE)", "format": "reference"},
    DC_ID: {**B2_MODEL, "id": DC_ID, "name": "선행모델(D&C)", "format": "reference"},
}
RUNNER_MODELS = {**B2_MODELS, **REFERENCE_MODELS}
RUNNER_VERSIONS = {**B2_VERSIONS, APPLE_ID: "apple", DC_ID: "dc"}
HazardType = Literal[
    "휘도 플래시", "교집합", "빠른 장면 전환", "적색 플래시",
    "휘도 연장", "적색 연장", "정적 공간 패턴", "동적 공간 패턴",
]
HAZARD_TYPES = get_args(HazardType)
B2_HAZARD_TYPES = {B2_ID: HAZARD_TYPES[:-1], LUMI11_ID: HAZARD_TYPES, LUMI12_ID: HAZARD_TYPES}
RUNNER_HAZARD_TYPES = {**B2_HAZARD_TYPES, APPLE_ID: ("휘도 플래시",), DC_ID: ("휘도 플래시", "적색 플래시")}
HazardSelection = Annotated[list[HazardType], Field(min_length=1, max_length=len(HAZARD_TYPES))]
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


class DangerSegment(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    risk: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    scene: Annotated[str, StringConstraints(strip_whitespace=True, max_length=240)] = ""

    @model_validator(mode="after")
    def validate_time_range(self):
        if self.end <= self.start:
            raise ValueError("위험 구간의 종료 시각은 시작 시각보다 커야 합니다.")
        return self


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
