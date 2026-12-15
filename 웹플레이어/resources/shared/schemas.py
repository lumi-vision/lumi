"""Validated MCP data contracts. All timeline values are milliseconds."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


JobState = Literal["queued", "running", "completed", "failed", "cancelled"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnalysisOptions(Contract):
    segment_ms: int = Field(default=5000, ge=500, le=60000, strict=True)
    extract_frames: bool = True
    max_frames: int = Field(default=120, ge=1, le=2000, strict=True)
    scene_detection: bool = False
    scene_threshold: float = Field(default=0.30, ge=0.01, le=1.0, allow_inf_nan=False)
    min_scene_ms: int = Field(default=500, ge=100, le=5000, strict=True)
    max_scene_ms: int = Field(default=3000, ge=500, le=60000, strict=True)

    @model_validator(mode="after")
    def scene_bounds(self):
        if self.min_scene_ms > self.max_scene_ms:
            raise ValueError("min_scene_ms must not exceed max_scene_ms")
        return self


class CaptionSegment(Contract):
    start_ms: int = Field(ge=0, strict=True)
    end_ms: int = Field(gt=0, strict=True)
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def valid_interval(self):
        if self.start_ms >= self.end_ms:
            raise ValueError("start_ms must be less than end_ms")
        return self


class MediaMetadata(Contract):
    duration_ms: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(ge=0, allow_inf_nan=False)


class SceneInterval(Contract):
    start_ms: int = Field(ge=0, strict=True)
    end_ms: int = Field(gt=0, strict=True)

    @model_validator(mode="after")
    def valid_interval(self):
        if self.start_ms >= self.end_ms:
            raise ValueError("Scene start_ms must be less than end_ms")
        return self


class FrameSample(Contract):
    timestamp_ms: int = Field(ge=0)
    path: str
    scene_start_ms: int | None = Field(default=None, ge=0)
    scene_end_ms: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def frame_interval(self):
        if (self.scene_start_ms is None) != (self.scene_end_ms is None):
            raise ValueError("Both scene bounds must be provided together")
        if self.scene_start_ms is not None and not self.scene_start_ms <= self.timestamp_ms < self.scene_end_ms:
            raise ValueError("Frame timestamp must lie within its scene interval")
        return self


class AgentStep(Contract):
    stage: str
    tool: str
    status: Literal["completed"] = "completed"
    detail: str = ""


class AgentPlanStep(Contract):
    stage: str
    tool: str


class AgentToolsResponse(Contract):
    agent: str
    planning: str
    plan: list[AgentPlanStep]
    local_tools: list[str]
    external_tools: list[dict[str, Any]]


class HazardKnowledgeSource(Contract):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    section: str = Field(min_length=1)


class HazardTypeExplanation(Contract):
    risk_type: str = Field(min_length=1)
    type_id: str | None = None
    description: str = Field(min_length=1)
    found: bool
    sources: list[HazardKnowledgeSource] = Field(default_factory=list)
    scope: Literal["type_meaning"] = "type_meaning"
    generation_status: Literal["retrieved", "generated", "not_found", "unavailable", "failed"] = "retrieved"
    generation_model: str | None = None
    trace_id: str | None = None
    cache_hit: bool = False
    retrieved_definition: str | None = None
    knowledge_version: str | None = None

    @model_validator(mode="after")
    def generated_explanation_has_provenance(self):
        if self.generation_status == "generated" and not (
            self.found and self.type_id and self.sources and self.trace_id
            and self.generation_model and self.retrieved_definition and self.knowledge_version
        ):
            raise ValueError("Generated type explanations require retrieval and generation provenance")
        return self


class HazardTypeInterval(Contract):
    event_id: str | None = None
    start_ms: int = Field(ge=0, strict=True)
    end_ms: int = Field(gt=0, strict=True)
    warning_start_ms: int = Field(ge=0, strict=True)
    risk_types: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_interval(self):
        if self.start_ms >= self.end_ms or self.warning_start_ms != max(0, self.start_ms - 3000):
            raise ValueError("Invalid hazard or warning interval")
        return self


class AnalysisResult(Contract):
    media_id: str
    feature: Literal["scene_caption", "hazard_subtitles"] = "scene_caption"
    model_version: str
    results: list[CaptionSegment]
    metadata: MediaMetadata
    frames: list[FrameSample] = Field(default_factory=list)
    is_mock: bool = True
    hazard_job_id: str | None = None
    hazard_count: int | None = Field(default=None, ge=0)
    hazard_events: list[HazardTypeInterval] = Field(default_factory=list)
    hazard_explanations: list[HazardTypeExplanation] = Field(default_factory=list)
    hazard_knowledge_version: str | None = None
    scenes: list[SceneInterval] = Field(default_factory=list)
    agent_trace: list[AgentStep] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_timeline(self):
        if any(event.end_ms > self.metadata.duration_ms for event in self.hazard_events):
            raise ValueError("Hazard exceeds the original media duration")
        self.results.sort(key=lambda segment: segment.start_ms)
        previous_end = 0
        for segment in self.results:
            if segment.start_ms < previous_end:
                raise ValueError("Overlapping captions are not supported")
            if segment.end_ms > self.metadata.duration_ms:
                raise ValueError("Caption exceeds the original media duration")
            previous_end = segment.end_ms
        if any(frame.timestamp_ms >= self.metadata.duration_ms for frame in self.frames):
            raise ValueError("Frame timestamp exceeds media duration")
        if self.scenes:
            cursor = 0
            for scene in self.scenes:
                if scene.start_ms != cursor or scene.end_ms > self.metadata.duration_ms:
                    raise ValueError("Scenes must cover the original timeline without gaps")
                cursor = scene.end_ms
            if cursor != self.metadata.duration_ms:
                raise ValueError("Scenes must cover the complete original duration")
            if [(c.start_ms, c.end_ms) for c in self.results] != [(s.start_ms, s.end_ms) for s in self.scenes]:
                raise ValueError("Captions must align with the detected scene timeline")
        return self


class CapabilitiesResponse(Contract):
    features: list[Literal["scene_caption"]] = Field(default_factory=lambda: ["scene_caption"])
    model_version: str
    provider: str = "mock"
    time_unit: Literal["ms"] = "ms"
    ready: bool = True
    configuration_message: str | None = None
    scene_detection: bool = True
    orchestration: bool = True
    caption_backend: str = "mock"


class StartAnalysisResponse(Contract):
    job_id: str
    media_id: str
    status: JobState
    cached: bool = False


class JobStatusResponse(Contract):
    job_id: str
    media_id: str
    status: JobState
    progress: float = Field(ge=0, le=100, allow_inf_nan=False)
    error_message: str | None = None
    stage: str | None = None


class CancelAnalysisResponse(Contract):
    job_id: str
    status: JobState
    cancelled: bool
