"""게이트형 파이프라인 오케스트레이터: Phase 2→5를 고정 순서로 실행한다(설계 원칙 3).

탐지(CNN·vendor) → 구간마다 근거 수집(키프레임·패턴 측정·Grad-CAM·장면 설명·앞뒤 장면·대사)
→ 불확실 게이트 → 자막(건너뛰기 + 기존 경고). 단계별 진행률을 기록하고, 취소하면 워커 프로세스까지 멈춘다.

- M2: start에 detections(웹 백엔드가 실행한 규칙 기반 탐지 모델과 딥러닝 기반 탐지 모델 판정 결과)를 주면 vendor 탐지는 그 입력을 쓰고
  엔진을 다시 돌리지 않는다. 엔진 버전과 입력 해시가 모델 버전(= 캐시 키)에 들어가므로 버전이 다르면 다른 작업이다.

- 탐지 실패는 작업 실패다(탐지는 강제). 근거 수집·자막 실패는 그 항목을 null로 두고 SegmentRecord.errors에 사유를 남긴다.
- 고정 파이프라인과 근거 조회형 MCP 도구는 같은 tools/ 함수를 호출한다. 도구는 캐시를 먼저 읽고 비어 있을 때만 계산한다.
- 외부 API에는 선택된 JPEG와 텍스트만 보낸다. 허용 폴더 밖 파일은 읽지 않고, 원본 영상은 복사·업로드·삭제하지 않는다.
- Phase 8: 게이트가 불확실로 표시한 구간만 에이전트(agent.py)가 보강한다. agent.enabled면 작업 안에서 자동으로,
  아니면 reinforce(근거 조회형 MCP 도구)로 요청할 때만. 에이전트 도구는 PipelineToolbox가 같은 tools/ 함수로 실행한다.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from core.explanation.hazard_subtitles.contracts import to_srt
from core.explanation.hazard_subtitles.detector import REVISION, DetectorError
from core.explanation.hazard_subtitles.media import MediaError
from core.explanation.hazard_subtitles.openai_client import (
    KEY_MISSING, USAGE_FILE, DailyQuota, OpenAIError, daily_limit, openai_key, openai_model,
)
from core.explanation.hazard_subtitles.service import MediaMissingError, resolve_media
from shared.media import VideoProcessingError, probe_video
from shared.config import Settings
from shared.media_identity import MediaIdentity
from shared.schemas import MediaMetadata, SceneInterval

from .config import PipelineConfig, load_config
from .agent import AgentState, SegmentAgent
from .contracts import (
    ENGINE_NAMES, DetectedSegment, Detections, PipelineResult, SceneDescription, SegmentEvidence, SegmentRecord,
)
from .detectors.base import Detector
from .detectors.cnn_adapter import CnnDetector
from .detectors.merge import merge_detections
from .detectors.vendor_adapter import DetectionsInput, EngineRequest, VendorDetector
from .export import to_danger_segments
from .gate import UncertaintyGate, load_ood_reference, scene_low_info
from .store import MAX_JOBS, PipelineStore, cache_key
from .subtitles import (
    NO_SCENE_SUBTITLE, STATIC_PATTERN, SubtitleError, build_warning_result, generate_subtitle,
)
from .tools import DescriberError, EvidenceError
from .tools.adjacent import get_adjacent_scenes, scan_scenes
from .tools.gradcam import get_gradcam
from .tools.keyframes import select_keyframes
from .tools.measure import measure_pattern
from .tools.reinforce import COMPOSITE_NOTE, CORRECTED_NOTE, corrected_keyframes, describe_images, median_composite
from .tools.scene import analyze_scene, observe_pattern_scene, scene_range, stored_scene_evidence
from .tools.transcript import get_transcript
from .vlm.base import (
    OBSERVATION_PROMPT_VERSION, SCENE_PROMPT_VERSION, SUBTITLE_PROMPT_VERSION, SceneDescriber, VlmError,
    create_describer,
)

MAX_SEGMENTS = 100      # 기존 위험 자막 서비스와 같은 한 영상당 구간 상한
MAX_ACTIVE_JOBS = 4
# 저장된 결과의 원본 영상이 원래 위치에 없을 때(옮김·삭제). 챗봇·결과 조회가 이 문장을 그대로 보여준다.
SOURCE_MISSING = ("영상 없음, 다시 분석 필요 · 이 분석 결과의 원본 영상이 원래 위치에 없어요(옮겨졌거나 지워졌어요). "
                  "영상을 다시 분석해 주세요.")
EXPECTED_ERRORS = (ValueError, DetectorError, MediaError, VideoProcessingError, EvidenceError, SubtitleError, VlmError)
EVIDENCE_FIELDS = ("keyframes", "measurement", "gradcam", "scene", "adjacent")
SUMMARY_CHARS = 60      # 에이전트 기록에 남길 장면 설명 앞부분 길이(표시용)


def _summary(text: str) -> str:
    return text if len(text) <= SUMMARY_CHARS else text[:SUMMARY_CHARS] + "…"


class PipelineToolbox:
    """에이전트 도구 실행기. 파이프라인과 같은 tools/ 함수만 부르고, 판정·게이트를 바꾸는 도구는 없다."""

    DESCRIBER_TOOLS = ("corrected_frames", "median_composite", "adjacent_scenes")

    def __init__(self, pipeline: PipelineOrchestrator, video: Path, *, scenes: list[SceneInterval] | None = None,
                 metadata: MediaMetadata | None = None) -> None:
        self.pipeline, self.video, self.scenes, self.metadata = pipeline, video, scenes, metadata

    def check(self, tool: str, state: AgentState) -> str | None:
        pipeline, segment, evidence = self.pipeline, state.record.segment, state.evidence
        if tool in self.DESCRIBER_TOOLS and pipeline.describer is None:
            return pipeline.configuration_message or "장면 설명 백엔드가 설정되지 않음"
        if tool == "corrected_frames" and not evidence.keyframes_ms:
            return "키프레임이 없어 밝기 보정 프레임을 만들 수 없음"
        if (tool == "adjacent_scenes" and evidence.adjacent is not None
                and pipeline.config.agent.adjacent_scenes <= pipeline.config.evidence.adjacent_scenes):
            return "파이프라인이 같은 범위의 앞뒤 장면을 이미 모음"
        if tool == "transcript" and not pipeline.config.evidence.transcript:
            return "설정에서 대사 수집이 꺼져 있음(evidence.transcript: false)"
        if tool == "measure_pattern":
            if segment.hazard_type != STATIC_PATTERN:
                return "정적 공간 패턴 구간에만 해당"
            if evidence.measurement is not None:
                return "정적 패턴 측정이 이미 있음"
        if tool == "get_gradcam":
            if segment.source != "cnn":
                return "CNN이 판정한 구간에만 해당"
            if evidence.gradcam is not None:
                return "Grad-CAM이 이미 있음"
            if not evidence.keyframes_ms:
                return "키프레임이 없어 Grad-CAM을 계산할 수 없음"
        return None

    def _keep_scene(self, state: AgentState, scene: SceneDescription) -> str:
        """정보가 충분한 설명을 이미 얻었으면 바꾸지 않는다."""
        settings = self.pipeline.config.uncertainty_gate.VLM_LOW_INFO
        if state.scene is None or scene_low_info(state.scene, settings):
            state.scene = scene
        status = "정보 부족" if scene_low_info(scene, settings) else "설명 확보"
        return f"{status}: {_summary(scene.text)}"

    async def _scenes(self) -> list[SceneInterval]:
        if self.scenes is None:
            pipeline = self.pipeline
            try:
                metadata = self.metadata or await probe_video(self.video, pipeline.settings.ffmpeg_path,
                                                              pipeline.settings.ffprobe_path)
            except VideoProcessingError as exc:
                raise EvidenceError(str(exc)) from exc
            self.scenes = await scan_scenes(self.video, metadata, pipeline.settings.ffmpeg_path)
        return self.scenes

    async def run(self, tool: str, state: AgentState) -> str:
        pipeline, segment, evidence = self.pipeline, state.record.segment, state.evidence
        config, ffmpeg = pipeline.config, pipeline.settings.ffmpeg_path
        if tool == "corrected_frames":
            images = await corrected_keyframes(self.video, evidence.keyframes_ms, config.vlm, config.agent, ffmpeg)
            scene = await describe_images(pipeline.describer, segment, images, CORRECTED_NOTE,
                                          measurement=evidence.measurement)
            return f"밝기 보정 키프레임 {len(images)}장 · " + self._keep_scene(state, scene)
        if tool == "median_composite":
            image = await median_composite(self.video, segment, config.vlm, config.agent)
            scene = await describe_images(pipeline.describer, segment, [image], COMPOSITE_NOTE,
                                          measurement=evidence.measurement)
            return "시간 중앙값 합성 1장 · " + self._keep_scene(state, scene)
        if tool == "adjacent_scenes":
            adjacent = await get_adjacent_scenes(self.video, segment, await self._scenes(), pipeline.describer,
                                                 config.agent.adjacent_scenes,
                                                 image_max_side=config.vlm.image_max_side, ffmpeg_path=ffmpeg)
            state.adjacent = adjacent
            return f"앞 장면 {len(adjacent.prev)}개 · 뒤 장면 {len(adjacent.next)}개 설명"
        if tool == "transcript":
            text = await get_transcript(self.video, segment, config.evidence.transcript,
                                        ffmpeg_path=pipeline.settings.ffmpeg_path)
            if text is None:
                raise EvidenceError("이 구간의 대사를 찾지 못했습니다.")
            state.transcript = text
            return f"대사 {len(text)}자"
        if tool == "measure_pattern":
            measurement = await measure_pattern(self.video, segment, config.evidence.measurement)
            state.evidence = state.evidence.model_copy(update={"measurement": measurement})
            return f"면적 {measurement.area_pct:g}% · 명암 {measurement.pairs}쌍 · {measurement.cpd:g} cpd"
        if tool == "get_gradcam":
            cnn = pipeline.detectors.get("cnn")
            regions = await get_gradcam(self.video, segment, evidence.keyframes_ms, config,
                                        detector=cnn if isinstance(cnn, CnnDetector) else None)
            state.evidence = state.evidence.model_copy(update={"gradcam": regions})
            return f"키프레임 {len(regions)}장의 주목 영역"
        raise EvidenceError(f"알 수 없는 에이전트 도구입니다: {tool}")


PROVIDER_NAMES = {"openai": "OpenAI", "gemini": "Google Gemini"}   # 외부로 보내는 백엔드만


def privacy_notice(config: PipelineConfig) -> str | None:
    """화면에 보여 줄 외부 전송 안내(04·06 §2.4). 외부로 보내지 않는 백엔드(fake 등)는 None.

    보내는 것만 사실대로 적는다. 받는 쪽이 데이터를 어떻게 보관·이용하는지는 우리가 확인한 내용이 아니므로 단정하지 않는다.
    """
    provider = PROVIDER_NAMES.get(config.vlm.backend)
    if provider is None:
        return None
    where = "위험 구간과 그 앞뒤 장면" if config.evidence.adjacent_scenes else "위험 구간"
    return (f"장면 설명을 위해 {where}의 일부 프레임(축소 이미지)을 {provider}로 보냅니다. 영상 파일 전체는 보내지 않습니다. "
            f"챗봇 답변을 만들 때는 질문과 검색한 근거 문장을 {provider}로 보냅니다. "
            f"보낸 내용을 {provider}가 어떻게 보관·이용하는지는 {provider}의 정책을 따르며, LUMI가 확인한 내용이 아닙니다.")


def gemini_configuration(settings: Settings) -> tuple[str, str | None]:
    """기존 LocalSubtitleService와 같은 규칙: 무료 프로젝트 확인과 로컬 .env의 API 키가 있어야 Gemini를 쓴다."""
    confirmed = os.getenv("LUMI_GEMINI_FREE_PROJECT_CONFIRMED", "false").lower() == "true"
    key = os.getenv("LUMI_GEMINI_API_KEY", "") or settings.gemini_api_key
    if not confirmed:
        return key, "결제가 연결되지 않은 Gemini 무료 프로젝트인지 확인한 뒤 설정하세요."
    if not key:
        return key, "Gemini API 키를 로컬 .env에 설정한 뒤 서버를 재시작하세요."
    return key, None


class PipelineOrchestrator:
    def __init__(self, settings: Settings, config: PipelineConfig | None = None, *,
                 detectors: Mapping[str, Detector] | None = None, describer: SceneDescriber | None = None,
                 before_request: Callable[[], None] | None = None,
                 ood_reference: Sequence[float] | None = None,
                 openai_transport: Any = None) -> None:
        """before_request는 gemini 백엔드의 일일 한도(기존 위험 자막 서비스 카운터)다.

        openai 백엔드는 LUMI_HAZARD_CHAT_DAILY_REQUESTS 카운터(openai_quota)를 장면 설명·자막 문장·질의응답이 같이 쓴다.
        openai_transport는 테스트용 가짜 OpenAI 응답이다.
        """
        self.settings = settings
        # 명세 12 P3: model_id만 받은 작업의 detections를 만드는 함수(서버가 core.engine 검출 서비스로 연결한다).
        self.engine_detections: Callable[..., Any] | None = None
        self.config = config or load_config(os.getenv("LUMI_PIPELINE_CONFIG") or None)
        if detectors is None:
            # CNN 탐지기는 CNN 확장 프로필로 cnn 설정이 있을 때만 만든다(기본 설정에는 없음).
            detectors = {"vendor": VendorDetector()}
            if self.config.cnn is not None:
                detectors["cnn"] = CnnDetector(self.config)
        self.detectors = dict(detectors)
        if ood_reference is None and "OOD" in self.config.uncertainty_gate.enabled and os.getenv("LUMI_OOD_REFERENCE"):
            ood_reference = load_ood_reference(os.environ["LUMI_OOD_REFERENCE"])
        self.gate = UncertaintyGate(self.config, ood_reference=ood_reference)
        # OOD 기준 분포는 yaml 밖에 있으므로, 켜져 있으면 그 해시를 모델 버전(= 캐시 키)에 넣는다.
        self.ood_version = (hashlib.sha256(json.dumps(list(ood_reference)).encode()).hexdigest()[:12]
                            if "OOD" in self.gate.enabled else None)
        self.describer = describer
        self.configuration_message: str | None = None
        self.openai_quota: DailyQuota | None = None
        self.openai_transport = openai_transport
        if describer is None:
            self.describer, self.configuration_message = self._make_describer(before_request)
        self.store = PipelineStore(settings.data_dir / "gated_pipeline")
        self.tasks: dict[str, asyncio.Task] = {}
        self.job_slots = asyncio.Semaphore(1)
        self.start_lock = asyncio.Lock()
        self.record_lock = asyncio.Lock()   # 근거 조회형 도구·보강이 같은 구간 행을 동시에 덮어쓰지 않게
        self.closed = False

    def _make_describer(self, before_request) -> tuple[SceneDescriber | None, str | None]:
        api_key, model, transport = "", "", None
        if self.config.vlm.backend == "gemini":
            api_key, message = gemini_configuration(self.settings)
            if message:
                return None, message
            model = self.settings.gemini_model
        if self.config.vlm.backend == "openai":
            # 키는 루트 .env(OPENAI_API_KEY) 또는 LUMI_OPENAI_ENV_FILE에서만 읽는다. 없으면 장면 설명만 쓰지 않는다.
            try:
                api_key = openai_key()
                if not api_key:
                    return None, KEY_MISSING
                self.openai_quota = DailyQuota(self.settings.data_dir / USAGE_FILE, daily_limit())
            except OpenAIError as exc:
                return None, str(exc)
            model = openai_model(self.config.vlm.openai_model)
            before_request, transport = self.openai_quota.consume, self.openai_transport
        try:
            return create_describer(self.config.vlm, api_key=api_key, model=model, before_request=before_request,
                                    transport=transport), None
        except VlmError as exc:
            return None, str(exc)

    # --- 식별·버전 -----------------------------------------------------------------------------------------

    def _identity(self, video_path: str | Path, expected: str | None = None) -> MediaIdentity:
        return resolve_media(video_path, self.settings.allowed_dirs, expected)

    def detectors_for(self, detections: Detections | None) -> dict[str, Detector]:
        """detections가 있으면 vendor 탐지를 그 입력으로 바꾼다(엔진을 다시 돌리지 않음). 다른 소스는 그대로."""
        if detections is None:
            return self.detectors
        return {**self.detectors, "vendor": DetectionsInput(detections)}

    def model_version(self, detectors: Mapping[str, Detector] | None = None) -> str:
        """판정 소스 탐지기 버전 + VLM 백엔드·모델·프롬프트 버전. 하나라도 바뀌면 캐시를 다시 쓰지 않는다.

        detections 입력이면 vendor 버전은 "<엔진 이름>@<엔진 버전>;detections=<입력 해시>"다.
        """
        detectors = self.detectors if detectors is None else detectors
        parts = []
        for source in sorted(set(self.config.detector_sources.values())):
            detector = detectors[source]
            if isinstance(detector, CnnDetector):
                version = detector.model_info().version
            elif isinstance(detector, VendorDetector):
                version = REVISION[:12]
            else:
                version = str(getattr(detector, "version"))
            parts.append(f"{source}={version}")
        vlm = f"{self.describer.backend}:{self.describer.model}" if self.describer else "unconfigured"
        parts.append(f"vlm={vlm}+{SCENE_PROMPT_VERSION}+{SUBTITLE_PROMPT_VERSION}")
        if callable(getattr(self.describer, "observe_pattern", None)):
            parts.append(f"observation={OBSERVATION_PROMPT_VERSION}")
        from . import aws_knowledge
        if aws_knowledge.configured(self):
            parts.append("knowledge=sydney-v3")
        if self.ood_version:
            parts.append(f"ood={self.ood_version}")
        return ";".join(parts)

    def judgment_source(self, job_id: str) -> dict[str, str | None]:
        """작업의 판정 소스(명세 12 P5): decision_authority(판정한 엔진 이름)와 engine_version(이름@버전, 모르면 None).

        core.engine 판정이면 엔진 이름(lumi-1.0·lumi-1.1), 내장 A1 코어(PySide6 개발용)면 a1-dev다.
        """
        job = self.store.job(self._job_id(job_id))
        if job is None:
            raise ValueError("파이프라인 작업을 찾을 수 없습니다.")
        for part in str(job["model_version"]).split(";"):
            if part.startswith("vendor="):
                value = part[len("vendor="):]
                name, _, version = value.partition("@")
                if name in ENGINE_NAMES.values():
                    return {"decision_authority": name, "engine_version": None if version == "lumi_engine" else value}
                return {"decision_authority": "a1-dev", "engine_version": f"a1-dev@{value}"}
        return {"decision_authority": None, "engine_version": None}

    def capabilities(self) -> dict[str, Any]:
        return {
            "feature": "gated_pipeline", "pipeline_version": self.config.pipeline_version,
            "config_hash": self.config.config_hash, "ready": self.configuration_message is None,
            "configuration_message": self.configuration_message,
            "detector_sources": dict(self.config.detector_sources),
            "vlm_backend": self.config.vlm.backend,
            "vlm_model": self.describer.model if self.describer else None,
            "privacy_notice": privacy_notice(self.config),
            "daily_request_limit": self.openai_quota.limit if self.openai_quota else None,
            "daily_requests_used": self.openai_quota.used() if self.openai_quota else None,
            "gate_triggers": list(self.gate.enabled),
            "agent_auto": self.config.agent.enabled, "agent_max_tool_calls": self.config.agent.max_tool_calls,
            "input": "allowed_local_video_path", "uploads_required": False,
            "detections_engines": dict(ENGINE_NAMES),   # detections 입력으로 받는 엔진(model_id → 이름)
        }

    # --- 작업 큐 -------------------------------------------------------------------------------------------

    @staticmethod
    def _job_id(value: str) -> str:
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("서버가 발급한 파이프라인 작업 ID를 사용하세요.")
        return value

    @staticmethod
    def _detections(value: Detections | Mapping[str, Any] | None) -> Detections | None:
        if value is None or isinstance(value, Detections):
            return value
        try:
            return Detections.model_validate(value)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(map(str, first["loc"])) or "detections"
            raise ValueError(f"detections 형식이 올바르지 않습니다 ({where}): {first['msg']}") from exc

    async def start(self, video_path: str, retry_failed: bool = False,
                    detections: Detections | Mapping[str, Any] | None = None,
                    model_id: str | None = None) -> dict[str, Any]:
        """작업을 시작한다. detections가 있으면 vendor 엔진을 실행하지 않고 그 판정 구간을 설명한다.

        detections 없이 model_id(규칙 기반 탐지 모델과 딥러닝 기반 탐지 모델)를 주면 작업 안에서 core.engine 결과로 detections를 만든다(명세 12 P3,
        engine_detections가 연결돼 있어야 한다). 둘 다 없으면 내장 A1 엔진(PySide6 개발용)이다.
        """
        if self.closed:
            raise ValueError("파이프라인 서버가 종료 중입니다.")
        detections = self._detections(detections)
        if detections is not None and model_id is not None and detections.engine.model_id != model_id:
            raise ValueError("detections의 엔진과 model_id가 다릅니다.")
        if detections is None and model_id is not None:
            if model_id not in ENGINE_NAMES:
                raise ValueError(f"설명 파이프라인은 {', '.join(ENGINE_NAMES)}만 받습니다.")
            if self.engine_detections is None:
                raise ValueError("루미 엔진 실행(lumi_engine)이 이 서버에 연결되지 않았습니다.")
            detectors = {**self.detectors, "vendor": EngineRequest(model_id, ENGINE_NAMES[model_id])}
        else:
            detectors = self.detectors_for(detections)
        identity = await asyncio.to_thread(self._identity, video_path)
        try:
            model_version = await asyncio.to_thread(self.model_version, detectors)
        except DetectorError as exc:
            raise ValueError(str(exc)) from exc
        # A stored explanation resolves later frames from its own source_path.
        # Two uploads of identical bytes may be deleted independently. Keep the
        # detector cache content-based, but scope frame references to the upload.
        job_id = cache_key(identity.media_id, model_version, self.config.config_hash,
                           source_path=identity.path)
        async with self.start_lock:
            if self.closed:
                raise ValueError("파이프라인 서버가 종료 중입니다.")
            existing = self.store.job(job_id)
            if existing and existing["status"] == "completed":
                try:
                    self.store.result(job_id)
                except ValueError as exc:
                    self.store.update(job_id, status="failed", stage="failed", error=str(exc))
                    existing = self.store.job(job_id)
            if existing and not (retry_failed and existing["status"] in ("failed", "cancelled")):
                return {"job_id": job_id, "media_id": identity.media_id, "status": existing["status"],
                        "cached": existing["status"] == "completed"}
            if sum(not task.done() for task in self.tasks.values()) >= MAX_ACTIVE_JOBS:
                raise ValueError("분석 대기열이 가득 찼습니다. 진행 중인 작업이 끝난 뒤 다시 요청하세요.")
            if not existing and self.store.job_count() >= MAX_JOBS:
                raise ValueError("파이프라인 작업 저장 한도에 도달했습니다.")
            self.store.create(job_id, identity.media_id, identity.path, model_version, self.config.config_hash)
            task = asyncio.create_task(self._run(job_id, identity, detectors))
            self.tasks[job_id] = task
            task.add_done_callback(lambda finished: self.tasks.pop(job_id, None)
                                   if self.tasks.get(job_id) is finished else None)
        return {"job_id": job_id, "media_id": identity.media_id, "status": "queued", "cached": False}

    async def _run(self, job_id: str, identity: MediaIdentity,
                   detectors: Mapping[str, Detector] | None = None) -> None:
        try:
            async with self.job_slots:
                self.store.update(job_id, status="running", stage="probe", progress=1)
                current = await asyncio.to_thread(self._identity, identity.path, identity.media_id)
                metadata = await probe_video(Path(current.path), self.settings.ffmpeg_path, self.settings.ffprobe_path)
                request = (detectors or {}).get("vendor")
                if isinstance(request, EngineRequest):   # 명세 12 P3: core.engine 결과(캐시)로 detections를 만든다
                    self.store.update(job_id, stage="detecting", progress=2)
                    detections = self._detections(
                        await self.engine_detections(Path(current.path), request.model_id, None))
                    detectors = self.detectors_for(detections)
                    # 작업 ID는 요청(model_id) 기준 그대로 두고, 기록에는 실제로 판정한 엔진 버전을 남긴다(공개 응답의 엔진 버전).
                    self.store.update(job_id, model_version=await asyncio.to_thread(self.model_version, detectors))

                async def verify() -> None:
                    await asyncio.to_thread(self._identity, identity.path, identity.media_id)

                def progress(stage: str, percent: int) -> None:
                    self.store.update(job_id, stage=stage, progress=percent)

                result = await self.run(Path(current.path), identity.media_id, metadata, progress=progress,
                                        verify=verify, detectors=detectors)
                await verify()
                self.store.complete(job_id, result)
        except asyncio.CancelledError:
            self.store.update(job_id, status="cancelled", stage="cancelled")
            raise
        except Exception as exc:
            message = str(exc) if isinstance(exc, EXPECTED_ERRORS) else "파이프라인 처리 중 오류가 발생했습니다."
            self.store.update(job_id, status="failed", stage="failed", error=message)

    def status(self, job_id: str) -> dict[str, Any]:
        row = self.store.job(self._job_id(job_id))
        if row is None:
            raise ValueError("파이프라인 작업을 찾을 수 없습니다.")
        return {"job_id": job_id, "media_id": row["media_id"], "status": row["status"], "stage": row["stage"],
                "progress": row["progress"], "error_message": row["error"]}

    def _completed(self, job_id: str) -> tuple[Any, PipelineResult]:
        row = self.store.job(self._job_id(job_id))
        if row is None:
            raise ValueError("파이프라인 작업을 찾을 수 없습니다.")
        result = self.store.result(job_id)
        try:
            self._identity(row["source_path"], row["media_id"])
        except MediaMissingError:   # 분석한 뒤 원본 영상이 옮겨지거나 지워졌다(예: 지운 작업 폴더)
            raise ValueError(SOURCE_MISSING) from None
        return row, result

    def result(self, job_id: str, format: str = "json") -> dict[str, Any]:
        _, result = self._completed(job_id)
        if format == "json":
            return result.model_dump(mode="json", by_alias=True)
        if format == "srt":
            return {"media_id": result.media_id, "format": "srt", "text": to_srt(result.warning.subtitles)}
        if format == "danger_segments":
            return {"media_id": result.media_id, "format": "danger_segments",
                    "danger_segments": to_danger_segments(result)}
        raise ValueError("format은 json, srt 또는 danger_segments여야 합니다.")

    async def cancel(self, job_id: str) -> dict[str, Any]:
        self.status(job_id)
        task = self.tasks.get(job_id)
        cancelled = task is not None and not task.done()
        if cancelled:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.store.update(job_id, only_active=True, status="cancelled", stage="cancelled")
        return {**self.status(job_id), "cancelled": cancelled}

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        tasks = list(self.tasks.items())
        for _, task in tasks:
            task.cancel()
        await asyncio.gather(*(task for _, task in tasks), return_exceptions=True)
        for job_id, _ in tasks:
            self.store.update(job_id, only_active=True, status="cancelled", stage="cancelled")
        self.store.close()
        if self.openai_quota is not None:
            self.openai_quota.close()
        if callable(getattr(self.describer, "close", None)):   # 로컬 모델 서버(qwen_llama)를 끈다
            await self.describer.close()

    # --- 고정 순서 실행 ----------------------------------------------------------------------------------------

    async def run(self, video: Path, media_id: str, metadata: MediaMetadata, *,
                  progress: Callable[[str, int], None] = lambda stage, percent: None,
                  verify: Callable[[], Any] | None = None,
                  detectors: Mapping[str, Detector] | None = None) -> PipelineResult:
        async def check() -> None:
            if verify is not None:
                await verify()

        detectors = self.detectors if detectors is None else detectors
        progress("detecting", 5)
        detections = {}
        for source in sorted(set(self.config.detector_sources.values())):
            detections[source] = await detectors[source].detect(video, media_id)
        segments = merge_detections(detections, self.config.detector_sources, media_id)
        if len(segments) > MAX_SEGMENTS:
            raise ValueError(f"검출된 위험 구간이 {MAX_SEGMENTS}개를 넘습니다. 영상을 나누어 분석하세요.")
        if any(segment.end_ms > metadata.duration_ms for segment in segments):
            raise ValueError("위험 구간이 원본 영상의 길이를 넘습니다.")
        await check()
        if segments and self.describer is None:
            raise ValueError(self.configuration_message or "장면 설명 백엔드가 설정되지 않았습니다.")
        scenes: list[SceneInterval] | None = None
        scene_error = None
        if segments and self.config.evidence.adjacent_scenes:
            progress("scenes", 40)
            try:
                scenes = await scan_scenes(video, metadata, self.settings.ffmpeg_path)
            except EvidenceError as exc:
                scene_error = str(exc)
        records = []
        for index, segment in enumerate(segments):
            progress("evidence", 40 + int(50 * index / len(segments)))
            evidence, errors, model_failed = await self.collect_evidence(video, segment, scenes, scene_error,
                                                                         media_id=media_id)
            decision = self.gate.evaluate(segment, evidence)
            subtitle = None
            if "scene" in model_failed:
                # 장면 설명 모델 호출이 실패했으면(키·한도·시간 초과·형식) 정보 부족 자막으로 덮지 않는다.
                # 자막이 없으면 웹 화면은 위험 유형만 보인다. 판정·게이트·경고는 그대로다.
                errors["subtitle"] = NO_SCENE_SUBTITLE
            else:
                try:
                    from . import aws_knowledge
                    from .decision import origin, Decision
                    if (aws_knowledge.configured(self) and origin(segment) == Decision.LEARNED
                            and evidence.scene and not evidence.scene.low_info):
                        draft = SegmentRecord(media_id=media_id, segment=segment, evidence=evidence,
                                              gate=decision, pipeline_version=self.config.pipeline_version,
                                              created_at=datetime.now(timezone.utc))
                        subtitle = await aws_knowledge.ask(draft, segment.segment_id, "이 장면에 무엇이 보이나요?",
                                                           caption=True)
                    if subtitle is None:
                        subtitle = await generate_subtitle(segment, evidence, self.describer, self.config, gate=decision)
                except SubtitleError as exc:
                    errors["subtitle"] = str(exc)
            records.append(SegmentRecord(
                media_id=media_id, segment=segment, evidence=evidence, gate=decision, subtitle=subtitle,
                errors=errors, pipeline_version=self.config.pipeline_version, created_at=datetime.now(timezone.utc),
            ))
            await check()
        if self.config.agent.enabled:
            toolbox = PipelineToolbox(self, video, scenes=scenes, metadata=metadata)
            agent = SegmentAgent(self.config, toolbox, self.describer)
            for index, record in enumerate(records):
                if record.gate.uncertain:
                    progress("agent", 90 + int(5 * index / len(records)))
                    records[index] = await agent.reinforce(record)
                    await check()
        progress("warning", 95)
        model = self.describer.model if self.describer else self.config.pipeline_version
        warning = build_warning_result(media_id, metadata, model, records)
        return PipelineResult.assemble(warning, records)

    async def collect_evidence(self, video: Path, segment: DetectedSegment, scenes: list[SceneInterval] | None,
                               scene_error: str | None = None, *,
                               media_id: str | None = None) -> tuple[SegmentEvidence, dict[str, str], set[str]]:
        """(근거, 항목별 실패 사유, 장면 설명 모델 호출이 실패한 항목)."""
        errors: dict[str, str] = {}
        values: dict[str, Any] = {}
        model_failed: set[str] = set()
        for step in EVIDENCE_FIELDS:
            if step == "adjacent" and scenes is None:
                if self.config.evidence.adjacent_scenes:
                    errors[step] = scene_error or "장면 경계를 찾지 못했습니다."
                continue
            try:
                values.update(await self._evidence_step(step, video, segment, values, scenes, media_id=media_id))
            except EvidenceError as exc:
                errors[step] = str(exc)
                if isinstance(exc, DescriberError):
                    model_failed.add(step)
        try:
            values["transcript"] = await get_transcript(video, segment, self.config.evidence.transcript,
                                                        ffmpeg_path=self.settings.ffmpeg_path)
        except EvidenceError as exc:
            errors["transcript"] = str(exc)
        return SegmentEvidence(**values), errors, model_failed

    async def _evidence_step(self, step: str, video: Path, segment: DetectedSegment, values: Mapping[str, Any],
                             scenes: Sequence[SceneInterval] | None, *,
                             media_id: str | None = None) -> dict[str, Any]:
        """근거 한 항목을 tools/ 함수로 계산한다. 고정 파이프라인과 근거 조회형 MCP 도구가 함께 쓴다."""
        evidence = self.config.evidence
        if step == "keyframes":
            selection = await select_keyframes(video, segment, evidence.keyframes)
            return {"keyframes_ms": selection.keyframes_ms, "keyframe_quality": selection.keyframe_quality}
        if step == "measurement":
            if segment.hazard_type != STATIC_PATTERN:
                return {}
            return {"measurement": await measure_pattern(video, segment, evidence.measurement)}
        if step == "gradcam":
            if segment.source != "cnn":
                return {}
            if not values.get("keyframes_ms"):
                raise EvidenceError("키프레임이 없어 Grad-CAM을 계산하지 않았습니다.")
            cnn = self.detectors.get("cnn")
            return {"gradcam": await get_gradcam(video, segment, values["keyframes_ms"], self.config,
                                                 detector=cnn if isinstance(cnn, CnnDetector) else None)}
        if self.describer is None:
            raise DescriberError(self.configuration_message or "장면 설명 백엔드가 설정되지 않았습니다.")
        if step == "scene":
            if not values.get("keyframes_ms"):
                raise EvidenceError("키프레임이 없어 장면 설명을 만들지 않았습니다.")
            source = SegmentEvidence(keyframes_ms=values["keyframes_ms"], keyframe_quality=values["keyframe_quality"])
            if (media_id is not None and segment.hazard_type == STATIC_PATTERN
                    and callable(getattr(self.describer, "observe_pattern", None))):
                observation = await observe_pattern_scene(video, scene_range(media_id, segment), source,
                                                          self.describer, self.config.vlm,
                                                          ffmpeg_path=self.settings.ffmpeg_path)
                return stored_scene_evidence(observation)
            return {"scene": await analyze_scene(video, segment, source, self.describer, self.config.vlm,
                                                 measurement=values.get("measurement"),
                                                 ffmpeg_path=self.settings.ffmpeg_path)}
        if step == "adjacent":
            return {"adjacent": await get_adjacent_scenes(video, segment, scenes or [], self.describer,
                                                          evidence.adjacent_scenes,
                                                          image_max_side=self.config.vlm.image_max_side,
                                                          ffmpeg_path=self.settings.ffmpeg_path)}
        raise ValueError(f"알 수 없는 근거 항목입니다: {step}")

    # --- 근거 조회형 도구 (캐시 먼저, 없을 때만 계산) -------------------------------------------------------

    def segment_record(self, job_id: str, segment_id: str) -> dict[str, Any]:
        return self.internal_segment_record(job_id, segment_id).model_dump(mode="json", by_alias=True)

    def internal_segment_record(self, job_id: str, segment_id: str) -> SegmentRecord:
        row, result = self._completed(job_id)
        for record in result.segments:
            if record.segment.segment_id == segment_id and record.media_id == row["media_id"]:
                return record
        raise ValueError("이 작업에서 해당 구간을 찾을 수 없습니다.")

    async def evidence(self, job_id: str, segment_id: str, step: str) -> dict[str, Any]:
        if step not in EVIDENCE_FIELDS:
            raise ValueError(f"알 수 없는 근거 항목입니다: {step}")
        row, _ = await asyncio.to_thread(self._completed, job_id)
        async with self.record_lock:
            return await self._evidence_locked(job_id, segment_id, step, row)

    async def _evidence_locked(self, job_id: str, segment_id: str, step: str, row: Any) -> dict[str, Any]:
        record = self.store.record(job_id, segment_id)
        if record.media_id != row["media_id"] or record.segment.segment_id != segment_id:
            raise ValueError("이 작업에서 해당 구간을 찾을 수 없습니다.")
        fields = ("keyframes_ms", "keyframe_quality") if step == "keyframes" else (step,)
        segment = record.segment
        if step == "measurement" and segment.hazard_type != STATIC_PATTERN:
            raise ValueError("정적 패턴 측정은 정적 공간 패턴 구간에만 있습니다.")
        if step == "gradcam" and segment.source != "cnn":
            raise ValueError("Grad-CAM은 CNN이 판정한 구간에만 있습니다.")
        current = record.evidence.model_dump(by_alias=True)
        if all(current[name] is not None for name in fields):
            return self._evidence_reply(job_id, record, fields, cached=True)
        video = Path(row["source_path"])
        values = {name: getattr(record.evidence, name) for name in SegmentEvidence.model_fields}
        scenes = None
        if step == "adjacent":
            if not self.config.evidence.adjacent_scenes:
                raise ValueError("설정에서 앞뒤 장면 수집이 꺼져 있습니다(evidence.adjacent_scenes: 0).")
            metadata = await probe_video(video, self.settings.ffmpeg_path, self.settings.ffprobe_path)
            scenes = await scan_scenes(video, metadata, self.settings.ffmpeg_path)
        if step in ("gradcam", "scene") and not values.get("keyframes_ms"):
            values.update(await self._evidence_step("keyframes", video, segment, values, scenes))
        values.update(await self._evidence_step(step, video, segment, values, scenes, media_id=record.media_id))
        await asyncio.to_thread(self._identity, row["source_path"], row["media_id"])
        errors = {name: message for name, message in record.errors.items()
                  if name != step and not (step in ("gradcam", "scene") and name == "keyframes")}
        updated = SegmentRecord.model_validate({**record.model_dump(by_alias=True),
                                                "evidence": SegmentEvidence(**values), "errors": errors})
        self.store.save_record(job_id, updated)
        return self._evidence_reply(job_id, updated, fields, cached=False)

    async def reinforce(self, job_id: str, segment_id: str) -> dict[str, Any]:
        """불확실 구간 보강(Phase 8). 이미 보강한 구간은 저장된 결과를 돌려준다. 판정·게이트 사유는 바꾸지 않는다."""
        row, _ = await asyncio.to_thread(self._completed, job_id)
        async with self.record_lock:
            record = self.store.record(job_id, segment_id)
            if record.agent is not None:
                return self._agent_reply(job_id, record, cached=True)
            if not record.gate.uncertain:
                raise ValueError("게이트가 불확실로 표시한 구간만 보강합니다.")
            toolbox = PipelineToolbox(self, Path(row["source_path"]))
            updated = await SegmentAgent(self.config, toolbox, self.describer).reinforce(record)
            await asyncio.to_thread(self._identity, row["source_path"], row["media_id"])
            result = self.store.result(job_id)
            records = [updated if item.segment.segment_id == segment_id else item for item in result.segments]
            warning = build_warning_result(result.media_id, result.warning.metadata, result.warning.model, records)
            self.store.save_record(job_id, updated, warning=warning)
        return self._agent_reply(job_id, updated, cached=False)

    @staticmethod
    def _agent_reply(job_id: str, record: SegmentRecord, *, cached: bool) -> dict[str, Any]:
        data = record.model_dump(mode="json", by_alias=True)
        return {"job_id": job_id, "segment_id": record.segment.segment_id, "cached": cached,
                "gate": data["gate"], "agent": data["agent"], "subtitle": data["subtitle"], "errors": data["errors"]}

    @staticmethod
    def _evidence_reply(job_id: str, record: SegmentRecord, fields: Sequence[str], *, cached: bool) -> dict[str, Any]:
        evidence = record.evidence.model_dump(mode="json", by_alias=True)
        return {"job_id": job_id, "segment_id": record.segment.segment_id, "cached": cached,
                **{name: evidence[name] for name in fields}}
