"""Policy-driven analysis agent: plan, run named tools, validate, return.

The configured route chooses a provider. Remote tool descriptions and generated
captions never change permissions or choose additional tools.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from apps.mcp_server.features.scene_caption import MockCaptionProvider, SceneCaptionProvider
from apps.mcp_server.features.vlm import GeminiCaptionProvider, VLMConfigurationError
from apps.mcp_server.mcp_registry import ExternalToolRegistry, MCPSceneCaptionProvider
from shared.scenes import detect_scenes, extract_scene_frames
from shared.config import Settings
from shared.schemas import AgentStep, AnalysisOptions, CaptionSegment, MediaMetadata


class UnconfiguredProvider(SceneCaptionProvider):
    provider_name = "gemini"
    is_mock = False
    ready = False

    def __init__(self, model: str, message: str):
        self.model_version = f"gemini:{model}:unconfigured"
        self.configuration_message = message
        self.cache_identity = {"provider": "gemini", "model": model, "configured": False}

    async def generate(self, metadata, frames, options):
        raise VLMConfigurationError(self.configuration_message)


def create_provider(settings: Settings, registry: ExternalToolRegistry) -> SceneCaptionProvider:
    if settings.caption_backend == "mock":
        return MockCaptionProvider()
    if settings.caption_backend == "gemini":
        try:
            return GeminiCaptionProvider(
                settings.gemini_model, settings.gemini_api_key,
                base_url=settings.gemini_base_url, timeout=settings.ai_timeout,
            )
        except VLMConfigurationError as exc:
            return UnconfiguredProvider(settings.gemini_model, str(exc))
    parts = settings.caption_backend.split(":")
    if len(parts) != 3 or parts[0] != "mcp":
        raise ValueError("MCP route must use mcp:server_name:tool_name")
    return MCPSceneCaptionProvider(registry, parts[1], parts[2], settings.remote_model_version)


@dataclass
class AgentOutput:
    captions: list[CaptionSegment]
    frames: list
    scenes: list
    trace: list[AgentStep]


class AnalysisAgent:
    def __init__(self, settings: Settings, provider: SceneCaptionProvider, registry: ExternalToolRegistry):
        self.settings, self.provider, self.registry = settings, provider, registry

    @property
    def caption_tool(self):
        if isinstance(self.provider, MCPSceneCaptionProvider):
            return f"{self.provider.server_name}::{self.provider.tool_name}"
        return f"{getattr(self.provider, 'provider_name', 'custom')}::describe_frames"

    def plan(self) -> list[dict]:
        return [
            {"stage": "probe", "tool": "local::probe_video"},
            {"stage": "scene_detection", "tool": "local::detect_scenes"},
            {"stage": "frame_extraction", "tool": "local::extract_scene_frames"},
            {"stage": "caption_generation", "tool": self.caption_tool},
            {"stage": "validation", "tool": "local::validate_captions"},
        ]

    async def run(self, path: Path, metadata: MediaMetadata, options: AnalysisOptions,
                  output_dir: Path, uniform_extractor: Callable, progress: Callable) -> AgentOutput:
        trace = [AgentStep(stage="probe", tool="local::probe_video", detail=f"{metadata.duration_ms}ms")]
        scenes, frames = [], []
        is_mock = isinstance(self.provider, MockCaptionProvider)
        requires_frames = getattr(self.provider, "provider_name", "custom") in {"gemini", "mcp"}
        if requires_frames and not options.extract_frames:
            raise ValueError("실제 AI 분석에는 대표 프레임 추출이 필요합니다.")
        if options.scene_detection or requires_frames:
            await progress("scene_detection", 22)
            scenes = await detect_scenes(path, metadata, options, self.settings.ffmpeg_path)
            trace.append(AgentStep(stage="scene_detection", tool="local::detect_scenes",
                                   detail=f"{len(scenes)} intervals; visual_cuts={options.scene_detection}"))
            if options.extract_frames:
                await progress("frame_extraction", 35)
                frames = await extract_scene_frames(path, metadata, output_dir, options, scenes,
                                                    self.settings.ffmpeg_path)
        elif options.extract_frames:
            await progress("frame_extraction", 35)
            frames = await uniform_extractor(path, metadata, output_dir, options, self.settings.ffmpeg_path)
        trace.append(AgentStep(stage="frame_extraction", tool="local::extract_scene_frames" if scenes else "local::extract_frames",
                               detail=f"{len(frames)} JPEG frames"))
        await progress("caption_generation", 60)
        if is_mock and scenes and not frames:
            captions = [CaptionSegment(start_ms=scene.start_ms, end_ms=scene.end_ms,
                                       text=f"[MOCK · 테스트 데이터] 구간 {index} — 실제 장면 설명이 아닙니다.")
                        for index, scene in enumerate(scenes, 1)]
        else:
            captions = await self.provider.generate(metadata, frames, options)
        trace.append(AgentStep(stage="caption_generation", tool=self.caption_tool,
                               detail=f"{len(captions)} captions"))
        await progress("validation", 88)
        if scenes:
            expected = [(scene.start_ms, scene.end_ms) for scene in scenes]
            actual = [(caption.start_ms, caption.end_ms) for caption in captions]
            if actual != expected:
                raise ValueError("AI 자막이 로컬 장면 시간축과 일치하지 않습니다. 결과를 저장하지 않습니다.")
        trace.append(AgentStep(stage="validation", tool="local::validate_captions", detail="original timeline checked"))
        return AgentOutput(captions, frames, scenes, trace)
