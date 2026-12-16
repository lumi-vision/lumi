"""Run with ``python -m apps.mcp_server.main`` (Streamable HTTP only).

한 서버 프로세스에 MCP 앱이 둘 있다(명세 12 §2.2): `/mcp`(내부: 웹 백엔드·PySide6, 전체 Tool)와
`/mcp/public`(외부 AI: 공개 Tool만, apps/mcp_server/public.py). 둘 다 루프백 전용이다.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from shared.config import Settings
from shared.schemas import (
    AnalysisOptions, AnalysisResult, AgentToolsResponse, CancelAnalysisResponse, CapabilitiesResponse,
    JobStatusResponse, StartAnalysisResponse,
)
from apps.mcp_server.detection import DetectionService, public_models
from core.engine.catalog import MODELS, mentions_other_engine
from apps.mcp_server.public import PUBLIC_PATH, create_public_server
from apps.mcp_server.jobs import JobManager
from apps.mcp_server.kg_tools import register_kg_tools
from core.explanation.hazard_subtitles.contracts import Hazard
from core.explanation.hazard_subtitles.display import answer_engine, shown_answer
from core.explanation.hazard_subtitles.service import LocalSubtitleService
from knowledge.graph.hazard_knowledge import explain_types
from core.explanation.hazard_subtitles.chat import answer_question
from shared.media import VideoProcessingError
from core.explanation.contracts import Detections
from core.explanation.orchestrator import PipelineOrchestrator
from core.explanation.qa import answer_pipeline_question, answer_pipeline_video_question, chat_backend

PIPELINE_ERRORS = (ValueError, OSError, VideoProcessingError)
DEFAULT_MODEL = "lumi-partial-1-1"   # 명세 12 P3: detections 없이 부르면 core.engine 딥러닝 기반 탐지 모델
DEV_A1_MODEL = "a1-dev"              # 내장 A1 코어(vendor/lumi/vdcorefs): PySide6 개발용, 내부 /mcp에서만


def create_server(settings: Settings | None = None) -> MCPServer:
    """내부 `/mcp` 서버. 공개 서버는 create_servers로 함께 만든다."""
    return create_servers(settings)[0]


def create_servers(settings: Settings | None = None) -> tuple[MCPServer, MCPServer]:
    """(내부 /mcp, 공개 /mcp/public). 같은 서비스를 공유하고, 서비스 종료는 내부 서버 lifespan이 맡는다."""
    settings = settings or Settings.from_env()
    manager = JobManager(settings)
    hazard_subtitles = LocalSubtitleService(settings)
    # 게이트형 파이프라인: vlm.backend가 gemini면 기존 위험 자막 서비스의 Gemini 일일 한도를 함께 쓰고,
    # openai(기본)면 LUMI_HAZARD_CHAT_DAILY_REQUESTS 카운터를 장면 설명·자막 문장·질의응답이 함께 쓴다.
    pipeline = PipelineOrchestrator(settings, before_request=hazard_subtitles._consume_request)
    # 명세 12 P3: 루미 검출은 웹과 같은 core.engine(엔진 결과 캐시·엔진 작업 잠금 공유)으로 한다.
    detection = DetectionService(settings)
    pipeline.engine_detections = detection.pipeline_detections

    @asynccontextmanager
    async def lifespan(server: MCPServer) -> AsyncIterator[dict]:
        try:
            yield {"jobs": manager}
        finally:
            await detection.close()
            await pipeline.close()
            await hazard_subtitles.close()
            await manager.close()

    mcp = MCPServer("LUMI Local Media Analysis", lifespan=lifespan)

    @mcp.tool()
    async def get_capabilities() -> CapabilitiesResponse:
        """Return only the analysis features implemented by this server."""
        return CapabilitiesResponse(
            model_version=manager.provider.model_version,
            provider=getattr(manager.provider, "provider_name", "custom"),
            ready=getattr(manager.provider, "ready", True),
            configuration_message=getattr(manager.provider, "configuration_message", None),
            caption_backend=settings.caption_backend,
        )

    @mcp.tool()
    async def list_agent_tools() -> AgentToolsResponse:
        """Discover namespaced orchestration tools; unconfigured tools are never executed."""
        return AgentToolsResponse(
            agent="lumi-scene-caption-v2", planning="configured-route",
            plan=manager.agent.plan(),
            local_tools=["local::probe_video", "local::detect_scenes",
                         "local::extract_scene_frames", "local::validate_captions"],
            external_tools=await manager.registry.discover(),
        )

    @mcp.tool()
    async def start_analysis(video_path: str, feature: str = "scene_caption",
                             options: AnalysisOptions | None = None) -> StartAnalysisResponse:
        """Queue local video analysis and return immediately; all times use milliseconds."""
        try:
            return await manager.start(video_path, feature, options)
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def get_job_status(job_id: str) -> JobStatusResponse:
        """Read a queued/running/completed/failed/cancelled job; progress is 0..100."""
        try:
            return await manager.status(job_id)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def get_analysis_result(job_id: str) -> AnalysisResult:
        """Read a completed caption timeline, metadata and extracted frame references."""
        try:
            return await manager.result(job_id)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def cancel_analysis(job_id: str) -> CancelAnalysisResponse:
        """Cancel a pending analysis and stop active FFmpeg work."""
        try:
            return await manager.cancel(job_id)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def get_hazard_subtitle_capabilities() -> dict[str, Any]:
        """위험 자막 모델 준비 상태와 로컬 영상 접근·일일 요청 한도를 조회합니다."""
        return hazard_subtitles.capabilities()

    @mcp.tool()
    async def get_hazard_type_explanations(risk_types: list[str] | None = None) -> dict[str, Any]:
        """JSON 지식그래프에서 위험 유형의 일반 설명과 출처를 조회합니다. 개별 구간 판정 이유는 제공하지 않습니다."""
        try:
            return explain_types(risk_types)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def generate_hazard_type_explanations(risk_types: list[str], retry_failed: bool = False) -> dict[str, Any]:
        """검색된 JSON 정의·출처를 Gemini에 전달해 유형 설명을 생성합니다. 최초 생성에는 API 요청이 발생하고 이후 캐시를 사용합니다."""
        try:
            return await hazard_subtitles.generate_type_explanations(risk_types, retry_failed)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def ask_hazard_question(question: str, job_id: str | None = None, event_id: str | None = None,
                                  previous_topic: str | None = None,
                                  event_ids: list[str] | None = None,
                                  pipeline_job_id: str | None = None,
                                  segment_id: str | None = None,
                                  hazard_types: list[str] | None = None,
                                  model_id: str | None = None) -> dict[str, Any]:
        """유형 질문에는 model_id가 필요합니다. 위험 유형 또는 선택한 검출 구간에 대해 기록과 문헌을 조회해 답합니다. pipeline_job_id와 segment_id를 함께 주면 게이트형 파이프라인 구간의 캐시된 근거를 먼저 읽고, 질문에 필요한데 비어 있는 근거만 새로 계산한 뒤 지식그래프·근거 카드·PDF RAG로 답합니다. pipeline_job_id만 주면 그 작업의 실제 구간 기록으로 영상 전체를 집계해 답합니다. 장면을 고르지 않은 유형 설명 질문에는 hazard_types로 먼저 설명할 유형을 줄 수 있습니다. 판정은 바꾸지 않고 안전 여부를 단정하지 않습니다."""
        # 보이는 문장만 표시 유형으로 바꾼다(교집합 → 휘도 플래시 + 빠른 장면 전환, 정적·동적 → 공간 패턴).
        answer = await _hazard_answer(question, job_id, event_id, previous_topic, event_ids, pipeline_job_id,
                                      segment_id, hazard_types, model_id)
        return shown_answer(answer, answer_engine(answer))

    async def _hazard_answer(question, job_id, event_id, previous_topic, event_ids, pipeline_job_id, segment_id,
                             hazard_types, model_id):
        try:
            if pipeline_job_id is not None or segment_id is not None:
                if not pipeline_job_id:
                    raise ValueError("파이프라인 구간 질문에는 pipeline_job_id와 segment_id가 모두 필요합니다.")
                if job_id or event_id or event_ids or hazard_types is not None:
                    raise ValueError("파이프라인 구간과 기존 위험 자막 장면·유형 지정은 한 질문에서 함께 고를 수 없습니다.")
                if segment_id is None:   # M8 (A01): 영상 전체 질문
                    return await answer_pipeline_video_question(pipeline, hazard_subtitles, question,
                                                                pipeline_job_id, previous_topic)
                return await answer_pipeline_question(pipeline, hazard_subtitles, question, pipeline_job_id,
                                                      segment_id, previous_topic)
            if job_id or event_id or event_ids:   # 기존 위험 자막 작업(플레이어)
                return await answer_question(hazard_subtitles, question, job_id, event_id, previous_topic, event_ids,
                                             hazard_types)
            # 유형 설명 질문: 답변 생성은 파이프라인과 같은 생성기·한도(M7, OpenAI는 이 서버만 부른다)
            from core.explanation.hazard_subtitles.chat import clarify_answer
            model = MODELS.get(model_id)
            if model is None:
                return clarify_answer("먼저 분석 모델을 선택해 주세요.", False)
            if mentions_other_engine(question, model.engine):
                reply = clarify_answer(f"현재 선택한 {model.name}의 기준만 설명할 수 있어요.", False)
            else:
                reply = await answer_question(chat_backend(pipeline, hazard_subtitles), question, None, None,
                                              previous_topic, None, hazard_types, engine=model.engine)
            return {**reply, "engine_name": model.engine}
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def get_hazard_rag_trace(trace_id: str) -> dict[str, Any]:
        """RAG에서 실제 검색한 자료·모델 입력·검증된 생성 결과를 기록 ID로 확인합니다."""
        try:
            return hazard_subtitles.rag_trace(trace_id)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def start_hazard_subtitle_analysis(video_path: str, hazards: list[Hazard] | None = None, retry_failed: bool = False) -> dict[str, Any]:
        """로컬 루미를 실행해 위험을 검출하고 이미지 설명 및 3초 전 경고 자막을 생성합니다."""
        try:
            return await hazard_subtitles.start(video_path, hazards, retry_failed)
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def get_hazard_subtitle_status(job_id: str) -> dict[str, Any]:
        """로컬 위험 자막 작업의 진행 상태와 오류를 조회합니다."""
        try:
            return hazard_subtitles.status(job_id)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def get_hazard_subtitle_result(job_id: str, format: str = "json") -> dict[str, Any]:
        """위험 정보·장면 설명·경고 자막을 JSON 또는 SRT 형식으로 반환합니다."""
        try:
            return hazard_subtitles.result(job_id, format)
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def cancel_hazard_subtitle_analysis(job_id: str) -> dict[str, Any]:
        """대기 중 또는 실행 중인 위험 자막 분석을 취소합니다."""
        try:
            return await hazard_subtitles.cancel(job_id)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    # --- 게이트형 파이프라인: 작업형 ---------------------------------------------------------------------

    @mcp.tool()
    async def get_pipeline_capabilities() -> dict[str, Any]:
        """설명 파이프라인의 준비 상태, 장면 설명 백엔드·모델, 외부 전송 안내 문구(privacy_notice), 오늘의 OpenAI 요청 수와 한도를 조회합니다. AI를 호출하지 않습니다."""
        return await asyncio.to_thread(pipeline.capabilities)

    # --- 루미 검출 (명세 12 P3, core.engine) ----------------------------------------------------------------

    @mcp.tool()
    async def list_models() -> dict[str, Any]:
        """판정 권한이 있는 규칙 기반 탐지 모델과 딥러닝 기반 탐지 모델과 각 모델이 검사하는 위험 유형을 조회합니다. 실험 모델은 없습니다."""
        return {"models": public_models()}

    @mcp.tool()
    async def start_detection(video_path: str, model_id: str = DEFAULT_MODEL, hazard_types: list[str] | None = None,
                              analysis_mode: str = "detect") -> dict[str, Any]:
        """허용 폴더 안의 로컬 영상을 루미 엔진(core.engine, 웹플레이어와 같은 엔진·버전)으로 검사합니다. analysis_mode는 detect(원본만 검사, 기본) 또는 verify(보정본 생성·재검사). 같은 영상·모델·유형·모드는 엔진을 다시 돌리지 않고 저장된 결과를 씁니다. 다른 루미 분석이 진행 중이면 끝날 때까지 기다립니다."""
        try:
            return await detection.start(video_path, model_id, hazard_types, analysis_mode)
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def get_detection_status(job_id: str) -> dict[str, Any]:
        """루미 검출 작업의 상태(queued·running·completed·failed)·단계·진행률을 조회합니다."""
        try:
            return await asyncio.to_thread(detection.status, job_id)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def get_detection_result(job_id: str) -> dict[str, Any]:
        """완료된 루미 검출 결과: 위험 구간(정수 ms, 시작 포함·끝 제외), 엔진 이름·버전, 검사한 유형, 보정 상태와 보정본 경로."""
        try:
            return await asyncio.to_thread(detection.result, job_id)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def start_pipeline_analysis(video_path: str, model_id: str | None = None, retry_failed: bool = False,
                                      detections: Detections | None = None) -> dict[str, Any]:
        """게이트형 파이프라인(탐지→근거 수집→불확실 게이트→건너뛰기·경고 자막)을 시작합니다. detections(이미 실행한 규칙 기반 탐지 모델과 딥러닝 기반 탐지 모델 판정 결과: 엔진 버전·구간(ms)·프레임 측정·기준값)를 주면 엔진을 다시 돌리지 않고 그 구간을 설명합니다. detections가 없으면 model_id(기본 lumi-partial-1-1)의 core.engine 결과(웹과 같은 엔진 결과 캐시)로 설명합니다. 같은 영상·판정 입력·모델·설정이면 캐시를 씁니다."""
        try:
            if model_id == DEV_A1_MODEL:
                if detections is not None:
                    raise ValueError("a1-dev(내장 A1 코어)에는 detections를 함께 줄 수 없습니다.")
                return await pipeline.start(video_path, retry_failed)
            if detections is None:
                model_id = model_id or DEFAULT_MODEL
            return await pipeline.start(video_path, retry_failed, detections, model_id)
        except PIPELINE_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def get_pipeline_status(job_id: str) -> dict[str, Any]:
        """파이프라인 작업의 상태·단계·진행률(0~100)·오류를 조회합니다."""
        try:
            return pipeline.status(job_id)
        except PIPELINE_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def get_pipeline_result(job_id: str, format: str = "json") -> dict[str, Any]:
        """완료된 파이프라인 결과를 json(구간 기록·경고 자막), srt(경고 자막), danger_segments(웹플레이어 형식)로 반환합니다."""
        try:
            return await asyncio.to_thread(pipeline.result, job_id, format)
        except PIPELINE_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def cancel_pipeline_analysis(job_id: str) -> dict[str, Any]:
        """대기 중이거나 실행 중인 파이프라인 작업을 취소하고 탐지 워커를 멈춥니다."""
        try:
            return await pipeline.cancel(job_id)
        except PIPELINE_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    # --- 게이트형 파이프라인: 근거 조회형 (캐시를 먼저 읽고, 없을 때만 계산) ---------------------------------

    @mcp.tool()
    async def get_segment_evidence(job_id: str, segment_id: str) -> dict[str, Any]:
        """저장된 구간 기록(탐지 결과·근거·게이트 사유·자막·실패 사유)을 계산 없이 조회합니다."""
        try:
            return await asyncio.to_thread(pipeline.segment_record, job_id, segment_id)
        except PIPELINE_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    async def evidence_tool(job_id: str, segment_id: str, step: str) -> dict[str, Any]:
        try:
            return await pipeline.evidence(job_id, segment_id, step)
        except PIPELINE_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def select_keyframes(job_id: str, segment_id: str) -> dict[str, Any]:
        """구간의 키프레임(밝기 포화가 아니고 선명한 프레임)과 품질을 조회합니다. 캐시에 없을 때만 계산합니다."""
        return await evidence_tool(job_id, segment_id, "keyframes")

    @mcp.tool()
    async def measure_pattern(job_id: str, segment_id: str) -> dict[str, Any]:
        """정적 공간 패턴 구간의 면적 비율·줄무늬 쌍 수·cpd를 조회합니다. 설명 근거일 뿐 판정에 쓰지 않습니다."""
        return await evidence_tool(job_id, segment_id, "measurement")

    @mcp.tool()
    async def get_gradcam(job_id: str, segment_id: str) -> dict[str, Any]:
        """CNN 구간의 키프레임별 Grad-CAM 요약(bbox·집중도)을 조회합니다. 히트맵 원본은 내보내지 않습니다."""
        return await evidence_tool(job_id, segment_id, "gradcam")

    @mcp.tool()
    async def analyze_scene(job_id: str, segment_id: str) -> dict[str, Any]:
        """키프레임과 측정 요약으로 만든 구간 장면 설명을 조회합니다. 없으면 VLM을 1회 호출합니다."""
        return await evidence_tool(job_id, segment_id, "scene")

    @mcp.tool()
    async def get_adjacent_scenes(job_id: str, segment_id: str) -> dict[str, Any]:
        """위험 구간 직전·직후 장면의 한 줄 캡션을 조회합니다. 없으면 장면당 1장만 VLM으로 설명합니다."""
        return await evidence_tool(job_id, segment_id, "adjacent")

    # --- 게이트형 파이프라인: 불확실 구간 보강 (Phase 8) ------------------------------------------------------

    @mcp.tool()
    async def reinforce_uncertain_segment(job_id: str, segment_id: str) -> dict[str, Any]:
        """게이트가 불확실로 표시한 구간에 근거를 더 모아(밝기 보정 프레임·시간 중앙값 합성·앞뒤 장면·측정·Grad-CAM) 자막을 다시 씁니다. 위험 판정과 게이트 사유는 바꾸지 않으며, 이미 보강한 구간은 저장된 결과를 돌려줍니다."""
        try:
            return await pipeline.reinforce(job_id, segment_id)
        except PIPELINE_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    async def public_ask(question: str, *, previous_topic: str | None, pipeline_job_id: str | None,
                         segment_id: str | None, hazard_types: list[str] | None, model_id=None) -> dict[str, Any]:
        """공개 질의응답: 옛 위험 자막 작업(job_id·event_id)은 받지 않는다."""
        answer = await _hazard_answer(question, None, None, previous_topic, None, pipeline_job_id, segment_id,
                                      hazard_types, model_id)
        return shown_answer(answer, answer_engine(answer))

    public = create_public_server(detection, pipeline, public_ask)
    for server in (mcp, public):   # 명세 13 K-6: 지식그래프 고정 질의는 두 엔드포인트에 같은 Tool로
        register_kg_tools(server)
    return mcp, public


def create_app(settings: Settings | None = None):
    """두 MCP 앱을 한 Starlette 앱으로 묶는다. 경로는 정확히 일치해야 하므로 `/mcp`가 `/mcp/public`을 가로채지 않는다."""
    from starlette.applications import Starlette

    settings = settings or Settings.from_env()
    internal, public = create_servers(settings)
    internal_app = internal.streamable_http_app(streamable_http_path="/mcp", json_response=True, host=settings.host)
    public_app = public.streamable_http_app(streamable_http_path=PUBLIC_PATH, json_response=True, host=settings.host)

    @asynccontextmanager
    async def lifespan(app) -> AsyncIterator[None]:
        async with internal_app.router.lifespan_context(app), public_app.router.lifespan_context(app):
            yield

    return Starlette(routes=[*public_app.routes, *internal_app.routes], lifespan=lifespan)


def main() -> None:
    settings = Settings.from_env()
    if settings.host not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("LUMI MVP only supports a loopback MCP server host.")
    from apps.mcp_server.startup import already_running

    try:
        if asyncio.run(already_running(settings)):
            print(f"LUMI 서버가 이미 실행 중입니다 ({settings.host}:{settings.port}). 플레이어를 사용하세요.")
            return
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    # Only the process that starts the server may recover interrupted job stores.
    import uvicorn

    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
