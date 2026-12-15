"""Typed Streamable HTTP client, shared by the UI and integration tests."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from mcp import Client

from shared.skip_subtitles import SkipSubtitleResult, parse_pipeline_result
from shared.schemas import (
    AnalysisOptions,
    AnalysisResult,
    AgentToolsResponse,
    CancelAnalysisResponse,
    CapabilitiesResponse,
    JobStatusResponse,
    StartAnalysisResponse,
)


class MCPConnectionError(RuntimeError):
    """A connection, protocol, or tool operation could not complete."""


class MCPToolError(MCPConnectionError):
    """A reachable server rejected an operation; the connection is still usable."""


class MCPClient:
    """Use the official MCP SDK v2; no HTTP endpoints are emulated here.

    Each call owns its connection. This permits recovery after a server restart
    without keeping a broken session in the desktop application.
    """

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self.url = url
        self.timeout = timeout

    async def list_tools(self) -> list[str]:
        try:
            async with asyncio.timeout(self.timeout):
                async with Client(self.url) as client:
                    result = await client.list_tools()
                    tools = result.tools if hasattr(result, "tools") else result
                    return [tool.name for tool in tools]
        except Exception as exc:
            raise MCPConnectionError(self._error_text(exc)) from exc

    async def _call(self, name: str, arguments: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        try:
            async with asyncio.timeout(self.timeout if timeout is None else timeout):
                async with Client(self.url) as client:
                    response = await client.call_tool(name, arguments)
                    if response.is_error:
                        detail = " ".join(
                            block.text for block in response.content if hasattr(block, "text")
                        )
                        raise MCPToolError(detail or f"도구 실행 실패: {name}")
                    data = response.structured_content
                    if data is None:
                        # Text is an official MCP representation too; validate it
                        # against the same application contracts before using it.
                        data = json.loads(next(b.text for b in response.content if hasattr(b, "text")))
                    if not isinstance(data, dict):
                        raise MCPConnectionError("서버 응답이 JSON 객체가 아닙니다.")
                    return data
        except MCPConnectionError:
            raise
        except Exception as exc:
            raise MCPConnectionError(self._error_text(exc)) from exc

    @staticmethod
    def _error_text(exc: BaseException) -> str:
        if isinstance(exc, BaseExceptionGroup):
            return "; ".join(MCPClient._error_text(child) for child in exc.exceptions)
        if isinstance(exc, TimeoutError):
            return "MCP 서버 응답 시간이 초과되었습니다. 서버 실행 상태와 URL을 확인하세요."
        return str(exc).strip() or type(exc).__name__

    async def get_capabilities(self) -> CapabilitiesResponse:
        return CapabilitiesResponse.model_validate(await self._call("get_capabilities", {}))

    async def list_agent_tools(self) -> AgentToolsResponse:
        return AgentToolsResponse.model_validate(await self._call("list_agent_tools", {}))

    async def start_analysis(
        self,
        video_path: str,
        feature: str = "scene_caption",
        options: AnalysisOptions | None = None,
    ) -> StartAnalysisResponse:
        args: dict[str, Any] = {"video_path": video_path, "feature": feature}
        if options is not None:
            args["options"] = options.model_dump(mode="json")
        return StartAnalysisResponse.model_validate(await self._call("start_analysis", args))

    async def get_job_status(self, job_id: str) -> JobStatusResponse:
        return JobStatusResponse.model_validate(await self._call("get_job_status", {"job_id": job_id}))

    async def get_analysis_result(self, job_id: str) -> AnalysisResult:
        return AnalysisResult.model_validate(await self._call("get_analysis_result", {"job_id": job_id}))

    async def cancel_analysis(self, job_id: str) -> CancelAnalysisResponse:
        return CancelAnalysisResponse.model_validate(await self._call("cancel_analysis", {"job_id": job_id}))

    async def get_hazard_subtitle_capabilities(self) -> dict[str, Any]:
        return await self._call("get_hazard_subtitle_capabilities", {})

    async def start_hazard_subtitle_analysis(
        self, video_path: str, hazards: list[dict[str, Any]] | None = None, *, retry_failed: bool = False,
    ) -> StartAnalysisResponse:
        return StartAnalysisResponse.model_validate(await self._call(
            "start_hazard_subtitle_analysis",
            {"video_path": video_path, "hazards": hazards, "retry_failed": retry_failed},
        ))

    async def get_hazard_subtitle_status(self, job_id: str) -> JobStatusResponse:
        return JobStatusResponse.model_validate(await self._call("get_hazard_subtitle_status", {"job_id": job_id}))

    async def get_hazard_subtitle_result(self, job_id: str) -> AnalysisResult:
        payload = await self._call("get_hazard_subtitle_result", {"job_id": job_id})
        if payload.get("time_unit") != "ms" or payload.get("lead_ms") != 3000:
            raise MCPToolError("위험 자막의 시간 단위 또는 예고 시간이 유효하지 않습니다.")
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict) or payload.get("duration_ms") != metadata.get("duration_ms"):
            raise MCPToolError("위험 자막의 원본 영상 정보가 일치하지 않습니다.")
        try:
            raw_events = payload.get("events", [])
            if not isinstance(raw_events, list) or any(not isinstance(event, dict) for event in raw_events):
                raise ValueError("Invalid hazard events")
            events = [{
                "event_id": event.get("event_id"), "start_ms": event["start_ms"], "end_ms": event["end_ms"],
                "warning_start_ms": event.get("warning_start_ms", max(0, event["start_ms"] - 3000)),
                "risk_types": event["risk_types"],
            } for event in raw_events]
            return AnalysisResult.model_validate({
                "media_id": payload["media_id"], "feature": "hazard_subtitles",
                "model_version": f"gemini:{payload['model']}", "metadata": metadata,
                "results": payload["subtitles"], "is_mock": False,
                "hazard_job_id": job_id, "hazard_count": len(raw_events), "hazard_events": events,
                "hazard_explanations": payload.get("hazard_explanations", []),
                "hazard_knowledge_version": payload.get("hazard_knowledge_version"),
            })
        except (KeyError, TypeError, ValueError) as exc:
            raise MCPToolError("위험 자막의 유형 설명 또는 시간 정보가 올바르지 않습니다.") from exc

    async def ask_hazard_question(self, arguments: dict) -> dict:
        return await self._call("ask_hazard_question", arguments, timeout=120)

    # --- 게이트형 파이프라인 (건너뛰기 자막 표시용) ---------------------------------------------------------

    async def start_pipeline_analysis(self, video_path: str, *, retry_failed: bool = False) -> StartAnalysisResponse:
        return StartAnalysisResponse.model_validate(await self._call(
            # PySide6는 개발용 내장 A1 코어를 쓴다(명세 12 P3: MCP 기본 경로는 core.engine).
            "start_pipeline_analysis", {"video_path": video_path, "retry_failed": retry_failed, "model_id": "a1-dev"},
        ))

    async def get_pipeline_status(self, job_id: str) -> JobStatusResponse:
        return JobStatusResponse.model_validate(await self._call("get_pipeline_status", {"job_id": job_id}))

    async def get_pipeline_result(self, job_id: str) -> SkipSubtitleResult:
        payload = await self._call("get_pipeline_result", {"job_id": job_id, "format": "json"})
        try:
            return parse_pipeline_result(payload)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise MCPToolError("건너뛰기 자막 결과의 형식이 올바르지 않습니다.") from exc

    async def cancel_pipeline_analysis(self, job_id: str) -> CancelAnalysisResponse:
        response = await self._call("cancel_pipeline_analysis", {"job_id": job_id})
        return CancelAnalysisResponse.model_validate({
            "job_id": response["job_id"], "status": response["status"], "cancelled": response["cancelled"],
        })

    async def cancel_hazard_subtitle_analysis(self, job_id: str) -> CancelAnalysisResponse:
        response = await self._call("cancel_hazard_subtitle_analysis", {"job_id": job_id})
        return CancelAnalysisResponse.model_validate({
            "job_id": response["job_id"], "status": response["status"], "cancelled": response["cancelled"],
        })
