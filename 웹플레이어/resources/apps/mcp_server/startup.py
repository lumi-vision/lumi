"""Check an occupied local port before opening stores or recovering jobs."""

from __future__ import annotations

import asyncio

from shared.mcp_client import MCPClient, MCPConnectionError
from shared.config import Settings


async def already_running(settings: Settings, timeout: float = 2.0) -> bool:
    """Return true for an existing LUMI server, false for a free port.

    An unrelated listener must never be stopped or have its port silently changed.
    """
    try:
        async with asyncio.timeout(min(timeout, 0.75)):
            _, writer = await asyncio.open_connection(settings.host, settings.port)
            writer.close()
            await writer.wait_closed()
    except OSError:
        return False
    except TimeoutError as exc:
        raise ValueError("로컬 서버 주소의 사용 상태를 확인하지 못했습니다. 잠시 후 다시 실행하세요.") from exc

    host = "[::1]" if settings.host == "::1" else settings.host
    client = MCPClient(f"http://{host}:{settings.port}/mcp", timeout=timeout)
    try:
        names = set(await client.list_tools())
        required = {"get_capabilities", "start_analysis", "get_job_status", "get_analysis_result", "cancel_analysis"}
        if required.issubset(names):
            capabilities = await client.get_capabilities()
            if "scene_caption" in capabilities.features:
                return True
    except MCPConnectionError:
        pass
    raise ValueError(
        f"{settings.host}:{settings.port} 주소를 다른 프로그램이 사용 중이거나 서버가 아직 준비 중입니다. "
        "기존 프로그램 상태를 확인한 뒤 다시 실행하세요."
    )
