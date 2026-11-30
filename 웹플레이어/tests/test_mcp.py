import asyncio
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_real_mcp_subprocess_converts_subtitles():
    async def check():
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        params = StdioServerParameters(command=sys.executable, args=["-m", "subtitle_mcp.server"], env=env)
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert {"convert_subtitles", "generate_subtitles"} <= {tool.name for tool in tools.tools}
                result = await session.call_tool("convert_subtitles", {"text": "1\n00:00:00,000 --> 00:00:01,000\nHello"})
                assert result.isError is False
                assert "WEBVTT" in str(result)
                result = await session.call_tool("generate_subtitles", {"source_url": "https://example.invalid/video.mp4"})
                assert result.isError is True
    asyncio.run(check())
