import asyncio
import importlib
import inspect
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import httpx
from mcp.server.fastmcp import FastMCP
from apps.web_player.backend.subtitles import normalize, from_segments

mcp = FastMCP("LUMI Subtitles")


def load_handler():
    spec = os.getenv("SUBTITLE_HANDLER", "")
    if not spec or ":" not in spec:
        raise RuntimeError("SUBTITLE_HANDLER에 기존 자막 함수 module:function을 설정해 주세요.")
    module, name = spec.split(":", 1)
    return getattr(importlib.import_module(module), name)


async def download(url, path):
    parsed = urlparse(url)
    hosts = {host.strip().lower() for host in os.getenv("SUBTITLE_MEDIA_HOSTS", "").split(",") if host.strip()}
    if not parsed.hostname or parsed.hostname.lower() not in hosts or parsed.username or parsed.password:
        raise ValueError("허용된 영상 저장소 주소만 사용할 수 있습니다.")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and os.getenv("SUBTITLE_ALLOW_HTTP") == "1"):
        raise ValueError("HTTPS 영상 주소를 사용해 주세요.")
    total = 0
    async with httpx.AsyncClient(timeout=120, follow_redirects=False, trust_env=False) as client:
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            with path.open("wb") as output:
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > 1024 * 1024 * 1024:
                        raise ValueError("영상이 1 GB를 초과했습니다.")
                    output.write(chunk)


@mcp.tool()
async def generate_subtitles(source_url: str, language: str = "ko") -> dict:
    """Generate timed subtitles using the configured local transcription function."""
    handler = load_handler()
    with tempfile.TemporaryDirectory(prefix="lumi-subtitles-") as folder:
        root = Path(folder)
        source = root / "input.mp4"
        await download(source_url, source)
        kwargs = {"input_path": str(source), "language": language, "output_dir": str(root)}
        if inspect.iscoroutinefunction(handler):
            result = await handler(**kwargs)
        else:
            result = await asyncio.to_thread(handler, **kwargs)
        if isinstance(result, list):
            vtt = from_segments(result)
        elif isinstance(result, dict) and "vtt" in result:
            vtt = normalize(result["vtt"])
        else:
            path = Path(result).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("자막 결과는 output_dir 안에 저장해 주세요.")
            vtt = normalize(path.read_text(encoding="utf-8-sig"))
        return {"vtt": vtt, "language": language}


@mcp.tool()
def convert_subtitles(text: str) -> dict:
    """Convert SRT or WebVTT text into validated WebVTT."""
    return {"vtt": normalize(text)}


if __name__ == "__main__":
    if os.getenv("SUBTITLE_HANDLER") == "apps.web_player.subtitle_mcp.lecture_stt:transcribe" and not os.getenv("LUMI_STT_PYTHON"):
        try:
            import faster_whisper  # noqa: F401 - Initialize native audio libraries before the Windows stdio loop.
        except ImportError:
            pass
    mcp.run(transport="stdio")
