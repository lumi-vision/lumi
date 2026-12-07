import asyncio
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from server.contracts import Prediction
from server.subtitles import normalize


async def infer(payload, output_dir: Path):
    base = os.getenv("COLAB_API_URL", "").rstrip("/")
    if not base:
        raise RuntimeError("모델 실행 서버가 아직 연결되지 않았습니다.")
    token = os.getenv("COLAB_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    timeout = float(os.getenv("LUMI_JOB_TIMEOUT", "1800"))
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False) as client:
        response = await client.post(base + "/predict", json=payload, headers=headers)
        response.raise_for_status()
        result = Prediction.model_validate(response.json())
        if payload.get("hazard_types") and result.hazard_types != payload["hazard_types"]:
            raise RuntimeError("원격 루미 실행기의 위험 유형 선택 결과를 확인하지 못했어요.")
        if payload.get("analysis_mode") == "detect" and result.kind != "detection":
            raise RuntimeError("원격 루미 실행기를 원본 검사 모드를 지원하는 버전으로 업데이트해 주세요.")
        metadata = {}
        if result.processed_risk_curve is not None:
            metadata["processed_risk_curve"] = result.processed_risk_curve
        if result.risk_curve is not None:
            metadata["risk_curve"] = result.risk_curve
        if result.danger_segments is not None:
            metadata["danger_segments"] = [segment.model_dump() for segment in result.danger_segments]
        if result.processed_danger_segments is not None:
            metadata["processed_danger_segments"] = [segment.model_dump() for segment in result.processed_danger_segments]
        if result.kind == "video":
            relative = result.output_path or ""
            if not relative.startswith("/outputs/") or ".." in relative or "?" in relative or "#" in relative or "\\" in relative:
                raise RuntimeError("모델 서버가 올바르지 않은 결과 경로를 반환했습니다.")
            async def save_video(worker_path, filename):
                size = 0
                async with client.stream("GET", base + worker_path, headers=headers) as download:
                    download.raise_for_status()
                    with (output_dir / filename).open("wb") as handle:
                        async for chunk in download.aiter_bytes():
                            size += len(chunk)
                            if size > 1024 * 1024 * 1024:
                                raise RuntimeError("처리된 영상이 1 GB를 초과했습니다.")
                            handle.write(chunk)

            await save_video(relative, "processed.mp4")
            if result.verified_strengths is not None:
                strengths = []
                for index, choice in enumerate(result.verified_strengths):
                    filename = "processed.mp4" if not index else f"strength-{choice.reduction_percent}.mp4"
                    expected = relative if not index else relative.removesuffix(".mp4") + "/" + filename
                    if choice.output_path != expected:
                        raise RuntimeError("모델 서버의 감광 후보 경로가 올바르지 않습니다.")
                    if index:
                        await save_video(expected, filename)
                    strengths.append(choice.metadata(filename))
                metadata["verified_strengths"] = strengths
            return {"kind": "video", "filename": "processed.mp4", **metadata}
        if result.kind == "detection":
            return {"kind": "detection", "verified_strengths": [], **metadata}
        return {"kind": "regions", "regions": [r.model_dump() for r in result.regions], **metadata}


async def _call(client: ClientSession, payload):
    await client.initialize()
    result = await client.call_tool("generate_subtitles", payload, read_timeout_seconds=timedelta(seconds=float(os.getenv("LUMI_JOB_TIMEOUT", "1800"))))
    if result.isError:
        raise RuntimeError("자막 서버가 요청을 처리하지 못했습니다.")
    data = getattr(result, "structuredContent", None)
    if data is None:
        texts = [item.text for item in result.content if getattr(item, "type", "") == "text"]
        if not texts:
            raise RuntimeError("자막 서버가 자막을 반환하지 않았습니다.")
        try:
            data = json.loads(texts[0])
        except json.JSONDecodeError:
            data = {"vtt": texts[0]}
    if not isinstance(data, dict) or not isinstance(data.get("vtt"), str):
        raise RuntimeError("자막 서버의 반환 형식은 vtt 문자열을 포함해야 합니다.")
    return normalize(data["vtt"])


async def subtitles(payload):
    remote = os.getenv("SUBTITLE_MCP_URL", "").strip()
    if remote:
        token = os.getenv("SUBTITLE_MCP_TOKEN", "")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        async with streamablehttp_client(remote, headers=headers, sse_read_timeout=1800) as (read, write, _):
            async with ClientSession(read, write) as client:
                return await _call(client, payload)
    if not os.getenv("SUBTITLE_HANDLER", "").strip():
        raise RuntimeError("자동 자막 기능이 아직 연결되지 않았습니다. 자막 파일을 불러올 수 있습니다.")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    parameters = StdioServerParameters(command=sys.executable, args=["-m", "subtitle_mcp.server"], env=environment)
    async with stdio_client(parameters) as (read, write):
        async with ClientSession(read, write) as client:
            return await _call(client, payload)


async def hazard_chat(payload, data_dir: Path):
    root = Path(__file__).resolve().parents[1]
    environment = {
        "PYTHONPATH": os.pathsep.join(map(str, (root.parent / "MCP", root.parent / "RAG", root))),
        "PYTHONDONTWRITEBYTECODE": "1",
        "LUMI_HAZARD_CHAT_DATA_DIR": str(data_dir),
    }
    for name in ("LUMI_PDF_RAG_DIR", "LUMI_OPENAI_ENV_FILE", "OPENAI_API_KEY",
                 "LUMI_HAZARD_CHAT_DAILY_REQUESTS", "LUMI_OPENAI_MODEL"):
        if name in os.environ:
            environment[name] = os.environ[name]
    parameters = StdioServerParameters(command=sys.executable, args=["-m", "hazard_mcp.server"], env=environment)
    async with asyncio.timeout(75):
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as client:
                await client.initialize()
                result = await client.call_tool("ask_hazard_question", payload)
    data = result.structuredContent
    if result.isError or not isinstance(data, dict) or not isinstance(data.get("text"), str):
        raise RuntimeError("위험 구간 챗봇의 응답 형식이 올바르지 않습니다.")
    return data
