"""Explicitly configured, namespaced Streamable HTTP tools for orchestration.

Remote descriptions and model output never grant tool permissions. Only local
configuration chooses the callable servers/tools; secrets remain in env vars.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import httpx2
from jsonschema import Draft202012Validator
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from apps.mcp_server.features.scene_caption import SceneCaptionProvider
from shared.schemas import AnalysisOptions, CaptionSegment, FrameSample, MediaMetadata


class MCPRegistryError(RuntimeError):
    """Sanitized remote-transport/configuration/contract error."""


class MCPServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    url: str
    allowed_tools: list[str] = Field(min_length=1, max_length=64)
    timeout_seconds: float = Field(default=30, ge=0.05, le=300)
    bearer_token_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")

    @field_validator("url")
    @classmethod
    def validate_url(cls, value):
        parsed = urlparse(value)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("Use an HTTP(S) URL without credentials, query or fragment")
        if parsed.scheme == "http":
            try:
                loopback = ipaddress.ip_address(parsed.hostname).is_loopback
            except ValueError:
                loopback = parsed.hostname.lower() == "localhost"
            if not loopback:
                raise ValueError("Remote MCP endpoints must use HTTPS; HTTP is allowed only for loopback")
        return value

    @field_validator("allowed_tools")
    @classmethod
    def validate_tool_names(cls, names):
        if len(set(names)) != len(names) or any(not name or "::" in name for name in names):
            raise ValueError("Tool names must be unique, nonempty and unqualified")
        return names


class MCPRegistryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    servers: list[MCPServerConfig] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def unique_names(self):
        names = [server.name for server in self.servers]
        if len(names) != len(set(names)):
            raise ValueError("MCP server names must be unique")
        return self


def _validate_schema(schema: dict) -> None:
    """No remote JSON Schema references (and therefore no implicit fetches)."""
    if len(json.dumps(schema)) > 131072:
        raise MCPRegistryError("Remote tool schema exceeds 128 KiB")

    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {"$ref", "$dynamicRef"} and isinstance(child, str) and not child.startswith("#"):
                    raise MCPRegistryError("External schema references are not supported")
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(schema)
    Draft202012Validator.check_schema(schema)


class ExternalToolRegistry:
    def __init__(self, config_path: Path | None = None, *, client_factory: Callable | None = None):
        try:
            if config_path is None:
                self.config = MCPRegistryConfig()
            else:
                path = Path(config_path)
                if path.stat().st_size > 65536:
                    raise ValueError("MCP config exceeds 64 KiB")
                self.config = MCPRegistryConfig.model_validate_json(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            raise MCPRegistryError("Cannot load MCP server configuration; check its path and JSON fields") from None
        self._servers = {server.name: server for server in self.config.servers}
        self._tools: dict[str, dict] = {}
        self._client_factory = client_factory
        # Env variable *names* participate, credentials and their values do not.
        self.fingerprint = hashlib.sha256(
            self.config.model_dump_json().encode("utf-8")
        ).hexdigest()

    @asynccontextmanager
    async def _client(self, server: MCPServerConfig):
        if self._client_factory is not None:
            async with self._client_factory(server) as client:
                yield client
            return
        headers = {}
        if server.bearer_token_env:
            token = os.getenv(server.bearer_token_env)
            if not token:
                raise MCPRegistryError(f"Missing credential environment variable: {server.bearer_token_env}")
            headers["Authorization"] = f"Bearer {token}"
        async with httpx2.AsyncClient(
            headers=headers, timeout=server.timeout_seconds, follow_redirects=False, trust_env=False,
        ) as http:
            transport = streamable_http_client(server.url, http_client=http)
            async with Client(transport, read_timeout_seconds=server.timeout_seconds) as client:
                yield client

    async def _discover_server(self, server: MCPServerConfig) -> list[dict]:
        self._tools = {key: value for key, value in self._tools.items() if value["server"] != server.name}
        try:
            async with asyncio.timeout(server.timeout_seconds):
                async with self._client(server) as client:
                    response = await client.list_tools()
                    definitions, cursors = list(response.tools), set()
                    while (cursor := getattr(response, "next_cursor", None)) is not None:
                        if cursor in cursors or len(cursors) >= 32 or len(definitions) > 5000:
                            raise MCPRegistryError("Remote tool pagination exceeds limits or repeats a cursor")
                        cursors.add(cursor)
                        response = await client.list_tools(cursor=cursor)
                        definitions.extend(response.tools)
                    entries = []
                    for tool in definitions:
                        if tool.name not in server.allowed_tools:
                            continue
                        schema = tool.input_schema
                        _validate_schema(schema)
                        output_schema = tool.output_schema
                        if output_schema is not None:
                            _validate_schema(output_schema)
                        entry = {
                            "name": f"{server.name}::{tool.name}", "server": server.name,
                            "tool": tool.name, "description": (tool.description or "")[:4000],
                            "input_schema": schema, "output_schema": output_schema, "status": "available",
                        }
                        entries.append(entry)
                    for entry in entries:
                        self._tools[entry["name"]] = entry
                    missing = set(server.allowed_tools) - {entry["tool"] for entry in entries}
                    entries.extend({
                        "name": f"{server.name}::{name}", "server": server.name, "tool": name,
                        "status": "unavailable", "error_message": "Configured tool is not exposed by this server",
                    } for name in sorted(missing))
                    return entries
        except asyncio.CancelledError:
            raise
        except Exception:
            return [{"name": None, "server": server.name, "status": "error",
                     "error_message": "MCP discovery failed; check endpoint, credentials, timeout and schemas"}]

    async def discover(self) -> list[dict]:
        results = await asyncio.gather(*(self._discover_server(server) for server in self.config.servers))
        return [entry for result in results for entry in result]

    async def call(self, server_name: str, tool_name: str, arguments: dict) -> dict:
        server = self._servers.get(server_name)
        if server is None or tool_name not in server.allowed_tools:
            raise MCPRegistryError("MCP tool is not allowed by local configuration")
        qualified = f"{server_name}::{tool_name}"
        if qualified not in self._tools:
            await self._discover_server(server)
        entry = self._tools.get(qualified)
        if entry is None:
            raise MCPRegistryError(f"Configured MCP tool is unavailable: {qualified}")
        try:
            Draft202012Validator(entry["input_schema"]).validate(arguments)
        except Exception:
            raise MCPRegistryError(f"Arguments do not match the MCP tool schema: {qualified}") from None
        try:
            async with asyncio.timeout(server.timeout_seconds):
                async with self._client(server) as client:
                    response = await client.call_tool(tool_name, arguments)
                    if response.is_error:
                        raise MCPRegistryError(f"Remote MCP tool reported failure: {qualified}")
                    payload = response.structured_content
                    if payload is None:
                        texts = [block.text for block in response.content if hasattr(block, "text")]
                        if len(texts) != 1 or len(texts[0]) > 2_000_000:
                            raise MCPRegistryError("Remote MCP tool must return one JSON object")
                        payload = json.loads(texts[0])
                    if not isinstance(payload, dict) or len(json.dumps(payload)) > 2_000_000:
                        raise MCPRegistryError("Remote MCP tool returned an invalid or oversized JSON object")
                    if entry["output_schema"] is not None:
                        Draft202012Validator(entry["output_schema"]).validate(payload)
                    return payload
        except asyncio.CancelledError:
            raise
        except MCPRegistryError:
            raise
        except Exception:
            raise MCPRegistryError(f"MCP tool call failed or timed out: {qualified}") from None


class MCPSceneCaptionProvider(SceneCaptionProvider):
    """Adapter for an explicitly allowlisted remote describe_frames tool."""
    provider_name = "mcp"

    def __init__(self, registry: ExternalToolRegistry, server_name: str, tool_name: str,
                 model_version: str = "remote-config-version"):
        server = registry._servers.get(server_name)
        if server is None or tool_name not in server.allowed_tools:
            raise MCPRegistryError("Caption route must name an explicitly allowed MCP tool")
        self.registry, self.server_name, self.tool_name = registry, server_name, tool_name
        self.model_version = model_version
        self.cache_identity = {
            "provider": self.provider_name, "server": server_name, "tool": tool_name,
            "registry": registry.fingerprint, "model_version": model_version, "contract_version": 1,
        }

    @staticmethod
    def _prepare(metadata: MediaMetadata, frames: list[FrameSample], offset: int = 0) -> list[dict]:
        if not frames or len(frames) > 6:
            raise MCPRegistryError("Caption MCP batches require between 1 and 6 scene frames")
        prepared, previous_end, total_bytes = [], 0, 0
        for index, frame in enumerate(frames):
            start, end = frame.scene_start_ms, frame.scene_end_ms
            if start is None or end is None or not 0 <= start < end <= metadata.duration_ms:
                raise MCPRegistryError("Caption MCP requires valid locally assigned scene intervals")
            if start < previous_end or not start <= frame.timestamp_ms < end:
                raise MCPRegistryError("Scene frames must be ordered, non-overlapping and inside their intervals")
            previous_end = end
            path = Path(frame.path)
            # Bound the actual read, not a preceding stat: the file may grow
            # or be replaced between those operations.
            with path.open("rb") as source:
                data = source.read(2_000_001)
            if len(data) > 2_000_000:
                raise MCPRegistryError("Scene JPEG exceeds 2 MB")
            total_bytes += len(data)
            if not data.startswith(b"\xff\xd8\xff") or total_bytes > 12_000_000:
                raise MCPRegistryError("Scene frames must be JPEG and total at most 12 MB")
            prepared.append({
                "scene_index": offset + index, "start_ms": start, "end_ms": end,
                "timestamp_ms": frame.timestamp_ms, "mime_type": "image/jpeg",
                "image_base64": base64.b64encode(data).decode("ascii"),
            })
        return prepared

    async def generate(self, metadata: MediaMetadata, frames: list[FrameSample],
                       options: AnalysisOptions) -> list[CaptionSegment]:
        if not frames or len(frames) > 2000:
            raise MCPRegistryError("Caption MCP requires between 1 and 2000 scene frames")
        for previous, current in zip(frames, frames[1:]):
            if (previous.scene_end_ms is None or current.scene_start_ms is None
                    or previous.scene_end_ms > current.scene_start_ms):
                raise MCPRegistryError("Scene frames must be ordered and non-overlapping")
        results = []
        for offset in range(0, len(frames), 6):
            prepared = await asyncio.to_thread(self._prepare, metadata, frames[offset:offset + 6], offset)
            batch, image_bytes = [], 0
            for frame in prepared:
                size = len(frame["image_base64"])
                # Stay below the SDK server's default 4 MiB HTTP body limit,
                # with headroom for JSON framing and MCP envelope fields.
                if batch and image_bytes + size > 3_000_000:
                    results.extend(await self._call_batch(batch))
                    batch, image_bytes = [], 0
                batch.append(frame)
                image_bytes += size
            if batch:
                results.extend(await self._call_batch(batch))
        return results

    async def _call_batch(self, prepared: list[dict]) -> list[CaptionSegment]:
        payload = await self.registry.call(self.server_name, self.tool_name,
                                           {"frames": prepared, "language": "ko"})
        captions = payload.get("captions")
        if not isinstance(captions, list) or len(captions) != len(prepared):
            raise MCPRegistryError("Caption MCP must return exactly one caption per scene")
        expected_indices = {frame["scene_index"] for frame in prepared}
        by_index = {}
        for caption in captions:
            if not isinstance(caption, dict):
                raise MCPRegistryError("Caption MCP returned an invalid caption")
            index, text = caption.get("scene_index"), caption.get("text")
            if (type(index) is not int or index not in expected_indices or index in by_index
                    or not isinstance(text, str) or not text.strip() or len(text) > 2000):
                raise MCPRegistryError("Caption MCP returned invalid scene IDs or text")
            by_index[index] = text.strip()
        # Remote timestamps are ignored; the original local timeline is authoritative.
        return [CaptionSegment(start_ms=frame["start_ms"], end_ms=frame["end_ms"],
                               text=by_index[frame["scene_index"]]) for frame in prepared]
