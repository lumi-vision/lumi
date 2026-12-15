"""로컬 Qwen VLM 장면 설명 백엔드(vlm.backend: qwen_llama, M9 선택 기능). 기본 백엔드는 openai 그대로다.

출처: lumi-lab-kim-gwanuk 웹플레이어/server/skip_captions.py의 LocalSceneModel(이 저장소 커밋 1959eba의
apps/web_player/backend/skip_captions.py, M4에서 웹에서 뺐다). llama.cpp `llama-server`를 루프백·무작위 포트·일회용 API 키로
띄우고 OpenAI 호환 `/v1/chat/completions`로 묻는 방식을 옮겼다. 프롬프트·응답 형식은 다른 백엔드와 같은
base.py 계약(SceneDescriber)을 따른다. 프레임은 이 PC 밖으로 나가지 않는다.

설정(.env): LUMI_SCENE_SERVER(llama-server 실행 파일), LUMI_SCENE_MODEL(Qwen VL GGUF), LUMI_SCENE_PROJECTOR(mmproj GGUF),
선택 LUMI_SCENE_DEVICE·LUMI_SCENE_GPU_LAYERS(기본 99). 이미 떠 있는 서버를 쓰려면 LUMI_SCENE_URL(루프백 주소만).
응답이 형식에 맞지 않으면 고치지 않고 실패로 올린다.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import secrets
import socket
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx2 as httpx
from pydantic import ValidationError

from core.explanation.hazard_subtitles.contracts import clean_description
from core.explanation.hazard_subtitles.gemini import SYSTEM_PROMPT as CAPTION_PROMPT

from .base import (
    OBSERVATION_SYSTEM_PROMPT, SCENE_SYSTEM_PROMPT, SUBTITLE_SYSTEM_PROMPT,
    PatternSceneOutput, SceneOutput, SubtitleLines, VlmError,
)

ALIAS = "lumi-scene"
PATH_ENV = ("LUMI_SCENE_SERVER", "LUMI_SCENE_MODEL", "LUMI_SCENE_PROJECTOR")
URL_ENV = "LUMI_SCENE_URL"
TEMPERATURE = 0.1
SCENE_MAX_TOKENS = 256
CAPTION_MAX_TOKENS = 95
START_SECONDS = 180          # 모델을 처음 읽는 시간까지 기다린다
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def configured_paths() -> tuple[Path, Path, Path] | None:
    paths = tuple(Path(os.getenv(name, "")).expanduser() for name in PATH_ENV)
    return paths if all(str(path) not in ("", ".") and path.is_file() for path in paths) else None


class QwenLlamaSceneDescriber:
    backend = "qwen_llama"

    def __init__(self, *, paths: tuple[Path, Path, Path] | None = None, url: str | None = None,
                 api_key: str = "", timeout: float = 60.0, transport: Any = None) -> None:
        if url is None and paths is None:
            raise VlmError("qwen_llama 백엔드에는 LUMI_SCENE_SERVER·LUMI_SCENE_MODEL·LUMI_SCENE_PROJECTOR "
                           f"(또는 {URL_ENV})가 필요합니다.")
        if url is not None and urlparse(url).hostname not in LOOPBACK:
            raise VlmError(f"{URL_ENV}는 이 PC의 루프백 주소만 쓸 수 있습니다.")
        self.paths, self.timeout, self.transport = paths, timeout, transport
        self.url = url.rstrip("/") if url else ""
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model = paths[1].name if paths else ALIAS
        self.process: asyncio.subprocess.Process | None = None
        self.start_lock = asyncio.Lock()

    @classmethod
    def from_env(cls, timeout: float = 60.0, transport: Any = None) -> "QwenLlamaSceneDescriber":
        url = os.getenv(URL_ENV, "").strip() or None
        return cls(paths=None if url else configured_paths(), url=url, timeout=timeout, transport=transport)

    def __repr__(self) -> str:
        return f"QwenLlamaSceneDescriber(model={self.model!r})"

    # --- llama-server 프로세스 ------------------------------------------------------------------------------

    async def _ensure_server(self, client: httpx.AsyncClient) -> None:
        if self.paths is None:   # 이미 떠 있는 서버(LUMI_SCENE_URL)
            return
        async with self.start_lock:
            if self.process is None or self.process.returncode is not None:
                binary, model, projector = (path.resolve() for path in self.paths)
                with socket.socket() as reserve:
                    reserve.bind(("127.0.0.1", 0))
                    port = reserve.getsockname()[1]
                key = secrets.token_urlsafe(24)
                self.url = f"http://127.0.0.1:{port}"
                self.headers = {"Authorization": f"Bearer {key}"}

                def argument(path: Path) -> str:
                    return os.path.relpath(path, binary.parent) if path.drive == binary.drive else str(path)

                device = os.getenv("LUMI_SCENE_DEVICE", "").strip()
                try:
                    self.process = await asyncio.create_subprocess_exec(
                        str(binary), "--model", argument(model), "--mmproj", argument(projector),
                        "--host", "127.0.0.1", "--port", str(port), "--api-key", key, "--alias", ALIAS,
                        "--parallel", "1", "--ctx-size", "4096",
                        "--n-gpu-layers", os.getenv("LUMI_SCENE_GPU_LAYERS", "99"),
                        *(["--device", device] if device else []), cwd=binary.parent,
                        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                        **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}),
                    )
                except OSError:
                    raise VlmError("로컬 장면 설명 모델(llama-server)을 실행하지 못했습니다.") from None
            deadline = asyncio.get_running_loop().time() + START_SECONDS
            while self.process.returncode is None and asyncio.get_running_loop().time() < deadline:
                try:
                    if (await client.get(self.url + "/health", timeout=1)).is_success:
                        return
                except httpx.RequestError:
                    pass
                await asyncio.sleep(0.2)
            raise VlmError("로컬 장면 설명 모델(llama-server)을 시작하지 못했습니다.")

    async def close(self) -> None:
        if self.process is not None and self.process.returncode is None:
            try:
                self.process.kill()
            except ProcessLookupError:
                pass
            await self.process.wait()

    # --- 요청 ---------------------------------------------------------------------------------------------

    async def _chat(self, system: str, text: str, images: list[bytes], *, max_tokens: int, json_mode: bool) -> str:
        parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
        parts += [{"type": "image_url",
                   "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")}}
                  for image in images]
        body: dict[str, Any] = {"model": ALIAS, "temperature": TEMPERATURE, "max_tokens": max_tokens, "stream": False,
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": parts}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        async with httpx.AsyncClient(timeout=self.timeout, trust_env=False, follow_redirects=False,
                                     transport=self.transport) as client:
            await self._ensure_server(client)
            try:
                response = await client.post(self.url + "/v1/chat/completions", headers=self.headers, json=body)
                response.raise_for_status()
                return str(response.json()["choices"][0]["message"]["content"])
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
                raise VlmError("로컬 장면 설명 모델이 응답하지 않았거나 형식이 올바르지 않습니다.") from None

    async def _json(self, system: str, context: dict[str, Any], images: list[bytes], max_tokens: int) -> Any:
        text = await self._chat(system, json.dumps(context, ensure_ascii=False), images, max_tokens=max_tokens,
                                json_mode=True)
        try:
            return json.loads(text)
        except ValueError:
            raise VlmError("로컬 장면 설명 모델이 JSON을 반환하지 않았습니다.") from None

    async def describe_scene(self, images: list[bytes], context: dict[str, Any]) -> SceneOutput:
        return await self._describe(images, context, SCENE_SYSTEM_PROMPT, SceneOutput)

    async def observe_pattern(self, images: list[bytes], context: dict[str, Any]) -> PatternSceneOutput:
        return await self._describe(images, context, OBSERVATION_SYSTEM_PROMPT, PatternSceneOutput)

    async def _describe(self, images, context, prompt, output):
        if not images:
            raise VlmError("장면 설명에 보낼 키프레임이 없습니다.")
        data = await self._json(prompt, context, images, SCENE_MAX_TOKENS)
        try:
            return output.model_validate(data, strict=True)
        except ValidationError:
            raise VlmError("로컬 장면 설명 모델이 형식에 맞는 장면 설명을 반환하지 않았습니다.") from None

    async def caption(self, image: bytes) -> str:
        text = await self._chat(CAPTION_PROMPT, '{"detected_risk_types": []}', [image],
                                max_tokens=CAPTION_MAX_TOKENS, json_mode=False)
        try:
            return clean_description(text)
        except ValueError:
            raise VlmError("로컬 장면 설명 모델이 완전한 1~30자 장면 설명을 반환하지 않았습니다.") from None

    async def write_lines(self, context: dict[str, Any]) -> SubtitleLines:
        data = await self._json(SUBTITLE_SYSTEM_PROMPT, context, [], SCENE_MAX_TOKENS)
        try:
            return SubtitleLines.model_validate(data, strict=True)
        except ValidationError:
            raise VlmError("로컬 장면 설명 모델이 형식에 맞는 자막 문장을 반환하지 않았습니다.") from None
