"""Gemini 장면 설명 백엔드.

기존 GeminiCaptioner를 재사용한다: 키·모델 검증과 앞뒤 장면의 한 줄(30자) 캡션.
여러 키프레임을 한 번에 보내는 장면 설명과 자막 문장(scene_line) 요청만
같은 REST 계약·오류 처리 방식으로 따로 만든다.
- 외부로는 선택된 JPEG와 맥락 텍스트만 보낸다. 자동 재시도·유료 대체·모델 전환을 하지 않는다.
- before_request(예: 기존 서비스의 일일 요청 한도 차감)를 요청마다 먼저 호출한다.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Callable

import httpx2 as httpx
from pydantic import ValidationError

from core.explanation.hazard_subtitles.contracts import Contract
from core.explanation.hazard_subtitles.gemini import CaptionError, GeminiCaptioner
from knowledge.graph.features import VISUAL_FEATURE_IDS

from .base import (
    OBSERVATION_SYSTEM_PROMPT, SCENE_SYSTEM_PROMPT, SUBTITLE_SYSTEM_PROMPT,
    PatternSceneOutput, SceneOutput, SubtitleLines, VlmError,
)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RESPONSE_SCHEMA = {"type": "OBJECT", "properties": {"text": {"type": "STRING"}, "low_info": {"type": "BOOLEAN"}},
                   "required": ["text", "low_info"]}
OBSERVATION_SCHEMA = {**RESPONSE_SCHEMA, "properties": {
    **RESPONSE_SCHEMA["properties"],
    "confirmed_feature_ids": {"type": "ARRAY", "nullable": True,
                              "items": {"type": "STRING", "enum": list(VISUAL_FEATURE_IDS)}},
}, "required": [*RESPONSE_SCHEMA["required"], "confirmed_feature_ids"]}
SUBTITLE_SCHEMA = {"type": "OBJECT", "properties": {"scene_line": {"type": "STRING"}}, "required": ["scene_line"]}


class GeminiSceneDescriber:
    backend = "gemini"

    def __init__(self, api_key: str, model: str, *, before_request: Callable[[], None] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        try:
            self._captioner = GeminiCaptioner(api_key, model, transport)
        except CaptionError as exc:
            raise VlmError(str(exc)) from exc
        self.model = model
        self._api_key = api_key
        self._transport = transport
        self._before_request = before_request

    def _consume(self) -> None:
        if self._before_request is not None:
            try:
                self._before_request()
            except CaptionError as exc:
                raise VlmError(str(exc)) from exc

    async def caption(self, image: bytes) -> str:
        self._consume()
        try:
            return await self._captioner.describe(image, [])
        except CaptionError as exc:
            raise VlmError(str(exc)) from exc

    async def describe_scene(self, images: list[bytes], context: dict[str, Any]) -> SceneOutput:
        return await self._describe(images, context, SCENE_SYSTEM_PROMPT, RESPONSE_SCHEMA, SceneOutput)

    async def observe_pattern(self, images: list[bytes], context: dict[str, Any]) -> PatternSceneOutput:
        return await self._describe(images, context, OBSERVATION_SYSTEM_PROMPT, OBSERVATION_SCHEMA, PatternSceneOutput)

    async def _describe(self, images, context, prompt, schema, output):
        if not images:
            raise VlmError("장면 설명에 보낼 키프레임이 없습니다.")
        parts = [{"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(image).decode("ascii")}}
                 for image in images]
        return await self._generate(prompt, context, parts, schema, output,
                                    "Gemini가 형식에 맞는 장면 설명을 반환하지 않았습니다.")

    async def write_lines(self, context: dict[str, Any]) -> SubtitleLines:
        return await self._generate(SUBTITLE_SYSTEM_PROMPT, context, [], SUBTITLE_SCHEMA, SubtitleLines,
                                    "Gemini가 형식에 맞는 자막 문장을 반환하지 않았습니다.")

    async def _generate(self, system_prompt: str, context: dict[str, Any], image_parts: list[dict],
                        schema: dict, output: type[Contract], format_error: str):
        self._consume()
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(context, ensure_ascii=False)}, *image_parts]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 256,
                                 "responseMimeType": "application/json", "responseSchema": schema,
                                 "thinkingConfig": {"thinkingBudget": 0}},
        }
        if self.model == "gemini-3.5-flash-lite":
            body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "minimal"}
        try:
            async with httpx.AsyncClient(timeout=60, transport=self._transport, follow_redirects=False) as client:
                response = await client.post(GEMINI_URL.format(model=self.model),
                                             headers={"x-goog-api-key": self._api_key}, json=body)
        except httpx.RequestError as exc:
            raise VlmError("Gemini 연결 실패 또는 응답 시간 초과입니다.") from exc
        if response.status_code == 429:
            raise VlmError("Gemini 사용 한도에 도달했습니다. 자동 재시도하지 않습니다.")
        if response.status_code != 200:
            raise VlmError(f"Gemini 요청 실패 (HTTP {response.status_code}). 키·모델·권한을 확인하세요.")
        try:
            candidate = response.json()["candidates"][0]
            if candidate.get("finishReason") != "STOP":
                raise ValueError("Incomplete or blocked response")
            text = "".join(part.get("text", "") for part in candidate["content"]["parts"] if not part.get("thought"))
            return output.model_validate(json.loads(text))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, ValidationError) as exc:
            raise VlmError(format_error) from exc
