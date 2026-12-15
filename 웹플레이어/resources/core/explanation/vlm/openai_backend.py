"""OpenAI 장면 설명 백엔드(vlm.backend: openai, M7 기본값). Responses API, 기본 모델 gpt-4.1-mini.

프롬프트·응답 형식은 Gemini 백엔드와 같다(base.py의 SCENE_SYSTEM_PROMPT·SUBTITLE_SYSTEM_PROMPT, 캡션은 기존
GeminiCaptioner 프롬프트). 같은 SceneDescriber 계약이라 파이프라인·에이전트·질의응답 코드는 바뀌지 않는다.
- 장면 설명: 키프레임 JPEG(최대 vlm.max_keyframes장, 긴 변 vlm.image_max_side px)와 맥락 JSON을 한 번에 보낸다.
- 앞뒤 장면 캡션: 장면당 1장.
- 자막 문장(scene_line): 텍스트 근거만 보낸다. 이미지·warning_line은 보내지 않는다(warning_line은 템플릿).
- 요청마다 before_request(일일 한도 차감)를 먼저 부른다. 한도를 넘으면 OpenAI에 요청하지 않는다.
- 응답이 형식에 맞지 않으면(필드 추가·누락, 너무 긴 문장, 거절 등) 고치지 않고 실패로 올린다.
"""

from __future__ import annotations

from typing import Any, Callable

from pydantic import ValidationError

from core.explanation.hazard_subtitles.contracts import clean_description
from core.explanation.hazard_subtitles.gemini import SYSTEM_PROMPT as CAPTION_PROMPT
from core.explanation.hazard_subtitles.openai_client import OpenAIError, OpenAIResponses
from knowledge.graph.features import VISUAL_FEATURE_IDS

from .base import (
    OBSERVATION_SYSTEM_PROMPT, SCENE_SYSTEM_PROMPT, SUBTITLE_SYSTEM_PROMPT,
    PatternSceneOutput, SceneOutput, SubtitleLines, VlmError,
)

TEMPERATURE = 0.1                       # Gemini 백엔드와 같은 생성 설정
SCENE_MAX_OUTPUT_TOKENS = 256
CAPTION_MAX_OUTPUT_TOKENS = 128
SCENE_SCHEMA = {"type": "object", "additionalProperties": False,
                "properties": {"text": {"type": "string"}, "low_info": {"type": "boolean"}},
                "required": ["text", "low_info"]}
OBSERVATION_SCHEMA = {**SCENE_SCHEMA, "properties": {
    **SCENE_SCHEMA["properties"], "confirmed_feature_ids": {
        "type": ["array", "null"], "items": {"type": "string", "enum": list(VISUAL_FEATURE_IDS)},
    },
}, "required": [*SCENE_SCHEMA["required"], "confirmed_feature_ids"]}
SUBTITLE_SCHEMA = {"type": "object", "additionalProperties": False,
                   "properties": {"scene_line": {"type": "string"}}, "required": ["scene_line"]}


class OpenAISceneDescriber:
    backend = "openai"

    def __init__(self, client: OpenAIResponses, *, before_request: Callable[[], None] | None = None,
                 image_detail: str = "low") -> None:
        self.client = client
        self.model = client.model
        self.image_detail = image_detail
        self._before_request = before_request

    def __repr__(self) -> str:
        return f"OpenAISceneDescriber(model={self.model!r})"

    def _consume(self) -> None:
        if self._before_request is not None:
            try:
                self._before_request()
            except OpenAIError as exc:
                raise VlmError(str(exc)) from None

    async def describe_scene(self, images: list[bytes], context: dict[str, Any]) -> SceneOutput:
        return await self._describe(
            images, context, SCENE_SYSTEM_PROMPT, SCENE_SCHEMA, SceneOutput, schema_name="scene_description"
        )

    async def observe_pattern(self, images: list[bytes], context: dict[str, Any]) -> PatternSceneOutput:
        return await self._describe(
            images, context, OBSERVATION_SYSTEM_PROMPT, OBSERVATION_SCHEMA, PatternSceneOutput,
            schema_name="pattern_observation",
        )

    async def _describe(self, images, context, prompt, schema, output, *, schema_name: str = "scene_description"):
        if not images:
            raise VlmError("장면 설명에 보낼 키프레임이 없습니다.")
        self._consume()
        try:
            data = await self.client.complete_json(
                prompt, context, schema=schema, schema_name=schema_name,
                max_output_tokens=SCENE_MAX_OUTPUT_TOKENS, temperature=TEMPERATURE, images=images,
                image_detail=self.image_detail)
            return output.model_validate(data, strict=True)
        except OpenAIError as exc:
            raise VlmError(str(exc)) from None
        except ValidationError:
            raise VlmError("OpenAI가 형식에 맞는 장면 설명을 반환하지 않았습니다.") from None

    async def caption(self, image: bytes) -> str:
        self._consume()
        try:
            text = await self.client.complete(
                CAPTION_PROMPT, '{"detected_risk_types": []}', max_output_tokens=CAPTION_MAX_OUTPUT_TOKENS,
                temperature=TEMPERATURE, images=[image], image_detail=self.image_detail)
            return clean_description(text)
        except OpenAIError as exc:
            raise VlmError(str(exc)) from None
        except ValueError:
            raise VlmError("OpenAI가 완전한 1~30자 장면 설명을 반환하지 않았습니다.") from None

    async def write_lines(self, context: dict[str, Any]) -> SubtitleLines:
        self._consume()
        try:
            data = await self.client.complete_json(
                SUBTITLE_SYSTEM_PROMPT, context, schema=SUBTITLE_SCHEMA, schema_name="skip_subtitle",
                max_output_tokens=SCENE_MAX_OUTPUT_TOKENS, temperature=TEMPERATURE)
            return SubtitleLines.model_validate(data, strict=True)
        except OpenAIError as exc:
            raise VlmError(str(exc)) from None
        except ValidationError:
            raise VlmError("OpenAI가 형식에 맞는 자막 문장을 반환하지 않았습니다.") from None
