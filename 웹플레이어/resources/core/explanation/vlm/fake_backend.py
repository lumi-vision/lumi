"""테스트용 가짜 장면 설명 백엔드(vlm.backend: fake).

실제 AI 호출 실패를 대신하는 대체 문구가 아니다. 설정에서 fake를 명시했을 때와 단위 테스트에서만 쓴다.
받은 입력을 calls에 기록해 테스트가 프롬프트·이미지 전달을 확인할 수 있게 한다.
"""

from __future__ import annotations

from typing import Any

from .base import SceneOutput, SubtitleLines, VlmError


class FakeSceneDescriber:
    backend = "fake"

    def __init__(self, text: str = "[가짜 VLM] 장면 설명", low_info: bool = False, *,
                 captions: list[str] | None = None, scene_line: str | None = None, fail: bool = False,
                 model: str = "fake-vlm") -> None:
        self.model = model
        self.text = text
        self.low_info = low_info
        self.captions = list(captions or [])
        self.scene_line = scene_line or "[가짜 LLM] 구간 장면 문장"
        self.fail = fail
        self.calls: list[tuple[str, Any]] = []

    async def describe_scene(self, images: list[bytes], context: dict[str, Any]) -> SceneOutput:
        self.calls.append(("describe_scene", {"images": list(images), "context": context}))
        if self.fail:
            raise VlmError("가짜 VLM 실패")
        return SceneOutput(text=self.text, low_info=self.low_info)

    async def caption(self, image: bytes) -> str:
        self.calls.append(("caption", image))
        if self.fail:
            raise VlmError("가짜 VLM 실패")
        index = sum(name == "caption" for name, _ in self.calls) - 1
        return self.captions[index] if index < len(self.captions) else f"[가짜 캡션 {index + 1}]"

    async def write_lines(self, context: dict[str, Any]) -> SubtitleLines:
        self.calls.append(("write_lines", context))
        if self.fail:
            raise VlmError("가짜 VLM 실패")
        return SubtitleLines(scene_line=self.scene_line)
