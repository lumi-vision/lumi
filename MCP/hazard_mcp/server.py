"""LUMI player tools backed by the hamsungdo knowledge and retrieval pipeline."""

import os
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field, model_validator

from hazard_rag.chat import ALIASES, answer_question
from hazard_rag.knowledge import explain_types
from hazard_rag.pdf_rag import index_directory, prepare_pdf_runtime
from hazard_rag.reference_papers import answer_reference
from hazard_rag.rag_generator import DEFAULT_MODEL, OpenAIRagGenerator, RagGenerationError

mcp = FastMCP("LUMI 위험 분석")


class AnswerSource(BaseModel):
    title: str
    url: str
    page: int | None = Field(default=None, gt=0)
    printed_page: str | None = None
    section: str | None = None


class HazardAnswer(BaseModel):
    text: str
    mode: str
    topic: str | None
    sources: list[AnswerSource]


class PlaybackEvent(BaseModel):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    risk_types: list[str] = Field(min_length=1, max_length=20)
    scenes: list[str] = Field(default_factory=list, max_length=20)
    view: Literal["original", "result"]

    @model_validator(mode="after")
    def check_time_range(self):
        if self.end_ms <= self.start_ms:
            raise ValueError("재생 구간의 종료 시각이 시작 시각보다 커야 합니다.")
        return self


class LimitedGenerator:
    def __init__(self, generator, data_dir, limit):
        self.generator = generator
        self.db = data_dir / "hazard-chat-quota.sqlite3"
        self.limit = limit

    async def generate_chat(self, context):
        try:
            with closing(sqlite3.connect(self.db)) as conn, conn:
                conn.execute("CREATE TABLE IF NOT EXISTS quota (day TEXT PRIMARY KEY, requests INTEGER NOT NULL)")
                row = conn.execute(
                    """INSERT INTO quota VALUES (?, 1)
                       ON CONFLICT(day) DO UPDATE SET requests = requests + 1
                       WHERE requests < ? RETURNING requests""",
                    (date.today().isoformat(), self.limit),
                ).fetchone()
            if row is None:
                raise RagGenerationError("오늘의 챗봇 생성 한도에 도달했습니다.")
        except sqlite3.Error as exc:
            raise RagGenerationError("챗봇 생성 요청 한도를 확인할 수 없습니다.") from exc
        return await self.generator.generate_chat(context)


def configured_generator(data_dir):
    if not data_dir:
        return None
    try:
        env_file = os.getenv("LUMI_OPENAI_ENV_FILE", "").strip()
        api_key = (
            dotenv_values(Path(env_file).expanduser(), interpolate=False).get("OPENAI_API_KEY")
            if env_file else os.getenv("OPENAI_API_KEY")
        )
        limit = int(os.getenv("LUMI_HAZARD_CHAT_DAILY_REQUESTS", "30"))
        if not api_key or limit < 1:
            return None
        model = os.getenv("LUMI_OPENAI_MODEL", "").strip() or DEFAULT_MODEL
        generator = OpenAIRagGenerator(api_key.strip(), model)
    except (OSError, ValueError):
        return None
    return LimitedGenerator(generator, data_dir, limit)


@mcp.tool()
async def ask_hazard_question(
    question: str,
    event: PlaybackEvent | None = None,
    previous_topic: str | None = None,
    model_id: Literal["reference-apple", "reference-dc"] | None = None,
) -> HazardAnswer:
    """위험 유형과 현재 재생 구간의 검출 기록을 검색하고 출처를 반환합니다."""
    playback = event.model_dump() if event else None
    supported = [label for label in event.risk_types if label in ALIASES] if event else []
    compact_question = "".join(question.split())
    unknown_type = "동적공간패턴" in compact_question
    if not model_id and event is None and unknown_type:
        return HazardAnswer(text="동적 공간 패턴 설명은 가져온 근거 자료에 없어요.",
                            mode="clarify", topic=None, sources=[])
    directory = os.getenv("LUMI_HAZARD_CHAT_DATA_DIR")
    data_dir = Path(directory) if directory else None
    pdf_directory = index_directory(data_dir)
    if model_id:
        reply = await answer_reference(question, model_id=model_id, event=playback,
                                       previous_topic=previous_topic, directory=pdf_directory,
                                       generator=configured_generator(data_dir))
    elif event and not supported:
        reply = {"text": "", "mode": "event", "topic": None, "sources": []}
    else:
        reply = await answer_question(
            question, event={**playback, "risk_types": supported} if supported else None,
            previous_topic=previous_topic if event is None else None, pdf_directory=pdf_directory,
            generator=configured_generator(data_dir),
        )
    if event:
        view = "보정본" if event.view == "result" else "원본"
        header = f"{view} {event.start_ms / 1000:g}–{event.end_ms / 1000:g}초 · " + " / ".join(event.risk_types)
        lines = [header, *(f"저장된 장면 설명 · {scene}" for scene in event.scenes),
                 "이 구간의 판정 기록에는 시작·종료 시각과 위험 유형이 저장되어 있어요."]
        if not model_id and any(label not in ALIASES for label in event.risk_types):
            lines.append("일부 검출 유형의 설명은 가져온 근거 자료에 없어요." if supported
                         else "이 검출 유형의 설명은 가져온 근거 자료에 없어요.")
        if reply["text"] and reply["mode"] != "clarify":
            lines.extend(("", reply["text"]))
        reply["text"] = "\n".join(lines)
        reply["mode"] = "event" if reply["mode"] == "clarify" else reply["mode"]
    return HazardAnswer.model_validate(reply)


@mcp.tool()
def get_hazard_type_explanations(risk_types: list[str] | None = None) -> dict[str, Any]:
    """JSON 지식그래프에서 위험 유형의 일반 설명과 출처를 조회합니다."""
    return explain_types(risk_types)


if __name__ == "__main__":
    directory = os.getenv("LUMI_HAZARD_CHAT_DATA_DIR")
    prepare_pdf_runtime(index_directory(Path(directory) if directory else None))
    mcp.run(transport="stdio")
