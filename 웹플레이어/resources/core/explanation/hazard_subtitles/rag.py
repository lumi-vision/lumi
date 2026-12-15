"""Retrieve approved definitions, generate from them, and persist auditable RAG traces."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import threading
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from shared.schemas import HazardTypeExplanation
from knowledge.graph.graph import KGBackendError
from knowledge.graph.hazard_knowledge import HazardTypeNode, load_graph
from .gemini import CaptionError
from .rag_generator import RAG_PROMPT_VERSION, RagGenerationError, build_request, validate_generation


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


class HazardRag:
    def __init__(self, data_dir: Path, model: str, consume_request: Callable[[], None],
                 generator: Any = None, configuration_message: str | None = None,
                 graph_loader=load_graph) -> None:
        self.model = model
        self.generator = generator
        self.configuration_message = configuration_message
        self.consume_request = consume_request
        self.graph_loader = graph_loader
        self.trace_dir = data_dir / "rag_traces"
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(data_dir / "rag.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("CREATE TABLE IF NOT EXISTS generations (cache_key TEXT PRIMARY KEY, trace_id TEXT, status TEXT, trace_json TEXT)")
        self.db.commit()
        self.lock = threading.RLock()
        self.generation_lock = asyncio.Lock()
        for row in self.db.execute("SELECT cache_key, trace_json FROM generations WHERE status='pending'").fetchall():
            trace = json.loads(row["trace_json"])
            trace.update(status="interrupted", error="서버가 재시작되어 RAG 생성 결과를 확인하지 못했습니다. 명시적으로 다시 시도하세요.")
            self._save(row["cache_key"], trace)

    def _retrieve(self, risk_types: list[str] | None) -> tuple[dict, dict[str, dict]]:
        if risk_types is not None and len(risk_types) > 100:
            raise ValueError("한 번에 조회할 위험 유형은 최대 100개입니다.")
        requested = list(dict.fromkeys(unicodedata.normalize("NFC", name).strip() or "(빈 유형)" for name in (risk_types or [])))
        try:
            graph = self.graph_loader()
        except (KGBackendError, OSError, ValueError):
            return {"scope": "type_meaning", "knowledge_version": None, "explanations": [
                HazardTypeExplanation(risk_type=name, description="위험 유형 설명 자료를 불러오지 못했습니다.",
                                      found=False, generation_status="unavailable").model_dump()
                for name in requested]}, {}
        if risk_types is None:
            requested = [node.name for node in graph.nodes if isinstance(node, HazardTypeNode)]
        retrieved = {"scope": "type_meaning", "knowledge_version": graph.knowledge_version,
                     "explanations": [graph.lookup(name).model_dump() for name in requested]}
        contexts = {}
        if retrieved["knowledge_version"] is not None:
            for item in retrieved["explanations"]:
                if not item["found"]:
                    continue
                definition_id = next(edge.target for edge in graph.edges
                                     if edge.source == item["type_id"] and edge.relation == "HAS_DEFINITION")
                contexts[item["risk_type"]] = {
                    "scope": "type_meaning", "knowledge_version": retrieved["knowledge_version"],
                    "risk_type": item["risk_type"], "type_id": item["type_id"],
                    "definition_id": definition_id, "definition_text": item["description"],
                    "sources": item["sources"],
                }
        return retrieved, contexts

    def _key(self, context: dict) -> str:
        return hashlib.sha256(_json({"context": context, "model": self.model,
                                     "prompt_version": RAG_PROMPT_VERSION}).encode()).hexdigest()

    def _record(self, key: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT trace_json FROM generations WHERE cache_key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def needs_generation(self, risk_types: list[str], retry_failed: bool = False) -> bool:
        if self.generator is None or self.configuration_message:
            return False
        _, contexts = self._retrieve(risk_types)
        for context in contexts.values():
            saved = self._record(self._key(context))
            if saved is None or (retry_failed and saved["status"] != "generated"):
                return True
        return False

    def read(self, risk_types: list[str] | None) -> dict:
        retrieved, contexts = self._retrieve(risk_types)
        output = []
        for item in retrieved["explanations"]:
            item = {**item, "knowledge_version": retrieved["knowledge_version"]}
            context = contexts.get(item["risk_type"])
            if context is not None:
                item["retrieved_definition"] = context["definition_text"]
                record = self._record(self._key(context))
                if record and record["status"] == "generated":
                    try:
                        answer = validate_generation(record["output"], context)
                    except ValueError:
                        item["generation_status"] = "failed"
                    else:
                        item.update(description=answer["explanation"], generation_status="generated",
                                    generation_model=self.model, trace_id=record["trace_id"], cache_hit=True,
                                    sources=[source for source in context["sources"] if source["id"] in answer["source_ids"]])
                elif record:
                    item.update(generation_status="failed", generation_model=self.model, trace_id=record["trace_id"])
                elif self.generator is None or self.configuration_message:
                    item["generation_status"] = "unavailable"
            output.append(HazardTypeExplanation.model_validate(item).model_dump())
        return {"scope": "type_meaning", "knowledge_version": retrieved["knowledge_version"], "explanations": output}

    async def generate(self, risk_types: list[str] | None, retry_failed: bool = False) -> dict:
        # Serialization prevents repeated calls when concurrent video jobs request the same type.
        fresh_traces = set()
        async with self.generation_lock:
            _, contexts = self._retrieve(risk_types)
            if self.generator is None or self.configuration_message:
                return self.read(risk_types)
            for context in contexts.values():
                key = self._key(context)
                existing = self._record(key)
                if existing is not None and (existing["status"] == "generated" or not retry_failed):
                    continue
                trace = {
                    "trace_id": uuid.uuid4().hex, "cache_key": key, "status": "pending",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "model": self.model, "prompt_version": RAG_PROMPT_VERSION,
                    "scope": "type_meaning", "retrieval_method": "hazard_type_graph_traversal",
                    "retrieval": context, "request": build_request(context, self.model),
                    "validation": "not_run", "output": None, "error": None,
                }
                try:
                    self._save(key, trace)
                    self.consume_request()
                    answer = await self.generator.generate(context)
                    trace.update(status="generated", output=validate_generation(answer, context),
                                 validation="schema_type_and_citations_checked")
                    fresh_traces.add(trace["trace_id"])
                except asyncio.CancelledError:
                    trace.update(status="cancelled", error="RAG 설명 생성이 취소되었습니다.")
                    self._save(key, trace)
                    raise
                except Exception as exc:
                    message = str(exc) if isinstance(exc, (RagGenerationError, CaptionError)) else "RAG 설명 생성에 실패했습니다. 자동으로 재시도하지 않습니다."
                    trace.update(status="failed", error=message)
                self._save(key, trace)
        response = self.read(risk_types)
        for item in response["explanations"]:
            if item["trace_id"] in fresh_traces:
                item["cache_hit"] = False
        return response

    def _save(self, key: str, trace: dict) -> None:
        content = _json(trace)
        # A trace contains only public retrieved text and model output, never keys or video paths.
        target = self.trace_dir / f"{trace['trace_id']}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(target)
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO generations VALUES (?, ?, ?, ?)",
                            (key, trace["trace_id"], trace["status"], content))

    def trace(self, trace_id: str) -> dict:
        if len(trace_id) != 32 or any(character not in "0123456789abcdef" for character in trace_id):
            raise ValueError("유효한 RAG 기록 ID가 필요합니다.")
        path = self.trace_dir / f"{trace_id}.json"
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("RAG 검색·생성 기록을 찾을 수 없습니다.") from exc
        return result

    def close(self) -> None:
        self.db.close()
