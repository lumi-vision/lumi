"""Deterministic HazardType -> Definition -> Source traversal of a local JSON graph.

Definitions explain type names only. They never assert why a video interval was
classified, alter detector output, or call a model/embedding service.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import Field, ValidationError, field_validator, model_validator

from .paths import PROJECT_ROOT
from .schemas import Contract, HazardKnowledgeSource, HazardTypeExplanation

DEFAULT_GRAPH_PATH = PROJECT_ROOT / "config" / "hazard_knowledge.json"


class HazardTypeNode(Contract):
    id: str = Field(min_length=1)
    kind: Literal["HazardType"]
    name: str = Field(min_length=1)


class DefinitionNode(Contract):
    id: str = Field(min_length=1)
    kind: Literal["Definition"]
    text: str = Field(min_length=1)


class SourceNode(HazardKnowledgeSource):
    kind: Literal["Source"]

    @field_validator("url")
    @classmethod
    def valid_source_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Knowledge source links must use HTTPS")
        return value


Node = Annotated[HazardTypeNode | DefinitionNode | SourceNode, Field(discriminator="kind")]


class Edge(Contract):
    source: str
    relation: Literal["HAS_DEFINITION", "SUPPORTED_BY"]
    target: str


class KnowledgeGraph(Contract):
    schema_version: Literal[1]
    knowledge_version: str = Field(min_length=1)
    scope: Literal["type_meaning"]
    nodes: list[Node]
    edges: list[Edge]

    @model_validator(mode="after")
    def validate_connections(self):
        nodes = {node.id: node for node in self.nodes}
        if len(nodes) != len(self.nodes):
            raise ValueError("Graph node IDs must be unique")
        names = [node.name for node in self.nodes if isinstance(node, HazardTypeNode)]
        if len(set(names)) != len(names):
            raise ValueError("Hazard type names must be unique")
        seen = set()
        for edge in self.edges:
            key = (edge.source, edge.relation, edge.target)
            if key in seen or edge.source not in nodes or edge.target not in nodes:
                raise ValueError("Graph has duplicate edges or missing nodes")
            seen.add(key)
            expected = ((HazardTypeNode, DefinitionNode) if edge.relation == "HAS_DEFINITION"
                        else (DefinitionNode, SourceNode))
            if not isinstance(nodes[edge.source], expected[0]) or not isinstance(nodes[edge.target], expected[1]):
                raise ValueError("Graph edge types/directions are invalid")
        for node in self.nodes:
            if isinstance(node, HazardTypeNode):
                if sum(e.source == node.id and e.relation == "HAS_DEFINITION" for e in self.edges) != 1:
                    raise ValueError("Each hazard type needs one definition")
            elif isinstance(node, DefinitionNode):
                if not any(e.source == node.id and e.relation == "SUPPORTED_BY" for e in self.edges):
                    raise ValueError("Every definition needs a source")
        return self

    def lookup(self, risk_type: str) -> HazardTypeExplanation:
        name = unicodedata.normalize("NFC", risk_type).strip()
        node = next((node for node in self.nodes if isinstance(node, HazardTypeNode) and node.name == name), None)
        if node is None:
            return HazardTypeExplanation(risk_type=name or "(빈 유형)", description="등록된 설명이 없습니다.", found=False,
                                         generation_status="not_found")
        index = {entry.id: entry for entry in self.nodes}
        definition_id = next(e.target for e in self.edges if e.source == node.id and e.relation == "HAS_DEFINITION")
        definition = index[definition_id]
        sources = [HazardKnowledgeSource.model_validate(index[e.target].model_dump(exclude={"kind"}))
                   for e in self.edges if e.source == definition_id and e.relation == "SUPPORTED_BY"]
        return HazardTypeExplanation(risk_type=name, type_id=node.id, description=definition.text,
                                     found=True, sources=sources)


def load_graph(path: Path = DEFAULT_GRAPH_PATH) -> KnowledgeGraph:
    return KnowledgeGraph.model_validate_json(path.read_text(encoding="utf-8-sig"))


def explain_types(risk_types: list[str] | None = None, *, path: Path = DEFAULT_GRAPH_PATH) -> dict:
    """Reload local definitions even for cached analysis; failure never breaks captions."""
    if risk_types is not None and len(risk_types) > 100:
        raise ValueError("한 번에 조회할 위험 유형은 최대 100개입니다.")
    requested = list(dict.fromkeys(unicodedata.normalize("NFC", name).strip() or "(빈 유형)" for name in (risk_types or [])))
    try:
        graph = load_graph(path)
    except (OSError, UnicodeError, ValueError, ValidationError):
        return {"scope": "type_meaning", "knowledge_version": None,
                "explanations": [HazardTypeExplanation(
                    risk_type=name, description="위험 유형 설명 자료를 불러오지 못했습니다.", found=False,
                    generation_status="unavailable",
                ).model_dump() for name in requested]}
    if risk_types is None:
        requested = [node.name for node in graph.nodes if isinstance(node, HazardTypeNode)]
    return {"scope": graph.scope, "knowledge_version": graph.knowledge_version,
            "explanations": [graph.lookup(name).model_dump() for name in requested]}
