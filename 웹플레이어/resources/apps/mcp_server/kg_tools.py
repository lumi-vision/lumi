"""공개 지식그래프 Tool(명세 13 K-6, 12 §2.2): kg_trace · kg_compare_versions · kg_get_sources.

내부 `/mcp`와 공개 `/mcp/public`에 같은 Tool로 등록한다. 지식그래프 고정 질의만 부르고(원시 Cypher 없음) 읽기만 한다.
백엔드는 LUMI_KG_BACKEND(json 기본, neo4j 선택)이고 두 백엔드는 같은 결과를 낸다.

- 결과에는 출처 유형(provenance: standard_as_is·standard_interpreted·lumi_design)과 근거 카드의 역할(role)이 그대로 있다.
- kg_trace의 risk_reasons: 그 유형의 위험 이유 중 확정 근거 카드가 있는 것만(카드가 0장인 이유는 내지 않는다).
- 근거 구절은 위치 정보(문서, PDF 쪽·인쇄 쪽, 절, 짧은 시작 문구)만 있다. 원문은 돌려주지 않는다.
- 공개 응답 규칙(명세 12 P5): decision_authority·engine_version·notice를 붙인다. 지식그래프는 판정을 바꾸지 않는다.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from knowledge.graph.graph import KGBackendError, KGQueryError, KnowledgeGraph, load_knowledge_graph
from apps.mcp_server.public import DESCRIPTION_RULE, RULE_ENGINES, public_result

KG_TOOLS = ("kg_trace", "kg_compare_versions", "kg_get_sources")
KG_ERRORS = (KGQueryError, KGBackendError)


def kg_trace_result(kg: KnowledgeGraph, hazard_type: str, engine: str) -> dict[str, Any]:
    trace = kg.kg_trace(hazard_type, engine)
    reasons = [reason for reason in kg.kg_risk_reasons(hazard_type) if reason["claims"]]
    return public_result({**trace, "risk_reasons": reasons}, authority=engine,
                         engine_version=versioned(kg, engine))


def kg_compare_result(kg: KnowledgeGraph, hazard_type: str, a: str, b: str) -> dict[str, Any]:
    compared = kg.kg_compare_versions(hazard_type, a, b)
    return public_result(compared, authority=RULE_ENGINES,
                         engine_version={name: versioned(kg, name) for name in (a, b)})


def kg_sources_result(kg: KnowledgeGraph, item_id: str) -> dict[str, Any]:
    return public_result(kg.kg_get_sources(item_id), authority=RULE_ENGINES, engine_version=None)


def versioned(kg: KnowledgeGraph, engine: str) -> str:
    """지식그래프에 기록된 엔진 버전(이름@기준 커밋)."""
    for item in kg.engines():
        if item["name"] == engine:
            return f"{engine}@{item['commit']}" if item.get("commit") else engine
    raise KGQueryError(f"지식그래프에 없는 엔진 버전입니다: {engine}")


def register_kg_tools(server: MCPServer, graph: Callable[[], KnowledgeGraph] = load_knowledge_graph) -> None:
    async def run(function, *args) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(lambda: function(graph(), *args))
        except KG_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(description="위험 유형이 그 엔진 버전(lumi-1.0·lumi-1.1)에서 어떤 규칙·기준·파라미터(값·출처 유형 provenance)·근거 카드"
                             "(역할 role)·문헌 위치·가정으로 판정되는지 따라갑니다. risk_reasons는 확정 근거 카드가 있는 위험 이유입니다. "
                             "고정 질의·읽기 전용." + DESCRIPTION_RULE)
    async def kg_trace(hazard_type: str, engine: str) -> dict[str, Any]:
        return await run(kg_trace_result, hazard_type, engine)

    @server.tool(description="두 엔진 버전의 기준별 파라미터 값 차이와 한쪽 버전에만 있는 위험 유형. 고정 질의·읽기 전용."
                             + DESCRIPTION_RULE)
    async def kg_compare_versions(hazard_type: str, a: str, b: str) -> dict[str, Any]:
        return await run(kg_compare_result, hazard_type, a, b)

    @server.tool(description="기준·규칙·근거 카드 ID의 출처: 근거 카드, 문서, PDF 쪽·인쇄 쪽, 절, 짧은 시작 문구, DOI·공식 URL. "
                             "원문은 돌려주지 않습니다. 고정 질의·읽기 전용." + DESCRIPTION_RULE)
    async def kg_get_sources(item_id: str) -> dict[str, Any]:
        return await run(kg_sources_result, item_id)
