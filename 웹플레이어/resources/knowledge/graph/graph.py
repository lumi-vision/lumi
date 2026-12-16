"""지식그래프 조회 인터페이스와 메모리 그래프. 서버는 Neo4j, DB 설정이 없는 데스크톱 플레이어는 번들 그래프를 사용한다.

조회는 이 인터페이스의 고정 질의 3개와 엔진·유형 조회만 쓴다. 원시 Cypher·임의 질의는 받지 않는다.
오프라인 빌드와 테스트는 이미 읽은 노드와 관계를 메모리 그래프로 전달할 수 있다.

결과는 JSON으로 바로 내보낼 수 있는 dict·list·str·숫자만 담고, 순서도 정해져 있다(백엔드끼리 비교할 수 있게).
"""

from __future__ import annotations

import re
import json
import os
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path

from shared.config import PROJECT_ROOT

SNAPSHOT_FILE = "knowledge/sources/kg_snapshot.json"
# 사용자에게 보이는 문장에 쓰지 않는 내부 이름: 엔진 내부 변수(I_LF 등)·집합 연산 기호·규칙 ID(O01 등).
# 규칙 ID는 참고 자료 목록(출처 제목)에만 쓴다. 매핑의 쉬운 말 설명(summary·caveat)과 챗봇 답변을 이것으로 검사한다.
# 종류별로 나눠 두고(거부·입력 정리 로그에 종류만 남긴다) 하나로 묶어 검사한다.
INTERNAL_KINDS = (
    ("내부 변수(I_…)", re.compile(r"(?<![A-Za-z0-9])I_[A-Z]{2,3}(?![A-Za-z0-9])")),
    ("집합 기호(∩·∪)", re.compile(r"[∩∪]")),
    ("논리 연산 이름(AND)", re.compile(r"(?<![A-Za-z])AND(?![A-Za-z])")),
    ("규칙 ID(O00)", re.compile(r"(?<![A-Za-z0-9-])O\d{2}(?![0-9])")),
)
INTERNAL_TERMS = re.compile("|".join(pattern.pattern for _, pattern in INTERNAL_KINDS))
RULE_ID = INTERNAL_KINDS[-1][1]


def internal_kinds(text: str | None) -> list[str]:
    """문장에 든 내부 이름의 종류(본문은 돌려주지 않는다)."""
    return [name for name, pattern in INTERNAL_KINDS if pattern.search(text or "")]


BACKEND_ENV = "LUMI_KG_BACKEND"


class KGQueryError(ValueError):
    """알 수 없는 유형·엔진·ID처럼 조회할 수 없는 입력."""


class KGBackendError(RuntimeError):
    """백엔드를 쓸 수 없다(설정 오류, 아직 없는 백엔드 등)."""


class KGDataError(KGBackendError):
    """조회에는 성공했지만 승인된 지식이나 이관 정보가 빠졌다."""


class KnowledgeGraph(ABC):
    """지식그래프 조회. 백엔드마다 이 메서드를 같은 결과로 구현한다."""

    @abstractmethod
    def engines(self) -> list[dict]:
        """엔진 버전 [{name, label, commit, aliases, hazard_types}] (이름 순)."""

    @abstractmethod
    def kg_trace(self, hazard_type: str, engine: str) -> dict:
        """유형 → 규칙 → 기준 → 그 버전의 파라미터 → 근거 카드(역할)·구절 → 가정.

        display는 그 버전에서 사용자에게 보이는 이름(hazard_display.json 순서, 표에 없으면 유형 이름 그대로).
        metrics는 기준이 비교하는 엔진 측정 열 {이름: 설명}. 그 버전이 검사하지 않는 유형이면 rules가 비어 있다.
        """

    @abstractmethod
    def kg_compare_versions(self, hazard_type: str, a: str, b: str) -> dict:
        """기준별 파라미터 값 차이와 한쪽 버전에만 있는 유형."""

    @abstractmethod
    def kg_get_sources(self, item_id: str) -> dict:
        """기준·규칙·근거 카드 ID → 근거 카드, 문서, PDF 쪽·인쇄 쪽, 절, 짧은 시작 문구, DOI·공식 URL."""

    @abstractmethod
    def kg_risk_reasons(self, hazard_type: str) -> list[dict]:
        """유형 → 위험 이유 [{id, text, common, claims}] (등록 순서). claims는 역할(근거·참고·대조·해석 주의)이 붙은 근거 카드.

        common은 모든 유형에 공통인 이유(RR-COMMON-번호)이고 유형별 이유보다 먼저 온다.

        사용자가 원문으로 확인해 매핑에 넣은 이유만 있다. 없으면 빈 목록이다(챗봇은 이유를 지어내지 않는다).
        """

    # --- 인터페이스 위의 공통 도우미(백엔드와 상관없음) -------------------------------------------------------

    def _answer_view(self, labels=None):
        """한 답변에서 여러 번 참조할 기준·역할·출처에 동일한 그래프를 쓴다."""
        return self

    def engine_hazard_types(self, engine: str) -> list[str]:
        """엔진 버전이 검사하는 위험 유형(엔진 config.py의 LABEL_* 순서). 목록을 코드에 두지 않는다."""
        for item in self.engines():
            if item["name"] == engine:
                return list(item["hazard_types"])
        raise KGQueryError(f"지식그래프에 없는 엔진 버전입니다: {engine}")

    def resolve_engine(self, model_name: str, version: str | None = None) -> str | None:
        """구간 기록의 모델 이름 → 엔진 버전 이름. 별칭(루트 A1 내장 엔진)은 같은 커밋일 때만. 모르면 None."""
        for item in self.engines():
            if model_name == item["name"]:
                return item["name"]
            if model_name in item["aliases"] and version and item["commit"] and version == item["commit"]:
                return item["name"]
        return None


# --------------------------------------------------------------------------------------------------------------

class MemoryGraph(KnowledgeGraph):
    """DB 질의 결과 또는 오프라인 검증 데이터를 메모리에서 순회한다."""

    def __init__(self, snapshot: dict) -> None:
        self.nodes = {node["id"]: node for node in snapshot["nodes"]}
        self.out: dict[tuple[str, str], list[dict]] = {}
        self.into: dict[tuple[str, str], list[dict]] = {}
        for edge in snapshot["edges"]:
            self.out.setdefault((edge["type"], edge["source"]), []).append(edge)
            self.into.setdefault((edge["type"], edge["target"]), []).append(edge)
        self.hazards = {node["props"]["label"]: node_id for node_id, node in self.nodes.items()
                        if node["label"] == "HazardType"}

    def definitions(self):
        from .hazard_knowledge import project_definitions
        return project_definitions(self)

    def research(self):
        from .research_graph import project_research
        return project_research(self)

    # --- 내부 조회 ---------------------------------------------------------------------------------------------

    def _props(self, node_id: str) -> dict:
        return self.nodes[node_id]["props"]

    def _targets(self, kind: str, source: str) -> list[tuple[str, dict]]:
        return [(edge["target"], edge["props"]) for edge in self.out.get((kind, source), [])]

    def _sources(self, kind: str, target: str) -> list[tuple[str, dict]]:
        return [(edge["source"], edge["props"]) for edge in self.into.get((kind, target), [])]

    def _hazard(self, hazard_type: str) -> str:
        if hazard_type not in self.hazards:
            raise KGQueryError(f"지식그래프에 없는 위험 유형입니다: {hazard_type}")
        return self.hazards[hazard_type]

    def _engine(self, engine: str) -> str:
        node_id = f"engine:{engine}"
        if node_id not in self.nodes or self.nodes[node_id]["label"] != "EngineVersion":
            raise KGQueryError(f"지식그래프에 없는 엔진 버전입니다: {engine}")
        return node_id

    def _checked(self, engine_id: str) -> list[str]:
        checks = sorted((edge.get("order", 0), self._props(target)["label"])
                        for target, edge in self._targets("CHECKS", engine_id))
        return [label for _, label in checks]

    def _passage(self, passage_id: str) -> dict:
        props = self._props(passage_id)
        documents = self._targets("IN", passage_id)
        if len(documents) != 1:
            raise KGDataError(f"인용 구절의 문서 연결이 올바르지 않습니다: {passage_id}")
        document_id = documents[0][0]
        document = self._props(document_id)
        return {"document": props["document"], "document_title": document.get("title"), "url": document.get("url"),
                "pdf_page": props["pdf_page"], "printed_page": props["printed_page"],
                "section": props.get("section"), "start": props["start"]}

    def _claim(self, claim_id: str, role: str | None = None, note: str | None = None) -> dict:
        props = self._props(claim_id)
        passages = sorted((self._passage(target) for target, _ in self._targets("CITES", claim_id)),
                          key=lambda p: (p["document"], p["pdf_page"], p["start"]))
        item = {"id": props["code"], "role": role, "title": props["title"], "kind": props.get("kind"),
                "claim": props.get("claim"), "value": props.get("value"), "limit": props.get("limit"),
                "source_type": props.get("source_type"), "source_title": props.get("source_title"),
                "url": props.get("source_url"), "passages": passages}
        if note:
            item["note"] = note
        return item

    def _parameter(self, parameter_id: str, provenance: str) -> dict:
        props = self._props(parameter_id)
        code = next((self._props(target) for target, _ in self._targets("DEFINED_IN", parameter_id)), {})
        return {"name": props["name"], "label": props.get("label", props["name"]), "value": props.get("value"),
                "expression": props.get("expression"), "op": props.get("op"), "unit": props.get("unit"),
                "provenance": provenance,
                "metrics": sorted(self._props(t)["name"] for t, _ in self._targets("CHECKED_BY", parameter_id)),
                "assumptions": sorted(self._props(t)["name"] for t, _ in self._targets("ASSUMES", parameter_id)),
                "code": {"file": code.get("file"), "symbol": code.get("symbol"), "line": code.get("line")}}

    def _criterion(self, criterion_id: str, engine: str) -> dict:
        props = self._props(criterion_id)
        implemented = sorted(((target, edge) for target, edge in self._targets("IMPLEMENTED_AS", criterion_id)
                              if self._props(target)["engine"] == engine), key=lambda item: item[1]["order"])
        claims = sorted((self._claim(target, edge.get("role")) for target, edge
                         in self._targets("SUPPORTED_BY", criterion_id)),
                        key=lambda c: (ROLE_ORDER[c["role"]], c["id"]))
        formulas = sorted(self._props(target)["name"] for target, _ in self._targets("EXPRESSED_BY", criterion_id))
        parameters = [self._parameter(target, edge["provenance"]) for target, edge in implemented]
        if props.get("metrics"):   # 이 기준이 비교하는 측정 열(휘도·적색이 같은 파라미터를 쓸 때)
            for parameter in parameters:
                parameter["metrics"] = [m for m in parameter["metrics"] if m in props["metrics"]]
        return {"id": props["code"], "text": props["text"], "combine": props.get("combine"),
                "provenance": props.get("provenance"), "note": props.get("note"),
                "parameters": parameters, "claims": claims, "formulas": formulas}

    def _rule(self, rule_id: str, engine: str, part_of: str | None) -> dict:
        props = self._props(rule_id)
        criteria = sorted((target for target, _ in self._targets("HAS_CRITERION", rule_id)),
                          key=lambda c: self._props(c)["order"])
        references = sorted((self._claim(target, edge.get("role"), edge.get("note"))
                             for target, edge in self._targets("SUPPORTED_BY", rule_id)), key=lambda c: c["id"])
        return {"id": props["code"], "hazard_type": props["hazard"], "kind": props.get("kind"),
                "bounds": props.get("bounds"), "limit": props.get("limit"),
                "summary": props.get("summary"), "caveat": props.get("caveat"), "part_of": part_of,
                "components": sorted(self._props(t)["code"] for t, _ in self._targets("COMBINES", rule_id)),
                "criteria": [self._criterion(c, engine) for c in criteria], "rule_references": references}

    # --- 인터페이스 ------------------------------------------------------------------------------------------

    def engines(self) -> list[dict]:
        items = []
        for node_id, node in sorted(self.nodes.items()):
            if node["label"] != "EngineVersion":
                continue
            props = node["props"]
            items.append({"name": props["name"], "label": props.get("display_label", props["name"]),
                          "commit": props.get("commit"), "aliases": list(props.get("aliases", [])),
                          "hazard_types": self._checked(node_id)})
        return items

    def kg_trace(self, hazard_type: str, engine: str) -> dict:
        hazard_id, engine_id = self._hazard(hazard_type), self._engine(engine)
        engine_props = self._props(engine_id)
        checked = hazard_type in self._checked(engine_id)
        shown = sorted((edge.get("order", 0), self._props(target)["name"])
                       for target, edge in self._targets("SHOWN_AS", hazard_id) if edge.get("engine") == engine)
        result = {"hazard_type": hazard_type, "engine": engine,
                  "engine_label": engine_props.get("display_label", engine), "commit": engine_props.get("commit"),
                  "checked": checked, "display": [name for _, name in shown] or [hazard_type],
                  "rules": [], "metrics": {}, "assumptions": []}
        if not checked:
            return result
        queue = [(target, None) for target in sorted(t for t, _ in self._targets("DETECTED_BY", hazard_id))]
        seen = set()
        while queue:
            rule_id, parent = queue.pop(0)
            if rule_id in seen:
                continue
            seen.add(rule_id)
            rule = self._rule(rule_id, engine, parent)
            result["rules"].append(rule)
            queue.extend((target, rule["id"]) for target in sorted(t for t, _ in self._targets("COMBINES", rule_id)))
        used = [parameter for rule in result["rules"] for criterion in rule["criteria"]
                for parameter in criterion["parameters"]]
        result["metrics"] = {name: self._props(f"metric:{name}")["text"]
                             for name in sorted({m for parameter in used for m in parameter["metrics"]})}
        names = sorted({name for parameter in used for name in parameter["assumptions"]})
        for name in names:
            props = dict(self._props(f"assumption:{engine}:{name}"))
            props.pop("engine", None)
            result["assumptions"].append(props)
        return result

    def kg_compare_versions(self, hazard_type: str, a: str, b: str) -> dict:
        traces = {name: self.kg_trace(hazard_type, name) for name in (a, b)}
        types = {name: self._checked(self._engine(name)) for name in (a, b)}
        criteria: dict[str, dict] = {}
        for name, trace in traces.items():
            for rule in trace["rules"]:
                for criterion in rule["criteria"]:
                    entry = criteria.setdefault(criterion["id"], {"id": criterion["id"], "rule": rule["id"],
                                                                  "text": criterion["text"], "parameters": {}})
                    for parameter in criterion["parameters"]:
                        row = entry["parameters"].setdefault(parameter["name"], {
                            "name": parameter["name"], "label": parameter["label"], "op": parameter["op"],
                            "unit": parameter["unit"], "provenance": parameter["provenance"], a: None, b: None})
                        row[name] = parameter["value"]
        rows = []
        for entry in criteria.values():
            parameters = list(entry["parameters"].values())
            for row in parameters:   # 한쪽 버전에 없는 기준이면 비교하지 않는다(None)
                row["same"] = None if row[a] is None or row[b] is None else row[a] == row[b]
            rows.append({**entry, "parameters": parameters})
        diff = next((edge for source, target in ((a, b), (b, a))
                     for t, edge in self._targets("CHANGED_FROM", f"engine:{source}") if t == f"engine:{target}"),
                    None)
        return {"hazard_type": hazard_type, "a": a, "b": b,
                "checked": {a: traces[a]["checked"], b: traces[b]["checked"]},
                "only_in": {a: [t for t in types[a] if t not in types[b]],
                            b: [t for t in types[b] if t not in types[a]]},
                "criteria": rows,
                "changed": [row["name"] for entry in rows for row in entry["parameters"] if row["same"] is False],
                "engine_diff": diff}

    def kg_get_sources(self, item_id: str) -> dict:
        key = source_key(item_id)
        criterion, rule, claim = source_node_ids(item_id)
        if criterion in self.nodes:
            props = self._props(criterion)
            claims = sorted((self._claim(t, e.get("role")) for t, e in self._targets("SUPPORTED_BY", criterion)),
                            key=lambda c: (ROLE_ORDER[c["role"]], c["id"]))
            documents = {}
            for parameter, _ in self._targets("IMPLEMENTED_AS", criterion):
                for document, _ in self._targets("SOURCED_FROM", parameter):
                    doc = self._props(document)
                    documents[doc["code"]] = {"id": doc["code"], "title": doc.get("title"), "url": doc.get("url"),
                                              "section": doc.get("section"),
                                              "parameter": self._props(parameter)["name"]}
            return {"id": key, "kind": "criterion", "text": props["text"], "rule": props["rule"],
                    "claims": claims, "documents": [documents[k] for k in sorted(documents)]}
        if rule in self.nodes:
            claims = sorted((self._claim(t, e.get("role"), e.get("note"))
                             for t, e in self._targets("SUPPORTED_BY", rule)), key=lambda c: c["id"])
            return {"id": key, "kind": "rule", "hazard_type": self._props(rule)["hazard"], "claims": claims,
                    "documents": []}
        if claim in self.nodes:
            return {"id": key, "kind": "claim", "claims": [self._claim(claim)], "documents": []}
        raise KGQueryError(f"지식그래프에 없는 기준·규칙·근거 카드입니다: {item_id}")

    def kg_risk_reasons(self, hazard_type: str) -> list[dict]:
        hazard_id = self._hazard(hazard_type)
        reasons = []
        for target, edge in self._targets("HAS_RISK_REASON", hazard_id):
            props = self._props(target)
            # 역할 순서(근거 → 참고 → 대조 → 해석 주의) 안에서는 매핑에 적은 순서다(관계의 order).
            supported = sorted(self._targets("SUPPORTED_BY", target),
                               key=lambda te: (ROLE_ORDER[te[1].get("role")], te[1].get("order", 0), te[0]))
            claims = [self._claim(t, e.get("role")) for t, e in supported]
            reasons.append((edge.get("order", 0), {"id": props["code"], "text": props["text"],
                                                   "common": props.get("scope") == "common", "claims": claims}))
        return [reason for _, reason in sorted(reasons, key=lambda item: (item[0], item[1]["id"]))]

    def feature_evidence(self, hazard_type, feature_ids):
        """Project approved literature for observed features without choosing a judgment engine."""
        from .features import METRIC_IDS, RISK_REASONS, select_features
        selected = select_features(hazard_type, feature_ids)
        if not selected:
            return []
        reasons = {reason["id"]: reason for reason in self.kg_risk_reasons(hazard_type)}
        # The existing HAS_RISK_REASON → SUPPORTED_BY → CITES → IN path authorizes each PDF candidate.
        def literature(claim):
            cid = "claim:" + claim["id"]
            passages = []
            for pid, _ in self._targets("CITES", cid):
                props = self._props(pid)
                prefix = props.get("index_prefix")
                if prefix != f"PDF-{props['document']}-{props['index']}" or claim["id"] not in props["card_ids"]:
                    raise KGDataError(f"근거 구절과 색인 연결을 확인할 수 없습니다: {pid}")
                doc_id = self._targets("IN", pid)[0][0]  # _claim checked the document cardinality.
                passages.append({**self._passage(pid), "passage_id": pid, "index_prefix": prefix,
                                 "document_id": doc_id})
            return {**claim, "condition": self._props(cid).get("condition"), "passages": passages}

        result = []
        for feature in selected:
            rid = RISK_REASONS[feature]
            if rid not in reasons or not reasons[rid]["claims"]:
                raise KGDataError(f"등록된 특징 근거가 누락되었습니다: {rid}")
            reason = reasons[rid]
            key = METRIC_IDS.get(feature)
            metric = self.nodes.get(f"metric:{key}") if key else None
            reference = None
            if feature == "pattern_area":
                citation = self.kg_get_sources("O07.area")
                reference = {**citation, "use": "reference_only", "comparison": "not_comparable"}
                reference["provenance"] = list(dict.fromkeys(
                    edge["provenance"] for _, edge in self._targets("IMPLEMENTED_AS", "criterion:O07.area")
                ))
                reference["claims"] = [literature(claim) for claim in citation["claims"]]
            result.append({"feature_id": feature, "metric": metric, "reference": reference,
                           "reason": {**reason, "claims": [literature(claim) for claim in reason["claims"]]}})
        return result


# caveat(해석 주의): 위험 이유를 읽을 때 붙이는 단서 카드(예: F05-1). 기준에는 쓰지 않는다.
ROLE_ORDER = {"support": 0, "reference": 1, "contrast": 2, "caveat": 3, None: 4}


def source_key(item_id: str) -> str:
    """kg_get_sources 입력 → ID("criterion:O07.area"처럼 접두어가 붙어도 된다)."""
    return item_id.split(":", 1)[1] if ":" in item_id else item_id


def source_node_ids(item_id: str) -> tuple[str, str, str]:
    """kg_get_sources가 찾아보는 노드 ID(기준 → 규칙 → 근거 카드 순서)."""
    key = source_key(item_id)
    return f"criterion:{key}", f"rule:{key}", f"claim:{key}"


def snapshot_path(root=PROJECT_ROOT) -> Path:
    return Path(root) / SNAPSHOT_FILE


JsonKnowledgeGraph = MemoryGraph  # 오프라인 검증 코드의 기존 이름. 파일 로더는 제공하지 않는다.


def _use_bundled_graph() -> bool:
    """데스크톱과 중계 배포본은 별도 DB 설정이 없어도 동봉한 그래프를 읽는다."""
    from shared.paths import APP_ROOT
    if not ((APP_ROOT / "LUMI.exe").is_file() or (PROJECT_ROOT / "relay.json").is_file()):
        return False

    # 운영 연결을 지정한 경우에는 설정 누락이나 연결 실패를 감추지 않는다.
    from dotenv import dotenv_values
    path = APP_ROOT / ".env"
    values = dotenv_values(path) if path.is_file() else {}
    keys = (BACKEND_ENV, "NEO4J_URI", "NEO4J_USERNAME", "NEO4J_USER", "NEO4J_PASSWORD")
    return not any((os.getenv(k) or "").strip() or (values.get(k) or "").strip() for k in keys)


@lru_cache(maxsize=2)
def _load(force_neo4j: bool = False) -> KnowledgeGraph:
    if not force_neo4j and _use_bundled_graph():
        try:
            snapshot = json.loads((PROJECT_ROOT / "config" / "knowledge.seed.json").read_bytes())
            if not snapshot["nodes"] or not snapshot["edges"]:
                raise ValueError("empty graph")
            graph = MemoryGraph(snapshot)
            graph.definitions()
            graph.research()
            return graph
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise KGBackendError("배포본의 지식 자료를 읽을 수 없습니다.") from exc
    from .neo4j_backend import Neo4jKnowledgeGraph
    return Neo4jKnowledgeGraph()


def load_knowledge_graph(backend: str | None = None) -> KnowledgeGraph:
    """엔진 입력 검증은 지식 설정이나 접속을 요구하지 않는다."""
    if backend is not None and backend.strip().lower() != "neo4j":
        raise KGBackendError(f"{BACKEND_ENV}={backend} 설정은 지원하지 않습니다. neo4j를 사용하세요.")
    return _load(force_neo4j=backend is not None)


load_knowledge_graph.cache_clear = _load.cache_clear   # 테스트에서 다시 읽게 할 때
