"""Neo4j 지식 조회. 서비스의 입력 검증은 DB 연결 없이 엔진 카탈로그를 사용한다.

- 읽기만 한다. Neo4j에 쓰는 코드는 scripts/knowledge/kg_sync.py뿐이다(원본은 git의 JSON/YAML, Neo4j는 스냅샷을 옮긴 조회 저장소).
- 엔진, 유형, 출처, 정의, 연구 자료별 고정 질의를 사용한다. 입력은 매개변수로만
  넘기고, 원시 Cypher를 받는 입구는 없다.
- LUMI 표시(kg: 'lumi')가 있는 노드·관계만 읽는다. 같은 인스턴스에 다른 노드·관계가 있어도 결과에 섞이지 않는다.
- 조회 결과를 MemoryGraph로 조립한다. 관계는 동기화 때 넣은 순서(seq)로 정렬한다.
- 접속 정보 우선순위(env_file 미지정 시):
  1) 프로세스/Docker 환경변수 (NEO4J_URI, NEO4J_USERNAME > NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE)
  2) APP_ROOT/.env 파일 (shared.paths.APP_ROOT 기준 루트 .env)
  env_file을 명시하면 테스트·이관 CLI 격리를 위해 지정 파일만 읽는다.
  비밀번호는 repr·로그·예외 메시지에 넣지 않는다.
- AuraDB Free는 3일 동안 쓰지 않으면 일시 정지된다. 연결할 수 없으면 콘솔에서 재개하라는 안내를 담은 KGBackendError다.
- 애플리케이션은 default_access_mode="READ" 읽기 전용 세션과 고정 조회 Cypher만 사용하지만,
  AuraDB Free 계정은 DB 수준 읽기 전용 계정이 아닌 관리자 자격 증명이므로 배포 환경에서는
  서버 측(AWS Secrets Manager/SSM 등)에서만 관리한다.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from dotenv import dotenv_values

from knowledge.graph.graph import (
    BACKEND_ENV, KGBackendError, KGDataError, KGQueryError, KnowledgeGraph, MemoryGraph, source_node_ids,
)
from shared.paths import APP_ROOT

log = logging.getLogger("lumi.kg")

ENV_FILE = ".env"
DEFAULT_DATABASE = "neo4j"
KG_LABEL = "KG"            # 동기화한 노드 모두에 붙는 공통 라벨(노드 종류 라벨과 함께)
MARK_KEY, MARK_VALUE = "kg", "lumi"   # LUMI가 만든 노드·관계의 표시. 동기화는 이 표시가 있는 것만 비교·삭제한다
MARK = f"{MARK_KEY}: '{MARK_VALUE}'"  # Cypher 속성 맵 안의 표기
PAUSED_HINT = ("AuraDB Free는 3일 동안 쓰지 않으면 일시 정지됩니다. Aura 콘솔(console.neo4j.io)에서 인스턴스를 "
               "재개한 뒤 다시 시도하세요.")

# 고정 질의가 따라가는 관계. json 백엔드가 그 질의에서 읽는 관계를 모두 담는다(테스트로 확인).
ENGINE_TYPES = ("CHECKS", "CHANGED_FROM")
TRACE_TYPES = ("DETECTED_BY", "COMBINES", "HAS_CRITERION", "IMPLEMENTED_AS", "DEFINED_IN", "CHECKED_BY", "ASSUMES",
               "EXPRESSED_BY", "SUPPORTED_BY", "CITES", "IN", "SHOWN_AS", "HAS_RISK_REASON")
SOURCE_TYPES = ("SUPPORTED_BY", "CITES", "IN", "IMPLEMENTED_AS", "SOURCED_FROM")
MAX_DEPTH = 12             # 스냅샷에서 가장 깊은 경로는 6단계(테스트로 확인)


def _subgraph_query(tag: str, start: str, types: tuple[str, ...]) -> str:
    relations = "|".join(f"`{kind}`" for kind in types)   # IN처럼 Cypher 낱말과 같은 관계 이름도 있어 따옴표로 감싼다
    return (f"// {tag}\n"
            f"{start}\n"
            f"MATCH p = (start)-[:{relations}*0..{MAX_DEPTH}]->(n:{KG_LABEL} {{{MARK}}})\n"
            f"WHERE all(rel IN relationships(p) WHERE rel.{MARK_KEY} = '{MARK_VALUE}')\n"
            "WITH collect(DISTINCT n) AS reached\n"
            "UNWIND reached AS a\n"
            f"OPTIONAL MATCH (a)-[r:{relations} {{{MARK}}}]->(b) WHERE b IN reached\n"
            f"RETURN a.id AS id, [l IN labels(a) WHERE l <> '{KG_LABEL}'] AS labels, properties(a) AS props,\n"
            "       collect(CASE WHEN r IS NULL THEN NULL\n"
            "               ELSE {type: type(r), target: b.id, props: properties(r)} END) AS out")


ENGINES_QUERY = _subgraph_query("kg:engines", f"MATCH (start:{KG_LABEL}:EngineVersion {{{MARK}}})", ENGINE_TYPES)
HAZARD_QUERY = _subgraph_query("kg:hazard", f"MATCH (start:{KG_LABEL}:HazardType {{label: $hazard, {MARK}}})",
                               TRACE_TYPES)
SOURCES_QUERY = _subgraph_query("kg:sources", f"MATCH (start:{KG_LABEL} {{{MARK}}}) WHERE start.id IN $ids",
                                SOURCE_TYPES)
DEFINITIONS_QUERY = _subgraph_query(
    "kg:definitions", f"MATCH (start:{KG_LABEL} {{{MARK}}}) WHERE start:KnowledgeSet OR start:HazardType",
    ("HAS_DEFINITION", "SUPPORTED_BY"))
RESEARCH_QUERY = _subgraph_query(
    "kg:research", f"MATCH (start:{KG_LABEL} {{{MARK}}}) WHERE start:KnowledgeSet OR start:Rule OR start:Claim",
    ("COMBINES", "CITES", "IN"))
READ_QUERIES = (ENGINES_QUERY, HAZARD_QUERY, SOURCES_QUERY, DEFINITIONS_QUERY, RESEARCH_QUERY)


# --- 접속 ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Neo4jSettings:
    uri: str
    user: str
    database: str
    password: str = field(repr=False)


def _env_value(key: str, file_values: dict[str, str | None], *, use_process_env: bool) -> str:
    if use_process_env:
        raw = os.getenv(key)
        if raw is not None and raw.strip():
            return raw.strip()
    return (file_values.get(key) or "").strip()


def _env_secret(key: str, file_values: dict[str, str | None], *, use_process_env: bool) -> str:
    if use_process_env:
        raw = os.getenv(key)
        if raw:
            return raw
    return file_values.get(key) or ""


def _env_username(file_values: dict[str, str | None], *, use_process_env: bool) -> str:
    if use_process_env:
        for key in ("NEO4J_USERNAME", "NEO4J_USER"):
            raw = os.getenv(key)
            if raw is not None and raw.strip():
                return raw.strip()
    return (file_values.get("NEO4J_USERNAME") or file_values.get("NEO4J_USER") or "").strip()


def neo4j_settings(env_file: Path | str | None = None) -> Neo4jSettings:
    """Neo4j 접속 설정을 읽는다. 없는 항목은 이름만 알리고 값은 출력하지 않는다.

    우선순위:
    - env_file 명시 시: 해당 파일만 읽는다(테스트·이관 도구 격리).
    - env_file 미지정 시: 1) 프로세스/Docker 환경변수(os.environ) → 2) APP_ROOT/.env.
    """
    use_process_env = env_file is None
    path = Path(env_file) if env_file is not None else Path(APP_ROOT) / ENV_FILE
    values = dotenv_values(path) if path.is_file() else {}
    uri = _env_value("NEO4J_URI", values, use_process_env=use_process_env)
    user = _env_username(values, use_process_env=use_process_env)
    password = _env_secret("NEO4J_PASSWORD", values, use_process_env=use_process_env)
    database = _env_value("NEO4J_DATABASE", values, use_process_env=use_process_env) or DEFAULT_DATABASE
    missing = [name for name, value in (("NEO4J_URI", uri), ("NEO4J_USERNAME(또는 NEO4J_USER)", user),
                                        ("NEO4J_PASSWORD", password)) if not value]
    if missing:
        source_label = str(path) if env_file is not None else "환경변수 또는 루트 .env"
        raise KGBackendError(f"{source_label}에 Neo4j 접속 정보가 없습니다: {', '.join(missing)}")
    return Neo4jSettings(uri, user, database, password)


def open_driver(settings: Neo4jSettings):
    """공식 neo4j 드라이버(만들 때는 접속하지 않는다).

    서버 알림(없는 라벨·속성 경고 등)은 받지 않는다. 드라이버가 알림을 로그로 내보내는데, 그 문구에 데이터베이스
    이름(AuraDB Free에서는 사용자 이름과 같다)이 들어간다(2026-12-10 첫 동기화에서 확인).
    """
    try:
        from neo4j import GraphDatabase, NotificationMinimumSeverity
    except ImportError as exc:
        raise KGBackendError("neo4j 드라이버가 설치되어 있지 않습니다. 루트 가상환경에 requirements.txt를 "
                             "설치하세요.") from exc
    return GraphDatabase.driver(settings.uri, auth=(settings.user, settings.password),
                                connection_timeout=3, connection_acquisition_timeout=5, max_transaction_retry_time=0,
                                notifications_min_severity=NotificationMinimumSeverity.OFF)


def run_read(driver, database: str, statement: str, parameters: dict | None = None) -> list[dict]:
    """고정 질의 하나를 읽기 세션으로 실행한다. 드라이버 오류는 KGBackendError(오류 종류만, 접속 정보 없이)."""
    try:
        with driver.session(database=database, default_access_mode="READ") as session:
            return [record.data() for record in session.run(statement, parameters or {})]
    except Exception as exc:   # 드라이버의 연결·인증·질의 오류(종류가 많다)를 한 가지로 알린다
        log.warning("Neo4j 지식그래프 조회 실패: %s", type(exc).__name__)
        raise KGBackendError(f"Neo4j에서 지식그래프를 읽지 못했습니다({type(exc).__name__}). {PAUSED_HINT}") from exc


# --- 조회 결과 조립 -------------------------------------------------------------------------------------------

def subgraph(rows: list[dict]) -> tuple[dict[str, dict], dict[str, tuple[int, dict]]]:
    """고정 질의 결과 → (노드 {id: 스냅샷 노드}, 관계 {key: (seq, 스냅샷 관계)})."""
    nodes: dict[str, dict] = {}
    edges: dict[str, tuple[int, dict]] = {}
    for row in rows:
        labels = list(row["labels"])
        if len(labels) != 1:
            raise KGBackendError(f"Neo4j 노드의 라벨이 스냅샷과 다릅니다: {row['id']}. "
                                 "python scripts/knowledge/kg_sync.py로 다시 동기화하세요.")
        props = {key: value for key, value in row["props"].items() if key not in ("id", MARK_KEY)}
        nodes[row["id"]] = {"id": row["id"], "label": labels[0], "props": props}
        for relation in row["out"]:
            props = {key: value for key, value in relation["props"].items() if key not in ("key", "seq", MARK_KEY)}
            key, seq = relation["props"].get("key"), relation["props"].get("seq")
            if key is None or seq is None:
                raise KGBackendError("Neo4j 관계에 동기화 표시(key·seq)가 없습니다. "
                                     "python scripts/knowledge/kg_sync.py로 다시 동기화하세요.")
            edges[key] = (seq, {"source": row["id"], "type": relation["type"], "target": relation["target"],
                                "props": props})
    return nodes, edges


def local_graph(*parts: tuple[dict, dict]) -> MemoryGraph:
    """부분 그래프를 메모리에서 합친다(관계는 스냅샷 순서대로)."""
    nodes: dict[str, dict] = {}
    edges: dict[str, tuple[int, dict]] = {}
    for part_nodes, part_edges in parts:
        nodes.update(part_nodes)
        edges.update(part_edges)
    ordered = [edge for _, edge in sorted(edges.values(), key=lambda item: item[0])]
    return MemoryGraph({"nodes": list(nodes.values()), "edges": ordered})


class Neo4jKnowledgeGraph(KnowledgeGraph):
    """Neo4j를 고정 질의로 읽는다. 엔진 버전 부분 그래프만 한 번 읽어 두고, 나머지는 질의마다 읽는다."""

    def __init__(self, driver=None, database: str = DEFAULT_DATABASE) -> None:
        self._driver = driver
        self._lock = Lock()
        self._database = database
        self._engines: tuple[dict, dict] | None = None

    @classmethod
    def from_env(cls, env_file: Path | str | None = None) -> Neo4jKnowledgeGraph:
        settings = neo4j_settings(env_file)
        return cls(open_driver(settings), settings.database)

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()

    def engine_hazard_types(self, engine: str) -> list[str]:
        # DetectionEngine.validate_engine 호출 경로. 판정 권한이 있는 엔진의 공식 계약만 사용한다.
        from core.engine.catalog import list_models
        for model in list_models():
            if model.engine == engine:
                return list(model.hazard_types)
        raise KGQueryError(f"지식그래프에 없는 엔진 버전입니다: {engine}")

    def _connect(self):
        with self._lock:
            if self._driver is None:
                try:
                    settings = neo4j_settings()
                    self._database = settings.database
                    self._driver = open_driver(settings)
                except KGBackendError:
                    raise
                except Exception as exc:
                    raise KGBackendError("Neo4j 드라이버를 초기화하지 못했습니다.") from exc

    def _read(self, statement: str, **parameters) -> tuple[dict, dict]:
        backend = os.getenv(BACKEND_ENV)
        if backend is None or not backend.strip():
            root_env = Path(APP_ROOT) / ENV_FILE
            if root_env.is_file():
                backend = dotenv_values(root_env).get(BACKEND_ENV)
        if (backend or "neo4j").strip().lower() != "neo4j":
            raise KGBackendError(f"{BACKEND_ENV}의 구형 설정을 제거하거나 neo4j로 지정하세요.")
        self._connect()
        return subgraph(run_read(self._driver, self._database, statement, parameters))

    def definitions(self):
        return local_graph(self._read(DEFINITIONS_QUERY)).definitions()

    def research(self):
        return local_graph(self._read(RESEARCH_QUERY)).research()

    def _answer_view(self, labels=None):
        # Wording reads the same trace repeatedly. Keep a projection only for this answer.
        if labels is None:
            labels = [label for item in self.engines() for label in item["hazard_types"]]
        return local_graph(self._engine_part(),
                           *(self._read(HAZARD_QUERY, hazard=label) for label in dict.fromkeys(labels)))

    def _engine_part(self) -> tuple[dict, dict]:
        if self._engines is None:
            part = self._read(ENGINES_QUERY)
            if not part[0]:
                raise KGDataError("엔진 버전 지식이 등록되지 않았습니다.")
            self._engines = part
        return self._engines

    def engines(self) -> list[dict]:
        return local_graph(self._engine_part()).engines()

    def kg_trace(self, hazard_type: str, engine: str) -> dict:
        return local_graph(self._engine_part(), self._read(HAZARD_QUERY, hazard=hazard_type)).kg_trace(
            hazard_type, engine)

    def kg_compare_versions(self, hazard_type: str, a: str, b: str) -> dict:
        return local_graph(self._engine_part(), self._read(HAZARD_QUERY, hazard=hazard_type)).kg_compare_versions(
            hazard_type, a, b)

    def kg_get_sources(self, item_id: str) -> dict:
        return local_graph(self._read(SOURCES_QUERY, ids=list(source_node_ids(item_id)))).kg_get_sources(item_id)

    def kg_risk_reasons(self, hazard_type: str) -> list[dict]:
        # 위험 유형에서 따라가는 질의(HAS_RISK_REASON → SUPPORTED_BY → CITES → IN)를 그대로 쓴다
        return local_graph(self._read(HAZARD_QUERY, hazard=hazard_type)).kg_risk_reasons(hazard_type)

    def feature_evidence(self, hazard_type, feature_ids):
        from .features import select_features
        selected = select_features(hazard_type, feature_ids)
        if not selected:
            return []
        return local_graph(self._read(HAZARD_QUERY, hazard=hazard_type)).feature_evidence(hazard_type, selected)
