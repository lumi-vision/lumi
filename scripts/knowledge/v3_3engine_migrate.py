"""LUMI V3 3엔진·9유형 Neo4j 안전 이관 CLI (P1 338/583 -> 3엔진·9유형 400/717).

기존 p1_migrate.py / v25_reconcile.py의 안전 원칙을 그대로 따른다.
- 기본 실행(--dry-run): Neo4j에 접속하지 않고 resources/config/knowledge.seed.json의 P1/O09/O07
  구조 정합성과 목표 state_hash만 검증·출력한다.
- 읽기 점검(--inspect-db): 대상 DB를 default_access_mode="READ"로만 조회해 현재 state_hash,
  비표시 인벤토리, 정확히 분류된 변경 계획(엔진·유형 변경 vs 코드 출처 Claim 라벨 변경 vs
  학술 문헌 불변 검사)을 출력하고 선택적으로 전체 JSON 백업(--backup-out)을 저장한다.
- 실제 쓰기(--apply): 명시적 승인 옵션(--approve-3engine-write, 코드 출처 Claim 변경 포함 시
  --approve-code-claim-label)과 대상 URI/DB, 시드 SHA-256, 현재/목표 state_hash가 모두 일치할 때만
  EXPLAIN 사전 점검 후 단일 트랜잭션(CAS 갱신·정밀 키 삭제·DETACH DELETE 금지)으로 반영하고,
  커밋 전 트랜잭션 내부 state_hash 일치 및 비표시 데이터 불변을 확인한다.

학술 문헌 Claim(34건), Passage(43건), Document(9건), RiskReason(6건) 및
HAS_RISK_REASON / CITES / IN 관계에 대한 어떠한 수정·삭제도 허용하지 않는다.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import re
import sys
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[2]
RESOURCES_ROOT = APP_ROOT / "resources"
if str(RESOURCES_ROOT) not in sys.path:
    sys.path.insert(0, str(RESOURCES_ROOT))

from knowledge.graph.build import SNAPSHOT_FILE, load_sources  # noqa: E402
from knowledge.graph.graph import KGBackendError, MemoryGraph  # noqa: E402
from knowledge.graph.migration import (  # noqa: E402
    EDGE_SYNC_KEYS,
    LABEL_NAME,
    NODE_SYNC_KEYS,
    DatabaseState,
    MigrationConflictError,
    MigrationError,
    build_p1_delta,
    compute_state_hash,
    edge_key,
)
from knowledge.graph.neo4j_backend import (  # noqa: E402
    KG_LABEL,
    MARK,
    MARK_KEY,
    MARK_VALUE,
    PAUSED_HINT,
    READ_QUERIES,
    Neo4jKnowledgeGraph,
    neo4j_settings,
    open_driver,
)

DEFAULT_SEED_PATH = RESOURCES_ROOT / "config" / "knowledge.seed.json"
REL_TYPE_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
SHOWN_CONFLICTS = 20

# --- 승인 범위 고정(화이트리스트) ------------------------------------------------------------------------

IMMUTABLE_LITERATURE_LABELS = frozenset({"Passage", "Document", "RiskReason", "DisplayType"})
IMMUTABLE_LITERATURE_EDGES = frozenset({"HAS_RISK_REASON", "CITES", "IN"})

ALLOWED_CREATED_NODE_LABELS = frozenset({
    "Assumption", "CodeSymbol", "Criterion", "Definition", "EngineVersion",
    "HazardType", "Metric", "Parameter", "Rule", "Source",
})
ALLOWED_CREATED_EDGE_TYPES = frozenset({
    "ASSUMES", "CHANGED_FROM", "CHECKED_BY", "CHECKS", "DEFINED_IN",
    "DETECTED_BY", "HAS_CRITERION", "HAS_DEFINITION", "IMPLEMENTED_AS",
    "IN_ENGINE", "SHOWN_AS", "SOURCED_FROM", "SUPPORTED_BY",
})
ALLOWED_CREATED_SUPPORTED_BY_SOURCES = frozenset({
    "criterion:O09.score",
    "definition:neural_spatial_pattern",
})

RETIRED_LUMI11_PARAM_NAMES = frozenset({
    "dynamic_pattern_area_min",
    "dynamic_pattern_drift_hz_min",
    "dynamic_pattern_lum_diff_min_cd_m2",
    "dynamic_pattern_mask_iou_max",
    "dynamic_pattern_orient_dps_min",
    "pattern_area_min",
    "pattern_cpd_max",
    "pattern_cpd_min",
    "pattern_fft_energy_ratio_min",
    "pattern_hysteresis_cd_m2",
    "pattern_min_duration_sec",
    "pattern_min_pairs",
})
ALLOWED_DELETED_NODE_IDS = frozenset(
    {f"parameter:lumi-1.1:{name}" for name in RETIRED_LUMI11_PARAM_NAMES}
    | {f"code:lumi-1.1:PSEConfig.{name}" for name in RETIRED_LUMI11_PARAM_NAMES}
)

# 정확히 보고·승인된 구형 lumi-1.1 패턴 규칙 관계 56개의 고정 SHA-1 키 목록
ALLOWED_DELETED_EDGE_KEYS = frozenset({
    "0e54eaecdd513301df64dc904b6de9455da0cf56",  # parameter:lumi-1.1:pattern_min_pairs -[DEFINED_IN]-> code
    "11e1077b8fee25e069b1efa5b3895faa9be6d121",  # parameter:lumi-1.1:pattern_min_duration_sec -[DEFINED_IN]-> code
    "160ac821589a05b03020f9a37ab1f5ac1cfd59fc",  # parameter:lumi-1.1:pattern_area_min -[CHECKED_BY]-> metric
    "1d093af1967fa36931fbe5eefc7ce2cfcb4f38fc",  # parameter:lumi-1.1:dynamic_pattern_area_min -[IN_ENGINE]-> engine:lumi-1.1
    "225b1a1bb614d5b9f059fac45f1f5389bad84a8c",  # criterion:O07.area -[IMPLEMENTED_AS]-> parameter:lumi-1.1:pattern_area_min
    "2a6819d76cbadef968104abf1ef81315c1a4b211",  # parameter:lumi-1.1:pattern_min_duration_sec -[IN_ENGINE]-> engine:lumi-1.1
    "341ed0a92fbe136a1317cf268b95da40f1bd6c39",  # engine:lumi-1.1 -[CHANGED_FROM]-> engine:lumi-1.0
    "3601d90941a00a3c0f6849ead6dcb7a871bdc083",  # criterion:O08.pairs -[IMPLEMENTED_AS]-> parameter:lumi-1.1:pattern_min_pairs
    "38ea6ea5fb446be66687cb1863cbe25696588f39",  # criterion:O08.motion -[IMPLEMENTED_AS]-> parameter:lumi-1.1:dynamic_pattern_drift_hz_min
    "439051f84a7de6c5b3bfc14f5f36fb41d074c030",  # criterion:O08.motion -[IMPLEMENTED_AS]-> parameter:lumi-1.1:dynamic_pattern_mask_iou_max
    "449607333949e13db9a573e48f4c9bab64d55cdd",  # criterion:O08.motion -[IMPLEMENTED_AS]-> parameter:lumi-1.1:dynamic_pattern_orient_dps_min
    "49b47987010d8e5eb92fe6c1b8e0496b3301a8b0",  # parameter:lumi-1.1:dynamic_pattern_lum_diff_min_cd_m2 -[IN_ENGINE]-> engine:lumi-1.1
    "58aecd2e46f34c1b0eeb275fbc4e83420f03d38e",  # parameter:lumi-1.1:pattern_fft_energy_ratio_min -[DEFINED_IN]-> code
    "5ccff1051273ba31c43e00ee0d4c5cf05fb364fa",  # criterion:O07.fft_path -[IMPLEMENTED_AS]-> parameter:lumi-1.1:pattern_fft_energy_ratio_min
    "6337280ce8adced8da99e05584ea98691086c067",  # parameter:lumi-1.1:dynamic_pattern_orient_dps_min -[DEFINED_IN]-> code
    "64adc51b77105cf050c65cd01f55eef49103e404",  # criterion:O08.area -[IMPLEMENTED_AS]-> parameter:lumi-1.1:dynamic_pattern_area_min
    "66823e14bc367229d828a17fe24bc6d37a6de1ae",  # criterion:O08.duration -[IMPLEMENTED_AS]-> parameter:lumi-1.1:pattern_min_duration_sec
    "68ab782c56509d09d020378bf0ac0dc3802a240a",  # hazard:static_spatial_pattern -[SHOWN_AS]-> display:공간 패턴
    "6a3e54e9a404706d5ba3ced1eabe6529ff84460a",  # parameter:lumi-1.1:pattern_cpd_min -[DEFINED_IN]-> code
    "70997e51c4114e03aa9148bf6eb4a3e0ecfef740",  # parameter:lumi-1.1:pattern_fft_energy_ratio_min -[IN_ENGINE]-> engine:lumi-1.1
    "70f4097ba579e32171030e21110de559a16f622b",  # parameter:lumi-1.1:pattern_hysteresis_cd_m2 -[IN_ENGINE]-> engine:lumi-1.1
    "7d4462af57e4cb3b40720446a7c7965ff95bb181",  # criterion:O07.cpd -[IMPLEMENTED_AS]-> parameter:lumi-1.1:pattern_cpd_max
    "89c7195ff12ea1dab54b809979dcc6848d8ec977",  # parameter:lumi-1.1:dynamic_pattern_lum_diff_min_cd_m2 -[DEFINED_IN]-> code
    "8c01ed946954b9b89b50f05803b7966efe4cc27a",  # criterion:O08.motion -[IMPLEMENTED_AS]-> parameter:lumi-1.1:dynamic_pattern_lum_diff_min_cd_m2
    "8e4a8eb3bf23d78587b87cdb2bb06b29b7e18f09",  # parameter:lumi-1.1:pattern_area_min -[IN_ENGINE]-> engine:lumi-1.1
    "903172de6dccba1f0ae7aa03be79893cad8f62e8",  # parameter:lumi-1.1:dynamic_pattern_drift_hz_min -[IN_ENGINE]-> engine:lumi-1.1
    "93040592030544f5ca92ad4204e6c15a5ed0d674",  # criterion:O07.cpd -[IMPLEMENTED_AS]-> parameter:lumi-1.1:pattern_cpd_min
    "97171384fef8ba2437fed727d1bd5f950c3327bb",  # criterion:O07.pairs -[IMPLEMENTED_AS]-> parameter:lumi-1.1:pattern_min_pairs
    "9783fa75240c5e50769decfe4a0babbde9117748",  # parameter:lumi-1.1:pattern_hysteresis_cd_m2 -[DEFINED_IN]-> code
    "9a3ced73f929ffb396c9f4558f03e27e7d78f129",  # parameter:lumi-1.1:dynamic_pattern_mask_iou_max -[DEFINED_IN]-> code
    "9c8b88e2e88110d479c098e4dba0805a7c278374",  # parameter:lumi-1.1:pattern_cpd_max -[DEFINED_IN]-> code
    "9daa51834e11527822f591e603d9491f7a83c5b2",  # parameter:lumi-1.1:dynamic_pattern_lum_diff_min_cd_m2 -[ASSUMES]-> assumption
    "9dadc9614ba0990fc05ed4ad9d605f27fd2fffa3",  # parameter:lumi-1.1:pattern_hysteresis_cd_m2 -[ASSUMES]-> assumption
    "a6c696dd7f739966235b54273adf61388709db6f",  # parameter:lumi-1.1:pattern_cpd_max -[CHECKED_BY]-> metric
    "a938caad1ba476511f54a27245f1bde8cf70535e",  # parameter:lumi-1.1:pattern_min_pairs -[IN_ENGINE]-> engine:lumi-1.1
    "aa94aaf49305f1b6614bbbdd314a10d32ced3ff9",  # criterion:O07.contrast -[IMPLEMENTED_AS]-> parameter:lumi-1.1:bright_michelson_min
    "af36100ce278e765e6ee0bdf97c5a2f7f91a5aa8",  # parameter:lumi-1.1:pattern_min_pairs -[CHECKED_BY]-> metric
    "b9dd7964b66a30c6991e696f6a3760dd8b9d5bf7",  # engine:lumi-1.1 -[CHECKS]-> hazard:static_spatial_pattern
    "ba46d15eeb79d461850c66477ec4f26df705e407",  # parameter:lumi-1.1:pattern_cpd_max -[ASSUMES]-> assumption
    "c1b024837ea9b9496d4ca4a0e306f429c875e32d",  # parameter:lumi-1.1:pattern_cpd_min -[ASSUMES]-> assumption
    "c2d602157ccf9dd7dab9db47d7364df11784673e",  # parameter:lumi-1.1:dynamic_pattern_drift_hz_min -[DEFINED_IN]-> code
    "c8c45251031806af6f18b13ac9d576f45a236aa2",  # parameter:lumi-1.1:pattern_area_min -[DEFINED_IN]-> code
    "d643691d3c2e6ec433149ad391dfb015dd1a4078",  # parameter:lumi-1.1:dynamic_pattern_area_min -[DEFINED_IN]-> code
    "d6e884990effdad05d2240a0a886783040f4edfb",  # parameter:lumi-1.1:dynamic_pattern_area_min -[CHECKED_BY]-> metric
    "da1a7c96814a0e7efe9a451549231bd87c300a9d",  # hazard:dynamic_spatial_pattern -[SHOWN_AS]-> display:공간 패턴
    "dcea1fe190d1eb09ec316c7ee443369c952cf9e2",  # parameter:lumi-1.1:dynamic_pattern_orient_dps_min -[IN_ENGINE]-> engine:lumi-1.1
    "e082eaf428384fcaee113be515e12950a4b49d33",  # criterion:O07.contrast -[IMPLEMENTED_AS]-> parameter:lumi-1.1:delta_lum_min_cd_m2
    "e1c9c5f43b37fcf9fd47b71219b7ae656e71e312",  # parameter:lumi-1.1:dynamic_pattern_drift_hz_min -[CHECKED_BY]-> metric
    "e32c17c8b183285e4435e7de8a6c68f50c55f0ac",  # engine:lumi-1.1 -[CHECKS]-> hazard:dynamic_spatial_pattern
    "ef6193dd8f2065c972f0aa07b821e94c104d0692",  # criterion:O07.contrast -[IMPLEMENTED_AS]-> parameter:lumi-1.1:dark_lum_limit_cd_m2
    "f3647afcf844130e2417e1270a23a0c6e549f4bd",  # criterion:O07.hysteresis -[IMPLEMENTED_AS]-> parameter:lumi-1.1:pattern_hysteresis_cd_m2
    "f489ccc7a8efd7d613448a44515d78878a107de7",  # parameter:lumi-1.1:pattern_cpd_min -[CHECKED_BY]-> metric
    "f5229061aeaea9baaee9ce35101d06d6a4285470",  # parameter:lumi-1.1:dynamic_pattern_mask_iou_max -[IN_ENGINE]-> engine:lumi-1.1
    "f78f36bba9fcaf6f2bff83a8fdd3fecb8a7fa909",  # criterion:O07.duration -[IMPLEMENTED_AS]-> parameter:lumi-1.1:pattern_min_duration_sec
    "fc7bc29646a4dfb305f873fff1c0a8abdf446dea",  # parameter:lumi-1.1:pattern_cpd_max -[IN_ENGINE]-> engine:lumi-1.1
    "fe526bdd5c1ebf1375c668561e6cc19de6c725fa",  # parameter:lumi-1.1:pattern_cpd_min -[IN_ENGINE]-> engine:lumi-1.1
})
EXPECTED_FULL_COUNTS = (86, 24, 190, 56, 71, 3, 520)

# 코드 출처 Claim(claim:LUMI11-1)의 엔진 표기(루미 1.1 -> 루미 R2) 변경은 별도 승인으로 분리한다.
CODE_CLAIM_ID = "claim:LUMI11-1"
ALLOWED_CODE_CLAIM_PROPS = frozenset({"title", "condition", "source_title"})

ALLOWED_ENGINE_PROP_RULES: dict[tuple[str, str], frozenset[str] | None] = {
    ("CodeSymbol", "line"): None,           # lumi-1.1 symbols only (checked in validator)
    ("CodeSymbol", "upstream_path"): None,  # lumi-1.1 symbols only
    ("EngineVersion", "display_label"): frozenset({"engine:lumi-1.0", "engine:lumi-1.1"}),
    ("EngineVersion", "path"): frozenset({"engine:lumi-1.1"}),
    ("Rule", "caveat"): frozenset({"rule:O07", "rule:O08"}),
    ("Rule", "limit"): frozenset({"rule:O08"}),
    ("Rule", "method"): frozenset({"rule:O08"}),
    ("Rule", "summary"): frozenset({"rule:O08"}),
    ("Definition", "text"): frozenset({"definition:dynamic_spatial_pattern"}),
    ("Formula", "engines"): frozenset({"formula:pattern_split"}),
    ("Metric", "text"): frozenset({"metric:pattern_drift_hz"}),
    ("Source", "title"): frozenset({"source:spatial_lumi11"}),
    ("KnowledgeSet", "definition_ids"): frozenset({"knowledge:approved"}),
    ("KnowledgeSet", "rule_ids"): frozenset({"knowledge:approved"}),
    ("KnowledgeSet", "source_digest"): frozenset({"knowledge:approved"}),
}

# --- 고정 Cypher (DETACH DELETE / 전체 덮어쓰기 SET n = 금지) --------------------------------------------

IS_LUMI = f"{{v}}.{MARK_KEY} = '{MARK_VALUE}'"

READ_LUMI_NODES = (
    "// v3_3engine_migrate:read_nodes\n"
    f"MATCH (n) WHERE {IS_LUMI.format(v='n')}\n"
    f"RETURN n.id AS id, n:{KG_LABEL} AS kg_label, [l IN labels(n) WHERE l <> '{KG_LABEL}'] AS labels,\n"
    "       properties(n) AS props"
)
READ_LUMI_EDGES = (
    "// v3_3engine_migrate:read_edges\n"
    f"MATCH (a)-[r]->(b) WHERE {IS_LUMI.format(v='r')}\n"
    "RETURN a.id AS source, type(r) AS type, b.id AS target, properties(r) AS props"
)
READ_UNMARKED_NODES = (
    "// v3_3engine_migrate:unmarked_nodes\n"
    f"MATCH (n) WHERE coalesce(n.{MARK_KEY}, '') <> '{MARK_VALUE}' RETURN count(n) AS count"
)
READ_UNMARKED_EDGES = (
    "// v3_3engine_migrate:unmarked_edges\n"
    f"MATCH ()-[r]->() WHERE coalesce(r.{MARK_KEY}, '') <> '{MARK_VALUE}' RETURN count(r) AS count"
)
READ_CROSS_EDGES = (
    "// v3_3engine_migrate:cross_edges\n"
    "MATCH (a)-[r]->(b)\n"
    f"WHERE (coalesce(a.{MARK_KEY}, '') = '{MARK_VALUE}' AND coalesce(b.{MARK_KEY}, '') <> '{MARK_VALUE}')\n"
    f"   OR (coalesce(a.{MARK_KEY}, '') <> '{MARK_VALUE}' AND coalesce(b.{MARK_KEY}, '') = '{MARK_VALUE}')\n"
    "RETURN count(r) AS count"
)
READ_STATEMENTS = (
    READ_LUMI_NODES,
    READ_LUMI_EDGES,
    READ_UNMARKED_NODES,
    READ_UNMARKED_EDGES,
    READ_CROSS_EDGES,
)

DELETE_EDGE_CAS = (
    "// v3_3engine_migrate:delete_edge_cas\n"
    "UNWIND $rows AS row\n"
    f"MATCH (a:{KG_LABEL} {{id: row.source, {MARK}}})-[r {{key: row.key, {MARK}}}]->(b:{KG_LABEL} {{id: row.target, {MARK}}})\n"
    "WHERE type(r) = row.type\n"
    "DELETE r\n"
    "RETURN count(r) AS count"
)
DELETE_ISOLATED_NODE_CAS = (
    "// v3_3engine_migrate:delete_isolated_node_cas\n"
    "UNWIND $rows AS row\n"
    f"MATCH (n:{KG_LABEL} {{id: row.id, {MARK}}})\n"
    "WHERE row.label IN labels(n) AND size(labels(n)) = 2 AND NOT (n)--()\n"
    "DELETE n\n"
    "RETURN count(n) AS count"
)
CREATE_NODE_TEMPLATE = (
    "// v3_3engine_migrate:create_node\n"
    "UNWIND $rows AS row\n"
    f"CREATE (n:{KG_LABEL}:{{label}} {{{{id: row.id, {MARK}}}}})\n"
    "SET n += row.props\n"
    "RETURN count(n) AS count"
)
CREATE_EDGE_TEMPLATE = (
    "// v3_3engine_migrate:create_edge\n"
    "UNWIND $rows AS row\n"
    f"MATCH (a:{KG_LABEL} {{{{id: row.source, {MARK}}}}})\n"
    f"MATCH (b:{KG_LABEL} {{{{id: row.target, {MARK}}}}})\n"
    f"CREATE (a)-[r:`{{rel_type}}` {{{{key: row.key, seq: row.seq, {MARK}}}}}]->(b)\n"
    "SET r += row.props\n"
    "RETURN count(r) AS count"
)
UPDATE_PROP_CAS = (
    "// v3_3engine_migrate:update_prop_cas\n"
    "UNWIND $rows AS row\n"
    f"MATCH (n:{KG_LABEL} {{id: row.id, {MARK}}})\n"
    "WHERE row.label IN labels(n) AND size(labels(n)) = 2\n"
    "  AND n[row.prop] = row.old_value\n"
    "SET n += row.patch\n"
    "RETURN count(n) AS count"
)
UPDATE_EDGE_SEQ_CAS = (
    "// v3_3engine_migrate:update_edge_seq_cas\n"
    "UNWIND $rows AS row\n"
    f"MATCH (a:{KG_LABEL} {{id: row.source, {MARK}}})-[r {{key: row.key, {MARK}}}]->(b:{KG_LABEL} {{id: row.target, {MARK}}})\n"
    "WHERE type(r) = row.type AND r.seq = row.old_seq\n"
    "SET r.seq = row.new_seq\n"
    "RETURN count(r) AS count"
)


@dataclass(frozen=True)
class ThreeEnginePlan:
    seed_sha256: str
    before_state_hash: str
    target_state_hash: str
    nodes_to_create: tuple[dict, ...]
    nodes_to_delete: tuple[dict, ...]
    edges_to_create: tuple[dict, ...]
    edges_to_delete: tuple[dict, ...]
    engine_prop_updates: tuple[dict, ...]
    code_claim_prop_updates: tuple[dict, ...]
    edge_seq_updates: tuple[dict, ...]
    conflicts: tuple[str, ...]
    warnings: tuple[str, ...]
    unmarked_inventory: dict[str, int]

    @property
    def already_migrated(self) -> bool:
        return (
            not self.conflicts
            and not self.nodes_to_create
            and not self.nodes_to_delete
            and not self.edges_to_create
            and not self.edges_to_delete
            and not self.engine_prop_updates
            and not self.code_claim_prop_updates
            and not self.edge_seq_updates
        )

    @property
    def all_prop_updates(self) -> tuple[dict, ...]:
        return self.engine_prop_updates + self.code_claim_prop_updates


@dataclass(frozen=True)
class ThreeEngineApproval:
    approve_write: bool
    approve_code_claim_label: bool
    target_uri: str
    target_database: str
    expected_seed_sha256: str
    expected_before_hash: str
    expected_target_hash: str


@dataclass(frozen=True)
class ThreeEngineReport:
    applied: bool
    already_migrated: bool
    seed_sha256: str
    before_state_hash: str
    after_state_hash: str
    explained_statements: int
    nodes_created: int
    nodes_deleted: int
    edges_created: int
    edges_deleted: int
    engine_props_updated: int
    code_claim_props_updated: int
    seqs_updated: int
    unmarked_inventory: dict[str, int]


def _run_read(driver, database: str, statement: str, parameters: dict | None = None) -> list[dict]:
    with driver.session(database=database, default_access_mode="READ") as session:
        return [record.data() for record in session.run(statement, parameters or {})]


def _count(rows: list[dict]) -> int:
    return int(rows[0]["count"]) if rows else 0


def explain_text(statement: str) -> str:
    body = "\n".join(line for line in statement.splitlines() if not line.startswith("//"))
    return "EXPLAIN " + body


def read_database_state(driver, database: str) -> DatabaseState:
    nodes = tuple(_run_read(driver, database, READ_LUMI_NODES))
    edges = tuple(_run_read(driver, database, READ_LUMI_EDGES))
    unmarked_nodes = _count(_run_read(driver, database, READ_UNMARKED_NODES))
    unmarked_edges = _count(_run_read(driver, database, READ_UNMARKED_EDGES))
    cross_edges = _count(_run_read(driver, database, READ_CROSS_EDGES))
    state_hash = compute_state_hash(
        nodes,
        edges,
        unmarked_nodes=unmarked_nodes,
        unmarked_edges=unmarked_edges,
        cross_edges=cross_edges,
    )
    return DatabaseState(
        nodes=nodes,
        edges=edges,
        unmarked_nodes=unmarked_nodes,
        unmarked_edges=unmarked_edges,
        cross_edges=cross_edges,
        state_hash=state_hash,
    )


def _read_state_in_tx(tx) -> DatabaseState:
    nodes = tuple(record.data() for record in tx.run(READ_LUMI_NODES, {}))
    edges = tuple(record.data() for record in tx.run(READ_LUMI_EDGES, {}))
    unmarked_nodes = _count([record.data() for record in tx.run(READ_UNMARKED_NODES, {})])
    unmarked_edges = _count([record.data() for record in tx.run(READ_UNMARKED_EDGES, {})])
    cross_edges = _count([record.data() for record in tx.run(READ_CROSS_EDGES, {})])
    state_hash = compute_state_hash(
        nodes,
        edges,
        unmarked_nodes=unmarked_nodes,
        unmarked_edges=unmarked_edges,
        cross_edges=cross_edges,
    )
    return DatabaseState(
        nodes=nodes,
        edges=edges,
        unmarked_nodes=unmarked_nodes,
        unmarked_edges=unmarked_edges,
        cross_edges=cross_edges,
        state_hash=state_hash,
    )


def compute_seed_state_hash(seed: dict, *, unmarked_inventory: dict[str, int] | None = None) -> str:
    inv = unmarked_inventory or {"unmarked_nodes": 0, "unmarked_edges": 0, "cross_edges": 0}
    nodes = [
        {
            "id": n["id"],
            "kg_label": True,
            "labels": [n["label"]],
            "props": {**n["props"], "id": n["id"], "kg": MARK_VALUE},
        }
        for n in seed["nodes"]
    ]
    edges = [
        {
            "source": e["source"],
            "type": e["type"],
            "target": e["target"],
            "props": {**e["props"], "key": edge_key(e), "seq": seq, "kg": MARK_VALUE},
        }
        for seq, e in enumerate(seed["edges"])
    ]
    return compute_state_hash(
        nodes,
        edges,
        unmarked_nodes=inv["unmarked_nodes"],
        unmarked_edges=inv["unmarked_edges"],
        cross_edges=inv["cross_edges"],
    )


def validate_seed(seed: dict) -> list[str]:
    """Validate 3-engine/9-hazard seed structure, P1 metadata, and O07/O09 integrity offline."""
    errors: list[str] = []
    nodes = seed.get("nodes")
    edges = seed.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return ["시드 파일에 nodes/edges 목록이 없습니다."]

    node_ids: set[str] = set()
    by_id: dict[str, dict] = {}
    for node in nodes:
        nid, label, props = node.get("id"), node.get("label"), node.get("props")
        if not nid or not isinstance(props, dict) or not LABEL_NAME.match(str(label or "")) or label == KG_LABEL:
            errors.append(f"잘못된 노드 형식: {nid}")
            continue
        if nid in node_ids:
            errors.append(f"중복 시드 노드 ID: {nid}")
            continue
        node_ids.add(nid)
        by_id[nid] = node

    edge_keys: set[str] = set()
    for edge in edges:
        if not REL_TYPE_NAME.match(str(edge.get("type") or "")):
            errors.append(f"잘못된 관계 타입: {edge.get('type')}")
            continue
        if edge.get("source") not in node_ids or edge.get("target") not in node_ids:
            errors.append(f"끝점이 없는 관계: {edge.get('source')} -{edge.get('type')}-> {edge.get('target')}")
            continue
        key = edge_key(edge)
        if key in edge_keys:
            errors.append(f"중복 시드 관계 key: {key}")
            continue
        edge_keys.add(key)

    if errors:
        return errors

    # Verify MemoryGraph + P1 projection + feature_evidence work cleanly against this seed.
    try:
        graph = MemoryGraph(seed)
        engines = {item["name"]: item for item in graph.engines()}
        if set(engines) != {"lumi-1.0", "lumi-r2", "lumi-1.1"}:
            errors.append(f"기대한 3개 엔진(lumi-1.0, lumi-r2, lumi-1.1)과 다릅니다: {sorted(engines)}")
        graph.definitions()
        research = graph.research()
        if "PDF-W79-14" not in research.index_passages:
            errors.append("시드에 P1 구절 PDF-W79-14가 누락되었습니다.")
        fe = graph.feature_evidence("정적 공간 패턴", ["repetition", "pattern_area", "luminance_contrast"])
        if not fe:
            errors.append("시드에서 정적 공간 패턴 feature_evidence 조회 결과가 비어 있습니다.")
        o09_reasons = [e for e in edges if e["source"] == "hazard:neural_spatial_pattern" and e["type"] == "HAS_RISK_REASON"]
        if o09_reasons:
            errors.append("O09(공간 패턴)에 예상 밖 HAS_RISK_REASON 연결이 있습니다.")
        drift_node = by_id.get("metric:pattern_drift_hz")
        if not drift_node or drift_node["props"].get("text") != "무늬 위상 이동 속도(루미 R2만 기록)":
            errors.append("metric:pattern_drift_hz.text가 '무늬 위상 이동 속도(루미 R2만 기록)'과 일치하지 않습니다.")
    except Exception as exc:
        errors.append(f"시드 그래프 투영 검증 실패: {type(exc).__name__}: {exc}")

    # Also verify seed matches kg_snapshot.json + knowledge/sources/* round-trip when default files exist
    snap_path = RESOURCES_ROOT / SNAPSHOT_FILE
    if snap_path.is_file():
        try:
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            rebuilt = build_p1_delta(snap, load_sources(RESOURCES_ROOT)).seed_snapshot
            if rebuilt != seed:
                errors.append("knowledge.seed.json이 현재 kg_snapshot.json 및 sources와 일치하지 않습니다.")
        except Exception as exc:
            errors.append(f"시드-원본 정합성 검증 실패: {type(exc).__name__}: {exc}")

    return errors


def _edge_delete_allowed(edge: dict) -> bool:
    src, etype, tgt, props = edge["source"], edge["type"], edge["target"], edge["props"]
    if edge.get("key") not in ALLOWED_DELETED_EDGE_KEYS:
        return False
    if etype in IMMUTABLE_LITERATURE_EDGES:
        return False
    if src in ALLOWED_DELETED_NODE_IDS or tgt in ALLOWED_DELETED_NODE_IDS:
        return True
    if src == "engine:lumi-1.1" and etype == "CHECKS" and tgt in ("hazard:static_spatial_pattern", "hazard:dynamic_spatial_pattern"):
        return True
    if src == "engine:lumi-1.1" and etype == "CHANGED_FROM" and tgt == "engine:lumi-1.0":
        return True
    if etype == "SHOWN_AS" and props.get("engine") == "lumi-1.1" and src in ("hazard:static_spatial_pattern", "hazard:dynamic_spatial_pattern"):
        return True
    if src == "criterion:O07.contrast" and etype == "IMPLEMENTED_AS" and tgt.startswith("parameter:lumi-1.1:"):
        return True
    return False


def _edge_create_allowed(edge: dict) -> bool:
    src, etype = edge["source"], edge["type"]
    if etype in IMMUTABLE_LITERATURE_EDGES or etype not in ALLOWED_CREATED_EDGE_TYPES:
        return False
    if etype == "SUPPORTED_BY" and src not in ALLOWED_CREATED_SUPPORTED_BY_SOURCES:
        return False
    return True


def _prop_update_category(node_id: str, label: str, prop: str, old_val: Any, new_val: Any) -> str | None:
    """Return 'engine', 'code_claim', or None (disallowed)."""
    if label in IMMUTABLE_LITERATURE_LABELS:
        return None
    if label == "Claim":
        if (
            node_id == CODE_CLAIM_ID
            and prop in ALLOWED_CODE_CLAIM_PROPS
            and isinstance(old_val, str)
            and isinstance(new_val, str)
            and old_val.replace("루미 1.1", "루미 R2") == new_val
        ):
            return "code_claim"
        return None
    allowed_ids = ALLOWED_ENGINE_PROP_RULES.get((label, prop), "__DISALLOWED__")
    if allowed_ids == "__DISALLOWED__":
        return None
    if label == "CodeSymbol":
        if not node_id.startswith("code:lumi-1.1:"):
            return None
        if prop == "line" and isinstance(old_val, int) and isinstance(new_val, int):
            return "engine"
        if prop == "upstream_path" and old_val == "웹플레이어/colab/lumi11/vdcoreps/config.py" and new_val == "core/engine/runner/lumi11/config.py":
            return "engine"
        return None
    if label == "Metric" and node_id == "metric:pattern_drift_hz" and prop == "text":
        if old_val == "무늬 위상 이동 속도(루미 1.1만 기록)" and new_val == "무늬 위상 이동 속도(루미 R2만 기록)":
            return "engine"
        return None
    if allowed_ids is not None and node_id in allowed_ids:
        return "engine"
    return None


def plan_3engine_migration(seed: dict, seed_sha256: str, db_state: DatabaseState) -> ThreeEnginePlan:
    """Compute strictly scoped 3-engine/9-hazard migration plan; abort on any unexpected drift."""
    conflicts: list[str] = []
    warnings: list[str] = []

    if any(db_state.unmarked_inventory.values()):
        conflicts.append(f"예상 밖 비표시/교차 데이터 존재: {db_state.unmarked_inventory}")

    expected_nodes = {n["id"]: deepcopy(n) for n in seed["nodes"]}
    expected_edges: dict[str, dict] = {}
    for seq, edge in enumerate(seed["edges"]):
        key = edge_key(edge)
        expected_edges[key] = {
            "source": edge["source"],
            "type": edge["type"],
            "target": edge["target"],
            "key": key,
            "seq": seq,
            "props": deepcopy(edge["props"]),
        }

    id_counts = Counter(row.get("id") for row in db_state.nodes)
    for nid, cnt in sorted(id_counts.items(), key=lambda p: str(p[0])):
        if nid is None:
            conflicts.append("id 속성이 없는 LUMI 노드가 있습니다.")
        elif cnt > 1:
            conflicts.append(f"중복 노드 ID: {nid} ({cnt}개)")

    by_id = {row["id"]: row for row in db_state.nodes if row.get("id") is not None and id_counts[row["id"]] == 1}

    nodes_to_delete: list[dict] = []
    for nid in sorted(set(by_id) - set(expected_nodes)):
        row = by_id[nid]
        labels = list(row.get("labels") or ())
        if not row.get("kg_label") or len(labels) != 1:
            conflicts.append(f"삭제 대상 후보 라벨 이상: {nid} ({labels})")
            continue
        if nid in ALLOWED_DELETED_NODE_IDS and labels[0] in ("Parameter", "CodeSymbol"):
            nodes_to_delete.append({"id": nid, "label": labels[0]})
        else:
            conflicts.append(f"승인 범위 밖 삭제 대상 노드: {nid} ({labels[0]})")

    nodes_to_create: list[dict] = []
    engine_prop_updates: list[dict] = []
    code_claim_prop_updates: list[dict] = []

    for nid in sorted(expected_nodes):
        target = expected_nodes[nid]
        existing = by_id.get(nid)
        if existing is None:
            if target["label"] in ALLOWED_CREATED_NODE_LABELS:
                nodes_to_create.append({"id": nid, "label": target["label"], "props": deepcopy(target["props"])})
            else:
                conflicts.append(f"승인 범위 밖 신규 노드: {nid} ({target['label']})")
            continue

        labels = list(existing.get("labels") or ())
        if not existing.get("kg_label") or labels != [target["label"]]:
            conflicts.append(f"라벨 충돌: {nid} (현재={labels}, 기대={[target['label']]})")
            continue

        actual_props = {k: v for k, v in (existing.get("props") or {}).items() if k not in NODE_SYNC_KEYS}
        target_props = target["props"]

        extra_keys = sorted(set(actual_props) - set(target_props))
        if extra_keys:
            conflicts.append(f"승인되지 않은 속성 제거 시도: {nid} {extra_keys}")
        missing_keys = sorted(set(target_props) - set(actual_props))
        if missing_keys:
            conflicts.append(f"승인되지 않은 속성 추가 시도: {nid} {missing_keys}")

        for prop in sorted(set(actual_props) & set(target_props)):
            old_val, new_val = actual_props[prop], target_props[prop]
            if old_val == new_val:
                continue
            category = _prop_update_category(nid, target["label"], prop, old_val, new_val)
            item = {
                "id": nid,
                "label": target["label"],
                "prop": prop,
                "old_value": deepcopy(old_val),
                "patch": {prop: deepcopy(new_val)},
            }
            if category == "engine":
                engine_prop_updates.append(item)
                if nid == "metric:pattern_drift_hz" and prop == "text" and "루미 DL" in str(new_val):
                    warnings.append(
                        "metric:pattern_drift_hz.text가 시드에서 '루미 DL만 기록'으로 표기됨(실제 기록 엔진은 루미 R2)."
                    )
            elif category == "code_claim":
                code_claim_prop_updates.append(item)
            else:
                conflicts.append(f"승인 범위 밖 속성 변경(문헌/연구 보호 위반 포함): {nid} ({target['label']}).{prop}")

    seen_keys: Counter = Counter()
    edges_to_delete: list[dict] = []
    edge_seq_updates: list[dict] = []
    for row in db_state.edges:
        props = dict(row.get("props") or {})
        key = props.get("key")
        old_seq = props.get("seq")
        if not key:
            conflicts.append(f"key가 없는 LUMI 관계: {row.get('source')} -{row.get('type')}-> {row.get('target')}")
            continue
        seen_keys[key] += 1
        if seen_keys[key] > 1:
            conflicts.append(f"중복 관계 key: {key}")
            continue
        clean_props = {k: v for k, v in props.items() if k not in EDGE_SYNC_KEYS}
        live_edge = {
            "key": key,
            "source": row.get("source"),
            "type": row.get("type"),
            "target": row.get("target"),
            "props": clean_props,
        }
        target_edge = expected_edges.get(key)
        if target_edge is None:
            if _edge_delete_allowed(live_edge):
                edges_to_delete.append({"key": key, "source": live_edge["source"], "type": live_edge["type"], "target": live_edge["target"]})
            else:
                conflicts.append(
                    f"승인 범위 밖 삭제 대상 관계: {live_edge['source']} -[{live_edge['type']}]-> {live_edge['target']}"
                )
            continue
        if (live_edge["source"], live_edge["type"], live_edge["target"], clean_props) != (
            target_edge["source"], target_edge["type"], target_edge["target"], target_edge["props"],
        ):
            conflicts.append(
                f"승인 범위 밖 관계 내용 차이: {live_edge['source']} -[{live_edge['type']}]-> {live_edge['target']}"
            )
            continue
        if old_seq != target_edge["seq"]:
            if isinstance(old_seq, int):
                edge_seq_updates.append({
                    "key": key,
                    "source": target_edge["source"],
                    "type": target_edge["type"],
                    "target": target_edge["target"],
                    "old_seq": old_seq,
                    "new_seq": target_edge["seq"],
                })
            else:
                conflicts.append(f"관계 seq 형식 오류: {key} ({old_seq})")

    edges_to_create: list[dict] = []
    for key in sorted(expected_edges, key=lambda k: expected_edges[k]["seq"]):
        if key not in seen_keys:
            edge = expected_edges[key]
            if _edge_create_allowed(edge):
                edges_to_create.append(deepcopy(edge))
            else:
                conflicts.append(f"승인 범위 밖 신규 관계: {edge['source']} -[{edge['type']}]-> {edge['target']}")

    # 부분 적용된 불완전 상태 차단: 완전히 미적용(86/24/190/56/71/3/520) 또는 완료(0/0/0/0/0/0/0)만 허용
    counts = (
        len(nodes_to_create), len(nodes_to_delete),
        len(edges_to_create), len(edges_to_delete),
        len(engine_prop_updates), len(code_claim_prop_updates),
        len(edge_seq_updates),
    )
    if not conflicts and counts not in ((0, 0, 0, 0, 0, 0, 0), EXPECTED_FULL_COUNTS):
        conflicts.append(
            f"예정 변경 건수가 승인된 전체 3엔진·9유형 차이와 다릅니다: actual={counts}, expected={EXPECTED_FULL_COUNTS}"
        )

    target_hash = compute_seed_state_hash(seed, unmarked_inventory=db_state.unmarked_inventory)
    return ThreeEnginePlan(
        seed_sha256=seed_sha256,
        before_state_hash=db_state.state_hash,
        target_state_hash=target_hash,
        nodes_to_create=tuple(nodes_to_create),
        nodes_to_delete=tuple(nodes_to_delete),
        edges_to_create=tuple(edges_to_create),
        edges_to_delete=tuple(edges_to_delete),
        engine_prop_updates=tuple(engine_prop_updates),
        code_claim_prop_updates=tuple(code_claim_prop_updates),
        edge_seq_updates=tuple(edge_seq_updates),
        conflicts=tuple(conflicts),
        warnings=tuple(warnings),
        unmarked_inventory=db_state.unmarked_inventory,
    )


def verify_approval(
    approval: ThreeEngineApproval,
    *,
    actual_uri: str,
    actual_database: str,
    plan: ThreeEnginePlan,
) -> None:
    if not approval.approve_write:
        raise MigrationError("실제 쓰기 승인 옵션(--approve-3engine-write)이 없어 중단했습니다.")
    if plan.code_claim_prop_updates and not approval.approve_code_claim_label:
        raise MigrationError(
            f"코드 출처 Claim({CODE_CLAIM_ID}) 라벨 변경 {len(plan.code_claim_prop_updates)}건이 포함되어 "
            "--approve-code-claim-label 명시 승인이 필요합니다."
        )
    if approval.target_uri.strip() != actual_uri.strip():
        raise MigrationError("지정한 --target-uri가 설정의 대상 URI와 일치하지 않아 중단했습니다.")
    if approval.target_database.strip() != actual_database.strip():
        raise MigrationError("지정한 --target-database가 설정의 대상 DB와 일치하지 않아 중단했습니다.")
    if approval.expected_seed_sha256.strip().lower() != plan.seed_sha256.lower():
        raise MigrationError("지정한 --expected-seed-sha256이 시드 파일 SHA-256과 일치하지 않아 중단했습니다.")
    if approval.expected_before_hash.strip().lower() != plan.before_state_hash.lower():
        raise MigrationError("지정한 --expected-before-hash가 현재 DB 상태 해시와 일치하지 않아 중단했습니다.")
    if approval.expected_target_hash.strip().lower() != plan.target_state_hash.lower():
        raise MigrationError("지정한 --expected-target-hash가 목표 상태 해시와 일치하지 않아 중단했습니다.")


def preflight_3engine(driver, database: str, plan: ThreeEnginePlan) -> int:
    statements: list[tuple[str, dict]] = [(stmt, {}) for stmt in READ_STATEMENTS]
    statements += [(stmt, {"hazard": "", "ids": []}) for stmt in READ_QUERIES]
    if plan.edges_to_delete:
        statements.append((DELETE_EDGE_CAS, {"rows": []}))
    if plan.nodes_to_delete:
        statements.append((DELETE_ISOLATED_NODE_CAS, {"rows": []}))
    for label in sorted({n["label"] for n in plan.nodes_to_create}):
        if not LABEL_NAME.match(label) or label == KG_LABEL:
            raise MigrationError(f"허용되지 않은 노드 라벨입니다: {label}")
        statements.append((CREATE_NODE_TEMPLATE.format(label=label), {"rows": []}))
    for rel_type in sorted({e["type"] for e in plan.edges_to_create}):
        if not REL_TYPE_NAME.match(rel_type):
            raise MigrationError(f"허용되지 않은 관계 타입입니다: {rel_type}")
        statements.append((CREATE_EDGE_TEMPLATE.format(rel_type=rel_type), {"rows": []}))
    if plan.all_prop_updates:
        statements.append((UPDATE_PROP_CAS, {"rows": []}))
    if plan.edge_seq_updates:
        statements.append((UPDATE_EDGE_SEQ_CAS, {"rows": []}))
    for stmt, params in statements:
        _run_read(driver, database, explain_text(stmt), params)
    return len(statements)


def apply_3engine_migration(
    driver,
    database: str,
    seed: dict,
    seed_sha256: str,
    approval: ThreeEngineApproval,
    *,
    actual_uri: str,
) -> ThreeEngineReport:
    """Apply strictly scoped 3-engine/9-hazard migration in one atomic transaction."""
    before_state = read_database_state(driver, database)
    plan = plan_3engine_migration(seed, seed_sha256, before_state)
    verify_approval(approval, actual_uri=actual_uri, actual_database=database, plan=plan)
    if plan.conflicts:
        raise MigrationConflictError(plan.conflicts)

    if plan.already_migrated:
        return ThreeEngineReport(
            applied=False,
            already_migrated=True,
            seed_sha256=seed_sha256,
            before_state_hash=before_state.state_hash,
            after_state_hash=before_state.state_hash,
            explained_statements=0,
            nodes_created=0,
            nodes_deleted=0,
            edges_created=0,
            edges_deleted=0,
            engine_props_updated=0,
            code_claim_props_updated=0,
            seqs_updated=0,
            unmarked_inventory=before_state.unmarked_inventory,
        )

    explained = preflight_3engine(driver, database, plan)

    edges_deleted = 0
    nodes_deleted = 0
    nodes_created = 0
    edges_created = 0
    props_updated = 0
    seqs_updated = 0

    with driver.session(database=database) as session:
        tx = session.begin_transaction()
        try:
            # 1) 정밀 키 기반 구형 관계 삭제 (먼저 관계 제거 후 고립 노드만 삭제)
            if plan.edges_to_delete:
                edges_deleted = _count(
                    [r.data() for r in tx.run(DELETE_EDGE_CAS, {"rows": list(plan.edges_to_delete)})]
                )
                if edges_deleted != len(plan.edges_to_delete):
                    raise MigrationConflictError(
                        [f"구형 관계 삭제 건수 불일치: {edges_deleted} != {len(plan.edges_to_delete)}"]
                    )

            # 2) 고립된 구형 lumi-1.1 패턴 노드 삭제 (NOT (n)--() 조건 강제)
            if plan.nodes_to_delete:
                nodes_deleted = _count(
                    [r.data() for r in tx.run(DELETE_ISOLATED_NODE_CAS, {"rows": list(plan.nodes_to_delete)})]
                )
                if nodes_deleted != len(plan.nodes_to_delete):
                    raise MigrationConflictError(
                        [f"구형 노드 삭제 건수 불일치(잔여 관계 또는 동시 변경): {nodes_deleted} != {len(plan.nodes_to_delete)}"]
                    )

            # 3) 신규 노드 생성 (라벨별 그룹)
            by_label: dict[str, list[dict]] = {}
            for node in plan.nodes_to_create:
                by_label.setdefault(node["label"], []).append({"id": node["id"], "props": node["props"]})
            for label in sorted(by_label):
                rows = by_label[label]
                cnt = _count([r.data() for r in tx.run(CREATE_NODE_TEMPLATE.format(label=label), {"rows": rows})])
                if cnt != len(rows):
                    raise MigrationConflictError([f"신규 노드 생성 건수 불일치({label}): {cnt} != {len(rows)}"])
                nodes_created += cnt

            # 4) 기존 노드 속성 CAS 갱신
            if plan.all_prop_updates:
                props_updated = _count(
                    [r.data() for r in tx.run(UPDATE_PROP_CAS, {"rows": list(plan.all_prop_updates)})]
                )
                if props_updated != len(plan.all_prop_updates):
                    raise MigrationConflictError(
                        [f"속성 CAS 갱신 건수 불일치(현재값 변동): {props_updated} != {len(plan.all_prop_updates)}"]
                    )

            # 5) 기존 관계 seq CAS 갱신
            if plan.edge_seq_updates:
                seqs_updated = _count(
                    [r.data() for r in tx.run(UPDATE_EDGE_SEQ_CAS, {"rows": list(plan.edge_seq_updates)})]
                )
                if seqs_updated != len(plan.edge_seq_updates):
                    raise MigrationConflictError(
                        [f"관계 seq CAS 갱신 건수 불일치: {seqs_updated} != {len(plan.edge_seq_updates)}"]
                    )

            # 6) 신규 관계 생성 (타입별 그룹)
            by_type: dict[str, list[dict]] = {}
            for edge in plan.edges_to_create:
                by_type.setdefault(edge["type"], []).append(edge)
            for rel_type in sorted(by_type):
                rows = by_type[rel_type]
                cnt = _count([r.data() for r in tx.run(CREATE_EDGE_TEMPLATE.format(rel_type=rel_type), {"rows": rows})])
                if cnt != len(rows):
                    raise MigrationConflictError([f"신규 관계 생성 건수 불일치({rel_type}): {cnt} != {len(rows)}"])
                edges_created += cnt

            # 7) 커밋 전 트랜잭션 내부 목표 상태 해시 및 비표시 인벤토리 검증
            in_tx_state = _read_state_in_tx(tx)
            if in_tx_state.state_hash != plan.target_state_hash:
                raise MigrationConflictError([
                    f"커밋 전 목표 state_hash 불일치: actual={in_tx_state.state_hash} != target={plan.target_state_hash}"
                ])
            if in_tx_state.unmarked_inventory != before_state.unmarked_inventory:
                raise MigrationConflictError(["커밋 전 비표시 노드/관계 또는 교차 연결 수가 변했습니다."])
            tx.commit()
        except Exception:
            tx.rollback()
            raise

    # 8) 커밋 후 읽기 전용 상태 해시 + 런타임 조회 계약 확인
    after_state = read_database_state(driver, database)
    if after_state.state_hash != plan.target_state_hash:
        raise MigrationConflictError([
            f"커밋 후 state_hash 불일치: actual={after_state.state_hash} != target={plan.target_state_hash}"
        ])
    if after_state.unmarked_inventory != before_state.unmarked_inventory:
        raise MigrationConflictError(["커밋 후 비표시 노드/관계 또는 교차 연결 수가 변했습니다."])

    kg = Neo4jKnowledgeGraph(driver, database)
    if {e["name"] for e in kg.engines()} != {"lumi-1.0", "lumi-r2", "lumi-1.1"}:
        raise MigrationConflictError(["커밋 후 Neo4j engines() 조회 결과가 3엔진과 일치하지 않습니다."])
    if not kg.feature_evidence("정적 공간 패턴", ["repetition", "pattern_area"]):
        raise MigrationConflictError(["커밋 후 Neo4j feature_evidence() 조회 결과가 비어 있습니다."])

    return ThreeEngineReport(
        applied=True,
        already_migrated=False,
        seed_sha256=seed_sha256,
        before_state_hash=before_state.state_hash,
        after_state_hash=after_state.state_hash,
        explained_statements=explained,
        nodes_created=nodes_created,
        nodes_deleted=nodes_deleted,
        edges_created=edges_created,
        edges_deleted=edges_deleted,
        engine_props_updated=len(plan.engine_prop_updates),
        code_claim_props_updated=len(plan.code_claim_prop_updates),
        seqs_updated=seqs_updated,
        unmarked_inventory=after_state.unmarked_inventory,
    )


def verify_backup_file(backup_path: Path, expected_state_hash: str) -> str:
    """Verify backup JSON integrity, sidecar .sha256 match, and live DB state_hash alignment."""
    if not backup_path.is_file():
        raise MigrationError(f"백업 파일을 찾을 수 없습니다: {backup_path}")
    actual_sha = sha256(backup_path.read_bytes()).hexdigest()
    sidecar = backup_path.with_name(backup_path.name + ".sha256")
    if sidecar.is_file():
        recorded = sidecar.read_text(encoding="utf-8").strip().split()[0].lower()
        if recorded != actual_sha.lower():
            raise MigrationError(f"백업 SHA-256 불일치: sidecar={recorded} != actual={actual_sha}")
    payload = json.loads(backup_path.read_text(encoding="utf-8"))
    recomputed = compute_state_hash(
        payload["nodes"],
        payload["edges"],
        **payload["unmarked_inventory"],
    )
    if payload.get("state_hash") != recomputed:
        raise MigrationError("백업 파일 내부 state_hash 무결성 검증에 실패했습니다.")
    if recomputed.lower() != expected_state_hash.lower():
        raise MigrationError(
            f"백업 state_hash({recomputed})가 현재 DB state_hash({expected_state_hash})와 일치하지 않습니다."
        )
    return actual_sha


def save_backup(db_state: DatabaseState, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "state_hash": db_state.state_hash,
        "unmarked_inventory": db_state.unmarked_inventory,
        "node_count": len(db_state.nodes),
        "edge_count": len(db_state.edges),
        "nodes": sorted(db_state.nodes, key=lambda n: str(n.get("id"))),
        "edges": sorted(
            db_state.edges,
            key=lambda e: (e.get("props", {}).get("seq", -1), str(e.get("props", {}).get("key"))),
        ),
    }
    raw = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    out_path.write_text(raw, encoding="utf-8")
    digest = sha256(out_path.read_bytes()).hexdigest()
    out_path.with_name(out_path.name + ".sha256").write_text(f"{digest}  {out_path.name}\n", encoding="utf-8")
    return digest


def _safe(text: str, settings) -> str:
    for secret in (settings.password, settings.uri, settings.uri.split("://")[-1]):
        if secret:
            text = text.replace(secret, "***")
    return text[:300]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LUMI V3 3엔진·9유형 Neo4j 안전 이관 도구(기본: dry-run)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="기본값: Neo4j 접속 없이 시드 구조와 목표 해시만 검증")
    mode.add_argument("--inspect-db", action="store_true", help="읽기 전용: 대상 DB 상태 해시·변경 계획·충돌 점검")
    mode.add_argument("--apply", action="store_true", help="실제 쓰기: 명시적 승인 인자와 모든 해시 일치 필요")

    parser.add_argument("--seed", default=str(DEFAULT_SEED_PATH), help="목표 knowledge.seed.json 경로")
    parser.add_argument("--env-file", default="", help="접속 정보를 읽을 .env 경로(미지정 시 환경변수 -> APP_ROOT/.env)")
    parser.add_argument("--backup-out", default="", help="--inspect-db 시 읽기 전용 전체 JSON 백업 저장 경로")
    parser.add_argument("--verify-backup", default="", help="--inspect-db/--apply 시 백업 파일 무결성 및 현재 DB 해시 일치 검증")
    parser.add_argument("--preflight-explain", action="store_true", help="--inspect-db 시 읽기 전용 Cypher EXPLAIN 사전 점검 수행")
    parser.add_argument("--approve-3engine-write", action="store_true", help="--apply 시 실제 DB 쓰기 명시 승인")
    parser.add_argument("--approve-code-claim-label", action="store_true", help="코드 출처 claim:LUMI11-1 라벨 변경 명시 승인")
    parser.add_argument("--target-uri", default="", help="승인 대상 NEO4J_URI")
    parser.add_argument("--target-database", default="", help="승인 대상 NEO4J_DATABASE")
    parser.add_argument("--expected-seed-sha256", default="", help="승인된 시드 파일 SHA-256")
    parser.add_argument("--expected-before-hash", default="", help="--inspect-db에서 확인한 현재 DB state_hash")
    parser.add_argument("--expected-target-hash", default="", help="--dry-run/--inspect-db에서 확인한 목표 state_hash")
    return parser


def main(argv=None, *, connect=None, env_file=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    seed_path = Path(args.seed)
    if not seed_path.is_file():
        print(f"시드 파일을 찾을 수 없습니다: {seed_path}", file=sys.stderr)
        return 1
    seed_bytes = seed_path.read_bytes()
    seed_sha = sha256(seed_bytes).hexdigest()
    seed = json.loads(seed_bytes.decode("utf-8"))

    seed_errors = validate_seed(seed)
    if seed_errors:
        for err in seed_errors:
            print(err, file=sys.stderr)
        return 1

    target_hash = compute_seed_state_hash(seed)
    print(f"시드 파일 SHA-256: {seed_sha}")
    print(f"목표 시드 요약: 노드 {len(seed['nodes'])}개 · 관계 {len(seed['edges'])}개 · target_state_hash={target_hash}")

    if not args.inspect_db and not args.apply:
        print("--dry-run: Neo4j에 접속하지 않았습니다.")
        return 0

    if args.apply:
        missing = [
            flag
            for flag, value in (
                ("--approve-3engine-write", args.approve_3engine_write),
                ("--target-uri", args.target_uri),
                ("--target-database", args.target_database),
                ("--expected-seed-sha256", args.expected_seed_sha256),
                ("--expected-before-hash", args.expected_before_hash),
                ("--expected-target-hash", args.expected_target_hash),
            )
            if not value
        ]
        if missing:
            parser.error(f"--apply에는 명시적 승인 인자가 필요합니다: {', '.join(missing)}")
    elif args.inspect_db:
        missing = [
            flag for flag, value in (("--target-uri", args.target_uri), ("--target-database", args.target_database))
            if not value
        ]
        if missing:
            parser.error(f"--inspect-db에는 대상 확인 인자가 필요합니다: {', '.join(missing)}")

    effective_env = env_file if env_file is not None else (Path(args.env_file) if args.env_file else None)
    try:
        settings = neo4j_settings(effective_env)
    except KGBackendError as exc:
        print(exc, file=sys.stderr)
        return 2

    if args.target_uri.strip() != settings.uri.strip() or args.target_database.strip() != settings.database.strip():
        print("지정한 --target-uri 또는 --target-database가 설정과 일치하지 않아 접속을 중단했습니다.", file=sys.stderr)
        return 1

    try:
        driver = (connect or open_driver)(settings)
    except KGBackendError as exc:
        print(exc, file=sys.stderr)
        return 2

    try:
        try:
            driver.verify_connectivity()
        except Exception as exc:
            print(f"Neo4j에 연결하지 못했습니다({type(exc).__name__}). {PAUSED_HINT}", file=sys.stderr)
            return 2

        if args.inspect_db:
            db_state = read_database_state(driver, settings.database)
            if args.backup_out:
                digest = save_backup(db_state, Path(args.backup_out))
                print(f"읽기 전용 백업 저장 완료: {args.backup_out} (SHA-256={digest})")
            if args.verify_backup:
                bsha = verify_backup_file(Path(args.verify_backup), db_state.state_hash)
                print(f"백업 무결성 및 현재 DB state_hash 일치 확인: SHA-256={bsha}")
            plan = plan_3engine_migration(seed, seed_sha, db_state)
            inv = plan.unmarked_inventory
            print(f"현재 DB: 노드 {len(db_state.nodes)}개 · 관계 {len(db_state.edges)}개 · before_state_hash={plan.before_state_hash}")
            print(
                f"비표시 인벤토리(보존 대상): 노드 {inv['unmarked_nodes']}개 · "
                f"관계 {inv['unmarked_edges']}개 · 교차 연결 {inv['cross_edges']}개"
            )
            print(
                f"예정 변경: 노드 +{len(plan.nodes_to_create)} / -{len(plan.nodes_to_delete)}, "
                f"관계 +{len(plan.edges_to_create)} / -{len(plan.edges_to_delete)}, "
                f"엔진·유형 속성 갱신 {len(plan.engine_prop_updates)}건, "
                f"코드 출처 Claim({CODE_CLAIM_ID}) 라벨 갱신 {len(plan.code_claim_prop_updates)}건, "
                f"관계 seq 이동 {len(plan.edge_seq_updates)}건, 학술 문헌 변경 0건"
            )
            for warning in plan.warnings:
                print(f"주의: {warning}")
            if plan.conflicts:
                print(f"충돌 {len(plan.conflicts)}건 감지(쓰기 불가):", file=sys.stderr)
                for msg in plan.conflicts[:SHOWN_CONFLICTS]:
                    print(f"  - {msg}", file=sys.stderr)
                return 1
            if args.preflight_explain and not plan.already_migrated:
                explained = preflight_3engine(driver, settings.database, plan)
                print(f"Cypher EXPLAIN 사전 점검 통과: {explained}건 (읽기 전용)")
            if plan.already_migrated:
                print("이미 3엔진·9유형 목표 상태와 일치합니다(쓰기 0건).")
            else:
                print("충돌 0건: 승인 후 --apply 실행 가능 상태입니다.")
            return 0

        if args.verify_backup:
            before_now = read_database_state(driver, settings.database)
            bsha = verify_backup_file(Path(args.verify_backup), before_now.state_hash)
            print(f"이관 직전 백업 무결성 확인 완료: SHA-256={bsha}")

        approval = ThreeEngineApproval(
            approve_write=args.approve_3engine_write,
            approve_code_claim_label=args.approve_code_claim_label,
            target_uri=args.target_uri,
            target_database=args.target_database,
            expected_seed_sha256=args.expected_seed_sha256,
            expected_before_hash=args.expected_before_hash,
            expected_target_hash=args.expected_target_hash,
        )
        try:
            report = apply_3engine_migration(
                driver,
                settings.database,
                seed,
                seed_sha,
                approval,
                actual_uri=settings.uri,
            )
        except MigrationError as exc:
            print(_safe(str(exc), settings), file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"Neo4j 이관 실행 중 오류가 발생했습니다({type(exc).__name__}).", file=sys.stderr)
            return 2

        if report.already_migrated:
            print(f"이미 이관 완료 상태입니다(쓰기 0건 · state_hash={report.after_state_hash}).")
        else:
            print(
                f"3엔진·9유형 이관 완료: EXPLAIN {report.explained_statements}건, "
                f"노드 +{report.nodes_created}/-{report.nodes_deleted}, "
                f"관계 +{report.edges_created}/-{report.edges_deleted}, "
                f"속성(엔진 {report.engine_props_updated} + 코드Claim {report.code_claim_props_updated}), "
                f"seq {report.seqs_updated}건, after_state_hash={report.after_state_hash}"
            )
        return 0
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
