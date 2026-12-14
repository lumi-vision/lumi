"""Offline P1 seed and pure-Python additive delta/plan validation.

This module lives in the runtime package and contains ZERO Neo4j write Cypher or driver I/O.
Actual Neo4j read/write execution for P1 migration is isolated in scripts/knowledge/p1_migrate.py.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha1, sha256
import json
import re
from typing import Any, Collection, Mapping

from .graph import MemoryGraph
from .neo4j_backend import KG_LABEL, MARK_KEY

LABEL_NAME = re.compile(r"^[A-Z][A-Za-z]*$")
NODE_SYNC_KEYS = ("id", MARK_KEY)
EDGE_SYNC_KEYS = ("key", "seq", MARK_KEY)


class MigrationError(RuntimeError):
    """Base error for P1 migration validation, approval, or execution failures."""


class MigrationConflictError(MigrationError):
    """Raised when DB state conflicts with approved P1 baseline or additive rules."""

    def __init__(self, conflicts: Collection[str]) -> None:
        self.conflicts = tuple(conflicts)
        summary = "; ".join(self.conflicts[:5])
        if len(self.conflicts) > 5:
            summary += f" (외 {len(self.conflicts) - 5}건)"
        super().__init__(f"P1 이관 충돌({len(self.conflicts)}건): {summary}")


@dataclass(frozen=True)
class P1Delta:
    """Verified additive-only delta between V2.5 snapshot and P1 seed."""

    base_snapshot: dict
    seed_snapshot: dict
    source_digest: str
    created_nodes: tuple[dict, ...]
    property_patches: tuple[dict, ...]
    base_nodes: dict[str, dict]
    seed_nodes: dict[str, dict]
    expected_edges: dict[str, tuple[str, dict]]

    @property
    def added_property_count(self) -> int:
        return sum(len(item["props"]) for item in self.property_patches)


@dataclass(frozen=True)
class DatabaseState:
    """Read-only snapshot of target DB LUMI graph and preserved non-LUMI inventory."""

    nodes: tuple[dict, ...]
    edges: tuple[dict, ...]
    unmarked_nodes: int
    unmarked_edges: int
    cross_edges: int
    state_hash: str

    @property
    def unmarked_inventory(self) -> dict[str, int]:
        return {
            "unmarked_nodes": self.unmarked_nodes,
            "unmarked_edges": self.unmarked_edges,
            "cross_edges": self.cross_edges,
        }


@dataclass(frozen=True)
class MigrationPlan:
    """Computed additive plan against a specific DB state."""

    source_digest: str
    state_hash: str
    nodes_to_create: tuple[dict, ...]
    property_patches: tuple[dict, ...]
    constraints: tuple[tuple[str, str], ...]
    conflicts: tuple[str, ...]
    preserved_extra_nodes: tuple[str, ...]
    preserved_extra_edges: tuple[str, ...]
    unmarked_inventory: dict[str, int]

    @property
    def already_migrated(self) -> bool:
        return not self.conflicts and not self.nodes_to_create and not self.property_patches

    @property
    def pending_property_count(self) -> int:
        return sum(len(item["props"]) for item in self.property_patches)


@dataclass(frozen=True)
class MigrationApproval:
    """Explicit operator approval required before any DB write."""

    approve_write: bool
    target_uri: str
    target_database: str
    expected_digest: str
    expected_state_hash: str


@dataclass(frozen=True)
class MigrationReport:
    """Result of applying (or skipping an already-migrated) P1 migration."""

    applied: bool
    already_migrated: bool
    source_digest: str
    before_state_hash: str
    after_state_hash: str
    explained_statements: int
    constraints_ensured: tuple[str, ...]
    nodes_created: int
    nodes_patched: int
    props_added: int
    unmarked_inventory: dict[str, int]


def p1_seed(snapshot, sources):
    """Deterministic input for kg_sync.plan. Validate the round trip before any driver is opened."""
    seed = deepcopy(snapshot)
    data = sources["knowledge"]
    research, pdf = sources["research"], sources["pdf"]
    props = {node["id"]: node["props"] for node in seed["nodes"]}
    metadata = {k: data[k] for k in ("schema_version", "knowledge_version", "scope")}
    metadata.update(
        revision=1, source_digest=sha256(json.dumps(
            [snapshot, data, research, pdf], ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        definition_ids=[n["id"] for n in data["nodes"]],
        rule_ids=[r["id"] for r in research["rules"]],
        claim_ids=[c["id"] for c in research["sources"]],
        document_ids=[d["id"] for d in pdf["documents"]],
    )
    seed["nodes"].append({"id": "knowledge:approved", "label": "KnowledgeSet", "props": metadata})
    for rule in research["rules"]:
        target = props["rule:" + rule["id"]]
        # SUPPORTED_BY also includes mapping-only references. Keep the original search list separate.
        target["answer_sources"] = list(rule["sources"])
        if "components" in rule:
            target["components"] = list(rule["components"])
    for card in research["sources"]:
        target = props["claim:" + card["id"]]
        target["original_url"] = card["url"]
        evidence = card["evidence"]
        if evidence["source_type"] == "web_snapshot":
            target["web_section"] = evidence["section"]
            for key in ("snapshot", "sha256"):
                if evidence[key] is not None:
                    target[key] = evidence[key]
    for doc in pdf["documents"]:
        code = doc["id"]
        props["document:" + code]["passage_count"] = len(doc["passages"])
        for i, row in enumerate(doc["passages"], 1):
            target = props[f"passage:{code}#{i}"]
            prefix = f"PDF-{code}-{i}"
            scope = pdf["passage_metadata"].get(prefix, {})
            target["index_prefix"] = prefix
            target["card_ids"] = list(row[3])
            target["scope_mode"] = "restricted" if "rules" in scope else "inherited"
            if "rules" in scope:
                target["allowed_rules"] = list(scope["rules"])
            if not row[5]:
                target["end"] = ""
    memory = MemoryGraph(seed)
    definitions = memory.definitions().model_dump()
    if definitions["nodes"] != data["nodes"] or definitions["edges"] != data["edges"]:
        raise ValueError("정의 또는 출처 순서가 원본과 다릅니다.")
    graph = memory.research()
    if (list(graph.rules.values()) != research["rules"] or list(graph.cards.values()) != research["sources"]
            or graph.passage_metadata != pdf["passage_metadata"]):
        raise ValueError("규칙·카드·구절 검색 범위가 원본과 다릅니다.")
    for doc in pdf["documents"]:
        actual = graph.documents[doc["id"]]
        if any(actual[k] != v for k, v in doc.items() if k != "passages"):
            raise ValueError(f"문서 출처가 원본과 다릅니다: {doc['id']}")
        for a, b in zip(actual["passages"], doc["passages"], strict=True):
            # Long extraction anchors stay in the offline manifest. The KG stores short locations only.
            if a[:4] != b[:4]:
                raise ValueError(f"페이지·절·카드 연결이 원본과 다릅니다: {doc['id']}")
    return seed


def edge_key(edge: Mapping[str, Any]) -> str:
    """Deterministic key matching scripts/knowledge/kg_sync.edge_key."""
    raw = json.dumps(
        [edge["source"], edge["type"], edge["target"], edge["props"]],
        ensure_ascii=False,
        sort_keys=True,
    )
    return sha1(raw.encode("utf-8")).hexdigest()


def build_p1_delta(base_snapshot: dict, sources: dict) -> P1Delta:
    """Compute and verify the strictly additive delta produced by p1_seed()."""
    seed = p1_seed(base_snapshot, sources)
    if seed["edges"] != base_snapshot["edges"]:
        raise MigrationError("P1 이관은 기존 관계 583개를 변경하거나 삭제할 수 없습니다.")

    base_nodes = {node["id"]: deepcopy(node) for node in base_snapshot["nodes"]}
    seed_nodes = {node["id"]: deepcopy(node) for node in seed["nodes"]}

    removed_nodes = sorted(set(base_nodes) - set(seed_nodes))
    if removed_nodes:
        raise MigrationError(f"P1 시드에서 기준 노드가 제거되었습니다: {removed_nodes[:5]}")

    created_nodes: list[dict] = []
    for node in seed["nodes"]:
        if node["id"] not in base_nodes:
            label = node["label"]
            if not LABEL_NAME.match(label) or label == KG_LABEL:
                raise MigrationError(f"허용되지 않은 신규 라벨입니다: {label}")
            created_nodes.append(deepcopy(node))

    property_patches: list[dict] = []
    for node_id in sorted(base_nodes):
        base_node, seed_node = base_nodes[node_id], seed_nodes[node_id]
        if base_node["label"] != seed_node["label"]:
            raise MigrationError(f"P1 시드에서 기존 노드 라벨이 변경되었습니다: {node_id}")
        base_props, seed_props = base_node["props"], seed_node["props"]
        removed_keys = sorted(set(base_props) - set(seed_props))
        if removed_keys:
            raise MigrationError(f"P1 시드에서 기존 속성이 제거되었습니다: {node_id} {removed_keys}")
        modified_keys = sorted(k for k in base_props if base_props[k] != seed_props[k])
        if modified_keys:
            raise MigrationError(f"P1 시드에서 기존 속성 값이 변경되었습니다: {node_id} {modified_keys}")
        added = {k: deepcopy(seed_props[k]) for k in sorted(seed_props) if k not in base_props}
        if added:
            property_patches.append({"id": node_id, "label": base_node["label"], "props": added})

    expected_edges: dict[str, tuple[str, dict]] = {}
    for seq, edge in enumerate(base_snapshot["edges"]):
        key = edge_key(edge)
        expected_edges[key] = (
            edge["type"],
            {
                "source": edge["source"],
                "target": edge["target"],
                "key": key,
                "seq": seq,
                "props": deepcopy(edge["props"]),
            },
        )

    knowledge_set = seed_nodes.get("knowledge:approved")
    if knowledge_set is None or "source_digest" not in knowledge_set["props"]:
        raise MigrationError("P1 시드에 knowledge:approved source_digest가 없습니다.")

    return P1Delta(
        base_snapshot=deepcopy(base_snapshot),
        seed_snapshot=seed,
        source_digest=str(knowledge_set["props"]["source_digest"]),
        created_nodes=tuple(created_nodes),
        property_patches=tuple(property_patches),
        base_nodes=base_nodes,
        seed_nodes=seed_nodes,
        expected_edges=expected_edges,
    )


def compute_state_hash(
    nodes: Collection[Mapping[str, Any]],
    edges: Collection[Mapping[str, Any]],
    *,
    unmarked_nodes: int,
    unmarked_edges: int,
    cross_edges: int,
) -> str:
    """Order-independent SHA-256 hash of LUMI graph state + non-LUMI inventory."""
    canon_nodes = sorted(
        (
            {
                "id": row.get("id"),
                "kg_label": bool(row.get("kg_label")),
                "labels": sorted(row.get("labels") or ()),
                "props": dict(row.get("props") or {}),
            }
            for row in nodes
        ),
        key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True),
    )
    canon_edges = sorted(
        (
            {
                "source": row.get("source"),
                "type": row.get("type"),
                "target": row.get("target"),
                "props": dict(row.get("props") or {}),
            }
            for row in edges
        ),
        key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True),
    )
    payload = {
        "nodes": canon_nodes,
        "edges": canon_edges,
        "unmarked_nodes": int(unmarked_nodes),
        "unmarked_edges": int(unmarked_edges),
        "cross_edges": int(cross_edges),
    }
    return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def plan_p1_migration(
    delta: P1Delta,
    db_state: DatabaseState,
    *,
    allowed_extra_node_ids: Collection[str] = (),
    allowed_extra_edge_keys: Collection[str] = (),
) -> MigrationPlan:
    """Compare target DB state against approved P1 delta and collect any conflicts."""
    conflicts: list[str] = []
    preserved_extra_nodes: list[str] = []
    preserved_extra_edges: list[str] = []
    allowed_nodes = set(allowed_extra_node_ids)
    allowed_edges = set(allowed_extra_edge_keys)

    patch_by_id = {item["id"]: item for item in delta.property_patches}
    created_by_id = {node["id"]: node for node in delta.created_nodes}

    id_counts = Counter(row.get("id") for row in db_state.nodes)
    for node_id, count in sorted(id_counts.items(), key=lambda pair: str(pair[0])):
        if node_id is None:
            conflicts.append("id 속성이 없는 LUMI 노드가 있습니다.")
        elif count > 1:
            conflicts.append(f"중복 노드 ID: {node_id} ({count}개)")

    by_id: dict[str, dict] = {}
    for row in db_state.nodes:
        node_id = row.get("id")
        if node_id is None or id_counts[node_id] > 1:
            continue
        by_id[node_id] = row

    for node_id in sorted(by_id):
        if node_id not in delta.seed_nodes:
            if node_id in allowed_nodes:
                preserved_extra_nodes.append(node_id)
            else:
                conflicts.append(f"예상 밖 LUMI 노드(쓰기 중단): {node_id}")

    nodes_to_create: list[dict] = []
    for node_id, expected_node in created_by_id.items():
        existing = by_id.get(node_id)
        if existing is None:
            nodes_to_create.append(deepcopy(expected_node))
            continue
        labels = list(existing.get("labels") or ())
        if not existing.get("kg_label") or labels != [expected_node["label"]]:
            conflicts.append(f"신규 노드 라벨 충돌: {node_id} (현재={labels}, 기대={[expected_node['label']]})")
            continue
        actual_props = {k: v for k, v in (existing.get("props") or {}).items() if k not in NODE_SYNC_KEYS}
        if actual_props != expected_node["props"]:
            conflicts.append(f"기존 신규 노드 속성 충돌(덮어쓰기 금지): {node_id}")

    pending_patches: list[dict] = []
    for node_id in sorted(delta.base_nodes):
        base_node = delta.base_nodes[node_id]
        existing = by_id.get(node_id)
        if existing is None:
            conflicts.append(f"기준 노드 누락: {node_id}")
            continue
        labels = list(existing.get("labels") or ())
        if not existing.get("kg_label") or labels != [base_node["label"]]:
            conflicts.append(f"라벨 충돌: {node_id} (현재={labels}, 기대={[base_node['label']]})")
            continue
        actual_props = {k: v for k, v in (existing.get("props") or {}).items() if k not in NODE_SYNC_KEYS}
        base_props = base_node["props"]
        added_props = patch_by_id[node_id]["props"] if node_id in patch_by_id else {}
        allowed_keys = set(base_props) | set(added_props)

        extra_keys = sorted(set(actual_props) - allowed_keys)
        if extra_keys:
            conflicts.append(f"승인되지 않은 기존 속성 존재(덮어쓰기 금지): {node_id} {extra_keys}")

        for key, expected_val in sorted(base_props.items()):
            if key not in actual_props or actual_props[key] != expected_val:
                conflicts.append(f"원본과 다른 승인 속성: {node_id}.{key}")

        needed_for_node: dict[str, Any] = {}
        for key, expected_val in sorted(added_props.items()):
            if key not in actual_props:
                needed_for_node[key] = deepcopy(expected_val)
            elif actual_props[key] != expected_val:
                conflicts.append(f"기존 P1 속성 충돌(덮어쓰기 금지): {node_id}.{key}")
        if needed_for_node:
            pending_patches.append({"id": node_id, "label": base_node["label"], "props": needed_for_node})

    seen_edge_keys: Counter = Counter()
    for row in db_state.edges:
        props = dict(row.get("props") or {})
        key = props.get("key")
        seq = props.get("seq")
        if not key:
            conflicts.append(f"key가 없는 LUMI 관계: {row.get('source')} -{row.get('type')}-> {row.get('target')}")
            continue
        seen_edge_keys[key] += 1
        if seen_edge_keys[key] > 1:
            conflicts.append(f"중복 관계 key: {key}")
            continue
        expected_entry = delta.expected_edges.get(key)
        if expected_entry is None:
            if key in allowed_edges:
                preserved_extra_edges.append(key)
            else:
                conflicts.append(
                    f"예상 밖 LUMI 관계(쓰기 중단): {row.get('source')} -{row.get('type')}-> {row.get('target')}"
                )
            continue
        expected_type, expected_edge = expected_entry
        actual_edge_props = {k: v for k, v in props.items() if k not in EDGE_SYNC_KEYS}
        if (row.get("source"), row.get("type"), row.get("target"), actual_edge_props, seq) != (
            expected_edge["source"],
            expected_type,
            expected_edge["target"],
            expected_edge["props"],
            expected_edge["seq"],
        ):
            conflicts.append(f"기준 관계 내용 불일치: {row.get('source')} -{row.get('type')}-> {row.get('target')}")

    for key, (expected_type, expected_edge) in delta.expected_edges.items():
        if key not in seen_edge_keys:
            conflicts.append(
                f"기준 관계 누락: {expected_edge['source']} -{expected_type}-> {expected_edge['target']}"
            )

    new_labels = sorted({node["label"] for node in delta.created_nodes})
    constraints = tuple(
        ("kg_id" if label == KG_LABEL else f"kg_{label.lower()}_id", label)
        for label in (KG_LABEL, *new_labels)
    )

    return MigrationPlan(
        source_digest=delta.source_digest,
        state_hash=db_state.state_hash,
        nodes_to_create=tuple(nodes_to_create),
        property_patches=tuple(pending_patches),
        constraints=constraints,
        conflicts=tuple(conflicts),
        preserved_extra_nodes=tuple(sorted(preserved_extra_nodes)),
        preserved_extra_edges=tuple(sorted(preserved_extra_edges)),
        unmarked_inventory=db_state.unmarked_inventory,
    )


def verify_approval(
    approval: MigrationApproval,
    *,
    actual_uri: str,
    actual_database: str,
    delta: P1Delta,
    db_state: DatabaseState,
) -> None:
    """Enforce explicit operator approval and target/digest/state-hash matching before writes."""
    if not approval.approve_write:
        raise MigrationError("실제 쓰기 승인 옵션(--approve-p1-write)이 없어 중단했습니다.")
    if not approval.target_uri or approval.target_uri.strip() != actual_uri.strip():
        raise MigrationError("지정한 --target-uri가 .env의 대상 URI와 일치하지 않아 쓰기를 중단했습니다.")
    if not approval.target_database or approval.target_database.strip() != actual_database.strip():
        raise MigrationError("지정한 --target-database가 .env의 대상 DB와 일치하지 않아 쓰기를 중단했습니다.")
    if not approval.expected_digest or approval.expected_digest.strip().lower() != delta.source_digest.lower():
        raise MigrationError("지정한 --expected-digest가 승인 원본 P1 해시와 일치하지 않아 쓰기를 중단했습니다.")
    if not approval.expected_state_hash or approval.expected_state_hash.strip().lower() != db_state.state_hash.lower():
        raise MigrationError(
            "지정한 --expected-state-hash가 현재 DB 상태 해시와 일치하지 않아 쓰기를 중단했습니다."
        )
