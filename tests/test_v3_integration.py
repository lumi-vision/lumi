"""Targeted unit & mock verification tests for LUMI V3 3-engine integration changes.

Covers only paths directly affected by this integration:
1. Neo4j single-runtime loading (no silent knowledge.seed.json fallback) & env precedence.
2. AWS relay observe_pattern (strict schema + confirmed_feature_ids), describe_scene compat,
   direct OpenAI API compat, and non-JSON local fallback.
3. Safe 3-engine/9-hazard Neo4j migration script (allowlist, academic immutability,
   separate code-claim approval, atomic fake-driver apply + idempotency + rollback).
4. RegNetY Decision.LEARNED contract & 45-chunk PDF RAG delivery bundle compatibility (O09/O07).
"""

from __future__ import annotations

import asyncio
import base64
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import types

import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
RESOURCES_ROOT = APP_ROOT / "resources"
SCRIPTS_KG = APP_ROOT / "scripts" / "knowledge"
RELAY_ROOT = APP_ROOT / "relay"

for p in (str(RESOURCES_ROOT), str(SCRIPTS_KG), str(RELAY_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core.explanation import decision  # noqa: E402
from core.explanation.contracts import Detections  # noqa: E402
from core.explanation.detectors.vendor_adapter import segments_from_detections  # noqa: E402
from core.explanation.hazard_subtitles import openai_client  # noqa: E402
from core.explanation.vlm import base as vlm_base  # noqa: E402
from core.explanation.vlm.openai_backend import OBSERVATION_SCHEMA, SCENE_SCHEMA, OpenAISceneDescriber  # noqa: E402
from knowledge.graph import graph as kg_graph  # noqa: E402
from knowledge.graph import neo4j_backend  # noqa: E402
from knowledge.graph.graph import KGBackendError, MemoryGraph  # noqa: E402
from knowledge.graph.migration import (  # noqa: E402
    DatabaseState,
    MigrationConflictError,
    MigrationError,
    compute_state_hash,
)
from knowledge.graph.neo4j_backend import Neo4jKnowledgeGraph  # noqa: E402
import v3_3engine_migrate as migrate  # noqa: E402

SAMPLE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


def _load_relay_handler():
    """Import relay/handler.py with dummy boto3 clients (no AWS network calls)."""
    fake_boto3 = types.SimpleNamespace(client=lambda *a, **kw: None)
    old_boto3 = sys.modules.get("boto3")
    old_env = {k: sys.modules.get(k) for k in ("handler",)}
    import os

    prev_table = os.environ.get("TABLE")
    prev_param = os.environ.get("PARAM")
    os.environ["TABLE"] = "dummy-table"
    os.environ["PARAM"] = "dummy-param"
    sys.modules["boto3"] = fake_boto3
    sys.modules.pop("handler", None)
    try:
        import handler as relay_handler

        return relay_handler
    finally:
        if old_boto3 is None:
            sys.modules.pop("boto3", None)
        else:
            sys.modules["boto3"] = old_boto3
        if prev_table is None:
            os.environ.pop("TABLE", None)
        else:
            os.environ["TABLE"] = prev_table
        if prev_param is None:
            os.environ.pop("PARAM", None)
        else:
            os.environ["PARAM"] = prev_param
        if old_env["handler"] is not None:
            sys.modules["handler"] = old_env["handler"]


# --- 1. Neo4j runtime & environment precedence ----------------------------------------------------------


def test_graph_load_uses_neo4j_even_when_seed_file_exists():
    seed = RESOURCES_ROOT / "config" / "knowledge.seed.json"
    assert seed.is_file(), "offline seed reference should remain on disk"
    kg_graph.load_knowledge_graph.cache_clear()
    try:
        loaded = kg_graph.load_knowledge_graph()
        assert isinstance(loaded, Neo4jKnowledgeGraph)
        assert not isinstance(loaded, MemoryGraph)
        with pytest.raises(KGBackendError):
            kg_graph.load_knowledge_graph("json")
    finally:
        kg_graph.load_knowledge_graph.cache_clear()


def test_neo4j_settings_precedence_and_secret_redaction(tmp_path, monkeypatch):
    app_env = tmp_path / ".env"
    app_env.write_text(
        "NEO4J_URI=neo4j+s://file-host.example\n"
        "NEO4J_USERNAME=file_user\n"
        "NEO4J_PASSWORD=file_secret_pw\n"
        "NEO4J_DATABASE=file_db\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(neo4j_backend, "APP_ROOT", tmp_path)
    for k in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        monkeypatch.delenv(k, raising=False)

    # 1) Falls back to APP_ROOT/.env when process env is unset
    s_file = neo4j_backend.neo4j_settings()
    assert (s_file.uri, s_file.user, s_file.database, s_file.password) == (
        "neo4j+s://file-host.example", "file_user", "file_db", "file_secret_pw",
    )
    assert "file_secret_pw" not in repr(s_file)

    # 2) Process/Docker env overrides APP_ROOT/.env (and NEO4J_USER in env beats NEO4J_USERNAME in .env)
    monkeypatch.setenv("NEO4J_URI", "neo4j+s://docker-host.example")
    monkeypatch.setenv("NEO4J_USER", "docker_user")
    monkeypatch.setenv("NEO4J_PASSWORD", "docker_secret_pw")
    monkeypatch.setenv("NEO4J_DATABASE", "docker_db")
    s_env = neo4j_backend.neo4j_settings()
    assert (s_env.uri, s_env.user, s_env.database, s_env.password) == (
        "neo4j+s://docker-host.example", "docker_user", "docker_db", "docker_secret_pw",
    )

    # 3) Within process env, NEO4J_USERNAME takes precedence over NEO4J_USER
    monkeypatch.setenv("NEO4J_USERNAME", "docker_primary")
    assert neo4j_backend.neo4j_settings().user == "docker_primary"

    # 4) Explicit env_file is strictly isolated from process env
    other = tmp_path / "explicit.env"
    other.write_text("NEO4J_URI=neo4j+s://only-file.example\nNEO4J_USER=u1\nNEO4J_PASSWORD=p1\n", encoding="utf-8")
    s_explicit = neo4j_backend.neo4j_settings(other)
    assert (s_explicit.uri, s_explicit.user, s_explicit.database, s_explicit.password) == (
        "neo4j+s://only-file.example", "u1", "neo4j", "p1",
    )


def test_neo4j_backend_rejects_legacy_json_setting_in_env_file(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("LUMI_KG_BACKEND=json\n", encoding="utf-8")
    monkeypatch.setattr(neo4j_backend, "APP_ROOT", tmp_path)
    monkeypatch.delenv("LUMI_KG_BACKEND", raising=False)
    kg = Neo4jKnowledgeGraph()
    with pytest.raises(KGBackendError, match="LUMI_KG_BACKEND"):
        kg._read("RETURN 1")


def test_env_example_has_required_keys_and_no_secrets():
    text = (APP_ROOT / ".env.example").read_text(encoding="utf-8")
    for key in ("NEO4J_URI=", "NEO4J_USERNAME=", "NEO4J_PASSWORD=", "NEO4J_DATABASE=", "LUMI_PDF_RAG_DIR=", "OPENAI_API_KEY="):
        assert key in text
    assert "LUMI_KG_BACKEND=json" not in [line.strip() for line in text.splitlines() if not line.strip().startswith("#")]
    assert "databases.neo4j.io" not in text
    assert "sk-" not in text


# --- 2. AWS relay observe_pattern & direct API compat ---------------------------------------------------


def test_relay_prompts_and_scope_support_pattern_observation_and_scene_description():
    import prompts as relay_prompts

    assert relay_prompts.SCENE_SYSTEM_PROMPT == vlm_base.SCENE_SYSTEM_PROMPT
    assert relay_prompts.OBSERVATION_SYSTEM_PROMPT == vlm_base.OBSERVATION_SYSTEM_PROMPT
    assert relay_prompts.SCENE_SCHEMA == SCENE_SCHEMA
    assert relay_prompts.OBSERVATION_SCHEMA == OBSERVATION_SCHEMA

    relay_handler = _load_relay_handler()
    jpeg_b64 = base64.b64encode(SAMPLE_JPEG).decode("ascii")

    # Backward-compatible scene_description
    body_scene = relay_handler.scope({"op": "scene_description", "input": {"hazard_type": "휘도 플래시"}, "jpeg": [jpeg_b64]})
    assert body_scene["instructions"] == vlm_base.SCENE_SYSTEM_PROMPT
    assert body_scene["text"]["format"] == {
        "type": "json_schema",
        "name": "scene_description",
        "schema": SCENE_SCHEMA,
        "strict": True,
    }

    # New pattern_observation op with strict schema including confirmed_feature_ids
    body_obs = relay_handler.scope({"op": "pattern_observation", "input": {"frame_times_ms": [200]}, "jpeg": [jpeg_b64]})
    assert body_obs["instructions"] == vlm_base.OBSERVATION_SYSTEM_PROMPT
    assert body_obs["text"]["format"] == {
        "type": "json_schema",
        "name": "pattern_observation",
        "schema": OBSERVATION_SCHEMA,
        "strict": True,
    }
    assert "confirmed_feature_ids" in body_obs["text"]["format"]["schema"]["required"]

    # Reject missing images for pattern_observation
    with pytest.raises(ValueError):
        relay_handler.scope({"op": "pattern_observation", "input": {}, "jpeg": []})


def test_openai_describer_observe_pattern_and_describe_scene_via_relay_and_direct(monkeypatch):
    relay_handler = _load_relay_handler()
    captured_ops: list[tuple[str, dict]] = []

    fake_cfg = {"url": "https://abc123.lambda-url.ap-southeast-2.on.aws", "public": "00" * 32, "ticket": "t", "until": 9999999999}

    async def fake_relay_post(config, operation, text, images, timeout):
        # Validate through real relay_handler.scope() to verify end-to-end op/schema compatibility!
        payload = {
            "op": operation,
            "input": json.loads(text),
            "jpeg": [base64.b64encode(img).decode("ascii") for img in images],
        }
        scoped = relay_handler.scope(payload)
        captured_ops.append((operation, scoped))
        if operation == "pattern_observation":
            out_json = {"text": "벽면에 세로 줄무늬가 반복됩니다.", "low_info": False, "confirmed_feature_ids": ["repetition", "luminance_contrast"]}
        else:
            out_json = {"text": "단색 화면의 밝기가 바뀝니다.", "low_info": False}
        resp_body = {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(out_json, ensure_ascii=False)}]}]}
        return openai_client.httpx.Response(200, json=resp_body)

    monkeypatch.setattr(openai_client, "relay_config", lambda: fake_cfg)
    monkeypatch.setattr(openai_client, "relay_post", fake_relay_post)

    client = openai_client.OpenAIResponses("lumi-relay", "gpt-4.1-mini", timeout=10)
    describer = OpenAISceneDescriber(client)

    obs = asyncio.run(describer.observe_pattern([SAMPLE_JPEG], {"frame_times_ms": [200]}))
    assert obs.text == "벽면에 세로 줄무늬가 반복됩니다."
    assert obs.low_info is False
    assert obs.confirmed_feature_ids == ("repetition", "luminance_contrast")

    scene = asyncio.run(describer.describe_scene([SAMPLE_JPEG], {"hazard_type": "휘도 플래시"}))
    assert scene.text == "단색 화면의 밝기가 바뀝니다."
    assert scene.low_info is False

    assert [op for op, _ in captured_ops] == ["pattern_observation", "scene_description"]

    # Direct OpenAI API path (relay_config -> None)
    direct_bodies: list[dict] = []

    def transport_handler(request) -> openai_client.httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        direct_bodies.append(body)
        out = {"text": "줄무늬가 보입니다.", "low_info": False, "confirmed_feature_ids": ["repetition", "pattern_spacing"]}
        return openai_client.httpx.Response(
            200,
            json={"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(out, ensure_ascii=False)}]}]},
        )

    monkeypatch.setattr(openai_client, "relay_config", lambda: None)
    direct_client = openai_client.OpenAIResponses(
        "test-direct-key", "gpt-4.1-mini", timeout=10,
        transport=openai_client.httpx.MockTransport(transport_handler),
    )
    direct_obs = asyncio.run(OpenAISceneDescriber(direct_client).observe_pattern([SAMPLE_JPEG], {"frame_times_ms": [200]}))
    assert direct_obs.confirmed_feature_ids == ("repetition", "pattern_spacing")
    assert direct_bodies[0]["text"]["format"]["name"] == "pattern_observation"
    assert direct_bodies[0]["text"]["format"]["strict"] is True


def test_aws_knowledge_local_fallback_does_not_enable_json_seed(tmp_path, monkeypatch):
    from core.explanation import aws_knowledge

    # Simulate remote relay unavailable -> aws_knowledge.ask returns None
    monkeypatch.setattr(aws_knowledge, "SETTINGS", tmp_path / "missing_relay.json")
    assert asyncio.run(aws_knowledge.ask(None, "job-1", "왜 위험해요?")) is None

    # Local fallback path calls load_knowledge_graph() -> must use Neo4jKnowledgeGraph, never MemoryGraph(seed)
    kg_graph.load_knowledge_graph.cache_clear()
    monkeypatch.setattr(neo4j_backend, "APP_ROOT", tmp_path)
    for k in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE", "LUMI_KG_BACKEND"):
        monkeypatch.delenv(k, raising=False)
    try:
        kg = kg_graph.load_knowledge_graph()
        assert isinstance(kg, Neo4jKnowledgeGraph)
        with pytest.raises(KGBackendError):
            kg.engines()
    finally:
        kg_graph.load_knowledge_graph.cache_clear()


# --- 3. 3-engine/9-hazard Neo4j safe migration verification ---------------------------------------------


class _FakeResult:
    def __init__(self, rows: list[dict]):
        self._rows = rows

    def __iter__(self):
        return iter([types.SimpleNamespace(data=lambda r=row: deepcopy(r)) for row in self._rows])


class _FakeDriver:
    """In-memory Neo4j driver simulating READ/WRITE sessions, single transaction rollback, and Cypher ops."""

    def __init__(self, initial_state: DatabaseState, *, fail_after_create: bool = False):
        self.nodes: dict[str, dict] = {n["id"]: deepcopy(n) for n in initial_state.nodes}
        self.edges: dict[str, dict] = {e["props"]["key"]: deepcopy(e) for e in initial_state.edges}
        self.unmarked_nodes = initial_state.unmarked_nodes
        self.unmarked_edges = initial_state.unmarked_edges
        self.cross_edges = initial_state.cross_edges
        self.fail_after_create = fail_after_create
        self.explained: list[str] = []

    def verify_connectivity(self):
        return None

    def close(self):
        return None

    def session(self, database="neo4j", default_access_mode=None):
        return _FakeSession(self, read_only=(default_access_mode == "READ"))


class _FakeSession:
    def __init__(self, driver: _FakeDriver, *, read_only: bool):
        self.driver = driver
        self.read_only = read_only

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def run(self, statement: str, params: dict):
        return self._exec(self.driver.nodes, self.driver.edges, statement, params)

    def begin_transaction(self):
        assert not self.read_only
        return _FakeTx(self)

    def _exec(self, nodes: dict[str, dict], edges: dict[str, dict], statement: str, params: dict):
        if statement.startswith("EXPLAIN "):
            self.driver.explained.append(statement)
            return _FakeResult([])
        if "// v3_3engine_migrate:read_nodes" in statement:
            return _FakeResult(list(nodes.values()))
        if "// v3_3engine_migrate:read_edges" in statement:
            return _FakeResult(list(edges.values()))
        if "// v3_3engine_migrate:unmarked_nodes" in statement:
            return _FakeResult([{"count": self.driver.unmarked_nodes}])
        if "// v3_3engine_migrate:unmarked_edges" in statement:
            return _FakeResult([{"count": self.driver.unmarked_edges}])
        if "// v3_3engine_migrate:cross_edges" in statement:
            return _FakeResult([{"count": self.driver.cross_edges}])
        if "// v3_3engine_migrate:delete_edge_cas" in statement:
            cnt = 0
            for row in params["rows"]:
                e = edges.get(row["key"])
                if e and (e["source"], e["type"], e["target"]) == (row["source"], row["type"], row["target"]):
                    del edges[row["key"]]
                    cnt += 1
            return _FakeResult([{"count": cnt}])
        if "// v3_3engine_migrate:delete_isolated_node_cas" in statement:
            cnt = 0
            for row in params["rows"]:
                n = nodes.get(row["id"])
                attached = any(e["source"] == row["id"] or e["target"] == row["id"] for e in edges.values())
                if n and n["labels"] == [row["label"]] and not attached:
                    del nodes[row["id"]]
                    cnt += 1
            return _FakeResult([{"count": cnt}])
        if "// v3_3engine_migrate:create_node" in statement:
            label = statement.split("MERGE" if "MERGE" in statement else "CREATE (n:KG:")[1].split(" ")[0]
            cnt = 0
            for row in params["rows"]:
                assert row["id"] not in nodes
                nodes[row["id"]] = {
                    "id": row["id"],
                    "kg_label": True,
                    "labels": [label],
                    "props": {**deepcopy(row["props"]), "id": row["id"], "kg": "lumi"},
                }
                cnt += 1
            if self.driver.fail_after_create:
                raise RuntimeError("injected failure mid-tx")
            return _FakeResult([{"count": cnt}])
        if "// v3_3engine_migrate:update_prop_cas" in statement:
            cnt = 0
            for row in params["rows"]:
                n = nodes.get(row["id"])
                if n and n["labels"] == [row["label"]] and n["props"].get(row["prop"]) == row["old_value"]:
                    n["props"].update(deepcopy(row["patch"]))
                    cnt += 1
            return _FakeResult([{"count": cnt}])
        if "// v3_3engine_migrate:update_edge_seq_cas" in statement:
            cnt = 0
            for row in params["rows"]:
                e = edges.get(row["key"])
                if e and e["type"] == row["type"] and e["props"].get("seq") == row["old_seq"]:
                    e["props"]["seq"] = row["new_seq"]
                    cnt += 1
            return _FakeResult([{"count": cnt}])
        if "// v3_3engine_migrate:create_edge" in statement:
            rel_type = statement.split("-[r:`")[1].split("`")[0]
            cnt = 0
            for row in params["rows"]:
                assert row["source"] in nodes and row["target"] in nodes
                edges[row["key"]] = {
                    "source": row["source"],
                    "type": rel_type,
                    "target": row["target"],
                    "props": {**deepcopy(row["props"]), "key": row["key"], "seq": row["seq"], "kg": "lumi"},
                }
                cnt += 1
            return _FakeResult([{"count": cnt}])
        if "// kg:engines" in statement or "// kg:hazard" in statement:
            # Minimal subgraph projection for post-commit Neo4jKnowledgeGraph verification
            rows = []
            for n in nodes.values():
                out = [
                    {"type": e["type"], "target": e["target"], "props": deepcopy(e["props"])}
                    for e in edges.values()
                    if e["source"] == n["id"]
                ]
                rows.append({"id": n["id"], "labels": list(n["labels"]), "props": deepcopy(n["props"]), "out": out})
            return _FakeResult(rows)
        raise AssertionError(f"Unexpected Cypher: {statement[:80]}")


class _FakeTx:
    def __init__(self, session: _FakeSession):
        self.session = session
        self.nodes = deepcopy(session.driver.nodes)
        self.edges = deepcopy(session.driver.edges)

    def run(self, statement: str, params: dict):
        return self.session._exec(self.nodes, self.edges, statement, params)

    def commit(self):
        self.session.driver.nodes = self.nodes
        self.session.driver.edges = self.edges

    def rollback(self):
        return None


def _backup_state() -> DatabaseState:
    backup = Path(r"C:\Users\lg\.gemini\antigravity\scratch\lumi-v3-handoff\backups\auradb_backup_2026-12-15_pre_3engine.json")
    data = json.loads(backup.read_text(encoding="utf-8"))
    return DatabaseState(
        nodes=tuple(data["nodes"]),
        edges=tuple(data["edges"]),
        unmarked_nodes=data["unmarked_inventory"]["unmarked_nodes"],
        unmarked_edges=data["unmarked_inventory"]["unmarked_edges"],
        cross_edges=data["unmarked_inventory"]["cross_edges"],
        state_hash=data["state_hash"],
    )


def test_3engine_migration_plan_apply_idempotent_and_guards():
    seed_path = RESOURCES_ROOT / "config" / "knowledge.seed.json"
    seed_bytes = seed_path.read_bytes()
    seed_sha = sha256(seed_bytes).hexdigest()
    seed = json.loads(seed_bytes.decode("utf-8"))
    assert migrate.validate_seed(seed) == []

    before = _backup_state()
    backup_path = Path(r"C:\Users\lg\.gemini\antigravity\scratch\lumi-v3-handoff\backups\auradb_backup_2026-12-15_pre_3engine.json")
    assert migrate.verify_backup_file(backup_path, before.state_hash)
    plan = migrate.plan_3engine_migration(seed, seed_sha, before)
    assert plan.conflicts == ()
    assert plan.warnings == ()
    assert len(plan.nodes_to_create) == 86
    assert len(plan.nodes_to_delete) == 24
    assert len(plan.edges_to_create) == 190
    assert len(plan.edges_to_delete) == 56
    assert len(plan.engine_prop_updates) == 71
    assert len(plan.code_claim_prop_updates) == 3
    assert len(plan.edge_seq_updates) == 520
    drift_patch = [p for p in plan.engine_prop_updates if p["id"] == "metric:pattern_drift_hz"]
    assert len(drift_patch) == 1 and drift_patch[0]["patch"]["text"] == "무늬 위상 이동 속도(루미 R2만 기록)"

    # Guard 1: Academic literature Claim edit MUST be rejected
    tampered = deepcopy(seed)
    for n in tampered["nodes"]:
        if n["id"] == "claim:W79-10":
            n["props"]["claim"] = "무단 변경"
    tampered_plan = migrate.plan_3engine_migration(tampered, seed_sha, before)
    assert any("claim:W79-10" in c for c in tampered_plan.conflicts)

    # Guard 2: Missing explicit --approve-code-claim-label MUST block apply
    driver = _FakeDriver(before)
    bad_approval = migrate.ThreeEngineApproval(
        approve_write=True,
        approve_code_claim_label=False,
        target_uri="neo4j+s://fake",
        target_database="neo4j",
        expected_seed_sha256=seed_sha,
        expected_before_hash=before.state_hash,
        expected_target_hash=plan.target_state_hash,
    )
    with pytest.raises(MigrationError, match="approve-code-claim-label"):
        migrate.apply_3engine_migration(driver, "neo4j", seed, seed_sha, bad_approval, actual_uri="neo4j+s://fake")

    # Guard 3: Mid-tx failure rolls back leaving DB untouched
    failing_driver = _FakeDriver(before, fail_after_create=True)
    ok_approval = migrate.ThreeEngineApproval(
        approve_write=True,
        approve_code_claim_label=True,
        target_uri="neo4j+s://fake",
        target_database="neo4j",
        expected_seed_sha256=seed_sha,
        expected_before_hash=before.state_hash,
        expected_target_hash=plan.target_state_hash,
    )
    with pytest.raises(RuntimeError, match="injected failure"):
        migrate.apply_3engine_migration(failing_driver, "neo4j", seed, seed_sha, ok_approval, actual_uri="neo4j+s://fake")
    assert migrate.read_database_state(failing_driver, "neo4j").state_hash == before.state_hash

    # Full atomic apply on fake driver + 2nd-run idempotency
    report = migrate.apply_3engine_migration(driver, "neo4j", seed, seed_sha, ok_approval, actual_uri="neo4j+s://fake")
    assert report.applied is True
    assert report.nodes_created == 86 and report.nodes_deleted == 24
    assert report.edges_created == 190 and report.edges_deleted == 56
    assert report.engine_props_updated == 71 and report.code_claim_props_updated == 3
    assert report.seqs_updated == 520
    assert report.after_state_hash == plan.target_state_hash
    assert len(driver.nodes) == 400 and len(driver.edges) == 717

    # 2nd run against already-migrated state is a no-op (0 writes)
    second_approval = migrate.ThreeEngineApproval(
        approve_write=True,
        approve_code_claim_label=True,
        target_uri="neo4j+s://fake",
        target_database="neo4j",
        expected_seed_sha256=seed_sha,
        expected_before_hash=report.after_state_hash,
        expected_target_hash=plan.target_state_hash,
    )
    second = migrate.apply_3engine_migration(driver, "neo4j", seed, seed_sha, second_approval, actual_uri="neo4j+s://fake")
    assert second.applied is False and second.already_migrated is True


# --- 4. RegNetY Decision.LEARNED & PDF delivery compatibility -------------------------------------------


def test_regnety_segment_maps_to_learned_and_delivery_pdf_rag_works():
    detections = Detections.model_validate({
        "engine": {
            "model_id": "lumi-partial-1-1",
            "name": "lumi-1.1",
            "version": "dl-test",
            "hazard_types_supported": ["휘도 플래시", "교집합", "빠른 장면 전환", "적색 플래시", "휘도 연장", "적색 연장", "공간 패턴"],
        },
        "hazard_types_checked": ["휘도 플래시", "공간 패턴"],
        "segments": [
            {"start_ms": 200, "end_ms": 900, "hazard_type": "공간 패턴"},
            {"start_ms": 1200, "end_ms": 1800, "hazard_type": "휘도 플래시"},
        ],
    })
    segs = segments_from_detections("a" * 64, detections)
    by_type = {s.hazard_type: s for s in segs}
    assert decision.origin(by_type["정적 공간 패턴"]) == decision.Decision.LEARNED
    assert "frame_measurements" not in by_type["정적 공간 패턴"].extra
    assert decision.origin(by_type["휘도 플래시"]) == decision.Decision.RULE

    from knowledge.rag import pdf_rag

    delivery_pdf = Path(r"C:\Users\lg\.gemini\antigravity\scratch\lumi-v3-handoff\pdf_rag_delivery\pdf_rag")
    seed = json.loads((RESOURCES_ROOT / "config" / "knowledge.seed.json").read_text(encoding="utf-8"))
    g = MemoryGraph(seed)
    rg = g.research()

    # O09 explicit retrieval
    o09 = pdf_rag.retrieve(delivery_pdf, "공간 패턴 기준 논문을 알려줘", ["공간 패턴"], rg, check_passages=True)
    assert o09["topic"] == "공간 패턴"
    assert o09["missing"] == []
    assert len(o09["hits"]) >= 1

    # O07 feature-based retrieval including PDF-W79-14-1
    fe = g.feature_evidence("정적 공간 패턴", ["repetition", "pattern_area"])
    feat_pdf = pdf_rag.retrieve_feature_passages(delivery_pdf, "반복 무늬 면적이 클수록 왜 위험한가요?", fe, limit=10)
    assert feat_pdf["status"] == "retrieved"
    assert feat_pdf["missing"] == []
    assert any(h["id"] == "PDF-W79-14-1" for h in feat_pdf["hits"])
