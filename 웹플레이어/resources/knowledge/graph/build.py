"""지식그래프 스냅샷 만들기(명세 13 §2·§3, K-2·K-3).

원본(git으로 관리)
  knowledge/sources/kg_mapping.yaml        사람이 정한 연결: 기준·파라미터와 provenance, 근거 역할, 비교 방향, 수식, 가정,
                                유형별 위험 이유(사용자가 원문으로 확인한 것만)
  knowledge/sources/hazard_knowledge.json  위험 유형·정의·코드 출처
  knowledge/sources/hazard_research.json   규칙·근거 카드
  knowledge/sources/pdf_evidence.json      PDF 문서·구절(위치만)
  config/hazard_display.json    표시 유형
  엔진 버전별 config.py          LABEL_* 유형 목록, PSEConfig·ViewingConfig 기본값과 줄 번호, _PROFILE_DEFAULTS
                                (ast로 읽고 실행하지 않는다. 상수와 사칙연산만 값으로 읽는다)
결과
  knowledge/sources/kg_snapshot.json       노드·엣지 목록. json 백엔드와 Neo4j 동기화(kg_sync.py)는 이 파일만 읽는다.

원본끼리 맞지 않으면 KGBuildError로 멈춘다. 규칙 출처에 있지만 기준에 잇지 않은 카드는 실패가 아니라
report.unlinked_claims로만 알린다(규칙 단위 참고로 이은 카드도 기준에는 잇지 않았으므로 함께 적는다).
파라미터·시청 조건 값은 버전별 노드에 넣고, 버전 사이 차이는 (EngineVersion)-[:CHANGED_FROM]->로 둔다.
"""

from __future__ import annotations

import ast
import json
import operator
from collections import Counter
from pathlib import Path

import yaml

from knowledge.graph.research_graph import ResearchGraph
from knowledge.graph.graph import INTERNAL_TERMS, SNAPSHOT_FILE
from shared.config import PROJECT_ROOT

MAPPING_FILE = "knowledge/sources/kg_mapping.yaml"
JSON_SOURCES = {
    "knowledge": "knowledge/sources/hazard_knowledge.json",
    "research": "knowledge/sources/hazard_research.json",
    "pdf": "knowledge/sources/pdf_evidence.json",
    "display": "config/hazard_display.json",
}
PROVENANCE = ("standard_as_is", "standard_interpreted", "lumi_design")
COMBINE = ("all", "any")
PHRASE_LIMIT = 40  # 구절 시작·끝 문구는 위치를 찾는 짧은 문구만 넣는다(본문을 올리지 않는다)
CRITERION_KEYS = {"id", "text", "parameters", "provenance", "combine", "claims", "reference", "contrast",
                  "formulas", "added_from", "note", "metrics"}
RULE_KEYS = {"criteria", "reference", "added_sources", "unlinked", "summary", "caveat"}
PLAIN_KEYS = ("summary", "caveat")   # 규칙마다 꼭 있어야 하는 쉬운 말 설명(사용자에게 보인다)
PARAMETER_KEYS = {"label", "op", "unit", "metrics", "assumes", "sources"}
ASSUMPTION_KEYS = {"text", "viewing_fields", "profile_defaults"}
# 위험 이유와 근거 카드의 역할. caveat(해석 주의)는 이유를 읽을 때 붙이는 단서 카드다(예: F05-1).
RISK_REASON_ROLES = ("support", "reference", "contrast", "caveat")
RISK_REASON_KEYS = {"id", "text", *RISK_REASON_ROLES}
NO_REASON = "이유를 적지 않음"
PROFILE_DEFAULTS = "_PROFILE_DEFAULTS"   # ViewingConfig.resolve_geometry가 쓰는 프로필별 기본 화면 크기·시청 거리
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


class KGBuildError(ValueError):
    """원본끼리 맞지 않는다. problems에 문제를 하나씩 담는다."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("지식그래프 원본 검증 실패:\n" + "\n".join(f"- {p}" for p in self.problems))


def short(text, limit=PHRASE_LIMIT):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def load_mapping(root=PROJECT_ROOT):
    return yaml.safe_load((Path(root) / MAPPING_FILE).read_text(encoding="utf-8"))


def load_sources(root=PROJECT_ROOT):
    return {key: json.loads((Path(root) / path).read_text(encoding="utf-8")) for key, path in JSON_SOURCES.items()}


# ---------------------------------------------------------------------------------------------------------
# 엔진 config.py 읽기(실행하지 않음)

def literal_value(node):
    """기본값 식 → 값. 상수, 부호, 사칙연산, 튜플(리스트로), 딕셔너리만 읽는다. 그 밖은 ValueError."""
    if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (bool, int, float, str))):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _number(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_number(node.left), _number(node.right))
    if isinstance(node, ast.Tuple):
        return [literal_value(item) for item in node.elts]
    if isinstance(node, ast.Dict) and None not in node.keys:
        return {literal_value(key): literal_value(value) for key, value in zip(node.keys, node.values)}
    raise ValueError(ast.unparse(node))


def _number(node):
    value = literal_value(node)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(ast.unparse(node))
    return value


def _default(node, line):
    """필드 하나의 기본값: {value, expression(식일 때), line} 또는 읽지 못하면 {error, line}."""
    if node is None:
        return {"line": line, "error": "기본값 없음"}
    try:
        value = literal_value(node)
    except ValueError:
        return {"line": line, "error": ast.unparse(node)}
    plain = isinstance(node, ast.Constant) or (isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant))
    return {"line": line, "value": value} if plain else {"line": line, "value": value, "expression": ast.unparse(node)}


def _class_defaults(tree, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return {stmt.target.id: _default(stmt.value, stmt.lineno) for stmt in node.body
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)}
    return None


def defined_symbols(path):
    """모듈의 함수·클래스와 메서드 이름(`Class.method`)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
            names.update(f"{node.name}.{item.name}" for item in node.body
                         if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)))
    return names


def read_engine(config_path, label_prefix="LABEL_"):
    """엔진 config.py → LABEL_* 문자열 상수(파일 순서), PSEConfig·ViewingConfig 기본값(필드 순서),
    _PROFILE_DEFAULTS. 필드 이름 목록(pse_fields, viewing_fields)도 함께 돌려준다."""
    tree = ast.parse(Path(config_path).read_text(encoding="utf-8"))
    labels, profiles = {}, None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            target = node.target
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        else:
            continue
        if not isinstance(target, ast.Name):
            continue
        if (target.id.startswith(label_prefix)
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            labels[target.id] = node.value.value
        elif target.id == PROFILE_DEFAULTS:
            profiles = _default(node.value, node.lineno)
    pse, viewing = _class_defaults(tree, "PSEConfig"), _class_defaults(tree, "ViewingConfig")
    return {"labels": labels, "pse": pse, "viewing": viewing, "profiles": profiles,
            "pse_fields": None if pse is None else list(pse),
            "viewing_fields": None if viewing is None else list(viewing)}


def _values(defaults):
    return {name: (item.get("value"), item.get("expression"), item.get("error")) for name, item in defaults.items()}


def _show(value):
    if value is None:
        return "없음"
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _diff(new, old):
    """기본값 사전 두 개(같은 클래스) → 추가·삭제·값 변경 문장 목록."""
    added = [f"{name} = {_show(new[name].get('value'))}" for name in new if name not in old]
    removed = [f"{name} = {_show(old[name].get('value'))}" for name in old if name not in new]
    changed = [f"{name}: {_show(old[name].get('value'))} → {_show(new[name].get('value'))}"
               for name in new if name in old and new[name].get("value") != old[name].get("value")]
    return added, removed, changed


# ---------------------------------------------------------------------------------------------------------

class _Graph:
    def __init__(self, problems):
        self.nodes = {}
        self.edges = {}
        self.problems = problems

    def node(self, node_id, node_label, /, **props):
        # 노드 라벨(Neo4j 라벨)과 HazardType의 label 속성(한글 이름)은 다르다.
        props = {key: value for key, value in props.items() if value not in (None, "", [], {})}
        record = {"id": node_id, "label": node_label, "props": props}
        if node_id in self.nodes and self.nodes[node_id] != record:
            self.problems.append(f"노드 id가 겹칩니다: {node_id}")
        self.nodes[node_id] = record
        return node_id

    def edge(self, kind, source, target, /, **props):
        props = {key: value for key, value in props.items() if value not in (None, "")}
        key = (kind, source, target, json.dumps(props, ensure_ascii=False, sort_keys=True))
        self.edges[key] = {"type": kind, "source": source, "target": target, "props": props}


def build_snapshot(root=PROJECT_ROOT, mapping=None, sources=None):
    """원본을 검증하고 병합한 스냅샷(dict). 같은 원본이면 항상 같은 결과다(시각·경로를 넣지 않는다)."""
    root = Path(root)
    mapping = load_mapping(root) if mapping is None else mapping
    sources = load_sources(root) if sources is None else sources
    knowledge, research, pdf, display = (sources[key] for key in ("knowledge", "research", "pdf", "display"))
    problems = []
    g = _Graph(problems)

    # 1. 위험 유형·정의·코드 출처(hazard_knowledge.json 그대로)
    hazard_ids = {}
    for item in knowledge["nodes"]:
        if item["kind"] == "HazardType":
            hazard_ids[item["name"]] = item["id"]
            g.node(item["id"], "HazardType", label=item["name"])
        else:
            g.node(item["id"], item["kind"], **{k: v for k, v in item.items() if k not in ("id", "kind")})
    for edge in knowledge["edges"]:
        g.edge(edge["relation"], edge["source"], edge["target"])

    # 2. 엔진 버전과 버전별 유형 목록(LABEL_*)
    type_rule = mapping["hazard_types"]
    engines, changes = {}, {}
    for name, info in mapping["engines"].items():
        path = root / info["config"]
        if not path.is_file():
            problems.append(f"엔진 {name}: {info['config']} 파일이 없습니다")
            continue
        engine = read_engine(path, type_rule["label_prefix"])
        if engine["pse_fields"] is None or engine["viewing_fields"] is None:
            problems.append(f"엔진 {name}: PSEConfig 또는 ViewingConfig를 찾지 못했습니다")
            continue
        for class_name, defaults in (("PSEConfig", engine["pse"]), ("ViewingConfig", engine["viewing"])):
            for field, item in defaults.items():
                if "error" in item:
                    problems.append(f"엔진 {name}: {class_name}.{field} 기본값을 읽지 못했습니다({item['error']})")
        if engine["profiles"] and "error" in engine["profiles"]:
            problems.append(f"엔진 {name}: {PROFILE_DEFAULTS} 값을 읽지 못했습니다({engine['profiles']['error']})")
        types = [label for const, label in engine["labels"].items() if const not in type_rule["exclude"]]
        for label in types:
            if label not in hazard_ids:
                problems.append(f"엔진 {name}: '{label}' 유형이 {JSON_SOURCES['knowledge']}에 없습니다")
        engine.update(folder=path.parent, types=[t for t in types if t in hazard_ids], info=info)
        engines[name] = engine
        engine_id = g.node(f"engine:{name}", "EngineVersion", name=name, model_id=info.get("model_id"),
                           display_label=info.get("label"), aliases=info.get("aliases"),
                           repository=info.get("repository"),
                           commit=info.get("commit"), path=info.get("path"), config=info["config"])
        for position, label in enumerate(engine["types"], start=1):   # 엔진 config.py의 LABEL_* 순서
            g.edge("CHECKS", engine_id, hazard_ids[label], order=position)
        same = info.get("same_config")
        if same:
            # 같은 커밋의 다른 사본(루트 검출기용). 유형·기본값이 모두 같아야 한다(줄 번호는 보지 않는다).
            copy = root / same
            if not copy.is_file():
                problems.append(f"엔진 {name}: same_config {same} 파일이 없습니다")
            else:
                other = read_engine(copy, type_rule["label_prefix"])
                for what, mine, theirs in (
                        ("LABEL_* 유형", engine["labels"], other["labels"]),
                        ("PSEConfig", _values(engine["pse"]), _values(other["pse"] or {})),
                        ("ViewingConfig", _values(engine["viewing"]), _values(other["viewing"] or {})),
                        (PROFILE_DEFAULTS, {"값": (engine["profiles"] or {}).get("value")},
                         {"값": (other["profiles"] or {}).get("value")})):
                    differs = sorted(set(mine) ^ set(theirs)
                                     | {k for k in set(mine) & set(theirs) if mine[k] != theirs[k]})
                    if differs:
                        problems.append(f"엔진 {name}: {same}의 {what} 값이 다릅니다: {', '.join(differs)}")
    for name, info in mapping["engines"].items():
        base = info.get("changed_from")
        if base and base not in mapping["engines"]:
            problems.append(f"엔진 {name}: changed_from {base}가 engines에 없습니다")
        elif base and name in engines and base in engines:
            # (:EngineVersion)-[:CHANGED_FROM {diff}]->(:EngineVersion). Neo4j 속성으로 쓰도록 문자열 목록만 둔다.
            new, old = engines[name], engines[base]
            pse_added, pse_removed, pse_changed = _diff(new["pse"], old["pse"])
            viewing_changed = [line for part in _diff(new["viewing"], old["viewing"]) for line in part]
            if (new["profiles"] or {}).get("value") != (old["profiles"] or {}).get("value"):
                viewing_changed.append(f"{PROFILE_DEFAULTS} 바뀜")
            types_added = [t for t in new["types"] if t not in old["types"]]
            types_removed = [t for t in old["types"] if t not in new["types"]]
            diff = (f"PSEConfig 추가 {len(pse_added)} · 삭제 {len(pse_removed)} · 값 변경 {len(pse_changed)}, "
                    f"유형 추가 {len(types_added)} · 삭제 {len(types_removed)}, 시청 조건 변경 {len(viewing_changed)}")
            change = {"diff": diff, "pse_added": pse_added, "pse_removed": pse_removed, "pse_changed": pse_changed,
                      "types_added": types_added, "types_removed": types_removed, "viewing_changed": viewing_changed}
            g.edge("CHANGED_FROM", f"engine:{name}", f"engine:{base}", **change)
            changes[name] = {"from": base, **change}

    def code_symbol(engine_name, symbol, line):
        """(:CodeSymbol): 엔진 config.py의 기호, 줄 번호(이 저장소 사본 기준), 엔진 기준 저장소·커밋."""
        info = engines[engine_name]["info"]
        upstream = f"{info['path']}/{Path(info['config']).name}" if info.get("path") else None
        return g.node(f"code:{engine_name}:{symbol}", "CodeSymbol", engine=engine_name, file=info["config"],
                      symbol=symbol, line=line, repository=info.get("repository"), commit=info.get("commit"),
                      upstream_path=upstream)

    # 3. 문서와 구절(위치 정보만). 끝 문구가 빈 구절(그 쪽 끝까지, W79#8)은 end 속성이 없다.
    for doc in pdf["documents"]:
        doc_id = g.node(f"document:{doc['id']}", "Document", code=doc["id"], title=doc["title"],
                        filename=doc["filename"], sha256=doc["sha256"], url=doc.get("url") or doc.get("download"),
                        download=doc.get("download"), source_type="pdf")
        for index, (page, printed, section, _cards, start, end) in enumerate(doc["passages"], start=1):
            subject = pdf.get("passage_metadata", {}).get(f"PDF-{doc['id']}-{index}", {}).get("subject")
            passage_id = g.node(f"passage:{doc['id']}#{index}", "Passage", document=doc["id"], index=index,
                                pdf_page=page, printed_page=str(printed), section=section,
                                start=short(start), end=short(end), subject=subject)
            g.edge("IN", passage_id, doc_id)
    for code, doc in (mapping.get("documents") or {}).items():
        g.node(f"document:{code}", "Document", code=code, **doc)

    # 4. 근거 카드(규칙에 잇지 않은 해석 주의 카드도 넣는다: 구절·문서까지만 이어진다)
    links = ResearchGraph(research, pdf.get("passage_metadata", {}), pdf["documents"])
    cards = {card["id"]: card for card in research["sources"]}
    documents = {doc["id"]: doc for doc in pdf["documents"]}
    for card_id, card in cards.items():
        evidence = card.get("evidence") or {}
        link = links.source_link(card_id)
        claim_id = g.node(f"claim:{card_id}", "Claim", code=card_id, title=card["title"], kind=card.get("kind"),
                          claim=card.get("claim"), value=card.get("value"), condition=card.get("condition"),
                          limit=card.get("limit"), location=card.get("location"),
                          source_type=evidence.get("source_type"), source_title=link["title"],
                          source_url=link["url"], retrieved=evidence.get("retrieved"),
                          repository=evidence.get("repository"), commit=evidence.get("commit"),
                          code_path=evidence.get("path"), code_lines=evidence.get("lines"))
        if evidence.get("source_type") == "pdf":
            doc = documents.get(evidence["document_id"])
            for index in evidence["passage_index"]:
                if doc is None or not 1 <= index <= len(doc["passages"]):
                    problems.append(f"{card_id}: {evidence['document_id']} {index}번 구절이 없습니다")
                    continue
                g.edge("CITES", claim_id, f"passage:{doc['id']}#{index}")

    # 5. 규칙
    rules = {rule["id"]: rule for rule in research["rules"]}
    mapped = mapping["rules"]
    for rule_id in sorted(rules.keys() - mapped.keys()):
        problems.append(f"규칙 {rule_id}가 {MAPPING_FILE}에 없습니다")
    for rule_id in sorted(mapped.keys() - rules.keys()):
        problems.append(f"{MAPPING_FILE}의 규칙 {rule_id}가 {JSON_SOURCES['research']}에 없습니다")
    for rule_id, rule in rules.items():
        node_id = g.node(f"rule:{rule_id}", "Rule", code=rule_id, hazard=rule["label"], kind=rule.get("kind"),
                         method=rule.get("method"), bounds=rule.get("bounds"), limit=rule.get("limit"))
        if rule["label"] not in hazard_ids:
            problems.append(f"규칙 {rule_id}: '{rule['label']}' 유형이 {JSON_SOURCES['knowledge']}에 없습니다")
        else:
            g.edge("DETECTED_BY", hazard_ids[rule["label"]], node_id)
        for component in rule.get("components", []):
            g.edge("COMBINES", node_id, f"rule:{component}")
        for card_id in rule["sources"]:
            if card_id not in cards:
                problems.append(f"규칙 {rule_id}: 출처 카드 {card_id}가 없습니다")

    # 6. 측정값·가정·수식
    for name, text in mapping["metrics"].items():
        g.node(f"metric:{name}", "Metric", name=name, text=text)
    # 가정(시청 조건)은 엔진 버전별 노드다. 값은 그 버전 ViewingConfig 기본값이고, profile_defaults.fields의 필드가
    # 비어 있으면(None) ViewingConfig.resolve_geometry처럼 _PROFILE_DEFAULTS[profile]의 같은 순서 값을 쓴다.
    for key, item in mapping["assumptions"].items():
        for key_name in sorted(item.keys() - ASSUMPTION_KEYS):
            problems.append(f"가정 {key}: 알 수 없는 항목 {key_name}")
        for engine_name, engine in engines.items():
            missing = [field for field in item["viewing_fields"] if field not in engine["viewing_fields"]]
            for field in missing:
                problems.append(f"가정 {key}: {engine_name} ViewingConfig에 {field}가 없습니다")
            if missing:
                continue
            values = {field: engine["viewing"][field].get("value") for field in item["viewing_fields"]}
            resolved, profile_list = [], []
            rule = item.get("profile_defaults")
            if rule:
                table = (engine["profiles"] or {}).get("value")
                chosen = values.get(rule["by"])
                if not isinstance(table, dict) or chosen not in table:
                    problems.append(f"가정 {key}: {engine_name} {PROFILE_DEFAULTS}에 '{chosen}' 프로필이 없습니다")
                    continue
                if any(len(row) != len(rule["fields"]) for row in table.values()):
                    problems.append(f"가정 {key}: {PROFILE_DEFAULTS}의 값 개수가 profile_defaults.fields와 다릅니다")
                    continue
                for field, default in zip(rule["fields"], table[chosen]):
                    if values.get(field) is None and default is not None:
                        values[field] = default
                        resolved.append(field)
                profile_list = [f"{profile}: " + ", ".join(f"{field}={_show(value)}"
                                                         for field, value in zip(rule["fields"], row))
                                for profile, row in table.items()]
            node_id = g.node(f"assumption:{engine_name}:{key}", "Assumption", name=key, engine=engine_name,
                             text=item["text"], viewing_fields=item["viewing_fields"], from_profile=resolved,
                             profiles=profile_list, **values)
            g.edge("IN_ENGINE", node_id, f"engine:{engine_name}")
            for field in item["viewing_fields"]:
                g.edge("DEFINED_IN", node_id,
                       code_symbol(engine_name, f"ViewingConfig.{field}", engine["viewing"][field]["line"]))
            if rule:
                g.edge("DEFINED_IN", node_id, code_symbol(engine_name, PROFILE_DEFAULTS, engine["profiles"]["line"]))
    formulas = mapping["formulas"]
    for key, item in formulas.items():
        applies = item.get("engines") or list(engines)
        for engine_name in applies:
            if engine_name not in engines:
                problems.append(f"수식 {key}: 엔진 {engine_name}이 없습니다")
                continue
            code_file = engines[engine_name]["folder"] / item["code"]["file"]
            if not code_file.is_file():
                problems.append(f"수식 {key}: {engine_name}에 {item['code']['file']}이 없습니다")
            elif item["code"]["symbol"] not in defined_symbols(code_file):
                problems.append(f"수식 {key}: {engine_name} {item['code']['file']}에 {item['code']['symbol']}이 없습니다")
        g.node(f"formula:{key}", "Formula", name=key, latex=item["latex"], text=item["text"],
               code_file=item["code"]["file"], code_symbol=item["code"]["symbol"], engines=item.get("engines"))

    # 7. 파라미터(엔진 버전별 노드). 값은 그 버전 PSEConfig 기본값, 위치는 (:CodeSymbol).
    parameters = mapping["parameters"]
    constants = mapping.get("not_criteria") or {}
    documents_known = {f"document:{doc['id']}" for doc in pdf["documents"]}
    documents_known |= {f"document:{code}" for code in mapping.get("documents") or {}}
    for name in sorted(parameters.keys() & constants.keys()):
        problems.append(f"파라미터 {name}이 parameters와 not_criteria에 함께 있습니다")
    all_fields = set().union(*(engine["pse_fields"] for engine in engines.values())) if engines else set()
    for name in sorted(all_fields - parameters.keys() - constants.keys()):
        problems.append(f"PSEConfig 필드 {name}이 {MAPPING_FILE}에 없습니다(parameters나 not_criteria에 넣으세요)")
    for name in sorted((parameters.keys() | constants.keys()) - all_fields):
        problems.append(f"{MAPPING_FILE}의 파라미터 {name}이 어느 엔진 PSEConfig에도 없습니다")
    for name, spec in parameters.items():
        for key in sorted(spec.keys() - PARAMETER_KEYS):
            problems.append(f"파라미터 {name}: 알 수 없는 항목 {key}")
        if not spec.get("label"):
            problems.append(f"파라미터 {name}: 답변에 쓰는 이름(label)이 없습니다")
        if spec.get("op") not in mapping["ops"]:
            problems.append(f"파라미터 {name}: 비교 방향 {spec.get('op')!r}이 ops에 없습니다")
        for metric in spec.get("metrics") or []:
            if metric not in mapping["metrics"]:
                problems.append(f"파라미터 {name}: 측정값 {metric}이 metrics에 없습니다")
        for assumption in spec.get("assumes") or []:
            if assumption not in mapping["assumptions"]:
                problems.append(f"파라미터 {name}: 가정 {assumption}이 assumptions에 없습니다")
        for doc in spec.get("sources") or []:
            if f"document:{doc}" not in documents_known:
                problems.append(f"파라미터 {name}: 출처 문서 {doc}가 없습니다")
    for engine_name, engine in engines.items():
        for field in engine["pse_fields"]:
            node_id = f"parameter:{engine_name}:{field}"
            default = engine["pse"][field]
            value = {"value": default.get("value"), "expression": default.get("expression")}
            if field in parameters:
                spec = parameters[field]
                g.node(node_id, "Parameter", name=field, engine=engine_name, label=spec.get("label"),
                       op=spec.get("op"), unit=spec.get("unit"), criterion=True, **value)
                for metric in spec.get("metrics") or []:
                    g.edge("CHECKED_BY", node_id, f"metric:{metric}")
                for assumption in spec.get("assumes") or []:
                    g.edge("ASSUMES", node_id, f"assumption:{engine_name}:{assumption}")
                for doc in spec.get("sources") or []:
                    g.edge("SOURCED_FROM", node_id, f"document:{doc}")
            elif field in constants:
                g.node(node_id, "Parameter", name=field, engine=engine_name, note=constants[field], criterion=False,
                       **value)
            else:
                continue
            g.edge("IN_ENGINE", node_id, f"engine:{engine_name}")
            g.edge("DEFINED_IN", node_id, code_symbol(engine_name, f"PSEConfig.{field}", default["line"]))

    # 8. 기준(규칙 → 기준 → 파라미터·근거 카드·수식)
    roles = mapping["claim_roles"]
    unlinked_report, added, added_sources, used = [], [], [], set()
    for rule_id, rule_map in mapped.items():
        rule = rules.get(rule_id)
        if rule is None:
            continue
        if rule_map == {"historical": True}:
            if any(rule["label"] in engine["types"] for engine in engines.values()):
                problems.append(f"현재 엔진이 검사하는 규칙 {rule_id}는 과거 전용으로 지정할 수 없습니다")
            continue
        for key in sorted(rule_map.keys() - RULE_KEYS):
            problems.append(f"규칙 {rule_id}: 알 수 없는 항목 {key}")
        for key in PLAIN_KEYS:   # 답변 문장에 쓰는 쉬운 말 설명: 내부 변수·연산 기호·규칙 ID 없이
            text = rule_map.get(key)
            if not isinstance(text, str) or not text.strip():
                problems.append(f"규칙 {rule_id}: {key}(쉬운 말 설명)가 없습니다")
            elif INTERNAL_TERMS.search(text):
                problems.append(f"규칙 {rule_id}: {key}에 내부 이름이 있습니다({INTERNAL_TERMS.search(text).group(0)})")
            else:
                g.nodes[f"rule:{rule_id}"]["props"][key] = text.strip()
        checking = [name for name, engine in engines.items() if rule["label"] in engine["types"]]
        if engines and not checking:
            problems.append(f"규칙 {rule_id}: '{rule['label']}' 유형을 검사하는 엔진이 없습니다")
        # 규칙 출처 = hazard_research.json의 sources + 사용자 결정으로 더한 카드(원본 JSON은 고치지 않는다)
        extra = rule_map.get("added_sources") or {}
        for card_id, reason in extra.items():
            if card_id not in cards:
                problems.append(f"규칙 {rule_id}: added_sources의 {card_id}는 쓸 수 있는 카드가 아닙니다")
            elif card_id in rule["sources"]:
                problems.append(f"규칙 {rule_id}: added_sources의 {card_id}는 이미 규칙 출처에 있습니다")
            elif not reason:
                problems.append(f"규칙 {rule_id}: added_sources의 {card_id}에 이유가 없습니다")
            else:
                added_sources.append({"rule": rule_id, "claim": card_id, "reason": reason})
        allowed = [*rule["sources"], *(card_id for card_id in extra if card_id in cards)]
        linked, seen = set(), set()
        for order, criterion in enumerate(rule_map["criteria"], start=1):
            cid = criterion["id"]
            if not cid.startswith(f"{rule_id}.") or cid in seen:
                problems.append(f"기준 id {cid}는 '{rule_id}.'로 시작하고 겹치지 않아야 합니다")
            seen.add(cid)
            for key in sorted(criterion.keys() - CRITERION_KEYS):
                problems.append(f"기준 {cid}: 알 수 없는 항목 {key}")
            params = criterion.get("parameters") or {}
            if params and "provenance" in criterion:
                problems.append(f"기준 {cid}: 파라미터가 있으면 provenance는 파라미터마다 적습니다")
            if not params and criterion.get("provenance") not in PROVENANCE:
                problems.append(f"기준 {cid}: 파라미터가 없으면 provenance(세 분류 중 하나)가 필요합니다")
            combine = criterion.get("combine", "all")
            if combine not in COMBINE:
                problems.append(f"기준 {cid}: combine {combine!r}은 all 또는 any여야 합니다")
            # metrics: 파라미터를 여러 측정 열이 함께 쓸 때(휘도·적색) 이 기준이 비교하는 열만 고른다.
            narrowed = criterion.get("metrics")
            if narrowed is not None:
                offered = {m for name in params for m in (parameters.get(name) or {}).get("metrics") or []}
                if not narrowed or any(m not in offered for m in narrowed):
                    problems.append(f"기준 {cid}: metrics {narrowed}는 파라미터의 metrics 안에서 골라야 합니다")
            node_id = g.node(f"criterion:{cid}", "Criterion", code=cid, rule=rule_id, order=order,
                             text=criterion["text"],
                             combine=combine if len(params) > 1 else None, provenance=criterion.get("provenance"),
                             added_from=criterion.get("added_from"), note=criterion.get("note"), metrics=narrowed)
            g.edge("HAS_CRITERION", f"rule:{rule_id}", node_id)
            if criterion.get("added_from"):
                added.append({"criterion": cid, "added_from": criterion["added_from"]})
            for position, (name, provenance) in enumerate(params.items(), start=1):
                if name not in parameters:
                    problems.append(f"기준 {cid}: 파라미터 {name}이 parameters에 없습니다")
                    continue
                if provenance not in PROVENANCE:
                    problems.append(f"기준 {cid}: {name}의 provenance {provenance!r}가 세 분류 중 하나가 아닙니다")
                used.add(name)
                for engine_name in checking:
                    if name not in engines[engine_name]["pse_fields"]:
                        problems.append(f"기준 {cid}: {engine_name}이 '{rule['label']}'를 검사하는데 {name}이 없습니다")
                    else:
                        g.edge("IMPLEMENTED_AS", node_id, f"parameter:{engine_name}:{name}", provenance=provenance,
                               order=position)
            role_of = {}
            for key, role in roles.items():
                for card_id in criterion.get(key) or []:
                    if card_id in role_of:
                        problems.append(f"기준 {cid}: {card_id}가 두 역할에 함께 있습니다")
                    elif card_id not in allowed:
                        problems.append(f"기준 {cid}: {card_id}가 규칙 {rule_id}의 출처에 없습니다")
                    else:
                        g.edge("SUPPORTED_BY", node_id, f"claim:{card_id}", role=role)
                        linked.add(card_id)
                    role_of[card_id] = role
            for formula in criterion.get("formulas") or []:
                if formula not in formulas:
                    problems.append(f"기준 {cid}: 수식 {formula}이 formulas에 없습니다")
                    continue
                limited = formulas[formula].get("engines")
                if limited and checking and not set(limited) & set(checking):
                    problems.append(f"기준 {cid}: 수식 {formula}의 엔진이 이 유형을 검사하지 않습니다")
                g.edge("EXPRESSED_BY", node_id, f"formula:{formula}")
        # 규칙 단위 참고 근거: (:Rule)-[:SUPPORTED_BY {role: reference, note}]->(:Claim). 기준에는 잇지 않는다.
        rule_refs = rule_map.get("reference") or {}
        for card_id, reason in rule_refs.items():
            if card_id not in allowed:
                problems.append(f"규칙 {rule_id}: reference의 {card_id}가 규칙 출처에 없습니다")
            elif card_id in linked:
                problems.append(f"규칙 {rule_id}: {card_id}가 규칙 reference와 기준에 함께 있습니다")
            elif not reason:
                problems.append(f"규칙 {rule_id}: reference의 {card_id}에 이유가 없습니다")
            else:
                g.edge("SUPPORTED_BY", f"rule:{rule_id}", f"claim:{card_id}", role=roles["reference"], note=reason)
        for card_id in extra:
            if card_id in cards and card_id not in linked and card_id not in rule_refs:
                problems.append(f"규칙 {rule_id}: added_sources의 {card_id}를 어느 기준·규칙에도 잇지 않았습니다")
        reasons = rule_map.get("unlinked") or {}
        for card_id in reasons:
            if card_id not in rule["sources"]:
                problems.append(f"규칙 {rule_id}: unlinked의 {card_id}가 규칙 출처에 없습니다")
            elif card_id in linked or card_id in rule_refs:
                problems.append(f"규칙 {rule_id}: {card_id}가 unlinked인데 기준이나 규칙에 연결돼 있습니다")
        for card_id in rule["sources"]:
            if card_id in linked:
                continue
            entry = {"rule": rule_id, "claim": card_id}
            if card_id in rule_refs:
                entry.update(rule_role=roles["reference"], reason=rule_refs[card_id])
            else:
                entry["reason"] = reasons.get(card_id, NO_REASON)
            unlinked_report.append(entry)

    # 9. 위험 이유: (:HazardType)-[:HAS_RISK_REASON {order}]->(:RiskReason)-[:SUPPORTED_BY {role}]->(:Claim).
    # 사용자가 PDF 원문으로 확인한 이유만 매핑에 넣는다. 챗봇은 "왜 위험해?"를
    # 이 노드로만 답한다. 규칙 ID로 묶지만 노드는 위험 유형에 잇는다(이유는 검출 규칙이 아니라 유형에 대한 것이다).
    # 모든 유형에 공통인 이유(common_risk_reasons, 'RR-COMMON-번호')는 노드 하나를 모든 위험 유형에 잇고,
    # 유형별 이유보다 먼저 답한다(12-11 사용자 결정: 유형마다 복사하지 않는다).
    reason_ids = set()

    def risk_reason(prefix, order, item, hazards, **props):
        rid = str(item.get("id") or "")
        if not rid.startswith(prefix) or rid in reason_ids:
            problems.append(f"위험 이유 id {rid or '(없음)'}는 '{prefix}'로 시작하고 겹치지 않아야 합니다")
        reason_ids.add(rid)
        for key in sorted(item.keys() - RISK_REASON_KEYS):
            problems.append(f"위험 이유 {rid}: 알 수 없는 항목 {key}")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            problems.append(f"위험 이유 {rid}: 답에 보일 문장(text)이 없습니다")
            return
        if INTERNAL_TERMS.search(text):
            problems.append(f"위험 이유 {rid}: text에 내부 이름이 있습니다({INTERNAL_TERMS.search(text).group(0)})")
        if not item.get("support"):
            problems.append(f"위험 이유 {rid}: 이유를 직접 말하는 근거(support) 카드가 없습니다")
        node_id = g.node(f"risk_reason:{rid}", "RiskReason", code=rid, text=text.strip(), **props)
        for hazard_id in hazards:
            g.edge("HAS_RISK_REASON", hazard_id, node_id, order=order)
        role_of = {}
        for role in RISK_REASON_ROLES:
            # order: 같은 역할 안에서 매핑에 적은 순서(사용자가 정한 순서대로 답에 나온다)
            for index, card_id in enumerate(item.get(role) or [], start=1):
                if card_id in role_of:
                    problems.append(f"위험 이유 {rid}: {card_id}가 두 역할에 함께 있습니다")
                elif card_id not in cards:
                    problems.append(f"위험 이유 {rid}: 근거 카드 {card_id}가 없습니다")
                else:
                    g.edge("SUPPORTED_BY", node_id, f"claim:{card_id}", role=role, order=index)
                role_of[card_id] = role

    common = mapping.get("common_risk_reasons") or []
    if not isinstance(common, list):
        problems.append("common_risk_reasons는 목록이어야 합니다")
        common = []
    for order, item in enumerate(common, start=1):
        risk_reason("RR-COMMON-", order, item, list(hazard_ids.values()), scope="common")
    for rule_id, items in (mapping.get("risk_reasons") or {}).items():
        rule = rules.get(rule_id)
        if rule is None or rule["label"] not in hazard_ids:
            problems.append(f"위험 이유 {rule_id}: {JSON_SOURCES['research']}에 없는 규칙입니다")
            continue
        for order, item in enumerate(items or [], start=len(common) + 1):
            risk_reason(f"RR-{rule_id}-", order, item, [hazard_ids[rule["label"]]], hazard=rule["label"])

    # 10. 표시 유형(엔진 버전별로 합친 표, 그 버전이 검사하는 유형만)
    known_types = set(hazard_ids)
    for table_name, table in [("default", display["default"]), *display.get("engines", {}).items()]:
        for engine_type in table:
            if engine_type not in known_types:
                problems.append(f"{JSON_SOURCES['display']} {table_name}: '{engine_type}' 유형이 없습니다")
    for engine_name, engine in engines.items():
        table = dict(display["default"])
        table.update(display.get("engines", {}).get(engine_name, {}))
        for engine_type, entry in table.items():
            if engine_type not in engine["types"]:
                continue
            for position, shown in enumerate(entry.get("display", []), start=1):
                g.node(f"display:{shown}", "DisplayType", name=shown)
                g.edge("SHOWN_AS", hazard_ids[engine_type], f"display:{shown}", engine=engine_name,
                       detail=entry.get("detail"), order=position)

    # 11. 엣지 끝점
    for edge in g.edges.values():
        for end in ("source", "target"):
            if edge[end] not in g.nodes:
                problems.append(f"{edge['type']} 엣지의 {end} {edge[end]} 노드가 없습니다")

    if problems:
        raise KGBuildError(dict.fromkeys(problems))

    nodes = sorted(g.nodes.values(), key=lambda n: (n["label"], n["id"]))
    edges = sorted(g.edges.values(), key=lambda e: (e["type"], e["source"], e["target"],
                                                     json.dumps(e["props"], ensure_ascii=False, sort_keys=True)))
    report = {
        "unlinked_claims": unlinked_report,
        "parameters_without_criteria": sorted(constants) + sorted(set(parameters) - used - set(constants)),
        "added_criteria": added,
        "added_sources": added_sources,
        "engines": {name: {"hazard_types": engine["types"], "parameters": len(engine["pse_fields"])}
                    for name, engine in engines.items()},
        "engine_changes": changes,
        "counts": {"nodes": dict(sorted(Counter(n["label"] for n in nodes).items())),
                   "edges": dict(sorted(Counter(e["type"] for e in edges).items()))},
    }
    return {
        "_comment": "scripts/knowledge/kg_build.py가 만든 파일이다. 직접 고치지 말고 sources의 원본을 고친 뒤 다시 만든다.",
        "schema_version": 1,
        "mapping_status": mapping.get("status"),
        "sources": [MAPPING_FILE, *JSON_SOURCES.values(), *(info["config"] for info in mapping["engines"].values())],
        "nodes": nodes,
        "edges": edges,
        "report": report,
    }


def render(snapshot):
    """사람이 diff로 읽기 쉽게: 노드·엣지는 한 줄에 하나."""
    parts = []
    for key, value in snapshot.items():
        if key in ("nodes", "edges"):
            rows = ",\n".join("  " + json.dumps(item, ensure_ascii=False, sort_keys=True) for item in value)
            parts.append(f" {json.dumps(key)}: [\n{rows}\n ]")
        else:
            text = json.dumps(value, ensure_ascii=False, indent=1).replace("\n", "\n ")
            parts.append(f" {json.dumps(key)}: {text}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def load_snapshot(root=PROJECT_ROOT):
    return json.loads((Path(root) / SNAPSHOT_FILE).read_text(encoding="utf-8"))


def summary_lines(snapshot):
    report = snapshot["report"]
    lines = [f"노드 {len(snapshot['nodes'])}개, 엣지 {len(snapshot['edges'])}개 (매핑 상태: {snapshot['mapping_status']})"]
    for name, engine in report["engines"].items():
        lines.append(f"  {name}: 유형 {len(engine['hazard_types'])}종, PSEConfig 필드 {engine['parameters']}개")
    lines.append(f"기준에 연결되지 않은 카드 {len(report['unlinked_claims'])}장")
    for item in report["unlinked_claims"]:
        where = f" (규칙 단위 {item['rule_role']}로 연결)" if item.get("rule_role") else ""
        lines.append(f"  {item['rule']} {item['claim']}{where}: {item['reason']}")
    lines.append(f"규칙 출처 밖에서 더한 카드 {len(report['added_sources'])}장")
    for item in report["added_sources"]:
        lines.append(f"  {item['rule']} {item['claim']}: {item['reason']}")
    for name, change in report["engine_changes"].items():
        lines.append(f"{name} ← {change['from']}: {change['diff']}")
        for key in ("pse_added", "pse_removed", "pse_changed", "types_added", "types_removed", "viewing_changed"):
            if change[key]:
                lines.append(f"  {key}: {', '.join(change[key])}")
    lines.append(f"기준이 아닌 파라미터: {', '.join(report['parameters_without_criteria']) or '없음'}")
    lines.append(f"bounds 밖에서 보충한 기준 {len(report['added_criteria'])}개")
    return lines
