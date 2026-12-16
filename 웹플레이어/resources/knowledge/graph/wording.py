"""지식그래프 조회 결과(kg_trace)를 답변에 쓰는 문장으로(K-4).

문장은 그래프 값으로만 만든다. 판정을 바꾸지 않고, 기준값·비교 방향·출처 성격·근거 역할을 그대로 옮긴다.
- 근거 역할(role): support → "근거", reference → "참고", contrast → "대조(표준과 다른 점)".
  규칙 단위 참고(예: O03의 FLA-2, O07의 W05-2)는 "규칙 배경 참고(기준값의 근거 아님)"이다.
- 출처 성격(provenance): standard_as_is → "표준 값 그대로", standard_interpreted → "표준을 LUMI가 해석·적용",
  lumi_design → "LUMI가 정한 값".
- 비교 방향(op): > 초과, >= 이상, < 미만, <= 이하. within은 시간 창의 길이다.
- 값은 그 구간을 분석한 엔진 버전의 값이다. 버전을 모르면 그 유형을 검사하는 버전들의 값을 쓰고, 같으면 한 번만 쓴다.
- 사용자에게 보이는 문장에는 규칙 ID(O01 등)·내부 변수를 쓰지 않는다(graph.INTERNAL_TERMS). 규칙 ID는 참고 자료 목록에만.
- 출처 문장(source_lines)과 버전 비교 문장(version_lines)은 답변 앞에 그대로 붙는 확정 문장이다(K-4 보완).
"""

from __future__ import annotations

import operator
import re

from .graph import KnowledgeGraph

ROLE_WORDS = {"support": "근거", "reference": "참고", "contrast": "대조(표준과 다른 점)"}
RULE_REFERENCE_WORD = "규칙 배경 참고(기준값의 근거 아님)"
ROLE_SEQUENCE = (*ROLE_WORDS.values(), RULE_REFERENCE_WORD)   # 역할을 나열하는 순서
# 위험 이유(백로그 18)에 이은 근거 카드의 역할. 기준값 문장이 아니라 "왜 위험한가" 문장의 근거라 따로 둔다.
RISK_ROLE_WORDS = {"support": "근거", "reference": "참고", "contrast": "대조", "caveat": "해석 주의"}
ROLE_NOTE = ("출처 역할 · 근거는 기준값을 뒷받침하는 자료, 참고는 값을 정할 때 참고한 자료, "
             "대조(표준과 다른 점)는 LUMI 기준이 표준과 어떻게 다른지 보여 주는 자료예요. "
             "근거가 아닌 자료를 기준값의 근거로 읽지 마세요.")
PROVENANCE_WORDS = {"standard_as_is": "표준 값 그대로", "standard_interpreted": "표준을 LUMI가 해석·적용",
                    "lumi_design": "LUMI가 정한 값"}
OP_WORDS = {">": "초과", ">=": "이상", "<": "미만", "<=": "이하"}
OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
# 값 뒤에 붙여 읽는 단위. 그 밖의 단위(마이컬슨 대비, IoU 등)는 파라미터 이름이 설명하므로 숫자만 쓴다.
SUFFIX_UNITS = ("cd/m²", "ms", "s", "cpd", "Hz", "°/s")
COUNT_UNITS = {"명암 쌍": "쌍", "교대 전이 수": "회", "직전 1초 교대 전이 수": "회"}
PERCENT_UNIT = "화면 비율"   # 0~1 비율을 %로 읽는다
MEASURED_NOTE = "측정 비교는 설명용이며 판정은 엔진 결과 그대로입니다."
# 정적 패턴 측정 요약(PatternMeasurement)의 값 → 엔진 측정 열. 요약은 구간 중앙값이다(core/explanation/tools/measure.py).
SUMMARY_METRICS = {"pattern_area": ("area_pct", 0.01), "pattern_pairs": ("pairs", 1), "pattern_cpd": ("cpd", 1)}


def number(value, digits: int = 4) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, int) or float(value).is_integer() and digits < 4:
        return str(int(value))
    return f"{round(value, digits):g}"


def amount(value, unit: str | None, measured: bool = False) -> str:
    """값을 단위와 함께 읽는 말로(0.4 화면 비율 → 40%, 6 명암 쌍 → 6쌍, 20 cd/m² → 20 cd/m²).

    measured: 측정값이면 소수 자릿수를 줄인다(비율은 소수 첫째 자리, 그 밖은 둘째 자리). 기준값은 그대로 쓴다.
    """
    if unit == PERCENT_UNIT:
        return f"{number(round(value * 100, 4), 1 if measured else 4)}%"
    text = number(value, 2 if measured else 4)
    if unit in COUNT_UNITS:
        return f"{text}{COUNT_UNITS[unit]}"
    if unit in SUFFIX_UNITS:
        return f"{text} {unit}"
    return text


def value_text(parameter: dict) -> str:
    if parameter["value"] is None:
        return "값 없음"
    expression = parameter.get("expression")
    if expression:   # 엔진 코드의 식 그대로(1.0 / 17.0 → 1/17)
        shown = re.sub(r"(\d+)\.0\b", r"\1", expression).replace(" ", "")
        return f"{shown}(약 {amount(parameter['value'], parameter['unit'])})"
    return amount(parameter["value"], parameter["unit"])


def condition_text(parameter: dict) -> str:
    """파라미터 하나의 조건: 이름 값 비교 방향(예: 무늬 면적 40% 초과)."""
    words = f"{parameter['label']} {value_text(parameter)}"
    return f"{words} {OP_WORDS[parameter['op']]}" if parameter.get("op") in OP_WORDS else words


def claims_text(claims: list[dict]) -> str:
    groups: dict[str, list[str]] = {}
    for claim in claims:
        groups.setdefault(ROLE_WORDS.get(claim["role"], "연결"), []).append(claim["id"])
    return ", ".join(f"{role} {'·'.join(ids)}" for role, ids in groups.items())


def criterion_line(criterion: dict) -> str:
    """기준 하나: 설명: 조건들 (출처 성격) · 근거 역할 카드."""
    parameters = criterion["parameters"]
    if parameters:
        joiner = " 또는 " if criterion.get("combine") == "any" else ", "
        kinds = list(dict.fromkeys(p["provenance"] for p in parameters))
        if len(kinds) == 1:
            body = joiner.join(condition_text(p) for p in parameters) + f" ({PROVENANCE_WORDS[kinds[0]]})"
        else:
            body = joiner.join(f"{condition_text(p)} ({PROVENANCE_WORDS[p['provenance']]})" for p in parameters)
        line = f"{criterion['text']}: {body}"
    else:
        line = f"{criterion['text']} ({PROVENANCE_WORDS.get(criterion.get('provenance'), '출처 성격 미정')})"
    claims = claims_text(criterion["claims"])
    return f"{line} · {claims}" if claims else line


def rule_lines(rule: dict) -> list[str]:
    lines = [criterion_line(criterion) for criterion in rule["criteria"]]
    if rule["rule_references"]:
        lines.append(f"{RULE_REFERENCE_WORD} · " + "·".join(c["id"] for c in rule["rule_references"]))
    return lines


def _engines_label(labels: list[str]) -> str:
    prefix = "루미 "
    if len(labels) > 1 and all(label.startswith(prefix) for label in labels):
        return prefix + "·".join(label[len(prefix):] for label in labels)
    return "·".join(labels)


def _checking(kg: KnowledgeGraph, hazard_type: str, engine: str | None) -> list[dict]:
    """값을 쓸 엔진 버전: 지정한 엔진에 기준이 없으면 다른 엔진의 값을 빌리지 않는다."""
    from core.engine.catalog import ENGINE_LABELS
    engines = [{**item, "label": ENGINE_LABELS[item["name"]]} for item in kg.engines()
               if item["name"] in ENGINE_LABELS and hazard_type in item["hazard_types"]]
    chosen = [item for item in engines if item["name"] == engine]
    return chosen if engine is not None else engines


def criteria_blocks(kg: KnowledgeGraph, hazard_type: str, engine: str | None = None,
                    rule_id: str | None = None) -> list[dict]:
    """유형(또는 그 규칙 하나)의 구현 기준 문장. [{engines, label, lines}] — 버전별 값이 같으면 한 덩어리.

    engine: 그 구간을 분석한 엔진 버전. 없거나(CNN 구간·유형 설명) 그 유형을 검사하지 않으면 검사하는 버전 모두.
    rule_id: 그 규칙의 기준만(교집합처럼 다른 규칙을 묶는 유형에서 규칙마다 따로 쓸 때).
    """
    blocks: list[dict] = []
    for item in _checking(kg, hazard_type, engine):
        trace = kg.kg_trace(hazard_type, item["name"])
        lines = [line for rule in trace["rules"] if rule_id in (None, rule["id"]) for line in rule_lines(rule)]
        same = next((block for block in blocks if block["lines"] == lines), None)
        if same is not None:
            same["engines"].append(item["name"])
            same["labels"].append(item["label"])
        else:
            blocks.append({"engines": [item["name"]], "labels": [item["label"]], "lines": lines})
    for block in blocks:
        block["label"] = _engines_label(block.pop("labels"))
        if len(block["engines"]) > 1:
            block["label"] += " 공통"
    return blocks


def criteria_text(kg: KnowledgeGraph, hazard_type: str, engine: str | None = None,
                  rule_id: str | None = None) -> list[str]:
    """criteria_blocks를 줄 목록으로: "[딥러닝 기반 탐지 모델 값]" 머리줄과 "- 기준" 줄."""
    lines: list[str] = []
    for block in criteria_blocks(kg, hazard_type, engine, rule_id):
        lines.append(f"[{block['label']} 값]")
        lines.extend(f"- {line}" for line in block["lines"])
    return lines


def _criterion_name(rule: dict, criterion: dict, rules: int) -> str:
    """기준 이름. 규칙이 여럿인 유형(교집합)에서는 어느 유형의 기준인지 붙인다. 규칙 ID는 쓰지 않는다."""
    return f"{rule['hazard_type']} · {criterion['text']}" if rules > 1 else criterion["text"]


def card_roles(kg: KnowledgeGraph, hazard_type: str, engine: str | None = None) -> dict[str, list[str]]:
    """근거 카드 → 이 유형의 기준과 이어진 방식(예: ITU-4 → ["무늬가 차지하는 면적 근거", …])."""
    roles: dict[str, list[str]] = {}
    for item in _checking(kg, hazard_type, engine):
        rules = kg.kg_trace(hazard_type, item["name"])["rules"]
        for rule in rules:
            for criterion in rule["criteria"]:
                for claim in criterion["claims"]:
                    text = f"{_criterion_name(rule, criterion, len(rules))} {ROLE_WORDS.get(claim['role'], '연결')}"
                    roles.setdefault(claim["id"], [])
                    if text not in roles[claim["id"]]:
                        roles[claim["id"]].append(text)
            for claim in rule["rule_references"]:
                text = f"{rule['hazard_type']} {RULE_REFERENCE_WORD}" if len(rules) > 1 else RULE_REFERENCE_WORD
                roles.setdefault(claim["id"], [])
                if text not in roles[claim["id"]]:
                    roles[claim["id"]].append(text)
    return roles


def role_tags(kg: KnowledgeGraph, hazard_types: list[str], engine: str | None = None) -> dict[str, list[str]]:
    """근거 카드 → 이 유형들의 기준에서 맡은 역할(근거·참고·대조·규칙 배경 참고, 정해진 순서). 참고 자료 목록에 붙인다."""
    found: dict[str, set[str]] = {}
    for hazard_type in hazard_types:
        for item in _checking(kg, hazard_type, engine):
            for rule in kg.kg_trace(hazard_type, item["name"])["rules"]:
                for criterion in rule["criteria"]:
                    for claim in criterion["claims"]:
                        found.setdefault(claim["id"], set()).add(ROLE_WORDS.get(claim["role"], "연결"))
                for claim in rule["rule_references"]:
                    found.setdefault(claim["id"], set()).add(RULE_REFERENCE_WORD)
    return {card: [word for word in ROLE_SEQUENCE if word in words] for card, words in found.items()}


def card_links(kg: KnowledgeGraph, hazard_types: list[str],
               engine: str | None = None) -> dict[str, list[tuple[str, str | None, str]]]:
    """근거 카드 → (기준의 유형, 기준 이름, 역할) 목록. 버전·유형을 여러 번 지나도 같은 조합은 한 번만 넣는다.

    기준 이름 끝의 괄호 설명은 뺀다(빠른 장면 전환의 "진폭 조건(휘도 플래시와 같은 전이를 쓴다)"는 휘도 플래시의
    "진폭 조건"과 같은 이름으로 묶인다). 규칙 배경 참고는 기준 이름이 None이다.
    """
    links: dict[str, list[tuple[str, str | None, str]]] = {}

    def add(card: str, entry: tuple[str, str | None, str]) -> None:
        known = links.setdefault(card, [])
        if entry not in known:
            known.append(entry)

    for hazard_type in hazard_types:
        for item in _checking(kg, hazard_type, engine):
            for rule in kg.kg_trace(hazard_type, item["name"])["rules"]:
                for criterion in rule["criteria"]:
                    name = re.sub(r"\s*\([^()]*\)$", "", criterion["text"])
                    for claim in criterion["claims"]:
                        add(claim["id"], (rule["hazard_type"], name, ROLE_WORDS.get(claim["role"], "연결")))
                for claim in rule["rule_references"]:
                    add(claim["id"], (rule["hazard_type"], None, RULE_REFERENCE_WORD))
    return links


def link_parts(entries: list[tuple[str, str | None, str]], with_types: bool = True) -> list[str]:
    """카드 하나의 기준 연결을 짧은 묶음으로: 같은 기준·역할에 이어진 유형을 모으고, 같은 유형·역할의 기준을 모은다.

    예: [("휘도 플래시", "진폭 조건", "근거"), ("빠른 장면 전환", "진폭 조건", "근거")]
        → ["휘도 플래시·빠른 장면 전환: 진폭 조건 근거"]. with_types=False(유형이 하나인 질문)이면 유형을 붙이지 않는다.
    """
    by_criterion: dict[tuple[str | None, str], list[str]] = {}
    for hazard, criterion, role in entries:
        types = by_criterion.setdefault((criterion, role), [])
        if hazard not in types:
            types.append(hazard)
    groups: dict[tuple[tuple[str, ...], str], list[str]] = {}
    for (criterion, role), types in by_criterion.items():
        names = groups.setdefault((tuple(types), role), [])
        if criterion and criterion not in names:
            names.append(criterion)
    parts = []
    for (types, role), names in groups.items():
        text = f"{', '.join(names)} {role}" if names else role
        parts.append(f"{'·'.join(types)}: {text}" if with_types else text)
    return parts


def rule_plain(kg: KnowledgeGraph, hazard_type: str, engine: str | None = None,
               rule_id: str | None = None) -> dict[str, str]:
    """규칙의 쉬운 말 설명 {summary, caveat}(매핑 원본). 사용자에게 보이는 답에 내부 변수 대신 쓴다."""
    for item in _checking(kg, hazard_type, engine):
        for rule in kg.kg_trace(hazard_type, item["name"])["rules"]:
            if rule_id in (None, rule["id"]) and (rule_id is not None or rule["part_of"] is None):
                return {key: rule[key] for key in ("summary", "caveat") if rule.get(key)}
    return {}


def _source_name(claim: dict) -> str:
    """카드 이름: ID 제목(문서 저자·연도). 문서 이름은 구절의 문서 제목 앞부분만 쓴다."""
    document = next((p["document_title"] for p in claim["passages"] if p.get("document_title")), None)
    short = document.split(" · ", 1)[0] if document else None
    return f"{claim['id']} {claim['title']}" + (f"({short})" if short else "")


def _source_block(trace: dict) -> list[str]:
    rules = trace["rules"]
    by_role: dict[str, dict[str, list[str]]] = {}
    unlinked = []
    for rule in rules:
        for criterion in rule["criteria"]:
            name = _criterion_name(rule, criterion, len(rules))
            if not criterion["claims"]:
                kinds = list(dict.fromkeys(p["provenance"] for p in criterion["parameters"]))
                kind = criterion.get("provenance") if not kinds else kinds[0] if len(kinds) == 1 else None
                unlinked.append(f"{name}({PROVENANCE_WORDS[kind]})" if kind in PROVENANCE_WORDS else name)
            for claim in criterion["claims"]:
                cards = by_role.setdefault(ROLE_WORDS.get(claim["role"], "연결"), {})
                used = cards.setdefault(_source_name(claim), [])
                if name not in used:
                    used.append(name)
        for claim in rule["rule_references"]:
            cards = by_role.setdefault(RULE_REFERENCE_WORD, {})
            cards.setdefault(_source_name(claim), [])
    lines = []
    for role in ROLE_SEQUENCE:
        cards = by_role.get(role)
        if cards:
            lines.append(f"{role}: " + "; ".join(f"{card} → {', '.join(used)}" if used else card
                                                  for card, used in cards.items()))
    if unlinked:
        lines.append("연결된 출처 카드가 없는 기준: " + ", ".join(unlinked))
    return lines


def source_lines(kg: KnowledgeGraph, hazard_type: str, engine: str | None = None) -> list[str]:
    """유형 기준의 출처를 역할별 확정 문장으로: "[유형 기준의 출처 · 루미 …]"와 "- 근거: …", "- 참고: …", "- 대조(…): …".

    역할은 기준마다 그래프의 연결 그대로다. 한 카드가 기준에 따라 근거이기도 하고 대조이기도 하면 두 줄에 모두 나온다.
    """
    blocks: list[dict] = []
    for item in _checking(kg, hazard_type, engine):
        lines = _source_block(kg.kg_trace(hazard_type, item["name"]))
        same = next((block for block in blocks if block["lines"] == lines), None)
        if same is not None:
            same["labels"].append(item["label"])
        else:
            blocks.append({"labels": [item["label"]], "lines": lines})
    out = []
    for block in blocks:
        label = _engines_label(block["labels"]) + (" 공통" if len(block["labels"]) > 1 else "")
        out.append(f"[{hazard_type} 기준의 출처 · {label}]")
        out.extend(f"- {line}" for line in block["lines"] or ["지식그래프에 연결된 출처가 없어요."])
    return out


def _parameter_index(kg: KnowledgeGraph, engine: str) -> dict[str, dict]:
    """엔진 버전의 기준 파라미터 이름 → {parameter, types(그 파라미터를 쓰는 유형)}."""
    index: dict[str, dict] = {}
    for hazard_type in kg.engine_hazard_types(engine):
        for rule in kg.kg_trace(hazard_type, engine)["rules"]:
            for criterion in rule["criteria"]:
                for parameter in criterion["parameters"]:
                    entry = index.setdefault(parameter["name"], {"parameter": parameter, "types": []})
                    if rule["hazard_type"] not in entry["types"]:
                        entry["types"].append(rule["hazard_type"])
    return index


def _setting_names(lines: list[str] | None, separator: str) -> list[str]:
    return [line.split(separator, 1)[0].strip() for line in lines or []]


def _settings_text(names: list[str], index: dict[str, dict], engine_label: str) -> str:
    known = [index[name] for name in names if name in index]
    other = len(names) - len(known)
    types = list(dict.fromkeys(t for entry in known for t in entry["types"]))
    # 괄호를 겹치지 않게 쓴다(표시 이름이 괄호를 붙인다: 공간 패턴(움직이는 무늬)).
    text = f"{len(names)}개 · {engine_label}" + (f"의 {', '.join(types)} 기준" if types else "")
    parts = [condition_text(entry["parameter"]) for entry in known]
    if other:
        parts.append(f"기준 문장에 쓰지 않는 엔진 설정값 {other}개")
    return f"{text}: {', '.join(parts)}"


def version_lines(kg: KnowledgeGraph, a: str | None = None, b: str | None = None) -> dict:
    """엔진 버전 두 개의 기준 차이를 확정 문장으로(kg_compare_versions + 버전 사이 config 차이).

    추가·빠짐·값 변경·공통을 모두 적는다(없으면 "없음"). 기준 문장에 쓰지 않는 엔진 설정값은 이름 대신 개수만 적는다.
    결과 {a, b, label, lines, types(차이가 있는 유형)}.
    """
    engines = {item["name"]: item for item in kg.engines()}
    names = list(engines)
    a, b = a or names[0], b or ("lumi-1.1" if "lumi-1.1" in engines else names[-1])
    label_a, label_b = engines[a]["label"], engines[b]["label"]
    types_a, types_b = engines[a]["hazard_types"], engines[b]["hazard_types"]
    compared = {hazard_type: kg.kg_compare_versions(hazard_type, a, b)
                for hazard_type in dict.fromkeys(types_b + types_a)}
    first = next(iter(compared.values()))
    diff = first["engine_diff"] or {}
    index_a, index_b = _parameter_index(kg, a), _parameter_index(kg, b)
    added_types, removed_types = first["only_in"][b], first["only_in"][a]
    common = [t for t in types_b if t in types_a]
    changed, changed_types = [], []
    for hazard_type in common:
        for row in compared[hazard_type]["criteria"]:
            for parameter in row["parameters"]:
                if parameter["same"] is False:
                    changed.append(f"{hazard_type} · {parameter['label']} {amount(parameter[a], parameter['unit'])}"
                                   f" → {amount(parameter[b], parameter['unit'])}")
                    if hazard_type not in changed_types:
                        changed_types.append(hazard_type)
    changed_settings = [name for name in _setting_names(diff.get("pse_changed"), ":") if name not in index_b]
    added = _setting_names(diff.get("pse_added"), " = ")
    removed = _setting_names(diff.get("pse_removed"), " = ")
    if not diff:
        # R2와 DL처럼 같은 기반에서 갈라진 모델은 각자 쓰는 기준을 직접 비교한다.
        added = sorted(index_b.keys() - index_a.keys())
        removed = sorted(index_a.keys() - index_b.keys())
    lines = [f"[{label_a} → {label_b} 기준 비교 · 지식그래프]",
             "- 추가된 유형: " + (", ".join(added_types) + f" · {label_b}만 검사" if added_types else "없음"),
             "- 추가된 기준값 " + _settings_text(added, index_b, label_b) if added else "- 추가된 기준값: 없음"]
    value_line = "; ".join(changed) if changed else "없음"
    if changed_settings:
        value_line += f" (기준 문장에 쓰지 않는 엔진 설정값 {len(changed_settings)}개도 바뀜)"
    lines.append(f"- 값이 바뀐 기준값: {value_line}")
    gone = []
    if removed_types:
        gone.append(", ".join(removed_types) + f" · {label_b}에서 검사하지 않음")
    if removed:
        gone.append("기준값 " + _settings_text(removed, index_a, label_a))
    lines.append("- 빠진 유형·기준값: " + ("; ".join(gone) if gone else "없음"))
    if diff.get("viewing_changed"):
        lines.append(f"- 바뀐 시청 조건 가정: {len(diff['viewing_changed'])}개")
    same = [t for t in common if t not in changed_types]
    if same:
        lines.append(f"- 두 버전 공통(기준값 같음): {', '.join(same)}")
    types = list(dict.fromkeys(added_types + removed_types + changed_types))
    differs = bool(types or added or removed or changed_settings or diff.get("viewing_changed"))
    return {"a": a, "b": b, "label": f"{label_a} → {label_b}", "lines": lines, "types": types, "differs": differs}


def _metric_name(trace: dict, metric: str) -> str:
    return trace["metrics"].get(metric, metric).split("(", 1)[0].strip()


def _compared(trace: dict):
    """측정 열로 비교할 수 있는 (파라미터, 측정 열). 같은 쌍은 한 번만."""
    seen = set()
    for rule in trace["rules"]:
        for criterion in rule["criteria"]:
            for parameter in criterion["parameters"]:
                if parameter.get("op") not in OPS or parameter["value"] is None:
                    continue
                for metric in parameter["metrics"]:
                    if (parameter["name"], metric) not in seen:
                        seen.add((parameter["name"], metric))
                        yield parameter, metric


def measured_lines(trace: dict, frames: dict) -> list[str]:
    """그 버전 엔진의 구간 프레임 측정(model_extra.frame_measurements)을 같은 버전 기준값과 비교한 문장.

    프레임마다 기준을 만족하는지 세고 측정 범위를 함께 적는다. 판정(여러 기준·시간 창의 조합)은 바꾸지 않는다.
    """
    lines = []
    for parameter, metric in _compared(trace):
        values = [v for v in frames.get(metric) or [] if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if not values:
            continue
        met = sum(OPS[parameter["op"]](v, parameter["value"]) for v in values)
        unit = parameter["unit"]
        lines.append(f"측정 비교 · {_metric_name(trace, metric)}: 구간 {len(values)}프레임의 측정 범위 "
                     f"{amount(min(values), unit, True)}–{amount(max(values), unit, True)}, "
                     f"기준({condition_text(parameter)})을 만족한 프레임 {met}개.")
    return lines + [MEASURED_NOTE] if lines else []


def summary_lines(trace: dict, measurement) -> list[str]:
    """정적 패턴 측정 요약(구간 중앙값, 같은 엔진 버전)을 같은 버전 기준값과 비교한 문장."""
    lines = []
    for parameter, metric in _compared(trace):
        if metric not in SUMMARY_METRICS:
            continue
        field, scale = SUMMARY_METRICS[metric]
        value = getattr(measurement, field) * scale
        state = "만족" if OPS[parameter["op"]](value, parameter["value"]) else "만족하지 않음"
        lines.append(f"측정 비교 · {_metric_name(trace, metric)} 구간 중앙값 "
                     f"{amount(value, parameter['unit'], True)}: "
                     f"기준({condition_text(parameter)}) {state}.")
    return lines + [MEASURED_NOTE] if lines else []
