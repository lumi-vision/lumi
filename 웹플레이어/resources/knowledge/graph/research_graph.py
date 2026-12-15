"""Traverse curated hazard, rule, evidence-card and PDF-passage relationships."""

import json
from collections import defaultdict, deque
from urllib.parse import quote

from .graph import KGDataError, load_knowledge_graph


def code_url(evidence):
    """커밋에 고정한 GitHub 링크와 줄 범위."""
    first, last = evidence["lines"]
    return (f"https://github.com/{evidence['repository']}/blob/{evidence['commit']}/"
            f"{quote(evidence['path'])}#L{first}-L{last}")


class ResearchGraph:
    def __init__(self, research, passage_metadata, documents=()):
        self.rules = {rule["label"]: rule for rule in research["rules"]}
        self.rules_by_id = {rule["id"]: rule for rule in research["rules"]}
        self.cards = {card["id"]: card for card in research["sources"]}
        self.passage_metadata = passage_metadata
        self.documents = {doc["id"]: doc for doc in documents}
        self.index_passages = {
            f"PDF-{code}-{i}": (doc, passage)
            for code, doc in self.documents.items()
            for i, passage in enumerate(doc["passages"], 1)
        }
        # 답변·참고 자료에 쓰는 카드: 어느 규칙의 출처에 있는 카드. 규칙에 잇지 않은 해석 주의 카드(F05-1)는
        # 기준 근거로 쓰지 않으므로 여기서 빠진다(위험 이유·임상 해석에서만 쓴다, 2026-12-10 사용자 결정).
        cited = {card_id for rule in research["rules"] for card_id in rule["sources"]}
        self.answer_cards = {k: v for k, v in self.cards.items() if k in cited}

    def answer_sources(self, rule):
        """규칙의 출처 카드 가운데 답변에 쓸 수 있는 것(rule은 규칙 dict)."""
        return [card_id for card_id in rule["sources"] if card_id in self.answer_cards]

    def source_link(self, card_id):
        """근거 카드의 원문 링크(명세 13 §4.3). 출처 유형마다 만들고 Notion 카드 링크는 쓰지 않는다.
        pdf: 문서 제목 + 쪽 + DOI(또는 공식 URL), web_snapshot: URL + 조회일, code: 커밋 고정 링크."""
        card = self.cards[card_id]
        head = f"{card_id} · {card['title']}"
        evidence = card.get("evidence")
        if evidence is None:
            raise ValueError(f"출처 유형이 없는 근거 카드입니다: {card_id}")
        kind = evidence["source_type"]
        if kind == "pdf":
            doc = self.documents[evidence["document_id"]]
            passages = [doc["passages"][i - 1] for i in evidence["passage_index"]]
            pages = sorted({p[0] for p in passages})
            # 인쇄 쪽도 PDF 쪽 순서로 쓴다(구절 등록 순서가 쪽 순서와 다를 수 있음: F25는 §5.7, §5.3, §5.4).
            printed = [p[1] for p in sorted(passages, key=lambda p: p[0]) if p[1] != "표기 없음"]
            where = f"PDF {'·'.join(map(str, pages))}쪽"
            if printed:
                where += f" (인쇄 {', '.join(dict.fromkeys(printed))})"
            url = doc["url"] + (f"#page={pages[0]}" if doc["url"].lower().endswith(".pdf") else "")
            return {"title": f"{head} · {doc['title']} · {where}", "url": url}
        if kind == "web_snapshot":
            return {"title": f"{head} · {evidence['section']} · {evidence['retrieved']} 조회", "url": evidence["url"]}
        if kind == "code":
            first, last = evidence["lines"]
            name = evidence["path"].rsplit("/", 1)[-1]
            return {"title": f"{head} · {evidence['repository']} {name} {first}–{last}줄 · 커밋 {evidence['commit'][:7]}",
                    "url": code_url(evidence)}
        raise ValueError(f"알 수 없는 출처 유형입니다: {kind}")

    def walk_rules(self, topics):
        """Yield (starting hazard type, rule path), including each component."""
        queue = deque((topic, (self.rules[topic]["id"],)) for topic in topics if topic in self.rules)
        while queue:
            topic, path = queue.popleft()
            yield topic, path
            for child in self.rules_by_id[path[-1]].get("components", ()):
                if child not in path:
                    queue.append((topic, (*path, child)))

    def passage_paths(self, walks, passages):
        """Follow rule-to-card and card-to-passage edges for this question."""
        by_card = defaultdict(list)
        for passage in passages:
            card_ids = passage["cards"]
            if isinstance(card_ids, str):
                card_ids = json.loads(card_ids)
            prefix, _, chunk = passage["id"].rpartition("-")
            if prefix not in self.index_passages or not chunk.isdecimal():
                continue
            _, approved = self.index_passages[prefix]
            scope = self.passage_metadata.get(prefix, {})
            for card_id in approved[3]:
                if card_id not in card_ids:
                    continue
                by_card[card_id].append((passage["id"], scope.get("rules")))

        paths = defaultdict(list)
        for topic, path in walks:
            rule_id = path[-1]
            for card_id in self.answer_sources(self.rules_by_id[rule_id]):
                for passage_id, allowed_rules in by_card[card_id]:
                    if allowed_rules is None or rule_id in allowed_rules:
                        paths[passage_id].append({
                            "topic": topic, "rule_ids": list(path), "card_id": card_id,
                            "passage_id": passage_id,
                        })
        return paths


def load_research_graph():
    return load_knowledge_graph().research()


def project_research(graph):
    """Restore the ordered V2.5 API from typed properties and COMBINES/CITES/IN edges."""
    try:
        return _project_research(graph)
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise KGDataError("규칙·카드·문서 또는 구절의 이관 정보가 누락되었거나 잘못되었습니다.") from exc


def _project_research(graph):
    meta = graph.nodes["knowledge:approved"]["props"]

    def props(key):
        return graph.nodes[key]["props"]

    def targets(key, kind):
        return [edge["target"] for edge in graph.out.get((kind, key), [])]

    rules, cards, documents, metadata = [], [], [], {}
    for code in meta["rule_ids"]:
        key = "rule:" + code
        p = props(key)
        rule = {k: p[k] for k in ("kind", "method", "bounds", "limit")}
        rule.update(id=code, label=p["hazard"], sources=list(p["answer_sources"]))
        if not set(rule["sources"]) <= set(meta["claim_ids"]):
            raise KGDataError(f"{code}의 답변용 카드가 누락되었습니다.")
        if "components" in p:
            rule["components"] = list(p["components"])
        children = rule.get("components", [])
        if (not set(children) <= set(meta["rule_ids"]) or
                sorted("rule:" + child for child in children) != sorted(targets(key, "COMBINES"))):
            raise KGDataError(f"{code}의 구성 규칙 연결이 일치하지 않습니다.")
        rules.append(rule)

    owners = defaultdict(list)
    for code in meta["claim_ids"]:
        key = "claim:" + code
        if key not in graph.nodes:
            raise KGDataError(f"등록된 근거 카드가 누락되었습니다: {code}")
        p = props(key)
        card = {k: p[k] for k in ("title", "kind", "claim", "value", "condition", "limit", "location")}
        evidence = {"source_type": p["source_type"]}
        if p["source_type"] == "pdf":
            cited = targets(key, "CITES")
            docs = {props(pid)["document"] for pid in cited}
            if len(docs) != 1 or not docs <= set(meta["document_ids"]):
                raise KGDataError(f"{code}의 문서·구절 연결이 일치하지 않습니다.")
            evidence.update(document_id=docs.pop(), passage_index=sorted(props(pid)["index"] for pid in cited))
            for pid in cited:
                owners[pid].append(code)
        elif p["source_type"] == "web_snapshot":
            evidence.update(url=p["source_url"], section=p["web_section"], retrieved=p["retrieved"],
                            snapshot=p.get("snapshot"), sha256=p.get("sha256"))
        elif p["source_type"] == "code":
            evidence.update(repository=p["repository"], path=p["code_path"], commit=p["commit"], lines=p["code_lines"])
            if "retrieved" in p:
                evidence["retrieved"] = p["retrieved"]
        else:
            raise KGDataError(f"{code}의 출처 유형을 확인할 수 없습니다.")
        cards.append(dict(card, id=code, url=p["original_url"], evidence=evidence))

    for code in meta["document_ids"]:
        key = "document:" + code
        d = props(key)
        doc = {k: d[k] for k in ("title", "filename", "download", "url", "sha256") if k in d}
        passages = []
        for i in range(1, d["passage_count"] + 1):
            pid, prefix = f"passage:{code}#{i}", f"PDF-{code}-{i}"
            p = props(pid)
            if (p["index_prefix"] != prefix or p["index"] != i or p["document"] != code
                    or targets(pid, "IN") != [key] or pid not in owners):
                raise KGDataError(f"PDF 색인과 구절 연결이 일치하지 않습니다: {pid}")
            scope = {}
            if "subject" in p:
                scope["subject"] = p["subject"]
            if p["scope_mode"] == "restricted":
                allowed = p["allowed_rules"]
                if not isinstance(allowed, list) or not set(allowed) <= set(meta["rule_ids"]):
                    raise KGDataError(f"구절 검색 범위가 잘못되었습니다: {pid}")
                scope["rules"] = list(allowed)
            elif p["scope_mode"] != "inherited" or "allowed_rules" in p:
                raise KGDataError(f"구절 검색 범위를 확인할 수 없습니다: {pid}")
            if scope:
                metadata[prefix] = scope
            if sorted(p["card_ids"]) != sorted(owners.pop(pid)):
                raise KGDataError(f"구절의 근거 카드와 인용 관계가 다릅니다: {pid}")
            passages.append([p["pdf_page"], p["printed_page"], p["section"], p["card_ids"], p["start"], p["end"]])
        documents.append(dict(doc, id=code, passages=passages))
    if owners:
        raise KGDataError("문서에서 찾을 수 없는 인용 구절이 있습니다.")
    return ResearchGraph({"rules": rules, "sources": cards}, metadata, documents)
