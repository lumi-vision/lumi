"""Intent routing and fixed, source-backed text for recorded observations and quotations."""

import asyncio
import re
from dataclasses import dataclass

from knowledge.graph import wording
from knowledge.graph.graph import KGBackendError, KGDataError, KGQueryError, load_knowledge_graph
from knowledge.graph.hazard_knowledge import load_graph
from knowledge.graph.research_graph import load_research_graph
from knowledge.rag.pdf_rag import index_directory, retrieve

from .gemini import CaptionError
from .rag_generator import RagGenerationError

ITU = re.compile(r"\bitu|ITU|BT\.?\s*1702|국제전기통신연합", re.I)
DOCUMENT = re.compile(r"pdf|원문|페이지|쪽수|몇\s*쪽|권고|링크|인쇄\s*쪽|논문명|논문\s*제목|문서명", re.I)
VISUAL = re.compile(r"보이|보여|보였|보인|생겼|생긴|어디에|무슨\s*장면|어떤\s*장면|"
                    r"(?:장면|화면|영상)\s*(?:은|이|을|에|에서)?\s*(?:뭐|무엇|묘사|설명|어땠|어때|내용|상황|어떤|어떻게)|"
                    r"사물|시각적|관찰|앞뒤|직전|직후|대사")
MEASURE = re.compile(r"측정|수치|점유|면적|주파수|cpd|몇\s*(?:%|퍼센트|쌍|번|회)|명암\s*쌍|얼마", re.I)
CRITERIA = re.compile(r"기준|규칙|조건|표준|임계|버전|루미\s*\d|lumi\s*\d", re.I)
RESEARCH = re.compile(r"연구|위험\s*(?:한\s*)?(?:이유|요인)|왜.*(?:위험|해로)|문헌|논문|근거|출처|study\s*\d", re.I)
DETECTION = re.compile(r"검출|판정|탐지|감지|걸렸|잡혔|건너|스킵|경고|모델|엔진")
DOMAIN = re.compile(r"위험|패턴|무늬|플래시|휘도|광과민|발작|번쩍|점멸|깜[박빡]|빛이|"
                    r"장면|구간|프레임|화면|영상|동영상|자막|보정|시청|유형|루미|lumi|검사|밝기|대비|"
                    r"점수|대사|전이|안전|봐도|괜찮|해석|원리|간격|빈도|색도|포화|위상|지속|횟수", re.I)
FOLLOW = re.compile(r"(?:그럼|그러면|그건|그게|그거|이건|이게|이거)?(?:왜.*|뭐야|뭔가요|어떻게|"
                    r"더자세히.*|자세히.*|다시.*|설명해.*|어떤거야|비교|차이|요약해.*|전체|어디서.*|얼마나.*)")
OUTSIDE = re.compile(r"날씨|미세먼지|주가|주식|환율|코인|맛집|메뉴|레시피|로또|운세|축구|야구|여행|"
                     r"뉴스|수도는|노래\s*추천|시간표|weather|stock price", re.I)


@dataclass(frozen=True)
class Intent:
    visual: bool
    measure: bool
    criteria: bool
    research: bool
    detection: bool
    document: bool
    relevant: bool

    @property
    def scene_only(self):
        return self.visual and not (self.measure or self.criteria or self.research or self.detection or self.document)

    @property
    def measurement_only(self):
        return self.measure and not (self.criteria or self.research or self.detection or self.document)


def intent(question, contextual=True):
    compact = re.sub(r"[\s?？!.]+", "", question)
    visual = bool(VISUAL.search(question) or re.search(r"장면(이었|이야|인가|에는|은요)|무슨일|뭘하", compact))
    measure = bool(MEASURE.search(question))
    criteria = bool(CRITERIA.search(question))
    detection = bool(DETECTION.search(question))
    document = bool(DOCUMENT.search(question) or ITU.search(question)
                    or re.search(r"(?:논문|문헌)(?:은|는|이|을|이랑|도)?\s*(?:알려|찾아|어디|뭐|[?？]|$)", question))
    research = bool(RESEARCH.search(question) or re.fullmatch(r"(?:그럼)?왜(?:요|그런가요|그래요|죠)?", compact))
    research = research and not (detection and not re.search("연구|논문|문헌|출처", question))
    relevant = (visual or measure or criteria or detection or document or research or DOMAIN.search(question)
                or contextual and (not compact or FOLLOW.fullmatch(compact) or compact.startswith("전체요약")))
    return Intent(visual, measure, criteria, research, detection, document,
                  bool(relevant and not (OUTSIDE.search(question) and not (visual and "장면" in question))))


OUT_OF_SCOPE = "영상의 장면, 위험 검출 기록, 측정값이나 관련 문헌에 관해 질문해 주세요."
UNAVAILABLE = "지식그래프에 연결하거나 조회할 수 없습니다."
MISSING = "요청한 근거가 지식그래프에 등록되어 있지 않습니다."
LIMIT = "개인별 발작 가능성이나 영상의 안전 여부는 이 기록으로 판단할 수 없습니다."


def recorded(topic, lines=()):
    return {"text": "\n".join(lines), "mode": "recorded", "topic": topic, "sources": [],
            "evidence_paths": [], "agent_steps": [], "generation_error": None, "unavailable": []}


def unavailable(answer, item, message):
    answer["unavailable"].append({"item": item, "reason": message})
    answer["text"] = (answer["text"] + "\n" + message).strip()
    return answer


async def type_explanation(topic, lines):
    """Short combined scene/reason question. The type definition is never a scene observation."""
    answer = recorded(topic, lines)
    try:
        definition = await asyncio.to_thread(lambda: load_graph().lookup(topic))
    except (KGDataError, KGQueryError):
        return unavailable(answer, "유형 설명", MISSING)
    except KGBackendError:
        return unavailable(answer, "유형 설명", UNAVAILABLE)
    if not definition.found:
        return unavailable(answer, "유형 설명", MISSING)
    answer["text"] += f"\n검출 유형의 의미 · {definition.description}\n{LIMIT}"
    answer["sources"] = [{"title": s.title, "url": s.url or ""} for s in definition.sources]
    answer["mode"] = "retrieved"
    return answer


def pdf_issues(answer, pdf, directory):
    if pdf is None and directory is None:
        reason = "이 답변에는 서버의 논문 검색 결과를 사용하지 못했습니다."
    elif pdf is None:
        reason = ("PDF 색인이 없습니다." if not (directory / "evidence.sqlite3").is_file()
                  else "PDF 색인 또는 임베딩을 사용할 수 없습니다.")
    elif pdf.get("status") == "index_missing":
        reason = "PDF 색인이 없습니다."
    elif pdf.get("status") == "index_unavailable":
        reason = "PDF 색인 또는 임베딩을 사용할 수 없습니다."
    elif pdf.get("missing"):
        reason = "색인에 없는 등록 구절 · " + ", ".join(pdf["missing"])
    elif not pdf["hits"]:
        reason = "허용된 근거에서 일치하는 구절을 찾지 못했습니다."
    else:
        return
    unavailable(answer, "PDF 원문", reason)


async def order_citations(service, question, answer, facts):
    """Only the ordering of approved sources is generative. Never render generated numbers or prose."""
    answer["mode"] = "retrieved"
    error = getattr(service, "configuration_message", None)
    generate = getattr(service.rag.generator, "generate_chat", None)
    if error or not generate or len(facts) < 2:
        answer["generation_error"] = error
        return []
    try:
        async with asyncio.timeout(55):
            service._consume_request()
            _, ids = await generate({"question": question, "sources": facts, "selected_event": False,
                                     "event_observations": [], "detected_types": [], "whole_video": False})
            if not ids or any(key not in facts for key in ids):
                raise RagGenerationError("확인할 수 없는 인용입니다.")
            answer["mode"] = "generated"
            return list(dict.fromkeys(ids))
    except (CaptionError, RagGenerationError, OSError, TimeoutError, ValueError, RuntimeError):
        answer.update(mode="fallback", generation_error="답변 생성에 실패해 확인된 근거를 그대로 표시합니다.")
        return []


def passage_line(title, page, printed, section):
    return f"{title} · PDF {page}쪽 (인쇄 {printed}) · {section}"


async def document_answer(service, question, labels, lines=(), *, reference=False):
    answer = recorded(labels[0], lines)
    directory = index_directory(service.data_dir) if getattr(service, "data_dir", None) is not None else None
    doc_id = "ITU" if ITU.search(question) else None
    try:
        graph = await asyncio.to_thread(load_research_graph)
        topics = [label for label in labels if label in graph.rules]
        if not topics:
            return unavailable(answer, "설명 지식", MISSING)
        pdf = None
        if directory is not None:
            pdf = await asyncio.to_thread(retrieve, directory, question, topics, graph,
                                          document_id=doc_id, check_passages=True)
    except (KGDataError, KGQueryError):
        return unavailable(answer, "설명 지식", MISSING)
    except KGBackendError:
        return unavailable(answer, "설명 지식", UNAVAILABLE)
    except (ValueError, OSError, KeyError, TypeError):
        return unavailable(answer, "PDF 원문", "PDF 색인을 읽을 수 없습니다.")
    pdf_issues(answer, pdf, directory)
    if not pdf or not pdf["hits"]:
        # Approved card metadata remains available independently of the SQLite full text.
        allowed = graph.passage_paths(graph.walk_rules(topics), [
            {"id": prefix + "-1", "cards": loc[3]} for prefix, (doc, loc) in graph.index_passages.items()
            if not doc_id or doc["id"] == doc_id
        ])
        for cid in dict.fromkeys(path["card_id"] for paths in allowed.values() for path in paths):
            card = graph.cards[cid]
            link = graph.source_link(cid)
            answer["sources"].append(link)
            answer["text"] += f"\n등록된 근거 카드 · {link['title']} · {card['location']}"
            if cid == "ITU-4":
                answer["text"] += (f"\n참고 권고 조건 · {card['value']} · {card['condition']} · {card['limit']}"
                                   "\n독립 측정과 직접 비교하지 않으며 면적만으로 표준 충족 여부를 판단할 수 없습니다.")
        return answer
    hits = {p["id"]: p for p in pdf["hits"]}
    facts = {pid: {"자료": p["title"], "PDF 페이지": p["page"], "절": p["section"], "원문": p["body"]}
             for pid, p in hits.items()}
    first = await order_citations(service, question, answer, facts)
    body = [answer["text"]] if answer["text"] else []
    if reference:
        body.append("참고 문헌입니다. 현재 검출에 적용된 조건으로 확인되지 않았습니다.")
    cards = {}
    for pid in dict.fromkeys([*first, *hits]):
        p = hits[pid]
        title = passage_line(p["title"], p["page"], p["printed"], p["section"])
        url = p["url"] + (f"#page={p['page']}" if p["url"].lower().endswith(".pdf") else "")
        ids = list(dict.fromkeys(link["card_id"] for link in p["paths"]))
        body.append(f"{title} · {', '.join(ids)}")
        if re.search("원문|인용|구절|본문", question):
            body.append("“" + p["body"] + "”")
        for cid in ids:
            cards[cid] = graph.cards[cid]
        answer["evidence_paths"].extend({**link, "page": p["page"]} for link in p["paths"])
        link = {"title": title, "url": url}
        if link not in answer["sources"]:
            answer["sources"].append(link)
    for cid, card in cards.items():
        body.append(f"{cid} · {card['title']} ({card['kind']})\n조건 · {card['condition']}\n한계 · {card['limit']}")
        if cid == "ITU-4":
            body.append(f"권고 조건 · {card['value']}\n독립 측정과 정의·적용 조건의 일치가 확인되지 않아 "
                        "수치를 직접 비교하지 않습니다. 면적만으로 전체 표준의 충족·위반을 판단할 수 없습니다.")
    body.extend(dict.fromkeys(link["url"] for link in answer["sources"] if link["url"]))
    answer["text"] = "\n".join(body)
    return answer


async def literature_answer(service, question, topic, lines, pattern, *, general=False, quote=False):
    answer = recorded(topic, lines)
    if pattern and pattern["status"] in ("knowledge_unavailable", "knowledge_missing"):
        message = MISSING if pattern["status"] == "knowledge_missing" else UNAVAILABLE
        return unavailable(answer, "특징 관련 연구", message)
    matched = pattern["literature"] if pattern else []
    if not matched:
        if quote:
            return unavailable(answer, "특징 관련 연구", "확인된 특징에 연결된 구절이 없습니다.")
        if not general:
            return answer
        try:
            kg = load_knowledge_graph()
            reasons = await asyncio.to_thread(kg.kg_risk_reasons, topic)
        except (KGDataError, KGQueryError):
            return unavailable(answer, "설명 지식", MISSING)
        except KGBackendError:
            return unavailable(answer, "설명 지식", UNAVAILABLE)
        reason = next((r for r in reasons if (topic != "정적 공간 패턴" or r["id"] == "RR-O07-1")
                       and any(c["role"] == "support" for c in r["claims"])), None)
        if not reason:
            return unavailable(answer, "위험 이유", "이 유형에 등록된 일반적인 위험 이유가 없습니다.")
        if topic == "정적 공간 패턴":
            # Without a size observation, use only the general hypothesis and interpretation limits.
            try:
                research = await asyncio.to_thread(kg.research)
            except (KGDataError, KGQueryError):
                return unavailable(answer, "설명 지식", MISSING)
            except KGBackendError:
                return unavailable(answer, "설명 지식", UNAVAILABLE)
            claims = [{**c, "condition": research.cards[c["id"]]["condition"]} for c in reason["claims"]
                      if c["id"] in research.cards and (c["id"] == "W79-3" or c["role"] == "caveat")]
            reason = {**reason, "claims": claims}
        matched = [{"reason": reason}]
        lines = [*lines, "유형에 관한 일반 연구입니다. 이 장면의 특정 특징과 연결할 근거는 부족합니다."]
    else:
        lines = [*lines, "관찰·측정된 특징과 관련된 연구입니다. 연구 조건은 실제 검출 조건과 구분됩니다."]

    facts, links, explanations = {}, {}, {}
    for item in matched:
        reason = item["reason"]
        if reason["id"] in explanations:
            continue
        supporting = []
        for claim in reason["claims"]:
            cid = claim["id"]
            role = wording.RISK_ROLE_WORDS[claim["role"]]
            links.setdefault(cid, {"title": claim["source_title"] + f" [{role}]", "url": claim["url"] or ""})
            facts.setdefault(cid, {key: claim.get(key) for key in ("title", "condition", "limit", "claim", "kind")})
            facts[cid].setdefault("장면에서 확보한 특징 관련 연구", []).append({"역할": role, "연구 설명": reason["text"]})
            if claim["role"] == "support":
                supporting.append(cid)
        if supporting:
            explanations[reason["id"]] = (supporting, reason["text"])
    if not explanations:
        return unavailable(answer, "위험 이유", MISSING)
    first = []
    if pattern and pattern["literature"] and not quote:
        first = await order_citations(service, question, answer, facts)
    cited = set()
    shared_limit = "발작성 EEG 반응(PPR)이며 임상 발작과 같지 않다."
    for ids, text in explanations.values():
        lines.append(f"{text} ({', '.join(ids)})")
        for cid in ids:
            if cid in cited:
                continue
            cited.add(cid)
            fact = facts[cid]
            if fact["condition"]:
                lines.append(f"{cid} · {fact['condition']}")
            limit = (fact["limit"] or "").replace(shared_limit, "").strip()
            if limit:
                lines.append(f"해석 제한 · {limit}")
    lines.append("발작성 뇌파 반응(PPR)과 임상 발작은 구분해야 합니다. " + LIMIT)
    pdf = pattern.get("pdf") if pattern else None
    for hit in pdf["hits"] if pdf else ():
        place = passage_line(hit["document_title"], hit["pdf_page"], hit["printed_page"], hit["section"])
        for cid in dict.fromkeys(p["card_id"] for p in hit["paths"] if p["card_id"] in links):
            answer["evidence_paths"].append({"topic": topic, "rule_ids": [], "card_id": cid,
                                             "passage_id": hit["id"], "page": hit["pdf_page"]})
            links[cid]["title"] += f" · {hit['section']}({hit['pdf_page']}쪽)"
        if quote:
            lines.append(place)
            if re.search("원문|인용|구절|본문", question):
                lines.append("“" + hit["body"] + "”")
    answer["text"] = "\n".join(lines)
    answer["sources"] = [links[cid] for cid in dict.fromkeys([*first, *links])]
    if answer["mode"] == "recorded":
        answer["mode"] = "retrieved"
    if quote or pdf:
        pdf_issues(answer, pdf, None)
    return answer
