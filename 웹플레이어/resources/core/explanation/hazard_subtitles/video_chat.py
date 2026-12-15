"""Read-only tools and a bounded LLM tool-selection loop for the current video."""

import asyncio
import json
from collections import defaultdict
from decimal import Decimal

from .gemini import CaptionError
from .rag_generator import RagGenerationError
from knowledge.graph.research_graph import load_research_graph
from knowledge.graph.graph import KGBackendError, KGDataError

MAX_TURNS = 6
MAX_SCENES = 8
TOOLS = {
    "summarize_video": "현재 영상의 유형별 검출 구간 수, 해당 장면 번호, 처음과 마지막 번호를 집계합니다. 동률도 반환합니다.",
    "read_scenes": "scene_numbers로 지정하거나 risk_type과 selection=first_last로 고른 구간의 측정 기록을 읽습니다. 같은 채널의 단일 판정창끼리 수치 차이도 계산합니다.",
    "search_evidence": "risk_type의 그래프 경로로 기준·문헌을 찾습니다. query로 질문을 구체화하며 card_id는 특정 근거를 추가 조회할 때 사용합니다.",
    "finish": "조회 결과만 사용해 한국어로 답변하고 사용한 source_ids를 반환합니다.",
}


class VideoTools:
    def __init__(self, service, job_id):
        self.service = service
        self.events = service.result(job_id)["events"]
        self._graph = None
        self.records = {
            i: {"scene_number": i, "start_ms": e["start_ms"], "end_ms": e["end_ms"],
                "risk_types": e["risk_types"], "measurements": e.get("measurements", {})}
            for i, e in enumerate(self.events, 1)
        }
        self.sources = {}
        self.links = {}
        self.paths = []

    @property
    def graph(self):
        if self._graph is None:
            self._graph = load_research_graph()
        return self._graph

    def summarize_video(self):
        groups = defaultdict(list)
        for number, event in self.records.items():
            for label in set(event["risk_types"]):
                groups[label].append(number)
        counts = []
        for label, numbers in groups.items():
            numbers.sort(key=lambda n: (self.records[n]["start_ms"], n))
            counts.append({"risk_type": label, "count": len(numbers),
                           "first_scene": numbers[0], "last_scene": numbers[-1],
                           "scene_numbers": numbers[:MAX_SCENES], "truncated": len(numbers) > MAX_SCENES})
        counts.sort(key=lambda row: (-row["count"], row["risk_type"]))
        output = {"total_scenes": len(self.events), "counts": counts,
                  "count_unit": "서로 다른 검출 구간 수. 복수 유형 구간은 각 유형에 한 번씩 포함"}
        self.sources["video-summary"] = output
        return output

    def read_scenes(self, scene_numbers, risk_type, selection):
        numbers = scene_numbers
        if selection == "first_last":
            candidates = sorted((n for n, e in self.records.items() if risk_type in e["risk_types"]),
                                key=lambda n: (self.records[n]["start_ms"], n))
            numbers = list(dict.fromkeys([candidates[0], candidates[-1]])) if candidates else []
        elif selection != "specified":
            raise ValueError("selection은 specified 또는 first_last여야 합니다.")
        if (not isinstance(numbers, list) or not 1 <= len(numbers) <= MAX_SCENES
                or any(type(n) is not int or n not in self.records for n in numbers)):
            raise ValueError("현재 영상의 유효한 장면 번호를 1~8개 지정하세요.")
        selected = [self.records[n] for n in dict.fromkeys(numbers)]
        for row in selected:
            self.sources[f"scene-{row['scene_number']}"] = row
        differences = []
        if len(selected) == 2:
            left, right = selected
            common = set(left["measurements"]) & set(right["measurements"])
            for label in sorted(common):
                a, b = left["measurements"][label], right["measurements"][label]
                if (len(a) != 1 or len(b) != 1
                        or any(a[0].get(k) != b[0].get(k) for k in ("channel", "relation", "spacing_stride"))):
                    continue
                delta = {k: float(Decimal(str(b[0][k])) - Decimal(str(a[0][k])))
                         for k in ("transitions", "min_area_pct", "max_spacing_ms")
                         if k in a[0] and k in b[0]}
                differences.append({"risk_type": label, "channel": a[0]["channel"],
                                    "second_minus_first": delta})
        output = {"scenes": selected, "differences": differences,
                  "comparison_scope": "각 유형의 저장된 판정창이 양쪽에 하나씩이고 같은 채널인 경우의 차이"}
        self.sources["scene-comparison"] = output
        return output

    async def search_evidence(self, question, risk_type, card_id):
        from .chat import answer_scene_question
        from knowledge.rag.pdf_rag import index_directory, retrieve

        if risk_type not in self.graph.rules:
            raise ValueError("등록된 위험 유형을 지정하세요.")
        context = await answer_scene_question(self.service, question, previous_topic=risk_type,
                                             _context_only=True, _risk_type=risk_type)
        if card_id:
            reachable = {c for _, path in self.graph.walk_rules([risk_type])
                         for c in self.graph.answer_sources(self.graph.rules_by_id[path[-1]])}
            if card_id not in reachable:
                raise ValueError("이 위험 유형에서 연결되지 않은 근거 카드입니다.")
            card = self.graph.cards[card_id]
            context["sources"][card_id] = {k: card[k] for k in
                                           ("title", "claim", "condition", "value", "limit", "location", "kind")}
            context["links"][card_id] = self.graph.source_link(card_id)
            directory = getattr(self.service, "data_dir", None)
            if directory is not None:
                extra = await asyncio.to_thread(
                    retrieve, index_directory(directory), question, [risk_type], self.graph, card_id=card_id)
                for p in extra["hits"] if extra else ():
                    context["sources"][p["id"]] = {"원문": p["body"], "PDF 페이지": p["page"],
                                                  "자료": p["title"], "검색 경로": p["paths"]}
                    context["links"][p["id"]] = {"title": f"{p['title']} · PDF {p['page']}쪽",
                                                 "url": p["url"]}
                    context["paths"].extend({**path, "page": p["page"]} for path in p["paths"])
        self.sources.update(context["sources"])
        self.links.update(context["links"])
        self.paths.extend(context["paths"])
        return {"sources": context["sources"], "evidence_paths": context["paths"]}

    async def call(self, choice):
        action = choice["action"]
        if action == "summarize_video":
            return self.summarize_video()
        if action == "read_scenes":
            return self.read_scenes(choice["scene_numbers"], choice["risk_type"], choice["selection"])
        if action == "search_evidence":
            return await self.search_evidence(choice["query"], choice["risk_type"], choice["card_id"])
        raise ValueError("지원하지 않는 도구입니다.")


async def answer_video_question(service, question, job_id, event_ids, previous_topic):
    tools = VideoTools(service, job_id)
    ids = {e.get("event_id") or f"event-{i}": i for i, e in enumerate(tools.events, 1)}
    if any(eid not in ids for eid in event_ids):
        raise ValueError("이 분석 결과에서 선택한 장면을 찾지 못했습니다.")
    selected = [ids[eid] for eid in event_ids]
    history, trace = [], []
    context = {"question": question, "selected_scenes": selected, "previous_topic": previous_topic,
               "video_available": True, "tools": TOOLS, "results": history}
    generator = service.rag.generator
    final = None
    reason = ""
    seen = set()
    try:
        async with asyncio.timeout(95):
            await asyncio.to_thread(lambda: tools.graph)
            for turn in range(MAX_TURNS):
                service._consume_request()
                choice = await generator.choose_video_action(
                    context, tools.sources, tools.graph, allow_tools=turn < MAX_TURNS - 1)
                if choice["action"] == "finish":
                    if not tools.sources:
                        raise RagGenerationError("조회 결과 없이 영상 답변을 생성했습니다.")
                    final = choice
                    trace.append({"action": "answer"})
                    break
                signature = json.dumps({k: v for k, v in choice.items() if k not in
                                        ("reason", "answer", "source_ids")}, sort_keys=True)
                if signature in seen:
                    raise RagGenerationError("같은 도구 요청이 반복되어 조회를 종료했습니다.")
                seen.add(signature)
                try:
                    result = await tools.call(choice)
                except ValueError as exc:
                    result = {"error": str(exc)}
                history.append({"tool": choice["action"], "arguments": {
                    k: choice[k] for k in ("risk_type", "scene_numbers", "selection", "query", "card_id")},
                    "result": result})
                trace.append({"action": "tool_call", "tool": choice["action"],
                              "arguments": history[-1]["arguments"], "reason": choice["reason"],
                              "result": result})
                trace[-1]["result_summary"] = tool_result_summary(trace[-1])
    except KGBackendError as exc:
        reason = str(exc) if isinstance(exc, KGDataError) else "지식그래프를 조회할 수 없습니다."
        answer = recorded_answer(service, job_id, event_ids)
        answer["unavailable"] = [{"item": "설명 지식", "reason": reason}]
        return answer
    except (CaptionError, RagGenerationError, TimeoutError) as exc:
        reason = str(exc) if not isinstance(exc, TimeoutError) else "도구 조회 시간이 초과됐어요."
    from .chat import ABSENCE_REJECTED, SAFETY_NOTE, absence_claim

    if final and absence_claim(final["answer"], len(tools.events)):
        if tools.events:   # "검출 없음"은 실제 구간 기록이 0개일 때만, 안전 보증이 아니라는 안내와 함께 말한다
            final, reason = None, ABSENCE_REJECTED
        elif SAFETY_NOTE not in final["answer"]:
            final = {**final, "answer": SAFETY_NOTE + "\n\n" + final["answer"]}
    if final:
        text, used, mode = final["answer"], final["source_ids"], "generated"
    else:
        text, used, mode = "AI 조회를 완료하지 못했어요. " + reason, list(tools.sources), "fallback"
    supplement = render_records(tools.sources)
    if supplement:
        text += "\n\n" + supplement
    topics = list(dict.fromkeys(step["arguments"]["risk_type"] for step in trace
                               if step["action"] == "tool_call" and "error" not in step["result"]
                               and step["arguments"]["risk_type"] in tools.graph.rules))
    return {"text": text, "mode": mode, "topic": topics[0] if len(topics) == 1 else None,
            "sources": [tools.links[i] for i in used if i in tools.links],
            "evidence_paths": tools.paths, "agent_steps": trace}


def render_records(sources):
    from .chat import measurement_lines

    lines = []
    summary = sources.get("video-summary")
    if summary is not None:
        lines.append("영상 전체 집계 · 검출 구간 수")
        lines.extend(f"{r['risk_type']} · {r['count']}구간" for r in summary["counts"])
        if not summary["counts"]:
            lines.append("저장된 검출 구간이 없어요.")
    comparison = sources.get("scene-comparison")
    if comparison:
        lines.append("조회한 장면 기록")
        for e in comparison["scenes"]:
            lines.append(f"장면 {e['scene_number']} · {e['start_ms']/1000:g}–{e['end_ms']/1000:g}초")
            records = measurement_lines(e)
            lines.extend(records or ["실제 측정값이 저장되지 않은 구간입니다."])
        for row in comparison["differences"]:
            labels = {"transitions": "교대 전이 차이 (회)", "min_area_pct": "최소 변화 면적 차이 (%p)",
                      "max_spacing_ms": "간격 최댓값 차이 (ms)"}
            lines.append(row["risk_type"] + " · 두 번째에서 첫 번째를 뺀 값")
            lines.extend(f"{labels[k]} · {v:g}" for k, v in row["second_minus_first"].items())
    return "\n".join(lines)


def tool_result_summary(step):
    result = step["result"]
    if "error" in result:
        return result["error"]
    if step["tool"] == "summarize_video":
        return " · ".join(f"{r['risk_type']} {r['count']}구간" for r in result["counts"]) or "검출 구간 없음"
    if step["tool"] == "read_scenes":
        return "장면 " + ", ".join(str(e["scene_number"]) for e in result["scenes"]) + "의 측정값 조회"
    return "근거 " + ", ".join(result["sources"])


def recorded_answer(service, job_id, event_ids):
    tools = VideoTools(service, job_id)
    ids = {e.get("event_id") or f"event-{i}": i for i, e in enumerate(tools.events, 1)}
    if any(eid not in ids for eid in event_ids):
        raise ValueError("이 분석 결과에서 선택한 장면을 찾지 못했습니다.")
    if event_ids:
        tools.read_scenes([ids[eid] for eid in event_ids], "", "specified")
    else:
        tools.summarize_video()
    return {"text": "AI 조회를 사용할 수 없어 저장된 기록을 표시했어요.\n\n" + render_records(tools.sources),
            "mode": "retrieved", "topic": None, "sources": [], "evidence_paths": [], "agent_steps": []}
