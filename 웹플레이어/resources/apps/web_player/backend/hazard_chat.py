"""M8 (spec 05 §4.1, 03 §0, A01): the player's chatbot asks the root MCP server, never OpenAI itself.

The web decides what a question is about and passes the matching ids to the root `ask_hazard_question`:

- segment: the playback position is inside a danger segment of this job that the explanation pipeline described
  → `pipeline_job_id` + `segment_id`. The position is original time in every view (the corrected video keeps the
  original timeline, spec 03 §0).
- video: a question about the whole video ("이 영상", "몇 개", "전체") of a job whose pipeline finished
  → `pipeline_job_id` only; the root counts the real segment records.
- type: everything else (no segment at the position, no pipeline) → a hazard-type explanation, with the segment's
  types as `hazard_types` when the position is inside an undescribed segment.
- no_result: the question points at the video ("현재 영상", "이 장면", "검출된", "구간", "몇 개", a playback position)
  but no analysis result is shown on the screen → a fixed answer without the root or any LLM (2026-12-08 rehearsal:
  a type explanation without the job's records said "no hazard was detected").

Which result: the one the player shows (`analysis_job_id`, app.js `chosenJob`). The chatbot never picks another
completed analysis by itself; it says which results exist and that 처리 내역 '보기' opens one. Every answer built on
a result names it (`result.label`, e.g. "보정 검증 결과") next to the engine in the heading.

The answer is always about this job's own engine (rule-based or deep learning): a reply about another engine or another
pipeline job is not shown. A position without a detected segment is never called safe. When the root MCP server is
off or slow, only the chatbot says so (`mode: "error"`); playback, skipping and captions do not depend on it.
"""
from dataclasses import dataclass, field
import asyncio
import httpx
import logging
import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, ValidationError

from apps.web_player.backend.contracts import B2_ENGINE_NAMES, B2_HAZARD_TYPES, B2_MODELS, HAZARD_TYPES, PIPELINE_MODELS, DangerSegment
from apps.web_player.backend.hazard_display import display_types, grouped_types, user_text
from shared.korean import josa
from core.engine.catalog import R2_ID, mentions_other_engine
from apps.web_player.backend.pipeline_adapter import NoResponse, PipelineError, leaves, unreachable

QUESTION_MAX = 600       # the root keeps the same limit
CHAT_SECONDS = 120       # whole request; the root itself stops answer generation after 55 seconds
VIDEO_TERMS = ("영상", "전체", "몇 개", "몇개", "모두", "모든", "총 ")
# A scene is meant only when a scene word follows the pointer (이 장면, 지금 구간, 현재 위치) or with "여기".
# "현재 영상" is the whole video (bare "현재"/"지금" used to make it a type question).
SCENE_POINTER = re.compile(r"(?<![가-힣])(?:이|현재|지금)\s*(?:장면|구간|부분|위치)|여기")
# Words that ask about this video's analysis rather than about a hazard type in general (compared without spaces).
VIDEO_REFERENCES = ("영상", "구간", "몇개", "검출된", "검출됐", "검출되었", "검출돼", "검출한", "검출결과", "검출기록")
NO_RESULT = "이 영상의 분석 결과가 선택돼 있지 않아요. 처리 내역에서 결과를 열고 다시 물어봐 주세요."
MODE_LABELS = {"detect": "원본 검사 결과", "verify": "보정 검증 결과"}
KEEP_WORKING = "재생·건너뛰기·자막은 그대로 쓸 수 있어요."
NOT_SAFE = "검출되지 않았다고 해서 안전이 보장되지는 않아요."
MODES = ("generated", "fallback", "retrieved", "recorded", "clarify")
MAX_SOURCES = 20
MAX_ITEMS = 10
logger = logging.getLogger("lumi.chat")


class HazardQuestion(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=QUESTION_MAX)]
    video_id: str | None = Field(default=None, max_length=80)
    model_id: str | None = Field(default=None, max_length=80)
    analysis_job_id: str | None = Field(default=None, max_length=80)
    at_seconds: float | None = Field(default=None, ge=0, le=1e8, allow_inf_nan=False)
    view: Literal["original", "result", "compare"] = "original"
    previous_topic: str | None = Field(default=None, max_length=80)


@dataclass
class ChatPlan:
    scope: Literal["segment", "video", "type", "no_result"]
    arguments: dict
    notices: list = field(default_factory=list)
    model_id: str | None = None        # the job's LUMI engine (web model id)
    segment: DangerSegment | None = None
    pipeline_job_id: str | None = None
    result: dict | None = None         # the analysis result the answer is built on (shown in the heading)
    answer: str | None = None          # a fixed answer: the root is not asked


def compact(text):
    return re.sub(r"\s+", "", text)


def named_types(question, model_id=None):
    """LUMI hazard types named in the question, in the contract's order."""
    text = compact(question)
    named = [name for name in HAZARD_TYPES if compact(name) in text]
    # A grouped shown name (공간 패턴, root config/hazard_display.json) names every engine type it stands for.
    for shown in display_types(HAZARD_TYPES):
        members = [name for name in grouped_types(shown) if name in HAZARD_TYPES]
        if len(members) > 1 and compact(shown) in text and not any(name in named for name in members):
            named += members
    if "휘도경계" in text:
        named.append("휘도 연장")
    if "적색경계" in text:
        named.append("적색 연장")
    if "공간 패턴" in named:
        specific = [t for t in ("정적 공간 패턴", "동적 공간 패턴") if compact(t) in text]
        if model_id == "lumi-partial-1-1":
            named = [t for t in named if t not in ("정적 공간 패턴", "동적 공간 패턴")]
        elif specific:
            named.remove("공간 패턴")
        else:
            scoped = B2_HAZARD_TYPES.get(model_id, ())
            patterns = ("공간 패턴", "정적 공간 패턴", "동적 공간 패턴")
            named = [t for t in named if t not in patterns]
            named += ["공간 패턴"] if "공간 패턴" in scoped else list(patterns[1:])
    return [name for name in HAZARD_TYPES if name in named]


def is_video_question(question):
    """A question about the whole video ("이 영상 …", "현재 영상 …", "전체 …"), not about one scene."""
    return any(term in question for term in VIDEO_TERMS) and not SCENE_POINTER.search(question)


def refers_to_video(question):
    """The question asks about this video's analysis (its scenes, segments or detections), not a type in general."""
    text = compact(question)
    return (is_video_question(question) or bool(SCENE_POINTER.search(question))
            or any(term in text for term in VIDEO_REFERENCES))


def engine_label(model_id):
    return B2_MODELS[model_id]["name"] if model_id in B2_MODELS else None


def result_info(job):
    """Which analysis result an answer is built on: its job, analysis range and, for a partial check, its types."""
    mode = job.get("analysis_mode") or "verify"
    label = MODE_LABELS.get(mode, "분석 결과")
    types = job.get("hazard_types")
    if isinstance(types, list) and len(types) < len(B2_HAZARD_TYPES.get(job.get("model_id"), [])):
        label += f"(선택한 {len(display_types(types, job.get('model_id')))}개 유형)"
    return {"job_id": job["id"], "analysis_mode": mode, "label": label}


def no_result_plan(body, available, experimental=False):
    """A question about the video without a shown result: say so, list what exists, never ask an LLM."""
    model_id = body.model_id if body.model_id in B2_MODELS else None
    engine = engine_label(model_id)
    if not body.video_id:
        notices = ["열린 영상이 없어요. 영상을 열고 분석 결과를 연 뒤 물어봐 주세요."]
    elif experimental:
        notices = ["이 모델의 결과는 LUMI 판정이 아니라서 챗봇이 쓰지 않아요. 규칙 기반 탐지 모델 또는 딥러닝 기반 탐지 모델의 결과를 열어 주세요."]
    elif available:
        shown = ", ".join(f"{engine} {result_info(job)['label']}(위험 구간 {len(saved_segments(job))}개)"
                          for job in available[:3])
        notices = [f"이 영상에는 {josa(shown, '이/가')} 있어요. 처리 내역에서 그 결과의 '보기'를 누르면 그 결과로 답해요."]
    else:
        notices = [f"이 영상은 아직 {josa(engine or '이 모델', '으로/로')} 분석을 마치지 않았어요."]
    return ChatPlan("no_result", {}, notices, model_id=model_id, answer=NO_RESULT)


def seconds(value):
    return f"{value:.2f}".rstrip("0").rstrip(".") + "초"


def saved_segments(job, key="danger_segments"):
    """The job's readable segments: `danger_segments` (original check) or `processed_danger_segments` (보정본)."""
    segments = []
    for value in ((job or {}).get("result") or {}).get(key) or []:
        try:
            segments.append(DangerSegment.model_validate(value))
        except ValidationError:
            continue
    return segments


def pipeline_job(job):
    """This job's finished pipeline job id, or None. Segment ids are only valid inside it (M4)."""
    result = job.get("result") or {}
    pipeline_job_id = job.get("pipeline_job_id")
    if (job.get("pipeline_status") == "completed" and isinstance(pipeline_job_id, str)
            and result.get("pipeline_job_id") == pipeline_job_id
            and result.get("pipeline_engine") == B2_ENGINE_NAMES.get(job.get("model_id"))):
        return pipeline_job_id
    return None


def missing_explanation(job):
    if job.get("model_id") not in PIPELINE_MODELS:
        return f"{josa(engine_label(job.get('model_id')) or '이 모델', '은/는')} 장면 설명을 아직 지원하지 않아"
    status = job.get("pipeline_status")
    if status in ("waiting", "queued", "running"):
        return "장면 설명을 아직 준비하고 있어"
    if status in ("failed", "cancelled"):
        return "장면 설명을 준비하지 못해"
    if status is None:
        return "장면 설명 파이프라인이 연결되지 않아"
    return "이 구간의 장면 설명 기록이 없어"


def unchecked_notice(question, model_id):
    """V02: a type the engine never checks is not "not detected"."""
    checked = B2_HAZARD_TYPES.get(model_id)
    if checked is None:
        return []
    return [f"{josa(engine_label(model_id), '은/는')} {josa(name, '을/를')} 검사하지 않아요. 이 결과에 없다고 해서 "
            "그 위험이 없다는 "
            "뜻은 아니에요." for name in named_types(question, model_id) if name not in checked]


def type_counts(segments):
    counts = {}
    for segment in segments:
        risk = user_text(segment.risk)
        counts[risk] = counts.get(risk, 0) + 1
    return ", ".join(f"{risk} {count}개" for risk, count in counts.items())


def lumi_types(risks):
    """The root accepts LUMI hazard type names only; None when no saved name is one (then nothing is sent)."""
    names = [name for name in dict.fromkeys(risks) if name in HAZARD_TYPES]
    return names or None


def choose_segment(segments, question, model_id):
    """One segment for the root: the one whose type the question names, else the shortest (spec 03 §0)."""
    named = set(named_types(question, model_id))
    if "공간 패턴" in named:
        named.update(("정적 공간 패턴", "동적 공간 패턴"))
    preferred = [segment for segment in segments if segment.risk in named] or segments
    return min(preferred, key=lambda segment: (segment.end - segment.start, segment.start))


def plan_question(body, job, available=(), experimental=False):
    """What to ask the root MCP server, and the notices the player shows above the answer.

    `job` is the analysis result shown on the screen (None when nothing is shown); `available` are this video's other
    completed results of the model, named when the question is about the video but nothing is shown.
    """
    question = body.question
    model_id = job["model_id"] if job else body.model_id
    if model_id not in B2_ENGINE_NAMES or experimental:
        return ChatPlan("no_result", {}, answer="어떤 분석 모델을 기준으로 설명할까요? 질문창에서 모델을 선택해 주세요.")
    if (body.analysis_job_id and (not job or job["id"] != body.analysis_job_id)
            or job and body.model_id != model_id):
        return ChatPlan("no_result", {}, answer="현재 영상과 모델에 맞는 분석 결과를 다시 선택해 주세요.")
    if mentions_other_engine(question, B2_ENGINE_NAMES[model_id]):
        return ChatPlan("no_result", {}, model_id=model_id,
                        answer=f"지금은 {engine_label(model_id)}의 기준만 설명할 수 있어요. 다른 모델의 기준은 해당 모델을 선택해 주세요.")
    supported = B2_HAZARD_TYPES[model_id]
    topic = body.previous_topic if body.previous_topic in supported else None
    base = {"question": question, "previous_topic": topic, "model_id": model_id}
    if job is None:
        if body.at_seconds is not None or refers_to_video(question):
            return no_result_plan(body, available, experimental)
        return ChatPlan("type", base, model_id=model_id)
    engine = engine_label(model_id)
    notices = unchecked_notice(question, model_id)
    pipeline_job_id = pipeline_job(job)
    segments = saved_segments(job)
    plan = ChatPlan("type", base, notices, model_id=model_id, pipeline_job_id=pipeline_job_id)

    if is_video_question(question) or body.at_seconds is None:
        if not refers_to_video(question):
            return plan
        plan.result = result_info(job)
        if pipeline_job_id is not None:
            plan.scope, plan.arguments = "video", {**base, "pipeline_job_id": pipeline_job_id}
            return plan
        if segments:
            notices.insert(0, f"{engine} 검사 결과 위험 구간은 {len(segments)}개({type_counts(segments)})예요. "
                              f"{missing_explanation(job)} 위험 유형 설명으로 답했어요.")
            plan.arguments = {**base, "hazard_types": lumi_types(segment.risk for segment in segments)}
        else:
            notices.insert(0, f"{engine} 검사 결과 위험 구간이 없어요. {NOT_SAFE}")
        return plan

    plan.result = result_info(job)
    at = body.at_seconds
    hits = [segment for segment in segments if segment.start <= at < segment.end]
    if body.view != "original" and hits:
        notices.append("보정본 화면에서 물었지만, 설명은 원본 검사에서 같은 시각에 검출한 구간 기준이에요.")
    if not hits:
        residual = ([segment for segment in saved_segments(job, "processed_danger_segments")
                     if segment.start <= at < segment.end] if body.view != "original" else [])
        if residual:  # a risk left in the corrected video where the original check has no segment
            risks = list(dict.fromkeys(segment.risk for segment in residual))
            notices.insert(0, f"{seconds(at)} 위치는 보정본에 {', '.join(risks)} 위험이 남은 구간이에요. 원본 검사에는 "
                              "이 위치의 구간 기록이 없어 위험 유형 설명으로 답했어요.")
            plan.arguments = {**base, "hazard_types": lumi_types(risks)}
            return plan
        notices.insert(0, f"{seconds(at)} 위치에는 {josa(engine or '이 모델', '이/가')} 검출한 위험 구간이 없어요. {NOT_SAFE}")
        if SCENE_POINTER.search(question) and not named_types(question, model_id):
            plan.answer = notices.pop(0)
        return plan
    explained = [segment for segment in hits if segment.segment_id] if pipeline_job_id else []
    if explained:
        chosen = choose_segment(explained, question, model_id)
        others = list(dict.fromkeys(segment.risk for segment in hits if segment.risk != chosen.risk))
        if others:
            notices.append(f"이 위치에는 {', '.join(others)} 구간도 겹쳐 있어요. {chosen.risk} 구간 기준으로 답했어요. "
                           "다른 유형은 유형 이름을 넣어 다시 물어보세요.")
        plan.scope, plan.segment = "segment", chosen
        plan.arguments = {**base, "pipeline_job_id": pipeline_job_id, "segment_id": chosen.segment_id}
        return plan
    risks = list(dict.fromkeys(segment.risk for segment in hits))
    notices.insert(0, f"{seconds(at)} 위치는 {josa(engine or '이 모델', '이/가')} 검출한 {', '.join(risks)} 구간이에요. "
                      f"{missing_explanation(job)} 위험 유형 설명으로 답했어요.")
    plan.arguments = {**base, "hazard_types": lumi_types(risks)}
    return plan


def text_value(value, limit):
    return value.strip()[:limit] if isinstance(value, str) and value.strip() else None


def clean_sources(values):
    """Sources as the player shows them: a title always, a link only when it is a web address."""
    sources = []
    for value in values if isinstance(values, list) else []:
        if not isinstance(value, dict):
            continue
        title = text_value(value.get("title"), 300)
        if title is None:
            continue
        url = value.get("url") if isinstance(value.get("url"), str) else ""
        sources.append({"title": title, "url": url if re.match(r"https?://", url) else None})
    return sources[:MAX_SOURCES]


def clean_items(values):
    items = []
    for value in values if isinstance(values, list) else []:
        if isinstance(value, dict) and text_value(value.get("item"), 80) and text_value(value.get("reason"), 300):
            items.append({"item": text_value(value["item"], 80), "reason": text_value(value["reason"], 300)})
    return items[:MAX_ITEMS]


def matches_plan(reply, plan):
    """The root's answer is about this job's own engine and pipeline job; anything else is not shown."""
    if plan.scope == "type":
        return reply.get("engine_name") == B2_ENGINE_NAMES[plan.model_id]
    info = reply.get("pipeline")
    expected = B2_ENGINE_NAMES.get(plan.model_id)
    if not isinstance(info, dict) or info.get("job_id") != plan.pipeline_job_id or info.get("scope") != plan.scope:
        return False
    if plan.scope == "segment":
        engine = info.get("engine")
        return (info.get("segment_id") == plan.segment.segment_id and isinstance(engine, dict)
                and engine.get("name") == expected)
    engines = info.get("engines")
    return isinstance(engines, list) and all(isinstance(item, dict) and item.get("name") == expected
                                             for item in engines)


# The UI groups both pattern types under one name. Keep their distinct R2 area
# conditions together even when the evidence list is shortened to three rules.
PATTERN_AREA = re.compile(r"(?:무늬|공간\s*패턴)\s*면적\s*(?:25|40)\s*%\s*초과")


def pattern_area_note(plan, text, question):
    if plan.model_id != R2_ID or plan.scope not in ("type", "segment"):
        return ""
    risk = plan.segment.risk if plan.scope == "segment" and plan.segment else None
    query = compact(question)
    # A measured segment may contain observations only, with no criterion list.
    comparison = "25%" in query and "40%" in query
    criteria = comparison or re.search(r"기준|조건|임계|면적|몇%|몇퍼센트", query)
    scene_why = re.search(r"왜|이유|원인", query) and not re.search(r"논문|문헌|출처|PDF", query, re.I)
    pattern = risk in ("정적 공간 패턴", "동적 공간 패턴")
    requested = (pattern and (scene_why or criteria)) or ("공간패턴" in query and criteria)
    if not PATTERN_AREA.search(text) and not (requested and "공간패턴" in compact(text)):
        return ""
    moving = "움직이는 무늬는 화면의 25% 초과"
    still = "정지한 무늬는 화면의 40% 초과"
    if pattern:
        applied, other = (moving, still) if risk == "동적 공간 패턴" else (still, moving)
        return f"이 구간에 적용한 기준 · {applied}\n비교 기준 · {other}"
    return f"공간 패턴의 면적 기준은 무늬의 움직임에 따라 달라요. {moving}, {still}예요."



def concise_answer(text, question, limit=600):
    """Keep the full record expandable. Never cut a condition, unit or evidence reference in half."""
    criteria = bool(re.search(r"기준|조건|임계|문턱|수치", question))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    rules = [line for line in lines if line.startswith("- ")]
    if len(text) <= limit and not (criteria and len(rules) > 3):
        return text
    note = "나머지 기준은 더 물어보시거나 전체 답변에서 확인해 주세요." if criteria else "전체 답변에서 자세한 내용을 확인해 주세요."
    summary = []
    if criteria and len(rules) >= 2 and any("구현 기준 (" in line for line in lines) and not any("초 · " in line or "검출 기록" in line for line in lines):
        # Prefer the criterion heading and intact rules over introductory definitions.
        title = next(line for line in lines if "구현 기준 (" in line)
        group = [line for line in lines if line.startswith("- ") or "구현 기준 (" in line]
        if group[0] == title and not any("안전" in line for line in lines):
            lines = group
    count = 0
    for line in lines:
        if line.startswith("- "):
            if count >= 3:
                break
            count += 1
        if len("\n".join([*summary, line, note])) > limit:
            break
        summary.append(line)
    while summary and (summary[-1].endswith(("]", ":")) or " 구현 기준 (" in summary[-1] and " · " not in summary[-1]):
        summary.pop()
    return "\n".join([*summary, note])


def chat_response(reply, plan):
    """Format the answer for the web player."""
    segment = plan.segment
    model_id = plan.model_id
    sources = [{**source, "title": user_text(source["title"], model_id)} for source in clean_sources(reply.get("sources"))]
    unavailable = [{"item": user_text(item["item"], model_id), "reason": user_text(item["reason"], model_id)}
                   for item in clean_items(reply.get("unavailable"))]
    # Shown text uses the shown hazard names (교집합 -> 휘도 플래시 + 빠른 장면 전환); the segment id stays.
    full = user_text(reply["text"].strip(), model_id)
    question = plan.arguments.get("question", "")
    note = pattern_area_note(plan, full, question) if reply.get("mode") in ("generated", "retrieved", "recorded") else ""
    if note:
        # Keep units, citations and the detailed rule intact in the expanded answer.
        full = full.replace("- 무늬가 차지하는 면적: 무늬 면적 40%", "- 정지한 무늬가 차지하는 면적: 무늬 면적 40%")
        body = "\n".join(line for line in full.splitlines()
                         if not (line.lstrip().startswith("- ") and PATTERN_AREA.search(line)))
        short = (note + "\n" + concise_answer(body, question, 599 - len(note))).strip()
        full = note + "\n" + full
    else:
        short = concise_answer(full, question)
    return {
        "text": short,
        **({"full_text": full} if full != short else {}),
        "mode": reply.get("mode") if reply.get("mode") in MODES else "retrieved",
        "scope": plan.scope,
        "topic": text_value(reply.get("topic"), 80),
        "engine": engine_label(plan.model_id),
        "result": plan.result,
        "segment": None if segment is None else {"segment_id": segment.segment_id, "start": segment.start,
                                                 "end": segment.end, "risk": user_text(segment.risk, model_id)},
        "notices": [user_text(notice, model_id) for notice in plan.notices],
        "sources": sources,
        "unavailable": unavailable,
        "generation_error": user_text(text_value(reply.get("generation_error"), 300), model_id),
        "agent_steps": [step for step in reply.get("agent_steps") or [] if isinstance(step, dict)][:MAX_ITEMS],
        "error": None,
    }


def error_response(code, message, plan=None):
    text = user_text(f"{message} {KEEP_WORKING}")
    return {"text": text, "mode": "error", "scope": plan.scope if plan else None, "topic": None,
            "engine": engine_label(plan.model_id) if plan else None,
            "result": plan.result if plan else None, "segment": None,
            "notices": [user_text(notice, plan.model_id) for notice in plan.notices] if plan else [],
            "sources": [], "unavailable": [], "generation_error": None,
            "agent_steps": [], "error": {"code": code, "message": message}}


async def ask(client, plan, config_error=None):
    """Ask the root MCP server. Every failure becomes an `error` answer; nothing else in the player changes."""
    if plan.answer is not None:   # no shown result for a question about the video: no root, no LLM
        return chat_response({"text": plan.answer, "mode": "clarify"}, plan)
    if client is None:
        message = ("챗봇은 루트 MCP 서버에 연결돼야 써요(웹플레이어 .env의 LUMI_PIPELINE_MCP_URL)."
                   + (f" {config_error}" if config_error else ""))
        return error_response("not_connected", message, plan)
    arguments = {key: value for key, value in plan.arguments.items() if value is not None}
    try:
        # The EXE may open the player just before MCP starts listening.
        # Retry only connection setup failures, never an accepted request.
        for delay in (0, .4, .8, 1.6, 2.4, 3.2):
            if delay:
                await asyncio.sleep(delay)
            try:
                reply = await client.call("ask_hazard_question", arguments, timeout=max(CHAT_SECONDS - 10, 1))
                break
            except Exception as error:
                if delay == 3.2 or not all(isinstance(e, (httpx.ConnectError, ConnectionRefusedError))
                                            for e in leaves(error)):
                    raise
    except (TimeoutError, NoResponse):
        return error_response("timeout", f"챗봇 응답이 {CHAT_SECONDS}초 안에 오지 않았어요. 잠시 후 다시 물어봐 주세요.", plan)
    except PipelineError as exc:  # the server answered with a tool error
        return error_response("server_error", f"챗봇이 답하지 못했어요: {str(exc)[:200]}", plan)
    except Exception as exc:
        if unreachable(exc):
            return error_response("unreachable", "챗봇 서버(루트 MCP)에 연결하지 못했어요. 서버가 켜져 있는지 확인해 주세요.",
                                  plan)
        logger.exception("Hazard chat failed")
        return error_response("server_error", "챗봇이 답하지 못했어요.", plan)
    if not isinstance(reply.get("text"), str) or not reply["text"].strip():
        return error_response("server_error", "챗봇의 응답 형식이 올바르지 않아요.", plan)
    if not matches_plan(reply, plan) or mentions_other_engine(reply["text"], B2_ENGINE_NAMES[plan.model_id]):
        logger.warning("Hazard chat reply of another job or engine was dropped (%s)", plan.scope)
        return error_response("mismatch", "다른 엔진이나 다른 작업의 기록이 섞인 답이라 보여주지 않았어요.", plan)
    return chat_response(reply, plan)
