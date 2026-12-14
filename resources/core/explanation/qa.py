"""Phase 8 장면 질의응답: 기존 ask_hazard_question을 게이트형 파이프라인 구간으로 확장한다.

순서(Phase 8): 캐시된 구간 기록 → 질문에 필요한데 비어 있는 근거만 근거 조회형 도구로 계산
→ 기존 chat.answer_scene_question(지식그래프·근거 카드·PDF RAG, 설정돼 있으면 LLM 답변 생성).

- 위험 판정은 탐지기 결과를 그대로 옮긴다. 이 모듈과 LLM은 판정·게이트 사유를 바꾸지 않는다(설계 원칙 1).
- 근거 계산은 오케스트레이터의 evidence(= MCP 근거 조회형 도구와 같은 함수)로만 한다(설계 원칙 2).
- 근거가 없거나 계산에 실패한 항목은 지어내지 않고 "확인하기 어려운 항목"으로 사유와 함께 적는다(설계 원칙 6).
- 보강 에이전트는 질문 중에 자동으로 돌리지 않는다(호출이 여러 번 필요해 응답 시간 한도를 넘을 수 있음).
  이미 보강한 구간이면 그 결과를 함께 쓰고, 아니면 보강 도구(reinforce_uncertain_segment)를 안내한다.
- M8: 답변은 그 구간을 판정한 엔진 버전(루미 R1/R2/DL)을 밝히고, 영상 전체 질문은 실제 구간 기록으로만 집계한다.
  비어 있는 근거 계산은 EVIDENCE_SECONDS 안에서만 하고(답변 생성 55초와 합쳐 웹·플레이어의 120초 안), 넘으면
  "확인하기 어려운 항목"으로 남긴다.
- K-4: 구현 기준 문장과 기준값은 지식그래프에서 그 구간을 판정한 엔진 버전의 것을 쓰고(criteria_engine), 같은 버전의
  측정값이 있으면 기준과 비교한 문장(측정 비교)을 관찰에 더한다. 비교는 설명용이며 판정을 바꾸지 않는다.
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from collections import Counter
from types import SimpleNamespace
from typing import Any

from core.explanation.hazard_subtitles import grounding
from core.explanation.hazard_subtitles.chat import (SAFETY_NOTE, answer_scene_question, clarify_answer,
                                                   measurement_lines, named_types, safety_question)
from core.explanation.hazard_subtitles.openai_client import OpenAIError
from core.explanation.hazard_subtitles.pattern_evidence import collect_pattern_evidence
from core.explanation.hazard_subtitles.rag_generator import OpenAIChatGenerator, RagGenerationError
from knowledge.graph import wording
from knowledge.graph.graph import KGBackendError, load_knowledge_graph
from knowledge.rag.pdf_rag import index_directory
from shared.korean import josa

from . import decision
from .contracts import INTEGER_MEASURES, PipelineResult, SegmentRecord
from .decision import Decision
from .orchestrator import EXPECTED_ERRORS, PipelineOrchestrator
from .subtitles import STATIC_PATTERN
from .tools.measure import REVISION, a1_source, same_engine
from .tools.scene import restore_pattern_observation, scene_range

MAX_QUESTION_CHARS = 600            # 기존 ask_hazard_question과 같은 질문 길이 상한
DEFAULT_QUESTION = "이 구간은 왜 위험으로 검출됐나요?"
DEFAULT_VIDEO_QUESTION = "이 영상에서 어떤 위험이 검출됐나요?"
EVIDENCE_SECONDS = 50               # 질문 중 비어 있는 근거 계산 한도(답변 생성 55초와 합쳐 120초 안)
EVIDENCE_TIMEOUT = "질문에 답하는 시간 안에 계산하지 못했습니다(시간 초과). 자동 재시도하지 않습니다."
MAX_LISTED_RANGES = 5               # 영상 전체 집계에서 유형마다 보여줄 구간 수
ADJACENT_TERMS = ("앞", "뒤", "전후", "직전", "직후", "이전", "다음", "맥락")

SOURCE_LABELS = {"cnn": "8클래스 CNN", "vendor": "규칙 엔진(LUMI)"}
REASON_LABELS = {
    "SCORE_MARGIN": "점수가 판정 기준에 가까움",
    "VLM_LOW_INFO": "화면 정보가 부족함(어둡거나 밝기 포화, 또는 장면 설명이 부족)",
    "TEMPORAL_FLIP": "구간 안에서 프레임별 판정이 자주 바뀜",
    "EXPLANATION_MISMATCH": "모델이 주목한 영역과 패턴 측정이 서로 맞지 않음",
    "OOD": "학습 때 본 화면과 성격이 다를 수 있음",
    "NEAR_CRITERIA": "측정값이 같은 엔진 버전의 판정 기준값에 가까움",
}
CRITERIA_LABELS = {"pattern_area": "면적", "pattern_pairs": "명암 쌍"}
CRITERIA_STATUS_LABELS = {
    "no_measurement": "판정 엔진의 같은 버전 측정값이 없어 기준과 비교하지 않음",
    "no_criteria": "판정 엔진의 같은 버전 기준값이 없어 기준과 비교하지 않음",
    "not_comparable": "측정이 판정 엔진과 다른 엔진으로 잰 값이라 기준과 비교하지 않음(not_comparable)",
}
STEP_LABELS = {"keyframes": "키프레임", "measurement": "정적 패턴 측정", "gradcam": "Grad-CAM",
               "scene": "장면 설명", "adjacent": "앞뒤 장면", "transcript": "대사", "subtitle": "건너뛰기 자막"}
TOOL_LABELS = {"corrected_frames": "밝기 보정 프레임", "median_composite": "시간 중앙값 합성",
               "adjacent_scenes": "앞뒤 장면", "transcript": "대사", "measure_pattern": "정적 패턴 측정",
               "get_gradcam": "Grad-CAM"}
STATUS_LABELS = {"ok": "성공", "failed": "실패", "skipped": "건너뜀"}


def needed_steps(record: SegmentRecord, question: str, adjacent_enabled: bool) -> list[str]:
    """Only explicit scene, measurement and detection questions may need additional work."""
    plan = grounding.intent(question)
    origin = decision.origin(record.segment)
    if origin == Decision.UNKNOWN or plan.document or not plan.relevant:
        return []
    steps = []
    if (plan.visual or plan.detection and not plan.criteria and "모델명" not in question) and not (
            origin == Decision.LEARNED and "scene" in record.errors):
        steps.append("scene")
    if (record.segment.hazard_type == STATIC_PATTERN and not plan.criteria
            and not (origin == Decision.LEARNED and record.segment.extra.get("frame_measurements") is not None)
            and (plan.measure or plan.detection and "모델명" not in question or plan.research and plan.visual)
            and "measurement" not in record.errors):
        steps.append("measurement")
    if plan.visual and adjacent_enabled and any(term in question for term in ADJACENT_TERMS):
        steps.append("adjacent")
    return steps


def _seconds(ms: int) -> str:
    return f"{ms / 1000:g}초"


def engine_label(name: str) -> str:
    """lumi-1.1 → 루미 DL. 그 밖의 이름(CNN 등)은 그대로."""
    return {"lumi-1.0": "루미 R1", "lumi-r2": "루미 R2", "lumi-1.1": "루미 DL"}.get(name, name)


def engine_of(record: SegmentRecord) -> dict[str, str]:
    return {"name": record.segment.model.name, "version": record.segment.model.version,
            "label": engine_label(record.segment.model.name)}


def criteria_engine(segment: Any) -> str | None:
    """구현 기준 값을 읽을 지식그래프 엔진 버전: 그 구간을 판정한 규칙 엔진. CNN 구간·모르는 엔진은 None.

    루트 A1 내장 엔진(lumi-lab-rockrovks/vdcorefs)은 지식그래프의 별칭으로, 같은 커밋일 때만 그 버전이다.
    """
    if segment.source != "vendor":
        return None
    try:
        return load_knowledge_graph().resolve_engine(segment.model.name, segment.model.version)
    except (KGBackendError, OSError, ValueError):
        return None


def measured_comparison(record: SegmentRecord) -> list[str]:
    """같은 엔진 버전의 측정값을 그 버전 기준값과 비교한 문장(백로그 3). 측정이 없거나 다른 엔진 것이면 빈 목록."""
    segment, measurement = record.segment, record.evidence.measurement
    engine = criteria_engine(segment)
    if engine is None:
        return []
    try:
        trace = load_knowledge_graph().kg_trace(segment.hazard_type, engine)
    except (KGBackendError, OSError, ValueError):
        return ["측정 비교 · 지식그래프를 읽지 못해 측정값을 기준과 비교하지 않음."]
    lines = []
    sent = segment.extra.get("criteria")
    if isinstance(sent, dict):   # 판정 엔진이 함께 보낸 기준값(detections.criteria)과 그래프 값이 다르면 알린다
        graph_values = {p["name"]: p["value"] for rule in trace["rules"] for c in rule["criteria"]
                        for p in c["parameters"]}
        differ = [f"{name}(엔진 {sent[name]:g}, 지식그래프 {graph_values[name]:g})" for name in sorted(sent)
                  if name in graph_values and graph_values[name] is not None and sent[name] != graph_values[name]]
        if differ:
            lines.append("기준값 확인 · 판정 엔진이 보낸 기준값이 지식그래프의 같은 버전 값과 다름: "
                         + ", ".join(differ) + ". 판정은 엔진 결과 그대로입니다.")
    frames = segment.extra.get("frame_measurements")
    if isinstance(frames, dict):
        if "pattern_cpd" in frames:
            frames = {**frames, "pattern_cpd": [v for v in frames["pattern_cpd"] or () if v and v > 0]}
        return lines + wording.measured_lines(trace, frames)
    if measurement is not None and same_engine(segment, measurement) and measurement.pairs and measurement.cpd:
        return lines + wording.summary_lines(trace, measurement)
    return lines


def unavailable_items(missing: dict[str, str]) -> list[dict[str, str]]:
    """확인하기 어려운 항목을 화면에 그대로 보여줄 수 있는 모양으로."""
    return [{"item": STEP_LABELS.get(step, step), "reason": reason} for step, reason in missing.items()]


def _criteria_value(measure: str, value: float) -> str:
    return f"{value:g}쌍" if measure in INTEGER_MEASURES else f"{value * 100:.1f}%"


def criteria_line(record: SegmentRecord) -> str | None:
    """NEAR_CRITERIA 기준 비교 관찰 문장. 판정은 그대로라는 점을 함께 적는다(08 §1.1)."""
    comparison = record.gate.criteria
    if comparison is None:
        return None
    if comparison.status != "compared":
        return f"기준 비교 · {CRITERIA_STATUS_LABELS[comparison.status]}."
    parts = []
    for check in comparison.checks:
        label = CRITERIA_LABELS.get(check.measure, check.measure)
        state = "기준에 가까움" if check.near else "기준과 차이가 있음"
        parts.append(f"{label} 중앙값 {_criteria_value(check.measure, check.value)}"
                     f"(기준값 {_criteria_value(check.measure, check.threshold)}, {state})")
    engine = f"{engine_label(record.segment.model.name)}@{record.segment.model.version}"
    return (f"기준 비교 · {engine}의 같은 버전 측정과 기준값: {', '.join(parts)}. "
            "기준에 가까워도 판정은 바뀌지 않으며 경고를 유지합니다.")


def observation_lines(record: SegmentRecord, missing: dict[str, str]) -> list[str]:
    """구간 기록을 사람이 읽는 관찰 문장으로. LLM에는 이 문장만 사실로 넘긴다."""
    segment, evidence, gate = record.segment, record.evidence, record.gate
    lines = []
    source = SOURCE_LABELS.get(segment.source, segment.source)
    if segment.source == "vendor":   # 판정한 엔진 버전을 밝힌다. 다른 버전의 기준으로 설명하지 않는다(M8).
        source = f"{engine_label(segment.model.name)} {source}({segment.model.version})"
    judged = f"판정 · {josa(source, '이/가')} {josa(segment.hazard_type, '으로/로')} 판정"
    if segment.score is not None and segment.threshold is not None:
        judged += f" (구간 점수 {segment.score:.2f}, 판정 기준 {segment.threshold:.2f})"
    else:
        judged += " (규칙 엔진은 점수 없이 조건 충족 여부로 판정)"
    lines.append(judged + ". 설명 단계에서도 판정은 그대로 유지됩니다.")
    if evidence.measurement is not None:
        lines.extend(measurement_summary(record, missing, Decision.RULE))
    windows = segment.extra.get("measurements") if segment.source == "vendor" else None
    if windows:   # 루트 A1 엔진 경로의 판정 창 측정(기존 위험 자막 챗봇과 같은 문장)
        try:
            lines.extend(measurement_lines({"risk_types": [segment.hazard_type],
                                            "measurements": {segment.hazard_type: windows}}))
        except (KeyError, TypeError):
            lines.append("판정 창 측정 · 저장된 측정 기록의 형식을 읽지 못해 측정값을 옮기지 않음.")
    lines.extend(measured_comparison(record))
    criteria = criteria_line(record)
    if criteria is not None:
        lines.append(criteria)
    if evidence.gradcam:
        largest = max(evidence.gradcam, key=lambda region: region.bbox[2] * region.bbox[3])
        area = largest.bbox[2] * largest.bbox[3] * 100
        lines.append(f"Grad-CAM · 키프레임 {len(evidence.gradcam)}장에서 모델이 주목한 영역을 확인함 "
                     f"(가장 넓은 영역이 화면의 {area:.0f}%, 집중도 {largest.concentration:.2f}).")
    agent = record.agent
    if evidence.scene or agent and agent.scene:
        lines.extend(scene_lines(record))
    if gate.uncertain:
        reasons = ", ".join(REASON_LABELS.get(code, code) for code in gate.reasons)
        lines.append(f"불확실 게이트 · 판단이 불확실한 구간으로 표시됨({reasons}). 안전을 위해 경고는 유지합니다.")
    else:
        lines.append("불확실 게이트 · 불확실 사유가 없는 구간입니다.")
    if agent is not None:
        used = [f"{TOOL_LABELS.get(a.tool, a.tool)} {STATUS_LABELS[a.status]}" for a in agent.actions]
        summary = f"보강 에이전트 · 도구 {agent.tool_calls}회 사용(예산 {agent.budget}회)"
        if used:
            summary += ": " + ", ".join(used)
        if agent.resolved:
            summary += ". 화면 정보 부족은 보강으로 해소됨"
        elif agent.exhausted:
            summary += ". 예산을 다 써서 정보 부족 상태로 마무리함"
        lines.append(summary + ".")
    elif gate.uncertain:
        lines.append("보강 에이전트 · 아직 실행하지 않음. 보강 분석을 요청하면 추가 근거를 모을 수 있습니다.")
    if missing:
        hard = "; ".join(f"{STEP_LABELS.get(step, step)}: {reason}" for step, reason in missing.items())
        lines.append(f"확인하기 어려운 항목 · {hard}")
    return lines


class PipelineChat:
    """answer_scene_question이 받는 서비스 모양. 답변 생성은 파이프라인과 같은 LLM(vlm.backend: openai)을 쓴다(M7).

    PDF 인덱스 위치(data_dir)는 기존 위험 자막 서비스와 같다. 한도는 장면 설명과 같은 OpenAI 카운터를 쓰고,
    한도를 넘으면 RagGenerationError로 바꿔 answer_scene_question이 근거 카드 답변으로 마무리하게 한다.
    """

    def __init__(self, data_dir: Any, generator: Any, quota: Any, configuration_message: str | None) -> None:
        self.data_dir = data_dir
        self.rag = SimpleNamespace(generator=generator)
        self.configuration_message = configuration_message
        self._quota = quota

    def _consume_request(self) -> None:
        try:
            self._quota.consume()
        except OpenAIError as exc:
            raise RagGenerationError(str(exc)) from None


def two_sentences(first: str, second: str) -> str:
    """장면 문장과 이유 문장을 한 줄로: 앞 문장이 문장 부호로 끝나지 않으면 마침표를 넣는다(백로그 4)."""
    first = first.strip()
    if first and first[-1] not in ".!?…。":
        first += "."
    return f"{first} {second.strip()}"


def chat_backend(pipeline: PipelineOrchestrator, service: Any) -> Any:
    """질의응답 답변 생성기. openai 백엔드면 장면 설명과 같은 클라이언트·한도, 아니면 기존 서비스(Gemini) 그대로.

    키가 없으면(describer 없음) 생성기 없이 근거 카드 답변만 한다(W05).
    """
    backend = pipeline.describer.backend if pipeline.describer is not None else pipeline.config.vlm.backend
    if backend != "openai":
        return service
    data_dir = getattr(service, "data_dir", None)
    client = getattr(pipeline.describer, "client", None)
    if client is None or pipeline.openai_quota is None:
        return PipelineChat(data_dir, None, None,
                            pipeline.configuration_message or "OpenAI 답변 생성기가 설정되지 않았습니다.")
    return PipelineChat(data_dir, OpenAIChatGenerator(client), pipeline.openai_quota, None)


def scene_lines(record, *, adjacent=False, transcript=False):
    evidence, agent = record.evidence, record.agent
    replaced = agent and agent.scene and "VLM_LOW_INFO" in agent.resolved
    scene = agent.scene if replaced else evidence.scene
    if not replaced and evidence.pattern_observation and restore_pattern_observation(record) is None:
        scene = None
    if scene is None or scene.low_info:
        lines = ["제공된 프레임에서 구체적인 시각적 특징을 확인하지 못했습니다."]
    else:
        lines = ["장면 설명 · " + scene.text]
    nearby = evidence.adjacent or (agent.adjacent if agent else None)
    if adjacent and nearby:
        for label, captions in (("앞", nearby.prev), ("뒤", nearby.next)):
            if captions:
                lines.append(f"{label} 장면 · " + " / ".join(captions))
    if transcript and evidence.transcript:
        lines.append("대사 · " + evidence.transcript)
    return lines


def verified_measurement(record, origin):
    measurement = record.evidence.measurement
    if origin == Decision.LEARNED and measurement and measurement.source != a1_source(REVISION):
        return None
    return measurement


def measurement_summary(record, missing, origin):
    segment, measurement = record.segment, verified_measurement(record, origin)
    if segment.hazard_type != STATIC_PATTERN:
        windows = segment.extra.get("measurements")
        if windows and origin == Decision.RULE:
            return measurement_lines({"risk_types": [segment.hazard_type],
                                      "measurements": {segment.hazard_type: windows}})
        return ["이 구간에 확인 가능한 측정값이 없습니다."]
    if measurement is None:
        status = "측정 실패" if "measurement" in missing else "측정 기록 없음"
        if record.evidence.measurement is not None:
            status = "독립 측정 출처 미확인"
        return [f"{status} · 무늬의 화면 점유율과 공간 주파수를 확인하지 못했습니다."]
    if measurement.pairs <= 0:
        return ["표본의 명암 쌍 중앙값으로는 무늬를 확인하지 못해 면적과 공간 주파수를 해석할 수 없습니다."]
    same = origin == Decision.RULE and same_engine(segment, measurement)
    title = "판정 엔진 측정" if same else "별도 측정"
    cpd = (f"무늬가 검출된 표본의 공간 주파수 중앙값은 {measurement.cpd:g} cpd입니다."
           if measurement.cpd > 0 else "유효한 공간 주파수를 확인하지 못했습니다.")
    return [f"{title} · 표본 프레임에서 무늬의 화면 점유율 중앙값은 {measurement.area_pct:g}%이고 "
            f"명암 쌍 수의 중앙값을 반올림하면 {measurement.pairs}쌍입니다. {cpd}",
            "화면 비율은 시야 점유율로 환산할 수 없습니다. 표본 중앙값은 최댓값이나 구간 내내 유지된 값으로 "
            "해석할 수 없습니다."]


def decision_line(record, origin):
    segment = record.segment
    title = f"{_seconds(segment.start_ms)[:-1]}–{_seconds(segment.end_ms)} · {segment.hazard_type} 검출"
    if origin == Decision.UNKNOWN:
        return title + "\n판정 출처가 확인되지 않아 실제 적용 기준이나 내부 원인을 설명할 수 없습니다."
    if origin == Decision.LEARNED:
        return title + "\n딥러닝 모델의 내부 판정 원인은 확인할 수 없습니다. 별도 측정과 장면 관찰은 설명용입니다."
    return (title + f"\n판정 · {engine_label(segment.model.name)} 규칙 엔진(LUMI)"
            f"({segment.model.name}@{segment.model.version})")


async def segment_answer(backend, question, previous_topic, record, missing, engine, origin, plan, deadline):
    segment = record.segment
    topic = segment.hazard_type
    lines = [decision_line(record, origin)]
    if origin == Decision.UNKNOWN:
        return await grounding.literature_answer(backend, question, topic, lines, None, general=plan.research)
    if plan.scene_only:
        return grounding.recorded(topic, scene_lines(record, adjacent=any(t in question for t in ADJACENT_TERMS),
                                                      transcript="대사" in question))
    if plan.measurement_only:
        if plan.visual:
            lines.extend(scene_lines(record))
        lines.extend(measurement_summary(record, missing, origin))
        return grounding.recorded(topic, lines)

    static = topic == STATIC_PATTERN
    learned = origin == Decision.LEARNED
    feature_request = static and (plan.research or "무늬" in question) and not plan.criteria
    if learned and "모델명" in question and not (plan.research or plan.visual or plan.measure):
        return grounding.recorded(topic, [*lines, f"기록된 모델 · {segment.model.name}@{segment.model.version}"])
    if plan.document and (grounding.ITU.search(question) or not feature_request):
        return await grounding.document_answer(backend, question, [topic], lines, reference=learned)
    if learned and plan.criteria and not plan.visual:
        if "표준" in question or "참고" in question:
            return await grounding.document_answer(backend, "ITU " + question, [topic], lines, reference=True)
        if "모델" in question and "버전" in question:
            lines.append(f"기록된 모델 · {segment.model.name}@{segment.model.version}")
        lines.append("실제 적용한 기준값은 기록에서 확인할 수 없습니다.")
        return grounding.recorded(topic, lines)
    if learned or feature_request:
        if plan.visual or not plan.document:
            lines.extend(scene_lines(record))
        if static and not plan.document:
            lines.extend(measurement_summary(record, missing, origin))
        if not feature_request and not plan.research:
            if re.search("모델명|모델 이름|어떤 모델|모델 버전", question):
                lines.append(f"기록된 모델 · {segment.model.name}@{segment.model.version}")
            return grounding.recorded(topic, [*lines, grounding.LIMIT])
        pattern = None
        if static:
            directory = None
            if getattr(backend, "data_dir", None) is not None and (plan.document or plan.research):
                directory = index_directory(backend.data_dir)
            try:
                async with asyncio.timeout_at(deadline):
                    pattern = await collect_pattern_evidence(
                        scene_range(record.media_id, segment), topic, question, directory=directory,
                        observation=restore_pattern_observation(record),
                        recorded_measurement=verified_measurement(record, origin),
                    )
            except TimeoutError:
                return grounding.unavailable(grounding.recorded(topic, lines), "특징 관련 연구", EVIDENCE_TIMEOUT)
        return await grounding.literature_answer(backend, question, topic, lines, pattern, general=True,
                                                  quote=plan.document)
    if plan.visual:
        lines.extend(scene_lines(record))
        if plan.research and not (plan.detection or plan.criteria):
            return await grounding.type_explanation(topic, lines)
    if engine is None:
        if not plan.visual and plan.detection:
            lines.extend(scene_lines(record))
        return grounding.unavailable(grounding.recorded(topic, lines), "구현 기준", grounding.UNAVAILABLE)
    event = {"event_id": segment.segment_id, "start_ms": segment.start_ms, "end_ms": segment.end_ms,
             "risk_types": [topic]}
    if plan.criteria and not plan.visual:
        observations = lines + measured_comparison(record)
        if record.evidence.measurement and not same_engine(segment, record.evidence.measurement):
            observations.append("측정 출처가 달라 이 기준과 직접 비교하지 않습니다.")
    elif plan.visual:
        observations = lines + measured_comparison(record)
    else:
        observations = observation_lines(record, missing)
    return await answer_scene_question(backend, question, previous_topic=previous_topic,
                                       _event=event, _observations=observations, _engine=engine, _fixed_record=True)


async def answer_pipeline_question(pipeline: PipelineOrchestrator, service: Any, question: str, job_id: str,
                                   segment_id: str, previous_topic: str | None = None) -> dict[str, Any]:
    question = unicodedata.normalize("NFC", question or "").strip()
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"질문은 1~{MAX_QUESTION_CHARS}자로 입력하세요.")
    question = question or DEFAULT_QUESTION
    plan = grounding.intent(question)
    internal_read = getattr(pipeline, "internal_segment_record", pipeline.segment_record)

    async def read_record():
        return SegmentRecord.model_validate(await asyncio.to_thread(internal_read, job_id, segment_id))

    record = await read_record()
    if not plan.relevant and not named_types(question):
        # The web player verifies the job and engine even for clarification responses.
        answer = clarify_answer(grounding.OUT_OF_SCOPE, False)
        answer["pipeline"] = {"scope": "segment", "job_id": job_id, "segment_id": segment_id,
                              "engine": engine_of(record)}
        return answer
    steps: list[dict[str, Any]] = []
    computed: dict[str, str] = {}
    loop = asyncio.get_running_loop()
    deadline = loop.time() + EVIDENCE_SECONDS
    for step in needed_steps(record, question, bool(pipeline.config.evidence.adjacent_scenes)):
        if getattr(record.evidence, step) is not None:
            continue
        try:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError
            async with asyncio.timeout(remaining):
                await pipeline.evidence(job_id, segment_id, step)
        except TimeoutError:
            computed[step] = EVIDENCE_TIMEOUT
            steps.append({"action": "pipeline_evidence", "step": step, "status": "failed"})
            continue
        except EXPECTED_ERRORS as exc:
            computed[step] = str(exc)
            steps.append({"action": "pipeline_evidence", "step": step, "status": "failed"})
            continue
        steps.append({"action": "pipeline_evidence", "step": step, "status": "ok"})
    if steps:
        record = await read_record()
    from . import aws_knowledge
    if (aws_knowledge.configured(pipeline) and not computed and not record.agent
            and "대사" not in question and not any(k in question for k in ADJACENT_TERMS)):
        remote = await aws_knowledge.ask(record, job_id, question)
        if remote is not None:
            remote["agent_steps"] = steps + list(remote.get("agent_steps", []))
            return remote
    # 새로 계산하지 못한 항목 → 저장된 실패 사유 순. 성공해 채워진 항목은 저장된 실패 사유가 지워져 있다.
    missing = {**{step: reason for step, reason in record.errors.items()}, **computed}
    segment = record.segment
    origin = decision.origin(segment)
    engine = None
    if origin == Decision.RULE and not (plan.scene_only or plan.measurement_only or plan.document):
        engine = await asyncio.to_thread(criteria_engine, segment)
    answer = await segment_answer(chat_backend(pipeline, service), question, previous_topic, record, missing,
                                  engine, origin, plan, deadline)
    if missing and "확인하기 어려운 항목" not in answer["text"] and (plan.detection or plan.research):
        answer["text"] += "\n확인하기 어려운 항목 · " + ", ".join(STEP_LABELS.get(k, k) for k in missing)
    if safety_question(question) and not answer["text"].startswith(SAFETY_NOTE):
        answer["text"] = SAFETY_NOTE + "\n" + answer["text"]
    answer["agent_steps"] = steps + list(answer.get("agent_steps", []))
    answer["unavailable"] = unavailable_items(missing) + list(answer.get("unavailable", []))
    answer["pipeline"] = {
        "scope": "segment", "job_id": job_id, "segment_id": segment_id, "hazard_type": segment.hazard_type,
        "source": segment.source, "engine": engine_of(record), "criteria_engine": engine,
        "start_ms": segment.start_ms, "end_ms": segment.end_ms,
        "uncertain": record.gate.uncertain, "reasons": list(record.gate.reasons),
        "reinforced": record.agent is not None,
        "subtitle_source": record.subtitle.source if record.subtitle is not None else None,
        "missing": missing,
    }
    return answer


def _ranges(records: list[SegmentRecord]) -> str:
    shown = [f"{_seconds(r.segment.start_ms)[:-1]}–{_seconds(r.segment.end_ms)}" for r in records[:MAX_LISTED_RANGES]]
    rest = len(records) - len(shown)
    return ", ".join(shown) + (f" 외 {rest}개" if rest > 0 else "")


def video_summary_lines(records: list[SegmentRecord]) -> list[str]:
    """영상 전체 집계(A01). 실제 구간 기록만 센다. 판정·게이트 사유는 그대로 옮긴다."""
    engines = list(dict.fromkeys(f"{engine_label(r.segment.model.name)}("
                                 f"{r.segment.model.version})" for r in records))
    lines = [f"검사 결과 · {josa(', '.join(engines), '이/가')} 찾은 위험 구간 {len(records)}개 "
             f"(이 판정은 설명 단계에서 바뀌지 않습니다)."]
    by_type: dict[str, list[SegmentRecord]] = {}
    for record in records:
        by_type.setdefault(record.segment.hazard_type, []).append(record)
    for hazard, items in by_type.items():
        lines.append(f"{hazard} · {len(items)}개: {_ranges(items)}")
    uncertain = [r for r in records if r.gate.uncertain]
    if uncertain:
        lines.append(f"불확실 게이트 · {len(uncertain)}개 구간이 판단이 불확실한 구간으로 표시됨: {_ranges(uncertain)}. "
                     "안전을 위해 경고는 유지합니다.")
    return lines


async def answer_pipeline_video_question(pipeline: PipelineOrchestrator, service: Any, question: str, job_id: str,
                                         previous_topic: str | None = None) -> dict[str, Any]:
    """영상 전체 질문(A01): 파이프라인 작업의 실제 구간 기록으로 집계하고, 검출된 유형의 근거로 설명한다."""
    question = unicodedata.normalize("NFC", question or "").strip()
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"질문은 1~{MAX_QUESTION_CHARS}자로 입력하세요.")
    question = question or DEFAULT_VIDEO_QUESTION
    plan = grounding.intent(question)
    result = PipelineResult.model_validate(pipeline.result(job_id))
    records = list(result.segments)
    failed = [r for r in records if "scene" in r.errors or "subtitle" in r.errors]
    unavailable = ([{"item": "장면 설명", "reason": f"{len(failed)}개 구간은 장면 설명을 만들지 못해 위험 유형만 있어요: "
                                                   f"{_ranges(failed)}"}] if failed else [])
    engines: dict[str, dict[str, str]] = {}
    for record in records:
        engine = engine_of(record)
        engines.setdefault(f"{engine['name']}@{engine['version']}", engine)
    if not plan.relevant and not named_types(question):
        answer = clarify_answer(grounding.OUT_OF_SCOPE, False)
        answer["pipeline"] = {"scope": "video", "job_id": job_id, "engines": list(engines.values())}
        return answer
    origins = [decision.origin(r.segment) for r in records]
    one_rule = len(engines) == 1 and all(o == Decision.RULE for o in origins)
    engine = await asyncio.to_thread(criteria_engine, records[0].segment) if one_rule else None
    pipeline_info = {"scope": "video", "job_id": job_id, "segment_count": len(records),
                     "hazard_types": list(dict.fromkeys(r.segment.hazard_type for r in records)),
                     "engines": list(engines.values()), "uncertain_count": sum(r.gate.uncertain for r in records),
                     "criteria_engine": engine}
    if not records:
        # 미검출은 안전 보증이 아니다. 생성 모델을 부르지 않고 기록 그대로 답한다.
        return {"text": "이 검사 결과에는 위험 구간이 없어요.\n" + SAFETY_NOTE, "mode": "recorded", "topic": None,
                "sources": [], "evidence_paths": [], "agent_steps": [], "generation_error": None,
                "unavailable": [], "pipeline": pipeline_info}
    types = pipeline_info["hazard_types"]
    if not one_rule or engine is None or plan.document:
        lines = [f"영상 전체 · 위험 구간 {len(records)}개"]
        if safety_question(question):
            lines.insert(0, SAFETY_NOTE)
        for record, origin in zip(records, origins):
            lines.append(decision_line(record, origin))
        if plan.document and one_rule:
            answer = await grounding.document_answer(service, question, named_types(question) or types, lines)
        else:
            answer = grounding.recorded(None, lines)
            if one_rule and not engine:
                grounding.unavailable(answer, "구현 기준", grounding.UNAVAILABLE)
            if plan.criteria and not one_rule:
                answer["text"] += "\n실제 적용 기준은 구간을 선택해 확인해 주세요."
        answer["unavailable"].extend(unavailable)
        answer["pipeline"] = pipeline_info
        return answer
    event = {"event_id": job_id, "start_ms": records[0].segment.start_ms,
             "end_ms": max(r.segment.end_ms for r in records), "risk_types": types}
    counts = Counter(r.segment.hazard_type for r in records)
    answer = await answer_scene_question(chat_backend(pipeline, service), question, previous_topic=previous_topic,
                                         _event=event, _observations=video_summary_lines(records), _scope="video",
                                         _segment_count=len(records), _engine=engine, _fixed_record=True,
                                         _counts=counts)
    answer["unavailable"] = unavailable + list(answer.get("unavailable", []))
    answer["pipeline"] = pipeline_info
    return answer
