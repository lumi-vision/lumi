"""자막 생성: 기존 경고 자막 + 새 건너뛰기 자막.

- 경고 자막: 기존 contracts.build_cues 그대로(위험 3초 전 예고, 설명 30자 이하). 설명은 warning_line.
  - warning_line은 위험 유형만으로 만드는 템플릿(WARNING_TEMPLATES)이다. 위험보다 먼저 나오므로
    장면 내용(VLM 설명·LLM 문장·앞뒤 장면)을 넣지 않는다. 넣으면 건너뛸 장면을 미리 알려 주게 된다.
- 건너뛰기 자막 = scene_line(무슨 일이 있었는지) + reason_line(왜 건너뛰었는지 한 줄).
  - reason_line은 템플릿. 정적 패턴 측정값이 있으면 면적을 쉬운 말(subtitles.area_phrases)로 바꾼다.
    판정한 엔진과 다른 엔진으로 잰 측정(not_comparable, 02 §4)은 쓰지 않는다.
  - 게이트가 NEAR_CRITERIA를 붙인 구간은 기준에 가까운 측정값을 밝힌다("화면의 약 41%로 기준에 가까운 반복 무늬").
    판정은 그대로이므로 "건너뛰었어요"로 끝나고, 위험하지 않을 수 있다는 식으로 약하게 말하지 않는다(08 §1.1).
  - scene_line은 LLM 1회(장면 설명·앞뒤 장면 캡션·있으면 대사, 이미지 없음).
  - 근거가 부족하거나 VLM이 정보 부족이면(게이트의 VLM_LOW_INFO 조건) LLM을 부르지 않고
    "내용을 확인하기 어려운 구간"이라고 안내한다. 지어내지 않는다.
  - 장면 설명 모델 호출 자체가 실패한 구간(M7)은 고정 파이프라인이 이 함수를 부르지 않고 자막 없이 둔다
    (errors["subtitle"] = NO_SCENE_SUBTITLE). 정보 부족 안내는 모델이 실제로 본 결과일 때만 쓴다.
- 길이 제한과 금지 표현은 pipeline.yaml에서 읽는다. LLM 문장이 규칙을 어기면 고치거나 바꿔 넣지 않고 실패로 올린다.
- 안전을 보장하는 표현은 쓰지 않는다. 보정본이 있으면 "보정된 버전이 있어요"까지만 덧붙인다.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from core.explanation.hazard_subtitles.contracts import (
    HAZARD_LABELS, DescribedHazard, SubtitleResult, build_cues, clean_description,
)
from shared.korean import josa
from shared.schemas import MediaMetadata

from .config import PipelineConfig, SubtitlesConfig
from .contracts import (
    DYNAMIC_PATTERN, INTEGER_MEASURES, NEAR_CRITERIA_MEASURES, STATIC_PATTERN, CriteriaCheck, DetectedSegment,
    GateDecision, PatternMeasurement, SegmentEvidence, SegmentRecord, SkipSubtitle, SubtitleSource,
)
from .detectors.merge import to_hazards
from .gate import is_low_info, is_saturated
from . import decision
from .tools.measure import same_engine
from .vlm.base import SUBTITLE_PROMPT_VERSION, SceneDescriber, VlmError

# 유형 설명은 knowledge/sources/hazard_knowledge.json의 정의 문장을 한 줄로 줄인 것이다.
REASON_TEMPLATES = {
    "휘도 플래시": "화면이 밝아졌다 어두워지는 깜박임이 빠르게 반복돼 건너뛰었어요.",
    "교집합": "밝기 깜박임과 빠른 화면 변화가 함께 겹쳐 건너뛰었어요.",
    "빠른 장면 전환": "화면의 넓은 영역이 짧은 간격으로 계속 바뀌어 건너뛰었어요.",
    "적색 플래시": "강한 붉은빛 변화가 빠르게 반복돼 건너뛰었어요.",
    "휘도 연장": "밝기 변화가 한동안 계속 반복돼 건너뛰었어요.",
    "적색 연장": "붉은빛 변화가 한동안 계속 반복돼 건너뛰었어요.",
    STATIC_PATTERN: "밝고 어두운 부분이 규칙적으로 반복되는 무늬가 있어 건너뛰었어요.",
    "동적 공간 패턴": "규칙적으로 반복되는 무늬가 움직이고 있어 건너뛰었어요.",
    "공간 패턴": "반복되는 무늬가 감지돼 건너뛰었어요.",
}
PATTERN_AREA_TEMPLATE = "{area} 반복 무늬가 있어 건너뛰었어요."
# NEAR_CRITERIA 구간: 기준에 가까운 측정값을 밝힌다. 판정을 약하게 말하지 않는다(08 §1.1).
NEAR_CRITERIA_TEMPLATE = "{measures} 기준에 가까운 {pattern}가 있어 건너뛰었어요."
NEAR_CRITERIA_PATTERNS = {STATIC_PATTERN: "반복 무늬", DYNAMIC_PATTERN: "움직이는 반복 무늬"}
if set(NEAR_CRITERIA_PATTERNS) != set(NEAR_CRITERIA_MEASURES):
    raise RuntimeError("기준 근처 자막 문구의 유형이 NEAR_CRITERIA_MEASURES와 다릅니다.")
CORRECTED_NOTE = "보정된 버전이 있어요."
LOW_INFO_SCENE = "장면 내용을 확인하기 어려운 구간이에요."
LOW_INFO_SATURATED_SCENE = "화면 전체가 섬광으로 덮여 내용을 확인하기 어려운 구간이에요."
# 구간 자막 생성에 실패해 건너뛰기 자막(scene_line)이 없을 때. 실패를 숨기지 않고 그대로 알린다.
MISSING_SCENE_LINE = "장면 설명을 만들지 못했어요"
# 장면 설명 모델 호출이 실패한 구간(키 없음·한도·시간 초과·형식 오류)의 errors["subtitle"].
# 정보 부족 자막으로 덮지 않고 자막을 만들지 않는다. 화면은 위험 유형만 보인다.
NO_SCENE_SUBTITLE = "장면 설명 모델 호출이 실패해 건너뛰기 자막을 만들지 않았습니다(화면에는 위험 유형만 표시)."
# 경고 자막 설명(warning_line). 위험 유형만으로 만들고 장면 내용은 넣지 않는다(미리 알려 주지 않기).
# 예고("3초 뒤")와 진행 중("현재") 모두에 붙으므로 시점 표현("곧" 등)을 쓰지 않는다.
WARNING_TEMPLATES = {
    "휘도 플래시": "섬광이 빠르게 반복돼요",
    "교집합": "섬광과 빠른 화면 변화가 겹쳐요",
    "빠른 장면 전환": "화면이 짧은 간격으로 계속 바뀌어요",
    "적색 플래시": "붉은 섬광이 빠르게 반복돼요",
    "휘도 연장": "밝기 깜박임이 한동안 이어져요",
    "적색 연장": "붉은빛 깜박임이 한동안 이어져요",
    STATIC_PATTERN: "규칙적인 반복 무늬가 나와요",
    "동적 공간 패턴": "움직이는 반복 무늬가 나와요",
    "공간 패턴": "반복되는 무늬가 나와요",
}
# 유형 목록은 기준 목록(HAZARD_LABELS) 하나만 쓴다. 유형이 바뀌었는데 문구가 빠지면 조용히 넘어가지 않고 멈춘다.
if set(WARNING_TEMPLATES) != set(HAZARD_LABELS) or set(REASON_TEMPLATES) != set(HAZARD_LABELS):
    raise RuntimeError("경고·이유 자막 템플릿의 위험 유형이 HAZARD_LABELS와 다릅니다.")


class SubtitleError(ValueError):
    pass


# --- 문장 검사 -------------------------------------------------------------------------------------------

def normalize_line(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _compact(text: str) -> str:
    return "".join(unicodedata.normalize("NFC", text).casefold().split())


def find_banned(text: str, phrases: Sequence[str]) -> str | None:
    """띄어쓰기·대소문자·한글 정규화 차이를 무시하고 금지 표현을 찾는다."""
    compact = _compact(text)
    return next((phrase for phrase in phrases if _compact(phrase) and _compact(phrase) in compact), None)


def check_line(text: str, max_chars: int, banned_phrases: Sequence[str], name: str) -> str:
    line = normalize_line(text)
    if not line:
        raise SubtitleError(f"{josa(name, '이/가')} 비어 있습니다.")
    if len(line) > max_chars:
        raise SubtitleError(f"{josa(name, '이/가')} {max_chars}자를 넘습니다({len(line)}자).")
    banned = find_banned(line, banned_phrases)
    if banned is not None:
        raise SubtitleError(f"{name}에 금지 표현({banned})이 있습니다.")
    return line


# --- reason_line (템플릿) -----------------------------------------------------------------------------------

def area_phrase(area_pct: float, settings: SubtitlesConfig) -> str:
    return next(phrase.text for phrase in settings.area_phrases if area_pct >= phrase.min_pct)


def usable_measurement(segment: DetectedSegment, evidence: SegmentEvidence) -> PatternMeasurement | None:
    """자막에 쓸 수 있는 정적 패턴 측정. 무늬를 찾지 못했거나, 규칙 엔진 구간인데 다른 엔진으로 잰 값이면 None."""
    measurement = evidence.measurement
    if measurement is None or measurement.pairs <= 0:
        return None
    if not same_engine(segment, measurement):
        return None     # not_comparable: 판정한 엔진의 측정이 아니다(02 §4, V04)
    return measurement


def _measure_phrase(check: CriteriaCheck) -> tuple[str, str]:
    """(측정값 표현, 뒤에 붙는 조사). 면적은 화면 대비 비율(0~1)이라 퍼센트로 바꾼다."""
    if check.measure in INTEGER_MEASURES:
        return f"명암 {check.value:g}쌍", "으로"
    return f"화면의 약 {round(check.value * 100)}%", "로"


def near_criteria_text(segment: DetectedSegment, gate: GateDecision | None) -> str | None:
    """게이트가 NEAR_CRITERIA를 붙인 구간의 reason_line 본문. 아니면 None."""
    if gate is None or "NEAR_CRITERIA" not in gate.reasons or gate.criteria is None:
        return None
    near = gate.criteria.near_checks()
    pattern = NEAR_CRITERIA_PATTERNS.get(segment.hazard_type)
    if not near or pattern is None:
        return None
    phrases = [_measure_phrase(check) for check in near]
    measures = ", ".join(text for text, _ in phrases) + phrases[-1][1]
    return NEAR_CRITERIA_TEMPLATE.format(measures=measures, pattern=pattern)


def reason_line(segment: DetectedSegment, evidence: SegmentEvidence, settings: SubtitlesConfig, *,
                corrected_available: bool = False, gate: GateDecision | None = None) -> str:
    measurement = usable_measurement(segment, evidence)
    near = near_criteria_text(segment, gate)
    if decision.origin(segment) != decision.Decision.RULE:
        text = f"{segment.hazard_type} 유형이 검출되어 건너뛰었어요."
    elif near is not None:
        text = near
    elif segment.hazard_type == STATIC_PATTERN and measurement is not None:
        text = PATTERN_AREA_TEMPLATE.format(area=area_phrase(measurement.area_pct, settings))
    else:
        text = REASON_TEMPLATES[segment.hazard_type]
    if corrected_available:
        text = f"{text} {CORRECTED_NOTE}"
    return check_line(text, settings.reason_line_max_chars, settings.banned_phrases, "reason_line")


# --- warning_line (템플릿) ----------------------------------------------------------------------------------

def warning_line(hazard_type: str, settings: SubtitlesConfig) -> str:
    """경고 자막 설명. 위험 유형만 입력으로 받는다: 장면 설명·정보 부족 여부·LLM 문장과 무관하게 같다."""
    return check_line(WARNING_TEMPLATES[hazard_type], settings.warning_max_chars, settings.banned_phrases,
                      "warning_line")


# --- 정보 부족 경로 -------------------------------------------------------------------------------------------

def _caption(text: str) -> str:
    return normalize_line(text).rstrip(" .。!?")


def low_info_scene_line(evidence: SegmentEvidence, config: PipelineConfig) -> str:
    """원인(섬광 포화)이 확인될 때만 원인을 말하고, 앞뒤 장면 캡션은 길이가 허락하는 만큼만 붙인다."""
    settings = config.subtitles
    saturated = is_saturated(evidence, config.uncertainty_gate.VLM_LOW_INFO)
    base = LOW_INFO_SATURATED_SCENE if saturated else LOW_INFO_SCENE
    adjacent = evidence.adjacent
    before = _caption(adjacent.prev[-1]) if adjacent and adjacent.prev else ""
    after = _caption(adjacent.next[0]) if adjacent and adjacent.next else ""
    options = []
    if before and after:
        options.append(f"{base} 직전에는 {before}, 직후에는 {after}.")
    if before:
        options.append(f"{base} 직전에는 {before}.")
    if after:
        options.append(f"{base} 직후에는 {after}.")
    options.append(base)
    for option in options:
        line = normalize_line(option)
        if len(line) <= settings.scene_line_max_chars and find_banned(line, settings.banned_phrases) is None:
            return line
    raise SubtitleError("정보 부족 안내 문장이 subtitles.scene_line_max_chars보다 길거나 금지 표현과 겹칩니다.")


# --- 구간 자막 ------------------------------------------------------------------------------------------------

def subtitle_context(evidence: SegmentEvidence, settings: SubtitlesConfig) -> dict[str, Any]:
    if evidence.scene is None:
        raise SubtitleError("장면 설명이 없어 LLM 자막을 만들 수 없습니다.")
    adjacent = evidence.adjacent
    return {
        "prompt_version": SUBTITLE_PROMPT_VERSION,
        "scene": evidence.scene.text,
        "previous_scenes": list(adjacent.prev) if adjacent else [],
        "next_scenes": list(adjacent.next) if adjacent else [],
        "transcript": evidence.transcript,
        "limits": {"scene_line_max_chars": settings.scene_line_max_chars},
        "banned_phrases": list(settings.banned_phrases),
    }


async def generate_subtitle(segment: DetectedSegment, evidence: SegmentEvidence, writer: SceneDescriber,
                            config: PipelineConfig, *, corrected_available: bool = False,
                            low_info: bool | None = None, source: SubtitleSource = "pipeline",
                            gate: GateDecision | None = None) -> SkipSubtitle:
    """low_info=None이면 is_low_info 규칙으로 정한다. 에이전트는 보강 프레임으로 받은 설명이 충분할 때만 False를 준다.

    gate는 그 구간의 게이트 판정이다. NEAR_CRITERIA가 있으면 reason_line이 기준에 가깝다는 사실을 밝힌다.
    """
    settings = config.subtitles
    reason = reason_line(segment, evidence, settings, corrected_available=corrected_available, gate=gate)
    warning = warning_line(segment.hazard_type, settings)
    if low_info is None:
        low_info = is_low_info(evidence, config.uncertainty_gate.VLM_LOW_INFO)
    if low_info:
        return SkipSubtitle(scene_line=low_info_scene_line(evidence, config), reason_line=reason,
                            warning_line=warning, source=source, low_info=True)
    if decision.origin(segment) == decision.Decision.LEARNED:
        try:
            line = normalize_line(evidence.scene.text if evidence.scene else "")
            limit = settings.scene_line_max_chars
            if len(line) > limit and not find_banned(line, settings.banned_phrases):
                # Keep complete leading sentences only. Never split decimals or cut a word.
                ends = re.finditer(r"""[.!?。！？]+["'”’」』)]*(?=\s|$)""", line)
                end = max((m.end() for m in ends if m.end() <= limit), default=0)
                line = line[:end]
            scene = check_line(line, limit, settings.banned_phrases, "scene_line")
        except SubtitleError:
            scene, low_info = low_info_scene_line(evidence, config), True
        return SkipSubtitle(scene_line=scene, reason_line=reason, warning_line=warning,
                            source=source, low_info=low_info)
    try:
        lines = await writer.write_lines(subtitle_context(evidence, settings))
    except VlmError as exc:
        raise SubtitleError(str(exc)) from exc
    return SkipSubtitle(
        scene_line=check_line(lines.scene_line, settings.scene_line_max_chars, settings.banned_phrases, "scene_line"),
        reason_line=reason, warning_line=warning, source=source, low_info=False,
    )


# --- 기존 경고 자막 ---------------------------------------------------------------------------------------------

def _measurements(record: SegmentRecord) -> list[dict]:
    if record.segment.source == "vendor":
        return list(record.segment.extra.get("measurements") or [])
    if record.evidence.measurement is not None:
        return [{"channel": "pattern", **record.evidence.measurement.model_dump()}]
    return []


def build_warning_result(media_id: str, metadata: MediaMetadata, model: str,
                         records: Sequence[SegmentRecord]) -> SubtitleResult:
    """탐지된 모든 구간으로 기존 경고 자막을 만든다. 같은 시간대 구간은 기존처럼 한 경고로 묶는다.

    설명은 묶음의 첫 유형(HAZARD_LABELS 순서)의 경고 템플릿이다. 구간 자막이 없거나(생성 실패) 정보 부족이어도
    같은 문구가 나간다: 경고는 장면 설명에 기대지 않는다. 자막 실패는 구간 기록의 errors에 남는다.
    """
    if any(record.media_id != media_id for record in records):
        raise SubtitleError("다른 영상의 구간이 섞여 있습니다.")
    groups: dict[tuple[int, int], list[SegmentRecord]] = defaultdict(list)
    for record in sorted(records, key=lambda r: HAZARD_LABELS.index(r.segment.hazard_type)):
        groups[(record.segment.start_ms, record.segment.end_ms)].append(record)
    events = []
    for index, hazard in enumerate(to_hazards([record.segment for record in records]), 1):
        group = groups[(hazard.start_ms, hazard.end_ms)]
        described = [record for record in group if record.subtitle is not None]
        chosen = next((record for record in described if not record.subtitle.low_info), None) or \
            next(iter(described), None)
        description = WARNING_TEMPLATES[group[0].segment.hazard_type]
        keyframes = (chosen or group[0]).evidence.keyframes_ms
        events.append(DescribedHazard(
            **hazard.model_dump(),
            measurements={record.segment.hazard_type: _measurements(record) for record in group},
            event_id=f"event-{index}", warning_start_ms=max(0, hazard.start_ms - 3000),
            representative_ms=keyframes[0] if keyframes else (hazard.start_ms + hazard.end_ms) // 2,
            description=clean_description(description),
        ))
    return SubtitleResult(media_id=media_id, model=model, duration_ms=metadata.duration_ms, metadata=metadata,
                          events=events, subtitles=build_cues(events))
