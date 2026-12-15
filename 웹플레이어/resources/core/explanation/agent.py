"""Phase 8 불확실 구간 보강 에이전트 (정책형).

설계 원칙 1·2·3을 지킨다.
- 게이트가 불확실로 표시한 구간에서만 돈다. 위험 판정과 게이트 사유는 바꾸지 않는다(그런 도구를 갖지 않는다).
- 도구 실행은 파이프라인과 같은 tools/ 함수를 쓰는 툴박스(orchestrator.PipelineToolbox)가 맡고,
  이 모듈은 "어떤 순서로 무엇을 시도할지"만 정한다. 순서는 pipeline.yaml의 agent.priorities(사유 코드별).
- 이미 있는 근거·해당 없는 도구는 예산을 쓰지 않고 건너뛴다. 실제로 시도한 도구만 agent.max_tool_calls를 쓴다.
- VLM_LOW_INFO는 보강 이미지로 받은 장면 설명이 정보 부족이 아니면 해결로 보고 남은 도구를 멈춘다.
  나머지 사유(점수·시계열·설명 불일치·OOD·NEAR_CRITERIA)는 판정 쪽 불확실이라 해결 개념이 없고 부족한 근거만 채운다.
  NEAR_CRITERIA 구간의 보강 자막도 게이트 기록(gate.criteria)으로 기준에 가깝다는 사실을 그대로 밝힌다.
- 정보가 부족한 채로 예산을 다 쓰면 정보 부족 자막으로 마무리한다. 자막 생성이 실패하면 파이프라인 자막을 그대로 둔다.
- 성공한 도구가 하나도 없으면(모두 건너뜀·실패) 자막을 다시 쓰지 않는다. 이때 subtitle.source는 pipeline으로 남는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .config import PipelineConfig
from .contracts import (
    AdjacentScenes, AgentAction, AgentRun, SceneDescription, SegmentEvidence, SegmentRecord,
)
from .gate import scene_low_info
from .subtitles import SubtitleError, generate_subtitle
from .tools import EvidenceError
from .vlm.base import SceneDescriber, VlmError

LOW_INFO = "VLM_LOW_INFO"


@dataclass
class AgentState:
    """보강 중인 구간 상태. evidence는 비어 있던 measurement·gradcam만 채운다(파이프라인 근거를 덮어쓰지 않음)."""

    record: SegmentRecord
    evidence: SegmentEvidence
    scene: SceneDescription | None = None
    adjacent: AdjacentScenes | None = None
    transcript: str | None = None


class AgentToolbox(Protocol):
    def check(self, tool: str, state: AgentState) -> str | None:
        """건너뛸 사유(예산을 쓰지 않음). 실행할 수 있으면 None."""

    async def run(self, tool: str, state: AgentState) -> str:
        """도구를 실행해 state를 갱신하고 결과 요약을 돌려준다. 실패는 EvidenceError."""


class AgentError(ValueError):
    pass


class SegmentAgent:
    def __init__(self, config: PipelineConfig, toolbox: AgentToolbox, writer: SceneDescriber | None) -> None:
        self.config, self.toolbox, self.writer = config, toolbox, writer

    def _resolved(self, state: AgentState) -> bool:
        return state.scene is not None and not scene_low_info(state.scene, self.config.uncertainty_gate.VLM_LOW_INFO)

    async def reinforce(self, record: SegmentRecord) -> SegmentRecord:
        if not record.gate.uncertain:
            raise AgentError("게이트가 불확실로 표시한 구간만 보강합니다.")
        settings = self.config.agent
        state = AgentState(record=record, evidence=record.evidence.model_copy(deep=True))
        actions: list[AgentAction] = []
        tried: set[str] = set()
        calls, exhausted = 0, False
        reasons = list(record.gate.reasons)
        for reason in reasons:
            if exhausted:
                break
            for tool in settings.priorities.get(reason, []):
                if reason == LOW_INFO and self._resolved(state):
                    break
                if tool in tried:
                    continue
                skip = self.toolbox.check(tool, state)
                if skip is not None:
                    tried.add(tool)          # 같은 도구를 다른 사유로 다시 건너뛴 기록은 남기지 않는다
                    actions.append(AgentAction(reason=reason, tool=tool, status="skipped", detail=skip))
                    continue
                if calls >= settings.max_tool_calls:
                    exhausted = True
                    break
                calls += 1
                tried.add(tool)
                try:
                    detail = await self.toolbox.run(tool, state)
                except EvidenceError as exc:
                    actions.append(AgentAction(reason=reason, tool=tool, status="failed", detail=str(exc)))
                    continue
                actions.append(AgentAction(reason=reason, tool=tool, status="ok", detail=detail))
        resolved = [LOW_INFO] if LOW_INFO in reasons and self._resolved(state) else []
        gathered = any(action.status == "ok" for action in actions)
        if gathered:
            subtitle, error = await self._subtitle(record, state, reasons, resolved)
        else:
            # 새로 얻은 근거가 없으면 같은 근거로 자막을 다시 쓸 이유가 없다(파이프라인 자막·실패 기록 유지).
            subtitle, error = record.subtitle, None
        run = AgentRun(actions=actions, tool_calls=calls, budget=settings.max_tool_calls, exhausted=exhausted,
                       resolved=resolved, scene=state.scene, adjacent=state.adjacent, transcript=state.transcript,
                       pipeline_subtitle=record.subtitle, error=error)
        filled = {step for step in ("measurement", "gradcam") if getattr(state.evidence, step) is not None}
        errors = {step: message for step, message in record.errors.items() if step not in filled}
        if gathered and error is None:
            errors.pop("subtitle", None)
        payload = record.model_dump(by_alias=True)
        payload.update(evidence=state.evidence.model_dump(by_alias=True),
                       subtitle=None if subtitle is None else subtitle.model_dump(),
                       errors=errors, agent=run.model_dump(by_alias=True))
        return SegmentRecord.model_validate(payload)

    async def _subtitle(self, record: SegmentRecord, state: AgentState, reasons: list[str],
                        resolved: list[str]):
        """보강한 근거로 자막을 다시 쓴다(source=agent). 실패하면 파이프라인 자막을 두고 사유를 돌려준다."""
        evidence = state.evidence
        writing = evidence.model_copy(update={
            "scene": state.scene if resolved else evidence.scene,
            "adjacent": state.adjacent or evidence.adjacent,
            "transcript": state.transcript or evidence.transcript,
        })
        # VLM_LOW_INFO 구간은 보강으로 해결됐을 때만 일반 자막, 아니면 정보 부족 자막. 그 밖은 기존 규칙.
        low_info = (LOW_INFO not in resolved) if LOW_INFO in reasons else None
        if self.writer is None and low_info is not True:
            return record.subtitle, "장면 설명 모델이 설정되지 않아 보강 자막을 만들 수 없습니다."
        try:
            subtitle = await generate_subtitle(record.segment, writing, self.writer, self.config,
                                               low_info=low_info, source="agent", gate=record.gate)
        except (SubtitleError, VlmError) as exc:
            return record.subtitle, str(exc)
        return subtitle, None
