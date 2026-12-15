"""불확실 게이트: 규칙으로 사유 코드를 붙인다(설계 원칙 3·4).

게이트는 위험 판정을 바꾸지 않는다. 구간·근거를 읽기만 하고, 결과(GateDecision)는 사유 코드 기록과
Phase 8 에이전트 라우팅에만 쓴다. 임계값은 pipeline.yaml의 uncertainty_gate에서 읽고,
enabled 목록에 있는 트리거만 실행한다(트리거 이름 = 사유 코드).

- SCORE_MARGIN: 점수가 있는 구간에서 |score - threshold| <= margin. 규칙 엔진(vendor) 구간은 점수가 없어 대상이 아니다.
- VLM_LOW_INFO: 다음 중 하나라도 해당하면 켠다.
  장면 설명이 없음(VLM 실패·미수집) / VLM이 low_info라고 답함 / 설명에 정보 부족 표현(keywords)이 있음 /
  선택된 키프레임의 평균 포화 비율 >= luma_saturated_ratio.
- TEMPORAL_FLIP: 구간 프레임 확률 시계열(model_extra.frame_probs.values)이 threshold를 넘나든 횟수 >= min_crossings.
  넘음 기준은 구간 집계와 같다(값 >= threshold). 시계열이 없는 구간(vendor)은 대상이 아니다.
- EXPLANATION_MISMATCH: Grad-CAM 영역과 정적 패턴 측정이 서로 맞지 않음.
  vendor 측정에는 무늬의 위치가 없고 면적 비율만 있으므로, 위치 대신 "가장 많이 겹칠 때의 IoU"
  (작은 쪽이 큰 쪽 안에 완전히 들어간 경우 = min(면적) / max(면적))를 키프레임마다 구해 중앙값을 쓴다.
  이 값 < min_bbox_overlap이면 켠다. 측정이 무늬를 찾지 못했으면(pairs 0) 겹침은 0이다.
  Grad-CAM이나 측정이 없는 구간은 대상이 아니다.
- OOD: 구간 클래스 평균 확률(model_extra.class_means)의 정규화 엔트로피 >= 기준 분포의 percentile 분위수.
  기준 분포는 Phase 7에서 학습에 쓰지 않은 영상으로 만든다. OOD를 켰는데 기준 분포가 없으면 시작할 때 멈춘다.
- NEAR_CRITERIA(M5, docs/spec 08 §1.1): 규칙 엔진이 판정한 대상 유형(types) 구간에서, 판정한 엔진 버전의
  프레임 측정(detections.measurements → model_extra.frame_measurements)의 구간 중앙값이 같은 버전 기준값
  (detections.criteria → model_extra.criteria) 근처면 켠다. 비교하는 측정·기준값 이름은 contracts.NEAR_CRITERIA_MEASURES.
  근처: 기준값의 ±relative_margin 안. 정수 측정(명암 쌍)은 기준값 이상 기준값 + 1 이하(명세 예: 6 → 6~7).
  같은 버전 측정이 없거나(다른 엔진 측정뿐이면 not_comparable) 기준값이 없으면 판단하지 않고 그 상태만 남긴다.
  판정은 그대로다. 비교 기록(GateDecision.criteria)은 자막·답변이 "기준에 가깝다"고 밝힐 때만 쓴다.
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean, median
from typing import Callable

import numpy as np

from .config import NearCriteriaConfig, PipelineConfig, VlmLowInfoConfig
from .contracts import (
    INTEGER_MEASURES, NEAR_CRITERIA_MEASURES, REASON_CODES, CriteriaCheck, CriteriaComparison, DetectedSegment,
    GateDecision, SceneDescription, SegmentEvidence,
)
from .tools.measure import same_engine

# 부동소수 비교 오차(예: 0.8 - 0.7 = 0.10000000000000009). 판정 임계값이 아니라 계산 오차 보정용이다.
FLOAT_TOLERANCE = 1e-9


class GateError(ValueError):
    pass


# --- 트리거가 쓰는 신호 (임계값 없이 계산. Phase 7 캘리브레이션 내보내기에서도 쓴다) ----------------------

def score_distance(segment: DetectedSegment) -> float | None:
    if segment.score is None or segment.threshold is None:
        return None
    return abs(segment.score - segment.threshold)


def mean_saturated_ratio(evidence: SegmentEvidence) -> float | None:
    if not evidence.keyframe_quality:
        return None
    return fmean(quality.saturated_ratio for quality in evidence.keyframe_quality)


def low_info_keyword(text: str, keywords: Sequence[str]) -> str | None:
    normalized = unicodedata.normalize("NFC", text).casefold()
    return next((keyword for keyword in keywords
                 if unicodedata.normalize("NFC", keyword).casefold() in normalized), None)


def _numbers(values: object, label: str) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise GateError(f"{label} 형식이 올바르지 않습니다.")
    numbers = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise GateError(f"{label}에 숫자가 아닌 값이 있습니다.")
        numbers.append(float(value))
    return numbers


def threshold_crossings(segment: DetectedSegment) -> int | None:
    frame_probs = segment.extra.get("frame_probs")
    if frame_probs is None or segment.threshold is None:
        return None
    if not isinstance(frame_probs, dict) or "values" not in frame_probs:
        raise GateError("model_extra.frame_probs 형식이 올바르지 않습니다.")
    values = _numbers(frame_probs["values"], "model_extra.frame_probs.values")
    above = [value >= segment.threshold for value in values]
    return sum(before != after for before, after in zip(above, above[1:]))


def explanation_overlap(evidence: SegmentEvidence) -> float | None:
    if not evidence.gradcam or evidence.measurement is None:
        return None
    measurement = evidence.measurement
    pattern = measurement.area_pct / 100 if measurement.pairs > 0 else 0.0
    if pattern <= 0:
        return 0.0
    bounds = []
    for region in evidence.gradcam:
        box = region.bbox[2] * region.bbox[3]
        bounds.append(min(box, pattern) / max(box, pattern))
    return median(bounds)


def ood_score(segment: DetectedSegment) -> float | None:
    class_means = segment.extra.get("class_means")
    if class_means is None:
        return None
    if not isinstance(class_means, dict) or len(class_means) < 2:
        raise GateError("model_extra.class_means 형식이 올바르지 않습니다.")
    values = _numbers(list(class_means.values()), "model_extra.class_means")
    total = sum(values)
    if any(value < 0 for value in values) or total <= 0:
        raise GateError("model_extra.class_means는 0 이상인 확률이어야 합니다.")
    entropy = -sum(p * math.log(p) for p in (value / total for value in values) if p > 0)
    return entropy / math.log(len(values))


def _median_or_none(values: object, label: str) -> float | None:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise GateError(f"{label} 형식이 올바르지 않습니다.")
    present = _numbers([value for value in values if value is not None], label)
    return median(present) if present else None


def is_near(measure: str, value: float, threshold: float, settings: NearCriteriaConfig) -> bool:
    if measure in INTEGER_MEASURES:
        return threshold - FLOAT_TOLERANCE <= value <= threshold + 1 + FLOAT_TOLERANCE
    return abs(value - threshold) <= settings.relative_margin * abs(threshold) + FLOAT_TOLERANCE


def criteria_comparison(segment: DetectedSegment, evidence: SegmentEvidence,
                        settings: NearCriteriaConfig) -> CriteriaComparison | None:
    """NEAR_CRITERIA 비교 기록. 대상이 아니면(CNN 구간, types 밖 유형) None.

    같은 버전 측정·기준만 쓴다: 둘 다 detections로 받은 판정 엔진의 값(model_extra)이다. 그 측정이 없을 때
    다른 엔진으로 잰 측정(evidence.measurement)이 있어도 기준과 비교하지 않고 not_comparable로 남긴다.
    """
    measures = NEAR_CRITERIA_MEASURES.get(segment.hazard_type)
    if segment.source != "vendor" or measures is None or segment.hazard_type not in settings.types:
        return None
    frames = segment.extra.get("frame_measurements")
    criteria = segment.extra.get("criteria")
    if criteria is not None and not isinstance(criteria, dict):
        raise GateError("model_extra.criteria 형식이 올바르지 않습니다.")
    if frames is None:
        other = evidence.measurement is not None and not same_engine(segment, evidence.measurement)
        return CriteriaComparison(status="not_comparable" if other else
                                  "no_criteria" if not criteria else "no_measurement")
    if not isinstance(frames, dict):
        raise GateError("model_extra.frame_measurements 형식이 올바르지 않습니다.")
    checks, measured = [], False
    for measure, name in measures:
        value = _median_or_none(frames.get(measure, []), f"model_extra.frame_measurements.{measure}")
        measured = measured or value is not None
        if value is None or not criteria or name not in criteria:
            continue
        threshold = _numbers([criteria[name]], f"model_extra.criteria.{name}")[0]
        checks.append(CriteriaCheck(measure=measure, criterion=name, value=value, threshold=threshold,
                                    near=is_near(measure, value, threshold, settings)))
    if checks:
        return CriteriaComparison(status="compared", checks=checks)
    return CriteriaComparison(status="no_criteria" if measured else "no_measurement")


def load_ood_reference(path: str | Path) -> list[float]:
    """calibration.suggest_thresholds --ood-reference로 만든 JSON에서 기준 분포(정규화 엔트로피)를 읽는다."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GateError(f"OOD 기준 분포 파일을 읽을 수 없습니다: {path}") from exc
    values = payload.get("values") if isinstance(payload, dict) else None
    reference = _numbers(values, "OOD 기준 분포") if values is not None else []
    if not reference or any(not 0 <= value <= 1 for value in reference):
        raise GateError("OOD 기준 분포는 0~1 사이 정규화 엔트로피 목록(values)이어야 합니다.")
    return reference


# --- 트리거 ---------------------------------------------------------------------------------------------

def _score_margin(gate: UncertaintyGate, segment: DetectedSegment, evidence: SegmentEvidence) -> bool:
    distance = score_distance(segment)
    return distance is not None and distance <= gate.settings.SCORE_MARGIN.margin + FLOAT_TOLERANCE


def is_saturated(evidence: SegmentEvidence, settings: VlmLowInfoConfig) -> bool:
    saturation = mean_saturated_ratio(evidence)
    return saturation is not None and saturation >= settings.luma_saturated_ratio - FLOAT_TOLERANCE


def scene_low_info(scene: SceneDescription | None, settings: VlmLowInfoConfig) -> bool:
    """장면 설명 자체가 정보 부족인지(없음·low_info·키워드). 키프레임 포화는 is_saturated가 따로 본다."""
    return scene is None or scene.low_info or low_info_keyword(scene.text, settings.keywords) is not None


def is_low_info(evidence: SegmentEvidence, settings: VlmLowInfoConfig) -> bool:
    """VLM_LOW_INFO 조건. 자막 생성도 이 함수로 정보 부족 경로를 고른다(트리거가 꺼져 있어도 지어내지 않도록)."""
    return scene_low_info(evidence.scene, settings) or is_saturated(evidence, settings)


def _vlm_low_info(gate: UncertaintyGate, segment: DetectedSegment, evidence: SegmentEvidence) -> bool:
    return is_low_info(evidence, gate.settings.VLM_LOW_INFO)


def _temporal_flip(gate: UncertaintyGate, segment: DetectedSegment, evidence: SegmentEvidence) -> bool:
    crossings = threshold_crossings(segment)
    return crossings is not None and crossings >= gate.settings.TEMPORAL_FLIP.min_crossings


def _explanation_mismatch(gate: UncertaintyGate, segment: DetectedSegment, evidence: SegmentEvidence) -> bool:
    overlap = explanation_overlap(evidence)
    return overlap is not None and overlap < gate.settings.EXPLANATION_MISMATCH.min_bbox_overlap - FLOAT_TOLERANCE


def _ood(gate: UncertaintyGate, segment: DetectedSegment, evidence: SegmentEvidence) -> bool:
    score = ood_score(segment)
    return score is not None and score >= gate.ood_cutoff - FLOAT_TOLERANCE


def _near_criteria(gate: UncertaintyGate, segment: DetectedSegment, evidence: SegmentEvidence) -> bool:
    comparison = criteria_comparison(segment, evidence, gate.settings.NEAR_CRITERIA)
    return comparison is not None and bool(comparison.near_checks())


Trigger = Callable[["UncertaintyGate", DetectedSegment, SegmentEvidence], bool]
TRIGGERS: dict[str, Trigger] = {
    "SCORE_MARGIN": _score_margin,
    "VLM_LOW_INFO": _vlm_low_info,
    "TEMPORAL_FLIP": _temporal_flip,
    "EXPLANATION_MISMATCH": _explanation_mismatch,
    "OOD": _ood,
    "NEAR_CRITERIA": _near_criteria,
}


class UncertaintyGate:
    """설정(과 OOD 기준 분포)을 한 번 검사해 두고 구간마다 evaluate를 호출한다."""

    def __init__(self, config: PipelineConfig, *, ood_reference: Sequence[float] | None = None) -> None:
        if not config.config_hash:
            raise GateError("설정 해시가 없습니다. load_config로 읽은 설정을 쓰세요.")
        self.config = config
        self.settings = config.uncertainty_gate
        self.enabled = tuple(code for code in REASON_CODES if code in self.settings.enabled)
        self.ood_cutoff = math.nan
        if "OOD" in self.enabled:
            if ood_reference is None or len(ood_reference) == 0:
                raise GateError("OOD 트리거를 켜려면 캘리브레이션 기준 분포(ood_reference)가 필요합니다. "
                                "Phase 7에서 학습에 쓰지 않은 영상으로 만든 뒤 켜세요.")
            reference = _numbers(ood_reference, "ood_reference")
            if any(not 0 <= value <= 1 for value in reference):
                raise GateError("ood_reference는 0~1 사이 정규화 엔트로피여야 합니다.")
            self.ood_cutoff = float(np.percentile(reference, self.settings.OOD.percentile))

    def evaluate(self, segment: DetectedSegment, evidence: SegmentEvidence) -> GateDecision:
        reasons = [code for code in self.enabled if TRIGGERS[code](self, segment, evidence)]
        criteria = (criteria_comparison(segment, evidence, self.settings.NEAR_CRITERIA)
                    if "NEAR_CRITERIA" in self.enabled else None)
        return GateDecision(uncertain=bool(reasons), reasons=reasons, config_hash=self.config.config_hash,
                            criteria=criteria)
