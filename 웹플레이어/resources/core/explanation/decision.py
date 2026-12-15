"""Explanation-only provenance. RegNetY shares the vendor transport with rule detections."""

from enum import StrEnum

from core.engine.catalog import list_models

from .tools.measure import REVISION, VENDOR_ENGINE


class Decision(StrEnum):
    RULE = "rule"
    LEARNED = "learned"
    UNKNOWN = "unknown"


def origin(segment) -> Decision:
    if segment.source == "vendor":
        if (segment.model.name == "lumi-1.1" and segment.hazard_type == "정적 공간 패턴"
                and segment.extra.get("pattern_model") == "regnet_y_1_6gf_b2_trunc"
                and "frame_measurements" not in segment.extra):
            return Decision.LEARNED
        # Archived 1.1 used separate rule-based static/dynamic labels.
        # Never reinterpret an unknown model tag as that legacy detector.
        if (segment.model.name == "lumi-1.1"
                and segment.hazard_type in ("정적 공간 패턴", "동적 공간 패턴")
                and "pattern_model" not in segment.extra):
            return Decision.RULE
        if any(segment.model.name == model.engine and segment.hazard_type in model.hazard_types
               for model in list_models()):
            return Decision.RULE
        if segment.model.name == VENDOR_ENGINE and segment.model.version == REVISION:
            return Decision.RULE
    return Decision.UNKNOWN
