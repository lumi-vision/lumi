"""Lookup keys from the approved O07 risk-reason and reference mappings."""

STATIC_PATTERN = "정적 공간 패턴"
VISUAL_FEATURE_IDS = ("repetition", "pattern_spacing", "luminance_contrast", "pattern_orientation_shape")
RISK_REASONS = {
    "repetition": "RR-O07-1",
    "pattern_spacing": "RR-O07-2",
    "spatial_frequency": "RR-O07-2",
    "luminance_contrast": "RR-O07-3",
    "pattern_orientation_shape": "RR-O07-4",
    "pattern_area": "RR-O07-5",
    "exposure_duration": "RR-O07-6",
}
METRIC_IDS = {"pattern_area": "pattern_area", "spatial_frequency": "pattern_cpd"}


def normalize_visual_feature_ids(ids):
    if not isinstance(ids, (tuple, list)):
        return None
    if not ids:
        return ()
    allowed = tuple(dict.fromkeys(key for key in ids if isinstance(key, str) and key in VISUAL_FEATURE_IDS))
    return allowed if "repetition" in allowed else None


def select_features(hazard_type, feature_ids):
    if hazard_type != STATIC_PATTERN:
        return ()
    return tuple(dict.fromkeys(key for key in feature_ids if key in RISK_REASONS))
