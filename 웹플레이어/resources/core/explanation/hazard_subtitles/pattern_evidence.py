"""Collect scene observations and approved literature for future answer assembly."""

import asyncio

from knowledge.graph.features import STATIC_PATTERN, VISUAL_FEATURE_IDS
from knowledge.graph.graph import KGBackendError, KGDataError, KGQueryError, load_knowledge_graph
from knowledge.rag.pdf_rag import retrieve_feature_passages

from ..tools.pattern_observation import MeasurementStatus, PatternObservation, SceneRange
from ..tools.scene import SceneObservation
from ..contracts import PatternMeasurement


def measured_features(measurement: PatternObservation | None) -> tuple[str, ...]:
    if measurement is None or measurement.status != MeasurementStatus.VALID:
        return ()
    keys = {"pattern_pairs": "repetition", "pattern_cpd": "spatial_frequency", "pattern_area": "pattern_area"}
    return tuple(key for metric, key in keys.items()
                 if metric in measurement.metrics and measurement.metrics[metric].status == MeasurementStatus.VALID)


async def collect_pattern_evidence(scene: SceneRange, hazard_type: str, question: str, *,
                                   measurement: PatternObservation | None = None,
                                   observation: SceneObservation | None = None,
                                   recorded_measurement: PatternMeasurement | None = None, directory=None):
    """Accept only evidence with the decision's identity and time range. The caller owns decision routing."""
    if hazard_type != STATIC_PATTERN:
        return {"status": "unsupported", "literature": []}
    unavailable = []
    if measurement is not None and measurement.scene != scene:
        measurement = None
        unavailable.append("measurement_scope_mismatch")
    if observation is not None and (observation.scene != scene or not observation.frames_ms or
                                    any(not scene.start_ms <= ms < scene.end_ms for ms in observation.frames_ms)):
        observation = None
        unavailable.append("observation_scope_mismatch")
    confirmed = None if observation is None or observation.output.low_info else observation.output.confirmed_feature_ids
    visual = tuple(key for key in (confirmed or ()) if key in VISUAL_FEATURE_IDS)
    measured = measured_features(measurement)
    if measurement is None and recorded_measurement is not None and recorded_measurement.pairs > 0:
        # The caller read this legacy summary from the same segment. Zero cpd may be a sentinel.
        measured = ("repetition",)
        if recorded_measurement.cpd > 0:
            measured += ("spatial_frequency",)
        if recorded_measurement.area_pct > 0:
            measured += ("pattern_area",)
    features = tuple(dict.fromkeys((*measured, *visual)))
    result = {"status": "no_features", "measurement": measurement, "observation": observation,
              "measurement_features": measured, "confirmed_feature_ids": confirmed,
              "literature": [], "pdf": None, "unavailable": unavailable}
    if not features:
        return result
    try:
        repository = load_knowledge_graph()
        literature = await asyncio.to_thread(repository.feature_evidence, hazard_type, features)
    except (KGDataError, KGQueryError):
        return {**result, "status": "knowledge_missing"}
    except KGBackendError:
        return {**result, "status": "knowledge_unavailable"}
    pdf = None if directory is None else await asyncio.to_thread(retrieve_feature_passages, directory, question, literature)
    return {**result, "status": "ok", "literature": literature, "pdf": pdf}
