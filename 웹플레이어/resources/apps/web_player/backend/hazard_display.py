"""Engine hazard type -> the name the viewer sees, from the root's config/hazard_display.json (the one table).

Judgments, measurements, saved results and the types sent to the root MCP server keep the engine's own names. Only
text shown to the viewer changes: 교집합 reads "휘도 플래시 + 빠른 장면 전환", 정적·동적 공간 패턴 read "공간 패턴".
The browser gets the same table through /api/config (web/hazard-display.js).
"""

from apps.web_player.backend.contracts import B2_ENGINE_NAMES
from core.explanation.hazard_subtitles import display


def table(model_id=None):
    return display.table(B2_ENGINE_NAMES.get(model_id))


def tables():
    """For /api/config: the table of each built-in LUMI engine, by model id."""
    return {model_id: table(model_id) for model_id in B2_ENGINE_NAMES}


def display_types(types, model_id=None):
    return display.display_types(types, B2_ENGINE_NAMES.get(model_id))


def explain_name(name, model_id=None):
    return display.explain_name(name, B2_ENGINE_NAMES.get(model_id))


def grouped_types(name, model_id=None):
    return display.grouped_types(name, B2_ENGINE_NAMES.get(model_id))


def user_text(text, model_id=None):
    return display.user_text(text, B2_ENGINE_NAMES.get(model_id))
