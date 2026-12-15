"""Engine hazard type -> the name the viewer sees, from the root's config/hazard_display.json (the one table).

Judgments, measurements, saved results and the types sent to the root MCP server keep the engine's own names. Only
text shown to the viewer changes: 교집합 reads "휘도 플래시 + 빠른 장면 전환", 정적·동적 공간 패턴 read "공간 패턴".
The browser gets the same table through /api/config (web/hazard-display.js).
"""

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

from apps.web_player.backend.contracts import B2_ENGINE_NAMES
from shared.paths import CONFIG_DIR

logger = logging.getLogger(__name__)
DEFAULT_FILE = CONFIG_DIR / "hazard_display.json"


def display_file():
    return Path(os.getenv("LUMI_HAZARD_DISPLAY_FILE") or DEFAULT_FILE)


@lru_cache(maxsize=4)
def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf8"))
    except (OSError, ValueError):
        # Without the table every type keeps its engine name: nothing is hidden or merged by guesswork.
        logger.warning("hazard display table unavailable: %s", path)
        return {"default": {}, "engines": {}}


def table(model_id=None):
    data = _load(str(display_file()))
    merged = dict(data.get("default", {}))
    merged.update(data.get("engines", {}).get(B2_ENGINE_NAMES.get(model_id, ""), {}))
    return merged


def tables():
    """For /api/config: the table of each built-in LUMI engine, by model id."""
    return {model_id: table(model_id) for model_id in B2_ENGINE_NAMES}


def display_types(types, model_id=None):
    rules = table(model_id)
    shown = []
    for name in types:
        for item in rules.get(name, {}).get("display", [name]):
            if item not in shown:
                shown.append(item)
    return shown


def explain_name(name, model_id=None):
    rule = table(model_id).get(name)
    base = " + ".join(display_types([name], model_id))
    return f"{base}({rule['detail']})" if rule and rule.get("detail") else base


def grouped_types(display, model_id=None):
    """Engine types one shown name stands for, e.g. 공간 패턴 -> 정적·동적 공간 패턴."""
    return [name for name, rule in table(model_id).items() if rule.get("display") == [display]]


def user_text(text, model_id=None):
    if not isinstance(text, str):
        return text
    for name in sorted(table(model_id), key=len, reverse=True):
        text = text.replace(name, explain_name(name, model_id))
    return text
