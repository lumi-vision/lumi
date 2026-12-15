"""엔진 유형 → 사용자에게 보이는 표시 유형(config/hazard_display.json 한 곳).

판정·측정·기준값·근거 연결은 엔진 유형 그대로 쓰고, 사용자에게 보이는 문장(챗봇 답, 출처 제목, 확인하기 어려운
항목)에서만 바꾼다. 예: 교집합 → "휘도 플래시 + 빠른 장면 전환", 정적·동적 공간 패턴 → "공간 패턴".
"""

import json
import os
from functools import lru_cache
from pathlib import Path

from shared.config import PROJECT_ROOT


def display_file():
    return Path(os.getenv("LUMI_HAZARD_DISPLAY_FILE") or PROJECT_ROOT / "config/hazard_display.json")


@lru_cache(maxsize=4)
def _load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def table(engine=None):
    """이 엔진 버전의 변환표 {엔진 유형: {"display": [...], "detail": "..."}}. 버전 항목이 기본값을 덮는다."""
    data = _load(str(display_file()))
    merged = dict(data["default"])
    merged.update(data.get("engines", {}).get(engine or "", {}))
    return merged


def display_types(types, engine=None):
    """나열용 표시 유형. 같은 표시 유형은 한 번만(예: 정적·동적 → 공간 패턴 하나)."""
    rules = table(engine)
    shown = []
    for name in types:
        for item in rules.get(name, {}).get("display", [name]):
            if item not in shown:
                shown.append(item)
    return shown


def explain_name(name, engine=None):
    """설명 문장 안의 이름. 묶인 유형은 원래 유형을 괄호로 구분한다(예: 공간 패턴(움직이는 무늬))."""
    rule = table(engine).get(name)
    base = " + ".join(display_types([name], engine))
    return f"{base}({rule['detail']})" if rule and rule.get("detail") else base


def grouped_types(display, engine=None):
    """표시 유형 하나가 묶는 엔진 유형(예: 공간 패턴 → 정적·동적 공간 패턴). 질문에서 묶음 이름을 풀 때 쓴다."""
    return [name for name, rule in table(engine).items() if rule.get("display") == [display]]


def user_text(text, engine=None):
    """사용자에게 보이는 문장 속 엔진 유형 이름을 표시 이름으로 바꾼다. 두 번 적용해도 같다."""
    if not isinstance(text, str):
        return text
    for name in sorted(table(engine), key=len, reverse=True):
        text = text.replace(name, explain_name(name, engine))
    return text


def shown_answer(answer, engine=None):
    """챗봇 답의 보이는 부분(text, 출처 제목, 확인하기 어려운 항목)만 바꾼다. topic·근거 경로 등 내부 값은 그대로."""
    if not isinstance(answer, dict):
        return answer
    shown = dict(answer)
    shown["text"] = user_text(answer.get("text"), engine)
    shown["sources"] = [{**s, "title": user_text(s.get("title"), engine)} if isinstance(s, dict) else s
                        for s in answer.get("sources") or []]
    shown["unavailable"] = [{**u, "item": user_text(u.get("item"), engine), "reason": user_text(u.get("reason"), engine)}
                            if isinstance(u, dict) else u for u in answer.get("unavailable") or []]
    return shown


def answer_engine(answer):
    """파이프라인 답의 엔진 이름(lumi-1.0 등). 없으면 None(기본 표)."""
    info = answer.get("pipeline") if isinstance(answer, dict) else None
    engine = info.get("engine") if isinstance(info, dict) else None
    if isinstance(engine, dict):
        return engine.get("name")
    engines = info.get("engines") if isinstance(info, dict) else None
    if isinstance(engines, list) and engines and isinstance(engines[0], dict):
        return engines[0].get("name")
    return None
