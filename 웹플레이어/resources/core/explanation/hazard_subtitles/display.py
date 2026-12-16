"""엔진 유형 → 사용자에게 보이는 표시 유형(config/hazard_display.json 한 곳).

판정·측정·기준값·근거 연결은 엔진 유형 그대로 쓰고, 사용자에게 보이는 문장(챗봇 답, 출처 제목, 확인하기 어려운
항목)에서만 바꾼다. 예: 교집합 → "휘도 플래시 + 빠른 장면 전환", 정적·동적 공간 패턴 → "공간 패턴".
"""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from core.engine.catalog import ENGINE_LABELS
from shared.config import PROJECT_ROOT


def display_file():
    return Path(os.getenv("LUMI_HAZARD_DISPLAY_FILE") or PROJECT_ROOT / "config/hazard_display.json")


@lru_cache(maxsize=4)
def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf8"))
    except (OSError, ValueError):
        if Path(path) == PROJECT_ROOT / "config/hazard_display.json":
            raise
        return _load(str(PROJECT_ROOT / "config/hazard_display.json"))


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
    """설명 문장 안의 이름. 세부 설명을 지정한 유형에만 괄호를 붙인다."""
    rule = table(engine).get(name)
    base = " + ".join(display_types([name], engine))
    return f"{base}({rule['detail']})" if rule and rule.get("detail") else base


def grouped_types(display, engine=None):
    """표시 유형 하나가 묶는 엔진 유형(예: 공간 패턴 → 정적·동적 공간 패턴). 질문에서 묶음 이름을 풀 때 쓴다."""
    return [name for name, rule in table(engine).items() if rule.get("display") == [display]]


# 기존 저장본과 외부 지식 서버의 문구도 같은 표시 규칙을 따른다.
_MODEL = re.compile(r"(?<![A-Za-z0-9_-])(?:루미\s*|LUMI\s*)?(R1|R2|DL)(?![A-Za-z0-9_-])", re.I)
_ENGINE = {"R1": "lumi-1.0", "R2": "lumi-r2", "DL": "lumi-1.1"}
_PATTERN = re.compile(r"(?:정적|동적)(?:\s*[·/]\s*(?:정적|동적))?\s*(?:공간\s*)?패턴|공간\s*패턴\s*\((?:정지한|움직이는) 무늬\)")
_BOUNDARY = re.compile(r"(?:휘도|적색)(?:\s*[·/]\s*(?:휘도|적색))?\s*연장")


def user_text(text, engine=None):
    """표시 문장만 변환한다. 모델 ID, 원본 판정과 근거 ID는 바꾸지 않는다."""
    if not isinstance(text, str):
        return text
    text = text.replace("루미 1.1 모델", "루미 DL").replace("루미 1.0 모델", "루미 R1")
    text = re.sub(r"루미\s*1\.1(?![\d.])", "루미 DL", text)
    text = re.sub(r"루미\s*1\.0(?![\d.])", "루미 R1", text)
    text = re.sub(r"(?:루미\s*)?R1\s*[·/]\s*(?=(?:R2|DL)\b)", "", text)
    text = _MODEL.sub(lambda m: ENGINE_LABELS.get(_ENGINE[m[1].upper()], "이전 모델"), text)
    text = text.replace("탐지 모델 모델", "탐지 모델")
    for old, new in (("모델는", "모델은"), ("모델가", "모델이"), ("모델를", "모델을"), ("모델와", "모델과")):
        text = text.replace("탐지 " + old, "탐지 " + new)
    if engine in ("lumi-1.1", "lumi-partial-1-1"):
        # Older knowledge servers may still describe the pre-segmentation pipeline.
        text = text.replace("검출된 프레임은 화면 전체를 감광합니다.", "반복 무늬 영역을 먼저 부분 보정하고, 재검사 결과에 따라 보정 범위를 넓힐 수 있습니다.")
        text = text.replace("점수가 기준에 이르면 그 프레임 전체가 감광 대상입니다.", "반복 무늬 영역을 먼저 부분 보정하고, 재검사 결과에 따라 보정 범위를 넓힐 수 있습니다.")
    text = _PATTERN.sub("공간 패턴", text)
    text = _BOUNDARY.sub("휘도/적색 경계", text)
    for name in sorted(table(engine), key=len, reverse=True):
        text = text.replace(name, explain_name(name, engine))
    text = re.sub(r"(공간 패턴|휘도/적색 경계)(?:\s*(?:과|와|및|,|·|/|\+)\s*\1)+", r"\1", text)
    for old, new in (("경계은", "경계는"), ("경계을", "경계를"), ("경계과", "경계와"), ("경계이 ", "경계가 ")):
        text = text.replace("휘도/적색 " + old, "휘도/적색 " + new)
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
