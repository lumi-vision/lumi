"""Answer hazard questions from scene records and graph evidence, with one optional follow-up lookup."""

import asyncio
import logging
import re
import unicodedata

from knowledge.graph import wording
from core.engine.catalog import ENGINE_LABELS, list_models, mentions_other_engine
from knowledge.graph.graph import RULE_ID, KGBackendError, KGDataError, internal_kinds, load_knowledge_graph

from . import pattern_context, risk_guidance
from .display import display_types, grouped_types, table
from knowledge.graph.hazard_knowledge import load_graph
from knowledge.rag.pdf_rag import index_directory, retrieve
from knowledge.graph.research_graph import load_research_graph
from . import grounding
from .gemini import CaptionError
from .rag_generator import RagGenerationError


ALIASES = {
    "휘도 플래시": ("휘도플래시", "밝기점멸", "밝기깜빡"),
    "교집합": ("교집합",),
    "빠른 장면 전환": ("장면전환", "화면전환", "빠른컷"),
    "적색 플래시": ("적색플래시", "적색점멸", "빨간깜빡", "빨간색플래시"),
    "휘도 연장": ("휘도연장", "밝기연장", "휘도경계"),
    "적색 연장": ("적색연장", "적색경계"),
    "공간 패턴": ("딥러닝패턴", "신경망패턴"),
    "정적 공간 패턴": ("정적공간패턴", "공간무늬", "줄무늬", "정적패턴"),
    "동적 공간 패턴": ("동적공간패턴", "동적패턴", "움직이는패턴", "움직이는무늬"),
}
DEFAULT_SOURCE = {"O01": "ITU-1", "O02": "ITU-7", "O03": "ITU-7", "O04": "W3C-1",
                  "O05": "IRIS-1", "O06": "IRIS-1", "O07": "ITU-4", "O08": "ITU-4", "O09": "ITU-4"}
ANSWER_SECONDS = 55  # 답변 생성 한도. 플레이어·웹은 MCP 요청 전체에 120초를 준다(M8).
# 안전 여부를 묻는 질문(M8). "안전 간격" 같은 기술 용어는 걸리지 않게 "안전해/하/한/성"만 본다.
SAFETY_QUESTION = re.compile(r"안전(?:해|하|한|성)|괜찮|봐도|볼\s*수\s*있|시청해도|시청할\s*수|위험하지\s*않|"
                             r"위험이?\s*없|문제\s*없|무해|안심")
SAFETY_NOTE = ("LUMI는 검사한 위험 유형의 기준에 맞는 구간만 표시해요. 위험이 검출되지 않았다고 해서 안전이 "
               "보장되지는 않으며, LUMI는 영상이 안전한지 판단하지 않아요.")
# 생성 답변의 "검출 없음" 단정(2026-12-08 리허설). "검출 없음"은 실제 구간 기록이 0개일 때만 기록 그대로 말한다
# (answer_pipeline_video_question, 생성 모델을 부르지 않음). 그 밖의 생성 답변이 말하면 쓰지 않고 근거로만 정리한다.
_NONE = r"(?:이|가|은|는)?\s*(?:하나도\s*|전혀\s*|아무것도\s*)?없"
ABSENCE = (r"(?:(?:검출|관측|탐지|감지|발견)되지\s*않"
           rf"|(?:검출|관측|탐지|감지|발견)된\s*(?:것|게|위험|구간|유형|장면)?\s*{_NONE}"
           rf"|위험\s*(?:요소|장면|구간|유형|한\s*(?:장면|구간|부분))?\s*{_NONE}"
           r"|문제\s*(?:가|는)?\s*없|괜찮)")
ABSENCE_CLAIM = re.compile(ABSENCE)
# 단서 예외는 답이 쓰는 결과의 구간이 0개일 때(유형 설명 포함)만 둔다. 구간이 1개 이상이면 같은 문장에 단서가
# 있어도 부재 표현 자체를 쓰지 않는다(2026-12-08). 0개일 때 통과하는 것: 같은 문장에 안전 보증이 아니라는 단서가
# 있는 문장(예: "검출되지 않았다고 해서 안전이 보장되지는 않아요"), 조건·일반 문장("괜찮은지 판단하지 않아요").
ABSENCE_CAVEAT = re.compile(r"보장되지(?:는|도)?\s*않|보장하지(?:는)?\s*않|보장(?:되는|하는)\s*(?:것은|건)\s*아니|"
                            r"뜻(?:은|이)\s*아니|의미(?:하지\s*않|는\s*아니)|(?:다|라)고\s*해서|더라도|검사하지\s*않")
GENERIC_ABSENCE = re.compile(ABSENCE + r"(?:았|었)?(?:다고|더라도|어도|다는\s*(?:뜻|의미|것(?:은|만으로))"
                                       r"|은지|는지|은\s*것(?:은|이|만으로))")
ABSENCE_REJECTED = "생성된 답변이 구간 기록으로 확인되지 않은 '검출 없음'을 말해 쓰지 않았습니다."
NATIVE_COUNTS = {1: "한", 2: "두", 3: "세", 4: "네", 5: "다섯", 6: "여섯", 7: "일곱", 8: "여덟", 9: "아홉", 10: "열"}
# K-4 보완(2026-12-10): 버전 비교·출처·기준 질문에는 지식그래프에서 만든 확정 문장(fixed)을 답 앞에 그대로 붙인다.
# 생성 모델은 그 뒤의 보충 설명만 쓰고, 확정 문장을 고치거나 빠뜨릴 수 없다.
# 엔진 버전 번호(이전 엔진의 "1.0"). 단위가 붙은 수(0.5초, 1.0 Hz)는 버전이 아니다.
VERSION_NUMBER = re.compile(r"(?i)(?<![a-z\d.])(r[12]|dl|\d+\.\d+)(?![a-z\d.])(?!\s*(?:초|s\b|ms|%|배|Hz|cd|cpd|°|프레임|쌍|개|번|회))")
COMPARE_WORDS = re.compile(r"달라|다르|다른\s*(?:점|게|건)|차이|비교|바뀌|바뀐|변경|변했|추가|새로\s*(?:생|들어|나온|추가)|"
                           r"업데이트")
SOURCE_QUESTION = re.compile(r"출처|문헌|논문|레퍼런스|참고\s*(?:자료|문헌)|근거\s*(?:자료|문헌|논문|카드)|"
                             r"어디(?:서|에서)\s*(?:나온|나왔|온|왔|가져|따온|따왔)")
CRITERIA_QUESTION = re.compile(r"기준|조건|임계|문턱|수치")
# 유형이 왜 위험한지 묻는 질문(백로그 18). 지식그래프의 위험 이유(사용자가 원문으로 확인해 등록한 것)로만 답하고
# 생성 모델은 쓰지 않는다. "왜 위험으로 검출됐나요"처럼 검출·판정 이유를 묻는 질문은 기준·측정값으로 답한다.
RISK_REASON_QUESTION = re.compile(r"왜\s*(?:그렇게\s*|이렇게\s*|더\s*)?(?:위험|해로|발작을?\s*일으)|"
                                  r"위험한\s*(?:이유|까닭|원리|원인)|위험\s*(?:이유|원리|원인)|어째서\s*위험|"
                                  r"(?:무엇|뭐)\s*때문에\s*위험")
DETECTION_WORDS = re.compile(r"검출|판정|탐지|감지|잡혔|잡힌|잡아|잡는|표시|걸렸|걸린|경고")
NO_RISK_REASON = "아직 등록된 근거가 없어요."
RISK_REASON_NOTE = ("위험 이유는 원문을 확인해 등록한 근거 카드로만 답해요. LUMI가 이 유형을 표시하는 기준은 "
                    "'기준이 뭐야?'로 물어볼 수 있어요.")
# "이 기준"처럼 가리키는 대상이 질문 안에 없는 말. 조사 "이"(값이 기준…)와 헷갈리지 않게 앞이 비어 있을 때만 본다.
DEICTIC = re.compile(r"(?:^|(?<=\s))(?:이|그|저|해당)\s*(?:기준|유형|규칙|값|수치|조건|출처|근거)")
VERSION_DENIAL = re.compile(r"(?:차이|달라진\s*(?:점|것|게)|다른\s*(?:점|것|게)|바뀐\s*(?:점|것|게))\s*(?:이|가|은|는)?\s*"
                            r"(?:전혀\s*|하나도\s*|특별히\s*|별로\s*)?없")
VERSION_SOURCE = "version-compare"   # 버전 비교 근거의 키(참고 자료 목록에 "버전 비교"로 보인다)
VERSION_REJECTED = "생성된 답변이 지식그래프 버전 비교와 어긋나(차이가 없다고 말해) 쓰지 않았습니다."
INTERNAL_REJECTED = "생성된 답변에 내부 변수나 규칙 ID가 있어 쓰지 않았습니다."
ROLE_REJECTED = "생성된 답변이 참고·대조 자료를 기준의 근거처럼 말해 쓰지 않았습니다."
NO_LINK_TAG = "기준값과 직접 연결 없음"
VALUE_REJECTED = "생성된 보충 설명이 확정 문장의 기준값을 다시 써서 쓰지 않았습니다."
# 기준값·비교 방향은 확정 문장에만 둔다(2026-12-10 앱 확인: 보충 설명이 1.1 움직이는 무늬의 조건 관계를 틀리게 풀어 씀).
# 확정 문장이 있는 답에서 생성된 보충 설명의 문장에 기준값이 있으면 그 문장을 뺀다. 버전 번호(딥러닝 기반 탐지 모델)·카드 ID(ITU-4)는
# 값이 아니다. 단위가 붙은 수, 비교 말이 붙은 수, 0.xx 같은 소수, 분수(1/17)를 기준값으로 본다.
CRITERION_VALUE = re.compile(r"(?<![\w.\-])(?:\d+(?:\.\d+)?\s*(?:%|퍼센트|Hz|헤르츠|cd|cpd|°|쌍|초|ms|s\b|프레임|회|번|배)"
                             r"|\d+(?:\.\d+)?\s*(?:초과|이상|미만|이하)|0\.\d+|\d+\s*/\s*\d+)")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
logger = logging.getLogger("lumi.chat")


def absence_claim(text, segments=0):
    """답이 이 영상에 위험이 없다고(검출되지 않았다고) 말하면 True. segments: 답이 쓰는 결과의 구간 수."""
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        if not segments:
            if ABSENCE_CAVEAT.search(sentence):
                continue
            sentence = GENERIC_ABSENCE.sub(" ", sentence)
        if ABSENCE_CLAIM.search(sentence):
            return True
    return False


def mentions_count(text, count):
    """영상 전체 답이 실제 구간 수를 말하는지("8개", "8 구간", "여덟 개")."""
    words = rf"(?<![\d.]){count}"
    if count in NATIVE_COUNTS:   # "검출한 구간"의 "한"은 수가 아니다: 앞에 한글이 붙으면 세지 않는다
        words += rf"|(?<![가-힣]){NATIVE_COUNTS[count]}"
    return bool(re.search(rf"(?:{words})\s*(?:개|구간|곳|군데|건)", text or ""))


def named_types(question, engine=None):
    """질문에 이름이 나온 위험 유형. 다른 유형의 더 긴 별칭 안에 든 짧은 별칭은 세지 않는다
    (예: "동적공간패턴" 안의 "공간패턴"은 정적 공간 패턴이 아니다).

    여러 표시 유형으로 보이는 유형의 화면 이름(config/hazard_display.json, 예: 교집합 → "휘도 플래시 + 빠른 장면 전환")을
    그대로 물으면 그 유형이다(백로그 5). 따로 이름이 나온 유형만 각각 연다("휘도 플래시와 빠른 장면 전환").
    """
    compact = re.sub(r"\s+", "", question)
    compact = compact.replace("휘도/적색경계", "휘도경계 적색경계")
    for key, rule in table().items():
        shown = rule.get("display") or []
        if key in ALIASES and len(shown) > 1:
            compact = compact.replace("+".join(re.sub(r"\s+", "", name) for name in shown), f" {ALIASES[key][0]} ")
    found = []
    for key, aliases in ALIASES.items():
        text = compact
        for other, longer_aliases in ALIASES.items():
            if other == key:
                continue
            for longer in longer_aliases:
                if any(alias != longer and alias in longer for alias in aliases):
                    text = text.replace(longer, " ")
        if any(term in text for term in aliases):
            found.append(key)
    # 묶은 표시 유형 이름(config/hazard_display.json, 예: "공간 패턴")만 물으면 묶인 유형을 모두 연다.
    for shown in display_types(ALIASES):
        members = grouped_types(shown)
        bare = compact
        for key in members:
            for alias in ALIASES[key]:
                bare = bare.replace(alias, " ")
        if len(members) > 1 and re.sub(r"\s+", "", shown) in bare:
            if shown == "공간 패턴":
                if engine == "lumi-1.1":
                    members = ["공간 패턴"]
                elif engine == "lumi-r2":
                    members = ["정적 공간 패턴", "동적 공간 패턴"]
                else:
                    members = ["정적 공간 패턴", "동적 공간 패턴", "공간 패턴"]
            found.extend(key for key in members if key not in found)
    if engine == "lumi-1.1":
        found = list(dict.fromkeys("공간 패턴" if name in ("정적 공간 패턴", "동적 공간 패턴")
                                   else name for name in found))
    elif engine == "lumi-r2" and "공간 패턴" in found:
        found = list(dict.fromkeys([name for name in found if name != "공간 패턴"]
                                   + ["정적 공간 패턴", "동적 공간 패턴"]))
    return found


def safety_question(question):
    return bool(SAFETY_QUESTION.search(question))


def model_terms(question):
    """표시 이름과 기존 약칭으로 받은 질문을 같은 엔진에 연결한다."""
    return re.sub(r"딥러닝\s*기반(?:\s*탐지)?(?:\s*모델)?", "DL",
                  re.sub(r"규칙\s*기반(?:\s*탐지)?(?:\s*모델)?", "R2", question))


def version_pair(kg, question):
    """현재 제공하는 두 모델만 비교한다."""
    question = model_terms(question)
    available = {item["name"] for item in kg.engines()}
    pair = ("lumi-r2", "lumi-1.1")
    if not set(pair).issubset(available):
        return None
    codes = {"R2": pair[0], "DL": pair[1], "1.1": pair[1]}
    named = {codes[n.upper()] for n in VERSION_NUMBER.findall(question) if n.upper() in codes}
    if len(named) == 2 or ((named or "버전" in question or "모델" in question) and COMPARE_WORDS.search(question)):
        return pair
    return None


def role_mixed(text, tags):
    """참고·대조로만 이어진 카드를 같은 문장에서 단서 없이 "근거"라고 말하면 True(tags: 카드 → 역할 목록)."""
    loose = [card for card, roles in tags.items() if roles and "근거" not in roles]
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        if "근거" not in sentence or re.search(r"참고|대조|다른\s*점|아니|아님", sentence):
            continue
        if any(re.search(rf"(?<![A-Za-z0-9-]){re.escape(card)}(?![0-9])", sentence) for card in loose):
            return True
    return False


def drop_value_sentences(text):
    """보충 설명에서 기준값이 든 문장을 뺀다. (남은 글, 뺀 문장 수)."""
    kept, dropped = [], 0
    for line in (text or "").split("\n"):
        sentences = [part for part in SENTENCE_END.split(line) if part.strip()]
        clean = [part for part in sentences if not CRITERION_VALUE.search(part)]
        dropped += len(sentences) - len(clean)
        if clean or not sentences:
            kept.append(" ".join(clean))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip(), dropped


def model_view(value, rule_names, where, removed):
    """생성 모델에 넘기는 글: 규칙 ID는 유형 이름으로 바꾸고, 그래도 내부 이름이 남은 문장은 뺀다(removed에 종류·위치)."""
    if isinstance(value, dict):
        return {key: model_view(item, rule_names, f"{where}.{key}", removed) for key, item in value.items()}
    if isinstance(value, list):
        return [model_view(item, rule_names, where, removed) for item in value]
    if not isinstance(value, str):
        return value
    text = RULE_ID.sub(lambda m: f"{rule_names[m.group(0)]} 규칙" if m.group(0) in rule_names else m.group(0), value)
    if not internal_kinds(text):
        return text
    parts = [part for part in SENTENCE_END.split(text) if part.strip()]
    for part in parts:
        for kind in internal_kinds(part):
            removed.append((kind, where))
    return " ".join(part for part in parts if not internal_kinds(part))


def model_context(context, rule_names):
    """생성 모델 입력: 규칙 근거의 키를 규칙 ID 대신 "유형 구현 기준"으로 바꾸고 PDF 검색 경로를 유형 이름으로 쓴다.

    (모델 입력, 모델 키 → 원래 키). 답변 검사(내부 이름 거부)에 걸리지 않게 입력 단계에서 쉬운 말로 넘긴다
    (2026-12-10 앱 확인: 키 "O02"·검색 경로의 규칙 ID를 본 모델이 답에 규칙 ID를 써서 답이 버려졌다).
    """
    names = {rule_id: f"{label} 구현 기준" for rule_id, label in rule_names.items()}
    sources, back, removed = {}, {}, []
    for key, fact in context["sources"].items():
        alias = names.get(key, key)
        back[alias] = key
        fact = dict(fact)
        if "검색 경로" in fact:
            fact["검색 경로"] = [{"유형": link["topic"], "규칙": " → ".join(rule_names.get(r, r) for r in link["rule_ids"]),
                               "근거 카드": link["card_id"]} for link in fact["검색 경로"]]
        sources[alias] = model_view(fact, rule_names, alias, removed)
    view = {**context, "sources": sources}
    for key in ("fixed_answer", "event_observations", "additional_evidence"):
        if key in view:
            view[key] = model_view(view[key], rule_names, key, removed)
    for kind, where in dict.fromkeys(removed):   # 본문 없이 종류와 항목 이름만
        logger.warning("생성 모델 입력에서 내부 이름이 든 문장을 뺌: 종류=%s 항목=%s", kind, where)
    return view, back


def plain_bounds(rule):
    """지식그래프를 못 읽을 때의 기준 요약: 내부 변수·연산 기호가 든 문장은 뺀다(규칙 원문은 고치지 않는다)."""
    parts = re.split(r"(?<=\.)\s+", rule.get("bounds") or "")
    return " ".join(part.strip() for part in parts if part.strip() and not internal_kinds(part))


def risk_reason_question(question):
    """유형이 왜 위험한지 묻는 질문이면 True. 검출·판정 이유를 묻는 질문은 아니다."""
    return bool(RISK_REASON_QUESTION.search(question)) and not DETECTION_WORDS.search(question)


def risk_reason_answer(labels, safety, engine=None):
    """위험 이유 질문의 답: 지식그래프의 위험 이유와 그 근거 카드(역할)만 쓴다. 생성 모델·PDF 검색을 쓰지 않는다.

    개별 이유 카드가 없을 때에는 검증된 표시 지침을 구분해 제시한다.
    """
    lines, unavailable, links, tags = [], [], {}, {}
    try:
        kg = load_knowledge_graph()
        # 확정 카드가 0장인 이유(카드 검증 전의 공통 이유 등)는 답에 내지 않는다(빈 "(모든 유형 공통)" 줄 금지).
        found, shared_studies = pattern_context.risk_evidence(kg, labels, engine)
        error = None
    except (KGBackendError, OSError, ValueError) as exc:
        found, error = None, exc
    guidance = {}
    if found is not None:
        try:
            guidance = risk_guidance.guidance(kg, labels, found, engine)
        except (KGBackendError, OSError, ValueError):
            logger.warning("위험 유형 참고 자료를 불러오지 못했습니다.")
    # The combined spatial question should leave room for the movement guidance, too.
    if "동적 공간 패턴" in guidance and found.get("정적 공간 패턴"):
        studies = found["정적 공간 패턴"]
        selected = [r for r in studies if r["id"] in pattern_context.STRIPE_STUDIES]
        found["정적 공간 패턴"] = selected or studies[:2]
    headings, summaries = set(), set()
    for label in labels:
        shown = " + ".join(display_types([label], engine))
        if shown not in headings:
            lines.append(f"[{shown} · 왜 위험한가요]")
            headings.add(shown)
        if label in guidance:
            summary, sources = guidance[label]
            if summary not in summaries:
                lines.append(f"- 지침 참고 · {summary} (참고 {'·'.join(sources)})")
                summaries.add(summary)
                for cid, link in sources.items():
                    links.setdefault(cid, link)
                    role = wording.RISK_ROLE_WORDS["reference"]
                    if role not in tags.setdefault(cid, []):
                        tags[cid].append(role)
            continue
        if found is None:
            lines.append("- 지식그래프를 읽지 못해 확인하기 어려워요.")
            unavailable.append({"item": f"{label} 위험 이유", "reason": f"지식그래프를 읽지 못했어요({error})."})
            continue
        if not found[label]:
            lines.append(f"- {NO_RISK_REASON}")
            unavailable.append({"item": f"{label} 위험 이유",
                                "reason": "원문을 확인해 등록한 위험 이유 카드가 아직 없어요."})
            continue
        if shared_studies and label == pattern_context.PATTERN:
            lines.append("줄무늬에 관한 연구 결과입니다. 개별 장면에서 모델이 판정한 이유와는 구분해 주세요.")
        for reason in found[label]:
            by_role = {}
            for claim in reason["claims"]:   # 근거 → 참고 → 대조 → 해석 주의 순서
                word = wording.RISK_ROLE_WORDS[claim["role"]]
                by_role.setdefault(word, []).append(claim["id"])
                links.setdefault(claim["id"], {"title": claim["source_title"], "url": claim["url"] or ""})
                if word not in tags.setdefault(claim["id"], []):
                    tags[claim["id"]].append(word)
            cited = " · ".join(f"{word} {'·'.join(ids)}" for word, ids in by_role.items())
            common = "(모든 유형 공통) " if reason.get("common") else ""
            lines.append(f"- {common}{reason['text']} ({cited})")
    if guidance:
        lines.append("표시 지침에 관한 설명입니다. 특정 장면의 판정 근거는 영상에서 해당 구간을 선택해 확인할 수 있어요.")
    else:
        lines.append(RISK_REASON_NOTE)
    text = "\n".join(lines)
    order = list(wording.RISK_ROLE_WORDS.values())   # 참고 자료 목록의 역할 표시도 근거 → 해석 주의 순서
    shown = {cid: "·".join(sorted(words, key=order.index)) for cid, words in tags.items()}
    return {"text": SAFETY_NOTE + "\n\n" + text if safety else text, "mode": "retrieved", "topic": labels[0],
            "sources": [{**link, "title": f"{link['title']} [{shown[cid]}]"} for cid, link in links.items()],
            "evidence_paths": [], "agent_steps": [], "generation_error": None, "unavailable": unavailable}


def clarify_answer(text, safety):
    return {"text": (SAFETY_NOTE + "\n\n" + text) if safety else text, "sources": [], "topic": None,
            "mode": "clarify", "evidence_paths": [], "agent_steps": [], "generation_error": None, "unavailable": []}


def measurement_lines(event):
    lines = []
    for label in event["risk_types"]:
        for w in event.get("measurements", {}).get(label, []):
            channel = w["channel"]
            if channel == "pattern":
                lines.append(f"{label} · {w['timestamp_ms']} ms에서 면적 {w['area_pct']}%, "
                             f"명암 {w['pairs']}쌍, {w['cpd']} cpd. 연속 {w['run_frames']}프레임 "
                             f"(지속 기준 {w['min_frames']}프레임).")
                continue
            span = f"{w['start_ms']}–{w['end_ms']} ms"
            if "active_frames" in w:
                lines.append(f"{label} · {span}의 {w['window_frames']}프레임 중 "
                             f"{w['active_frames']}프레임이 후방 1초당 {w['band_low']}~{w['band_high']}전이 조건 충족 "
                             f"(필요 {w['min_active_frames']}프레임).")
            else:
                name = {"lum": "휘도", "red": "적색", "scene": "넓은 화면 변화"}[channel]
                relation = "이어 붙인 이웃 판정창" if w["relation"] == "adjacent" else "겹치는 판정창"
                lines.append(f"{label} · {name} {relation} {span}: 교대 전이 {w['transitions']}회, "
                             f"전이별 최소 변화 면적 {w['min_area_pct']}%. "
                             f"{w['spacing_stride']}전이 간격의 최댓값 {w['max_spacing_ms']} ms "
                             f"(구현 경계 {w['spacing_limit_ms']} ms 미만).")
    return lines


def source_score(question, card, default):
    terms = re.findall(r"[가-힣a-z0-9]{2,}", question.lower())
    terms += [term for term in ("면적", "횟수", "빈도", "간격", "지속", "색도", "포화", "대비", "움직임")
              if term in question]
    content = " ".join(card[k] or "" for k in ("title", "claim", "condition"))
    return (sum(term in content for term in terms), card["id"] == default)


async def answer_question(service, question, job_id=None, event_id=None, previous_topic=None, event_ids=None,
                          hazard_types=None, *, engine=None):
    """hazard_types(M8): 유형 설명 질문에서 먼저 설명할 유형(웹이 재생 위치의 구간 유형을 넘긴다). 장면 선택과 함께 쓰지 않는다."""
    from .video_chat import answer_video_question

    if hazard_types is not None:
        if job_id or event_id or event_ids:
            raise ValueError("hazard_types는 장면을 고르지 않은 유형 설명 질문에만 씁니다.")
        if (not isinstance(hazard_types, list) or len(hazard_types) > len(ALIASES)
                or any(not isinstance(name, str) or name not in ALIASES for name in hazard_types)):
            raise ValueError(f"hazard_types에는 LUMI 위험 유형 이름을 {len(ALIASES)}개까지 넣으세요.")

    question = unicodedata.normalize("NFC", question).strip()
    if len(question) > 600 or not question and not (event_id or event_ids):
        raise ValueError("질문은 1~600자로 입력하세요.")
    requested = ([event_id] if event_id else []) + (event_ids or [])
    if any(not isinstance(e, str) for e in requested):
        raise ValueError("장면 ID는 문자열이어야 합니다.")
    selected = list(dict.fromkeys(requested))
    if len(selected) > 8:
        raise ValueError("장면은 한 번에 8개까지 선택하세요.")
    if selected and not job_id:
        raise ValueError("이 영상을 위험 분석한 뒤 장면을 선택하세요.")
    if engine is not None:
        supported = next((m.hazard_types for m in list_models() if m.engine == engine), ())
        if not supported or mentions_other_engine(question, engine) or not set(hazard_types or ()).issubset(supported):
            return clarify_answer("선택한 모델에서 확인할 수 있는 유형을 질문해 주세요.", False)
        if previous_topic not in supported:
            previous_topic = None
    named = named_types(question, engine)
    named_type = bool(named)
    plan = grounding.intent(question, bool(selected or job_id or hazard_types or previous_topic))
    if not plan.relevant and not named_type and (selected or job_id or hazard_types or previous_topic
                                                 or grounding.OUTSIDE.search(question)):
        return clarify_answer(grounding.OUT_OF_SCOPE, False)
    if plan.document:
        topics = named or list(hazard_types or [])
        if not topics and selected:
            events = service.result(job_id)["events"]
            topics = list(dict.fromkeys(t for e in events if e["event_id"] in selected for t in e["risk_types"]))
        if not topics and previous_topic in ALIASES:
            topics = [previous_topic]
        if not topics:
            return clarify_answer("어떤 위험 유형에 관한 문헌을 찾을까요?", False)
        return await grounding.document_answer(service, question, topics)
    video_scope = any(term in question for term in ("영상", "전체", "가장", "처음", "마지막", "비교", "차이"))
    # 장면을 고르지 않고 유형이 왜 위험한지 물으면 영상 기록이 아니라 지식그래프의 위험 이유로 답한다(백로그 18)
    reason = not selected and not video_scope and risk_reason_question(question) and (named_type or not job_id)
    if job_id and not reason and getattr(service.rag.generator, "choose_video_action", None) \
            and not service.configuration_message:
        return await answer_video_question(service, question or "선택한 장면은 왜 검출됐나요?",
                                           job_id, selected, previous_topic)
    if job_id and not reason and (len(selected) > 1 or not selected and (video_scope or not named_type)):
        from .video_chat import recorded_answer
        return recorded_answer(service, job_id, selected)
    return await answer_scene_question(service, question, job_id, event_id or next(iter(selected), None),
                                       previous_topic, _types=hazard_types, _engine=engine)


async def answer_scene_question(service, question, job_id=None, event_id=None, previous_topic=None,
                                *, _context_only=False, _risk_type=None, _event=None, _observations=None,
                                _scope="event", _types=None, _segment_count=None, _engine=None,
                                _fixed_record=False, _counts=None):
    # _event·_observations: 게이트형 파이프라인 질의응답(core/explanation/qa.py)이 구간과 관찰 문장을 직접 넘길 때 쓴다.
    # _scope: "event"(구간 하나) 또는 "video"(영상 전체 집계, _event는 검출된 유형을 모은 것).
    # _segment_count: 영상 전체 답이 쓰는 결과의 실제 구간 수. 생성 답변에 이 수가 없으면 쓰지 않는다.
    # _engine: 구현 기준 값을 읽을 엔진 버전(그 구간을 분석한 버전, K-4). 없으면 그 유형을 검사하는 버전 모두의 값.
    # 응답의 generation_error: 답변 생성을 하지 않았거나 실패해 근거로만 정리한 이유(키 없음·한도·시간 초과 등).
    # unavailable: 근거가 없어 답에 쓰지 못한 항목 [{"item", "reason"}]. 지어내지 않는다(설계 원칙 6).
    question = unicodedata.normalize("NFC", question).strip()
    if len(question) > 600 or not question and not (event_id or _event):
        raise ValueError("질문은 1~600자로 입력하세요.")
    question = question or "이 장면은 왜 위험으로 검출됐나요?"
    event = _event
    if event is None and event_id:
        if not job_id:
            raise ValueError("이 영상을 위험 분석한 뒤 장면을 선택하세요.")
        result = service.result(job_id)
        event = next((e for e in result["events"] if e["event_id"] == event_id), None)
        if event is None:
            raise ValueError("이 분석 결과에서 선택한 장면을 찾지 못했습니다.")
    pattern_engine = _engine
    if pattern_engine is None:
        codes = {"R2": "lumi-r2", "DL": "lumi-1.1"}
        mentioned = {codes[x.upper()] for x in VERSION_NUMBER.findall(model_terms(question)) if x.upper() in codes}
        if len(mentioned) == 1:
            pattern_engine = mentioned.pop()
    if not pattern_engine and ("공간 패턴" in (_types or ()) or re.search(r"루미\s*1\.1(?!\d)", question)):
        pattern_engine = "lumi-1.1"
    elif not pattern_engine and any(t in (_types or ()) for t in ("정적 공간 패턴", "동적 공간 패턴")):
        pattern_engine = "lumi-r2"
    named = named_types(question, pattern_engine)
    safety = safety_question(question)
    if not _context_only and _risk_type is None and grounding.intent(question).document:
        topics = named or (event["risk_types"] if event else list(_types or []))
        if not topics and previous_topic in ALIASES:
            topics = [previous_topic]
        if topics:
            return await grounding.document_answer(service, question, topics)
        return clarify_answer("어떤 위험 유형에 관한 문헌을 찾을까요?", safety)
    # 유형이 왜 위험한지(백로그 18): 지식그래프의 위험 이유로만 답한다. 장면·구간이 있으면 검출 이유로 답한다.
    if event is None and _risk_type is None and not _context_only and risk_reason_question(question):
        reason_labels = list(dict.fromkeys(named or list(_types or [])))
        if not reason_labels and previous_topic in ALIASES:
            reason_labels = [previous_topic]
        if not reason_labels:
            return clarify_answer("어떤 위험 유형이 왜 위험한지 궁금한가요? " + ", ".join(display_types(ALIASES))
                                  + " 중 하나를 넣어 물어봐 주세요.", safety)
        return await asyncio.to_thread(risk_reason_answer, reason_labels, safety, _engine)
    # 버전 비교 질문(K-4 보완): 지식그래프 비교 결과를 확정 문장으로 먼저 쓴다.
    kg, version = None, None
    if _engine is None and _risk_type is None and (VERSION_NUMBER.search(model_terms(question)) or "버전" in question or "모델" in question):
        try:
            kg = load_knowledge_graph()
            pair = await asyncio.to_thread(version_pair, kg, question)
            if pair:
                kg = await asyncio.to_thread(kg._answer_view)
                version = wording.version_lines(kg, *pair)
        except (KGBackendError, OSError, ValueError):
            kg = None   # 아래 기준 조회에서 다시 시도하고, 실패하면 "확인하기 어려운 항목"으로 남긴다
    source_question = version is None and bool(SOURCE_QUESTION.search(question))
    labels = list(dict.fromkeys((event["risk_types"] if event else []) + list(_types or []) + named))
    if _risk_type is not None:
        labels = [_risk_type]
    elif version is not None and not named:
        labels = list(dict.fromkeys(labels + version["types"]))
    # "이 기준"처럼 가리키는 유형이 질문에 없고 한 유형으로 정해지지 않으면 되묻는다(직전 주제로 넘겨짚지 않는다).
    candidates = named or (list(event["risk_types"]) if event else list(dict.fromkeys(_types or [])))
    if _risk_type is None and version is None and not named and DEICTIC.search(question) and len(candidates) != 1:
        shown = display_types(candidates or list(ALIASES))
        hint = display_types([previous_topic])[0] if previous_topic in ALIASES else shown[0]
        return clarify_answer(f"어떤 위험 유형의 기준을 말하는지 알려 주세요. {', '.join(shown)} 가운데 하나를 넣어 "
                              f"다시 물어봐 주세요(예: '{hint} 기준 출처가 뭐야?').", safety)
    try:
        research = await asyncio.to_thread(load_research_graph)
        graph = await asyncio.to_thread(load_graph)
    except KGBackendError as exc:
        if _context_only:
            raise
        reason = str(exc) if isinstance(exc, KGDataError) else "지식그래프에 연결하거나 조회할 수 없습니다."
        lines = [reason]
        if event:
            lines.append("검출 기록 · " + " / ".join(event["risk_types"]))
            lines.extend(_observations if _observations is not None else measurement_lines(event))
        if safety:
            lines.append(SAFETY_NOTE)
        return {"text": "\n".join(lines), "mode": "recorded" if event else "fallback",
                "topic": next(iter(labels), None), "sources": [], "evidence_paths": [], "agent_steps": [],
                "generation_error": None, "unavailable": [{"item": "설명 지식", "reason": reason}]}
    pdf = None
    data_dir = getattr(service, "data_dir", None)
    directory = index_directory(data_dir) if data_dir is not None else None
    if directory is not None and version is None:
        # The event already supplies its topic when the user sends only a scene chip.
        query = " ".join(labels + [question]) if event and not named else question
        pdf = await asyncio.to_thread(retrieve, directory, query, labels, research)
        if not labels and pdf and pdf["topic"]:
            labels = [pdf["topic"]]
    if not labels and previous_topic in ALIASES and version is None:
        labels = [previous_topic]
        if directory is not None:
            pdf = await asyncio.to_thread(retrieve, directory, question, labels, research)
    if not labels and not (pdf and pdf["hits"]) and version is None:
        return clarify_answer("어떤 위험 유형이 궁금한가요? " + ", ".join(display_types(ALIASES))
                              + " 중 하나를 묻거나 @장면을 선택해 주세요.", safety)
    cards, rules = research.cards, research.rules
    # 연구 그래프에 구현 규칙이 없는 유형은 정의만 쓰고, 기준·근거 카드는 "확인하기 어려운 항목"으로 남긴다.
    # (동적 공간 패턴은 K-1에서 O08 규칙과 딥러닝 기반 탐지 모델 코드 출처 LUMI11-1을 넣었다.)
    unavailable = [{"item": f"{label} 구현 기준·근거 카드",
                    "reason": "지식 그래프에 아직 등록되지 않아 정의만 설명할 수 있어요."}
                   for label in labels if label not in rules]
    walks = list(research.walk_rules([label for label in labels if label in rules]))
    expanded = list(dict.fromkeys(research.rules_by_id[path[-1]]["label"] for _, path in walks))
    facts = {}
    links = {}
    link_tags = {}   # 참고 자료 목록에 붙이는 역할(근거·참고·대조 등). 규칙 ID는 이 목록에만 보인다.
    # 구현 기준 문장은 지식그래프(K-4)에서: 분석한 엔진 버전의 값, 비교 방향, 출처 성격, 근거 역할을 그대로 쓴다.
    # 규칙 설명(구현·한계)은 매핑의 쉬운 말 설명을 쓴다. 규칙 원문의 내부 변수(I_LF 등)는 답에 넘기지 않는다.
    criteria, linked, plain, tags = {}, {}, {}, {}
    fixed = []          # 답 앞에 그대로 붙는 확정 문장(버전 비교·출처 역할·구현 기준)
    if _engine is not None:
        supported = next((m.hazard_types for m in list_models() if m.engine == _engine), ())
        expanded = [label for label in expanded if label in supported]
        if any(label not in supported for label in labels):
            return clarify_answer("이 분석 모델의 기록에서 해당 유형의 기준을 확인할 수 없어요.", safety)
    if expanded:
        try:
            kg = kg or load_knowledge_graph()
            kg = await asyncio.to_thread(kg._answer_view, expanded)
            for label in expanded:
                if (_engine == "lumi-1.1" and label in ("정적 공간 패턴", "동적 공간 패턴")
                        and label in (event or {}).get("risk_types", ())):
                    criteria[label] = ["이전 딥러닝 기반 탐지 모델 분석 기록입니다. 현재 분류 점수와 직접 비교할 수 없습니다."]
                    continue
                criteria[label] = wording.criteria_text(kg, label, pattern_engine, rule_id=rules[label]["id"])
                plain[label] = wording.rule_plain(kg, label, _engine, rules[label]["id"])
            # 카드마다 어느 유형의 어느 기준에 어떤 역할로 이어지는지(같은 조합은 한 번, 유형별로 묶음)
            linked = {card_id: wording.link_parts(entries, with_types=len(expanded) > 1)
                      for card_id, entries in wording.card_links(kg, expanded, _engine).items()}
            tags = wording.role_tags(kg, expanded, _engine)
            if source_question:
                for label in dict.fromkeys(label for label in labels if label in rules):
                    fixed.extend(wording.source_lines(kg, label, _engine))
                fixed.append(wording.ROLE_NOTE)
        except (KGBackendError, OSError, ValueError) as exc:
            criteria, linked, plain, tags, fixed = {}, {}, {}, {}, []
            unavailable.append({"item": "지식그래프 구현 기준",
                                "reason": f"지식그래프에서 구현 기준을 확인할 수 없어요({exc})."})
    if _engine is not None:
        for label in expanded:
            if not criteria.get(label):
                criteria[label] = ["선택한 모델의 구현 기준을 확인할 수 없어요."]
    if version is not None:
        fixed = list(version["lines"])
        facts[VERSION_SOURCE] = {"비교": version["label"], "결과": version["lines"]}
        links[VERSION_SOURCE] = {"title": f"지식그래프 버전 비교 · {version['label']} (엔진 기본 설정 차이)", "url": ""}
        link_tags[VERSION_SOURCE] = "버전 비교"
    elif _engine is None and (VERSION_NUMBER.search(model_terms(question)) or "버전" in question or "모델" in question) and kg is None and not expanded:
        unavailable.append({"item": "엔진 버전 비교", "reason": "지식그래프를 읽지 못해 버전 차이를 확인하기 어려워요."})
    if not fixed and not event and criteria and CRITERIA_QUESTION.search(question):
        for label in expanded:
            fixed.append(f"{label} 구현 기준 ({rules[label]['kind']})")
            fixed.extend(criteria[label])

    def card_tag(cid):
        return "·".join(tags.get(cid) or []) or (NO_LINK_TAG if criteria else None)

    def add_card(card):
        cid = card["id"]
        facts[cid] = {k: card[k] for k in ("title", "claim", "condition", "value", "limit", "location", "kind")}
        if criteria:
            facts[cid]["기준 연결"] = linked.get(cid) or ["이 유형의 기준값과 직접 잇지 않은 자료"]
        links[cid] = research.source_link(cid)
        link_tags[cid] = card_tag(cid)

    for label in expanded:
        rule = rules[label]
        explained = plain.get(label, {})
        if label == "동적 공간 패턴" and not explained:
            explained = {"summary": "이전 분석에서는 무늬의 위치와 방향 변화를 확인했습니다.",
                         "caveat": "이전 분석 기록을 설명하는 기준입니다."}
        facts[rule["id"]] = {key: value for key, value in {
            "유형": label, "기준 성격": rule["kind"], "정의": graph.lookup(label).description,
            "구현": explained.get("summary"), "조건": criteria.get(label) or plain_bounds(rule),
            "한계": explained.get("caveat")}.items() if value}
        # 구현 규칙은 LUMI 자체 문서라 원문 링크가 없다(옛 Notion 링크는 K-1에서 지웠다).
        links[rule["id"]] = {"title": rule["id"] + " · " + label + " 구현 기준", "url": ""}
        candidates = [cards[c] for c in research.answer_sources(rule)]
        candidates.sort(key=lambda c: source_score(question, c, DEFAULT_SOURCE[rule["id"]]), reverse=True)
        for card in candidates[:2]:
            add_card(card)
    # 확정 문장이 인용하는 카드(출처 역할·기준 문장의 카드 ID)는 참고 자료 목록에 역할과 함께 나온다.
    fixed_ids = [VERSION_SOURCE] if version is not None else []
    if fixed and version is None:
        for cid in tags:
            if cid in research.answer_cards:
                if source_question and cid not in facts:
                    add_card(cards[cid])
                links.setdefault(cid, research.source_link(cid))
                link_tags.setdefault(cid, card_tag(cid))
                fixed_ids.append(cid)
    passages = pdf["hits"] if pdf else []
    evidence_paths = []
    passage_cards, passage_places = {}, {}   # 참고 자료 목록에서 PDF 구절을 그 근거 카드 항목으로 합칠 때 쓴다

    def add_passage(p):
        pid = p["id"]
        paths = p["paths"]
        facts[pid] = {"자료": p["title"], "PDF 페이지": p["page"], "인쇄 쪽": p["printed"],
                      "절": p["section"], "연결 근거": list(dict.fromkeys(link["card_id"] for link in paths)),
                      "원문": p["body"], "검색 경로": paths}
        evidence_paths.extend({**path, "page": p["page"]} for path in paths)
        url = p["url"] + (f"#page={p['page']}" if p["url"].lower().endswith(".pdf") else "")
        links[pid] = {"title": f"{p['title']} · {p['section']} · PDF {p['page']}쪽 (인쇄 {p['printed']})",
                      "url": url}
        passage_cards[pid] = [cid for cid in dict.fromkeys(link["card_id"] for link in paths)
                              if cid in research.answer_cards]
        passage_places[pid] = f"{p['section']}({p['page']}쪽)"

    for passage in passages:
        add_passage(passage)
    observations = list(_observations) if _observations is not None else measurement_lines(event) if event else []
    context = {"question": question, "sources": facts, "detected_types": event["risk_types"] if event else [],
               "event_observations": observations, "selected_event": bool(event) and _scope == "event",
               "whole_video": _scope == "video"}
    if _engine in ENGINE_LABELS:
        context["analysis_engine"] = ENGINE_LABELS[_engine]
    if fixed:
        context["fixed_answer"] = fixed
    if _context_only:
        return {"sources": facts, "links": links, "paths": evidence_paths}
    selected = [rules[label]["id"] for label in labels if label in rules]
    text = "\n".join(f"{label} · {graph.lookup(label).description}" for label in labels)
    if not labels:
        text = "질문과 관련된 원문을 찾았어요. 특정 장면의 판정 이유는 장면을 선택하면 함께 확인할 수 있어요."
    detail = event or any(x in question for x in ("기준", "수치", "원리", "횟수", "어떻게", "면적", "왜", "근거", "조건", "간격"))
    if version is not None or source_question and fixed:
        # 버전 비교·출처 질문: 확정 문장 + 유형 정의(기준·카드 문장은 확정 문장에 이미 있다)
        text = "\n".join(fixed) + ("\n\n" + text if labels else "")
        expanded_cards = []
    else:
        expanded_cards = expanded
    if detail and labels and version is None and not (source_question and fixed):
        for label in expanded:
            if criteria.get(label):
                text += f"\n{label} 구현 기준 ({rules[label]['kind']})\n" + "\n".join(criteria[label])
            else:
                text += f"\n{label} 구현 기준 ({rules[label]['kind']}) · {plain_bounds(rules[label])}"
        selected = [rules[label]["id"] for label in expanded]
    for label in expanded_cards:
        available = [cards[c] for c in research.answer_sources(rules[label]) if c in facts]
        if not available:
            continue
        card = max(available, key=lambda c: source_score(question, c, DEFAULT_SOURCE[rules[label]["id"]]))
        selected.append(card["id"])
        text += f"\n{card['kind']} · {card['claim']}"
        if facts[card["id"]].get("기준 연결"):   # 근거·참고·대조를 구분해 기준의 근거처럼 읽히지 않게 한다(K-4)
            text += f" ({card['id']} · {'; '.join(facts[card['id']]['기준 연결'])})"
    if passages and expanded_cards and not _fixed_record:
        p = passages[0]
        excerpt = p["body"][:250] + ("…" if len(p["body"]) > 250 else "")
        text += f"\n\n검색된 PDF 원문 · {p['title']}, PDF {p['page']}쪽\n“{excerpt}”"
        selected.extend(p["id"] for p in passages)
    mode = "retrieved"
    agent_steps = []
    generation_error = None
    generator = service.rag.generator
    configuration_message = getattr(service, "configuration_message", None)
    if configuration_message:
        generation_error = configuration_message
    elif getattr(generator, "generate_chat", None) and not facts:
        generation_error = "답변에 인용할 근거가 없어 등록된 설명만 보여줘요."
    elif getattr(generator, "generate_chat", None):
        try:
            async with asyncio.timeout(ANSWER_SECONDS):  # The player allows 120 seconds for the whole MCP request.
                service._consume_request()
                options = {cid: cards[cid]["title"] for label in expanded
                           for cid in research.answer_sources(rules[label])}
                review = getattr(generator, "review_chat", None)
                rule_names = {rule["id"]: label for label, rule in rules.items()}
                if (not event and not observations and not source_question and version is None
                        and CRITERIA_QUESTION.search(question)):
                    summary = pattern_context.criteria_only(context, _engine, labels, rules)
                    if summary is not context:
                        options = {}
                        context = summary
                view, back = model_context(context, rule_names)
                if review and options:
                    decision = await review(view, options)
                else:
                    decision = await generator.generate_chat(view)
                if isinstance(decision, str):
                    if decision not in options:
                        raise RagGenerationError("허용되지 않은 근거 검색 요청입니다.")
                    added = []
                    if decision not in facts:
                        add_card(cards[decision])
                        added.append(decision)
                    if directory is not None:
                        extra = await asyncio.to_thread(
                            retrieve, directory, question, labels, research, card_id=decision,
                            exclude_ids={p["id"] for p in passages},
                        )
                        for passage in extra["hits"] if extra else ():
                            add_passage(passage)
                            added.append(passage["id"])
                    agent_steps.append({"action": "search_evidence", "card_id": decision,
                                        "title": options[decision], "new_source_ids": added})
                    selected.extend(added)
                    context["additional_evidence"] = agent_steps[-1]
                    service._consume_request()
                    view, back = model_context(context, rule_names)
                    decision = await generator.generate_chat(view)
                reply, citations = decision
                if _engine and mentions_other_engine(reply, _engine):
                    raise RagGenerationError("선택한 모델과 다른 설명이 포함되어 저장된 근거로 답했어요.")
                citations = [back.get(cid, cid) for cid in citations]
                # 구간 기록이 있는 답(구간·영상 전체)은 구간이 1개 이상이라 부재 표현을 단서와 함께여도 쓰지 않는다.
                # 유형 설명에는 이 영상의 기록이 없어 조건·일반 문장만 통과한다.
                records = (_segment_count or 1) if event else 0
                if absence_claim(reply, records):
                    raise RagGenerationError(ABSENCE_REJECTED)
                if _scope == "video" and _segment_count and not mentions_count(reply, _segment_count):
                    raise RagGenerationError(f"생성된 답변에 실제 위험 구간 수({_segment_count}개)가 없어 쓰지 않았습니다.")
                kinds = internal_kinds(reply)
                if kinds:   # 본문 없이 걸린 종류만 남긴다
                    logger.warning("챗봇 생성 답변의 내부 이름: 종류=%s", ", ".join(kinds))
                    raise RagGenerationError(INTERNAL_REJECTED)
                if fixed and not observations:
                    reply, dropped = drop_value_sentences(reply)
                    if dropped:
                        logger.warning("챗봇 보충 설명에서 기준값이 든 문장 %d개를 뺌", dropped)
                    if not reply:
                        raise RagGenerationError(VALUE_REJECTED)
                if version is not None and version["differs"] and VERSION_DENIAL.search(reply):
                    raise RagGenerationError(VERSION_REJECTED)
                if role_mixed(reply, tags):
                    raise RagGenerationError(ROLE_REJECTED)
                mode = "generated"
                if _fixed_record:
                    # Use the validated citation selection without letting prose overwrite recorded facts.
                    selected = list(dict.fromkeys([*citations, *selected]))
                else:
                    selected = citations
                    text = "\n".join(fixed) + "\n\n" + reply if fixed else reply
                if review and options:
                    agent_steps.append({"action": "answer"})
        except TimeoutError:
            mode = "fallback"
            generation_error = f"답변 생성 시간이 초과되었습니다({ANSWER_SECONDS}초). 자동 재시도하지 않습니다."
        except (CaptionError, RagGenerationError) as exc:
            mode = "fallback"
            generation_error = str(exc) or "답변 생성에 실패했습니다."
        if mode == "fallback":   # 본문·키 없이 이유만 남긴다
            logger.warning("챗봇 생성 답변을 쓰지 않고 근거로만 답함: %s", generation_error)
    if directory is not None and pdf is None and not evidence_paths and version is None:
        text += "\nPDF 유사도 검색을 사용할 수 없어 등록된 근거 카드로 답했어요."
        reason = ("PDF 색인이 없습니다." if not (directory / "evidence.sqlite3").is_file()
                  else "PDF 색인 또는 임베딩을 사용할 수 없습니다.")
        unavailable.append({"item": "PDF 원문", "reason": reason})
    elif pdf is not None and not evidence_paths:
        unavailable.append({"item": "PDF 원문", "reason": "허용된 근거에서 일치하는 구절을 찾지 못했습니다."})
    if _counts and not (CRITERIA_QUESTION.search(question) or source_question or version):
        text = f"위험 구간 {_segment_count}개가 있어요."
        text += " " + "와 ".join(f"{label} {n}개" for label, n in _counts.items()) + "예요."
    if event and _scope == "video":
        heading = "영상 전체 · " + " / ".join(event["risk_types"])
        text = heading + "\n" + text + "\n\n이 영상의 검출 기록\n" + "\n".join(observations)
    elif event:
        heading = f"{event['start_ms']/1000:g}–{event['end_ms']/1000:g}초 · " + " / ".join(event["risk_types"])
        if observations:
            text = heading + "\n" + text + "\n\n이 장면의 검출 기록\n" + "\n".join(observations)
        else:
            text = heading + "\n이 구간에는 유형·시간만 저장돼 있어 실제 측정값은 확인할 수 없어요. " \
                   "원본 영상에서 로컬 위험 분석을 다시 실행하면 측정 기록을 조회할 수 있어요.\n\n" + text
    if safety:
        text = SAFETY_NOTE + "\n\n" + text
    # 참고 자료 목록: PDF 구절은 그 구절의 근거 카드 항목으로 합치고(카드 제목 뒤에 구절 위치), 역할은 카드 항목에만 붙인다.
    shown, places = [], {}
    for key in dict.fromkeys([*selected, *fixed_ids]):
        owners = passage_cards.get(key) or []
        for cid in owners:
            links.setdefault(cid, research.source_link(cid))
            link_tags.setdefault(cid, card_tag(cid))
            if passage_places[key] not in places.setdefault(cid, []):
                places[cid].append(passage_places[key])
        shown.extend(owners or [key])

    def shown_link(key):
        title = links[key]["title"] + (f" · 구절: {', '.join(places[key])}" if places.get(key) else "")
        tag = link_tags.get(key)
        return {**links[key], "title": f"{title} [{tag}]" if tag else title}

    return {"text": text, "mode": mode, "topic": next(iter(named or labels), None),
            "sources": [shown_link(k) for k in dict.fromkeys(shown) if k in links],
            "evidence_paths": evidence_paths, "agent_steps": agent_steps,
            "generation_error": generation_error, "unavailable": unavailable}
