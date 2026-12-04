"""Retrieve evidence from the selected baseline paper, keyed by physical PDF page."""
import asyncio
import base64
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import unicodedata

from .paths import PROJECT_ROOT
from .pdf_rag import MODEL_REV, cached_encoder, index_directory
from .rag_generator import RagGenerationError


PAPERS = {"reference-apple": 5, "reference-dc": 1}
STOP = {"the", "for", "and", "are", "with", "what", "how", "why", "does", "this",
        "that", "paper", "model", "apple", "kaya", "lumi", "video", "please"}


@lru_cache(maxsize=2)
def paper(model_id):
    if model_id not in PAPERS:
        raise ValueError("알 수 없는 선행모델입니다.")
    return json.loads((PROJECT_ROOT / "config" / f"{model_id}.json").read_text(encoding="utf-8"))


def word_set(text):
    return set(re.findall(r"[a-z][a-z0-9-]+|\d+(?:\.\d+)?", text.lower())) - STOP


def semantic_scores(doc, query, directory):
    assets = Path(directory) / "assets" if directory else None
    if not assets or not (assets / "model_quantized.onnx").is_file():
        assets = index_directory().joinpath("assets")
    if doc.get("encoder") != MODEL_REV or not (assets / "model_quantized.onnx").is_file():
        return {}
    try:
        import numpy as np
        vector = cached_encoder(assets).encode([query], "query: ")[0]
        return {row["page"]: float(vector @ np.frombuffer(base64.b64decode(row["vector"]), dtype="<f4"))
                for row in doc["pages"]}
    except (ImportError, OSError, RuntimeError, ValueError, KeyError):
        return {}


def find_pages(model_id, question, event, previous_topic, directory):
    doc = paper(model_id)
    pages = doc["pages"]
    compact = re.sub(r"\s+", "", question.lower())
    prior = next((p for p in pages if previous_topic == f"{model_id}:{p['page']}"), None)
    if prior and re.fullmatch(r"(?:그럼|그거|그건|그게|조금|좀|더|다시|자세히|쉽게|예시로|설명|말해|알려|무슨뜻|왜|해|줄래|줘|요|[?.!])+", compact):
        return [prior]
    query = question
    if event and re.search("장면|구간|위험|판정|검출", question):
        query += " " + " ".join(event["risk_types"])
        if model_id == "reference-apple":
            query += " 점멸 원리"
    raw = query.lower()
    compact = re.sub(r"\s+", "", raw)
    terms = word_set(raw)
    semantic = semantic_scores(doc, query, directory)
    bodies = [word_set(row["text"]) for row in pages]
    idf = {term: math.log((len(pages)+1)/(1+sum(term in b for b in bodies))) for term in terms}
    ranked = []
    for row, body in zip(pages, bodies):
        keywords = [k for k in row["keywords"].lower().split() if k in compact]
        # Broad verbs like "보정" occur in questions about every correction;
        # the named channel or method carries more information.
        lexical = sum(.65 if k in {"보정", "검출", "판정", "방식", "점멸", "실험", "위험"}
                      else 1.5 + min(len(k), 5)*.15 for k in keywords)
        lexical += sum(idf[t] for t in terms & body)
        lexical += 2 * len(terms & word_set(row["section"]))
        similarity = semantic.get(row["page"], 0.)
        if lexical > 0 or similarity >= .87:
            ranked.append((lexical + (similarity-.8)*12 if semantic else lexical, row))
    ranked.sort(key=lambda pair: -pair[0])
    if ranked:
        return [row for score,row in ranked[:3] if score >= ranked[0][0] * .30]
    if re.search("어떤모델|무슨모델|무엇을|요약|어떤논문|뭐하는|어떻게작동", compact):
        return [pages[PAPERS[model_id]-1]]
    return []


async def answer_reference(question, *, model_id, event, previous_topic, directory, generator):
    question = unicodedata.normalize("NFC", question).strip()
    pages = await asyncio.to_thread(find_pages, model_id, question, event, previous_topic, directory)
    if not pages:
        return {"text": "선택한 모델의 원문에서 이 질문에 답할 근거를 찾지 못했어요.",
                "sources": [], "topic": None, "mode": "not_found"}
    doc = paper(model_id)
    selected = {f"P{p['page']}": p for p in pages}
    first = pages[0]
    reply = first["summary"]
    if not reply:
        reply = "관련 원문의 해당 페이지를 확인해 주세요."
    ids, mode = [next(iter(selected))], "retrieved"
    if generator:
        context = {"question": question, "paper": doc["title"],
                   "selected_event": bool(event), "detected_types": event["risk_types"] if event else [],
                   "event_observations": [], "sources": {
                       key: {"page": p["page"], "section": p["section"], "원문": p["text"]}
                       for key,p in selected.items()}}
        try:
            reply, ids = await generator.generate_chat(context)
            mode = "generated"
        except RagGenerationError:
            mode = "fallback"
    sources = []
    for key in dict.fromkeys(ids):
        p = selected[key]
        sources.append({"title": doc["title"], "page": p["page"], "section": p["section"] or None,
                        "url": f"/api/reference-papers/{model_id}.pdf#page={p['page']}"})
    return {"text": reply, "sources": sources, "topic": f"{model_id}:{selected[ids[0]]['page']}", "mode": mode}
