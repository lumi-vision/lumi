"""Build the local PDF evidence index. Run python -m hazard_rag.index_pdfs."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import urllib.request
from contextlib import closing
from pathlib import Path

from .paths import PROJECT_ROOT
from .pdf_rag import Encoder, INDEX_VERSION, MODEL_REV, index_directory

MODEL_FILES = {
    "tokenizer.json": ("tokenizer.json", "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
    "model_quantized.onnx": ("onnx/model_quantized.onnx", "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified_copy(path, expected, *, url=None, local=None):
    if path.is_file() and digest(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with (local.open("rb") if local else urllib.request.urlopen(url, timeout=120)) as source:
            with temp.open("wb") as out:
                shutil.copyfileobj(source, out)
        if digest(temp) != expected:
            raise ValueError(f"파일 판본 또는 다운로드가 일치하지 않습니다: {path.name}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_passages(path, doc):
    import pymupdf

    with pymupdf.open(path) as pdf:
        for i, (page, printed, section, cards, start, end) in enumerate(doc["passages"], 1):
            blocks = pdf[page-1].get_text("blocks")
            raw = " ".join(b[4] for b in blocks if b[6] == 0)
            cleaned = " ".join(raw.replace("\u00ad", "").split())
            left = cleaned.find(start)
            right = cleaned.find(end, left + len(start))
            if left < 0 or right < 0 or cleaned.find(start, left + 1) >= 0:
                raise ValueError(f"{doc['id']} PDF p.{page}: 지정한 근거 문단의 경계를 확인하세요.")
            passage = cleaned[left:right].strip()
            # Split only at sentence boundaries and repeat the page/section provenance.
            sentences = re.split(r"(?<=[.!?]) (?=[A-Z])", passage)
            chunks = [""]
            for sentence in sentences:
                if chunks[-1] and len(chunks[-1]) + len(sentence) > 1400:
                    chunks.append("")
                chunks[-1] = (chunks[-1] + " " + sentence).strip()
            for j, text in enumerate(chunks, 1):
                yield {"id": f"PDF-{doc['id']}-{i}-{j}", "title": doc.get("publication_title", doc["title"]), "page": page,
                       "printed": printed, "section": section, "url": doc["url"],
                       "cards": cards, "body": text}


def build(directory, supplied):
    manifest = json.loads((PROJECT_ROOT / "config/pdf_evidence.json").read_text(encoding="utf8"))
    research = json.loads((PROJECT_ROOT / "config/hazard_research.json").read_text(encoding="utf8"))
    source_cards = {c["id"]: c for c in research["sources"]}
    rules = research["rules"]
    if set(manifest["topics"]) != {r["id"] for r in rules}:
        raise ValueError("위험 유형과 검색용 설명이 일치하지 않습니다.")
    directory.mkdir(parents=True, exist_ok=True)
    assets = directory / "assets"
    for name, (remote, checksum) in MODEL_FILES.items():
        url = f"https://huggingface.co/Xenova/multilingual-e5-small/resolve/{MODEL_REV}/{remote}"
        verified_copy(assets / name, checksum, url=url)
    known = {d["sha256"] for d in manifest["documents"]}
    local = {}
    for path in supplied:
        checksum = digest(path)
        if checksum not in known:
            raise ValueError(f"등록된 원문 판본이 아닙니다: {path.name}")
        local[checksum] = path
    encoder = Encoder(assets)
    passages = []
    indexed_documents = set()
    for doc in manifest["documents"]:
        if doc.get("alternate_for") in indexed_documents and doc["sha256"] not in local:
            continue
        path = directory / "papers" / doc["filename"]
        original = local.get(doc["sha256"])
        if not original and not path.is_file() and not doc.get("download"):
            continue
        verified_copy(path, doc["sha256"], local=original, url=doc.get("download"))
        extracted = list(read_passages(path, doc))
        if extracted:
            indexed_documents.add(doc["id"])
        for p in extracted:
            p["labels"] = [r["label"] for r in rules if set(r["sources"]).intersection(p["cards"])]
            spec = manifest["passage_metadata"].get(p["id"].rsplit("-", 1)[0], {})
            if "rules" in spec:
                allowed = {r["label"] for r in rules if r["id"] in spec["rules"]}
                p["labels"] = [label for label in p["labels"] if label in allowed]
            p["subject"] = spec.get("subject") or " · ".join(source_cards[c]["title"] for c in p["cards"])
            if not p["labels"] or not set(p["cards"]) <= source_cards.keys():
                raise ValueError(f"노션 근거 연결이 없습니다: {p['id']}")
            passages.append(p)
    covered = {label for p in passages for label in p["labels"]}
    if not passages:
        raise ValueError("색인할 등록 PDF 원문이 없습니다.")
    if covered != {r["label"] for r in rules}:
        raise ValueError("모든 위험 유형에 연결된 PDF 원문이 필요합니다.")
    profiles = [r["label"] + ". " + manifest["topics"][r["id"]] for r in rules]
    topic_vectors = encoder.encode(profiles, "passage: ")
    rows = []
    for start in range(0, len(passages), 4):
        batch = passages[start:start+4]
        texts = [p["subject"] + "\n" + p["body"] for p in batch]
        for p, vector in zip(batch, encoder.encode(texts, "passage: "), strict=True):
            rows.append((p["id"], p["title"], p["page"], p["printed"], p["section"], p["url"], p["body"],
                         json.dumps(p["cards"]), json.dumps(p["labels"], ensure_ascii=False), vector.tobytes()))
    with closing(sqlite3.connect(directory / "evidence.sqlite3", timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS metadata(version TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS topics(label TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS passages(id TEXT PRIMARY KEY, title TEXT, page INTEGER,
                    printed TEXT, section TEXT, url TEXT, body TEXT, cards TEXT, labels TEXT, vector BLOB)""")
        for table in ("metadata", "topics", "passages"):
            db.execute(f"DELETE FROM {table}")
        db.execute("INSERT INTO metadata VALUES (?)", (INDEX_VERSION,))
        db.executemany("INSERT INTO topics VALUES (?,?)",
                       [(r["label"], v.tobytes()) for r, v in zip(rules, topic_vectors, strict=True)])
        db.executemany("INSERT INTO passages VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    return len(rows), len(covered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LUMI 논문 근거 PDF 색인")
    parser.add_argument("--directory", type=Path, help="모델과 SQLite를 저장할 폴더")
    parser.add_argument("--pdf", action="append", type=Path, default=[], help="추가할 등록 논문 PDF (반복 가능)")
    args = parser.parse_args()
    directory = args.directory or index_directory(PROJECT_ROOT.parent)
    count, labels = build(directory, args.pdf)
    print(f"PDF passages: {count}, risk types: {labels}, index: {directory}")
