"""Build the local PDF evidence index. Run python -m knowledge.rag.index_pdfs."""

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

from shared.config import PROJECT_ROOT, Settings
from .pdf_rag import Encoder, INDEX_VERSION, MODEL_REV, index_directory
from knowledge.graph.research_graph import ResearchGraph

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
            # 끝 문구가 빈 문자열이면 그 쪽 끝까지다(W79-7 환자 M.T. 재검사 문장이 PDF 8쪽 끝에서 끝난다).
            right = len(cleaned) if end == "" else cleaned.find(end, left + len(start))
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
                yield {"id": f"PDF-{doc['id']}-{i}-{j}", "title": doc["title"], "page": page,
                       "printed": printed, "section": section, "url": doc["url"],
                       "cards": cards, "body": text}


def build(directory, supplied):
    manifest = json.loads((PROJECT_ROOT / "knowledge/sources/pdf_evidence.json").read_text(encoding="utf8"))
    research = json.loads((PROJECT_ROOT / "knowledge/sources/hazard_research.json").read_text(encoding="utf8"))
    graph = ResearchGraph(research, manifest["passage_metadata"], manifest["documents"])
    source_cards = graph.cards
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
    for doc in manifest["documents"]:
        path = directory / "papers" / doc["filename"]
        original = local.get(doc["sha256"])
        if not original and not path.is_file() and not doc.get("download"):
            continue
        verified_copy(path, doc["sha256"], local=original, url=doc.get("download"))
        for p in read_passages(path, doc):
            spec = manifest["passage_metadata"].get(p["id"].rsplit("-", 1)[0], {})
            if not set(p["cards"]) <= source_cards.keys():
                raise ValueError(f"근거 카드 연결이 없습니다: {p['id']}")
            p["subject"] = spec.get("subject") or " · ".join(source_cards[c]["title"] for c in p["cards"])
            passages.append(p)
    paths = graph.passage_paths(graph.walk_rules(graph.rules), passages)
    for p in passages:
        p["labels"] = list(dict.fromkeys(path["topic"] for path in paths.get(p["id"], ())))
        # passage_metadata의 rules: []는 규칙 근거 검색에 쓰지 않는 구절이라는 표시다(해석 주의 카드 F05-1, 위험 이유 카드 등).
        # 그런 구절은 유형 없이 색인하고, 규칙에서 닿지 않으므로 근거 검색 결과에 나오지 않는다.
        unscoped = manifest["passage_metadata"].get(p["id"].rsplit("-", 1)[0], {}).get("rules") == []
        if not p["labels"] and not unscoped:
            raise ValueError(f"위험 유형에 연결되지 않은 원문입니다: {p['id']}")
    covered = {label for p in passages for label in p["labels"]}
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


# PDF 원문은 라이선스 때문에 git에 없다. 팀에서 색인 폴더(papers 포함)를 받은 컴퓨터에서만 색인한다.
SKIP_NOTICE = ("PDF 근거 색인은 선택 단계입니다. 팀에서 data/hazard_subtitles/pdf_rag 폴더를 받은 경우에만 실행하세요"
               "(없으면 건너뛰기, 챗봇은 근거 카드로만 답함).")


def has_papers(directory, supplied):
    papers = directory / "papers"
    return bool(supplied) or (papers.is_dir() and any(papers.glob("*.pdf")))


def main(argv=None):
    parser = argparse.ArgumentParser(description="LUMI 논문 근거 PDF 색인")
    parser.add_argument("--directory", type=Path, help="모델과 SQLite를 저장할 폴더")
    parser.add_argument("--pdf", action="append", type=Path, default=[], help="추가할 등록 논문 PDF (반복 가능)")
    args = parser.parse_args(argv)
    directory = args.directory or index_directory(Settings.from_env().data_dir / "hazard_subtitles")
    if not has_papers(directory, args.pdf):   # papers 폴더가 없거나 비었으면 오류 대신 안내만(내려받기도 하지 않음)
        print(SKIP_NOTICE)
        return 0
    count, labels = build(directory, args.pdf)
    print(f"PDF passages: {count}, risk types: {labels}, index: {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
