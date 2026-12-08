"""CPU-only multilingual retrieval of verified PDF passages for scene chat."""

import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from threading import Lock

from .paths import PROJECT_ROOT

MODEL_REV = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
INDEX_VERSION = "pdf-e5-v2:" + MODEL_REV


def index_directory(service_directory=None):
    configured = os.getenv("LUMI_PDF_RAG_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    bundled = PROJECT_ROOT.parent / "pdf_rag"
    if service_directory is None:
        return bundled
    saved = service_directory / "pdf_rag"
    return bundled if not (saved / "evidence.sqlite3").is_file() else saved


def _add_local_packages(directory):
    # A portable installation may keep the optional CPU wheels next to the index.
    packages = str(directory / "packages")
    if Path(packages).is_dir() and packages not in sys.path:
        sys.path.append(packages)


def prepare_pdf_runtime(directory):
    """Initialize native libraries on the MCP main thread before serving stdio."""
    if not (directory / "evidence.sqlite3").is_file():
        return
    _add_local_packages(directory)
    try:
        for package in ("numpy", "onnxruntime", "tokenizers"):
            import_module(package)
    except (ImportError, OSError, RuntimeError):
        # Search can still fall back to the curated cards if these are unavailable.
        return


class Encoder:
    def __init__(self, assets):
        _add_local_packages(assets.parent)
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(assets / "model_quantized.onnx"), opts,
                                           providers=["CPUExecutionProvider"])
        self.names = {i.name for i in self.session.get_inputs()}

    def encode(self, texts, prefix):
        import numpy as np

        encodings = self.tokenizer.encode_batch([prefix + t for t in texts])
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.names:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self.session.run(None, feed)[0]
        pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype("<f4")


@lru_cache(maxsize=2)
def cached_encoder(assets):
    return Encoder(assets)


# Serialize first loads and small CPU inference batches across concurrent chat requests.
_model_lock = Lock()


def retrieve(directory, question, labels):
    path = Path(directory) / "evidence.sqlite3"
    if not path.is_file():
        return None
    try:
        _add_local_packages(path.parent)
        import numpy as np

        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN")
            version = conn.execute("SELECT version FROM metadata").fetchone()
            if not version or version[0] != INDEX_VERSION:
                return None
            topics = list(conn.execute("SELECT label, vector FROM topics ORDER BY label"))
            passages = list(conn.execute("SELECT * FROM passages ORDER BY id"))
        with _model_lock:
            try:
                encoder = cached_encoder(path.parent / "assets")
                query = encoder.encode([question], "query: ")[0]
            except Exception:
                # Rust tokenizer and native ONNX bindings use different exception classes.
                return None
    except (ImportError, OSError, ValueError, RuntimeError, sqlite3.Error):
        return None

    def score(row):
        return float(np.dot(query, np.frombuffer(row["vector"], dtype="<f4")))

    if not labels:
        candidates = topics
        red = re.search("붉|빨간|빨강|빨갛|적색|새빨", question)
        flashing = re.search("깜빡|깜박|번쩍|반짝|점멸|플래시", question)
        if red and flashing:
            # An extended event requires evidence of duration as well as color.
            extended = re.search(r"오래|오랫|계속|내내|한참|지속|연장|동안|끊임|이어|길게|몇\s*초", question)
            label = "적색 연장" if extended else "적색 플래시"
            candidates = [t for t in topics if t["label"] == label]
        ranked = sorted(((score(t), t["label"]) for t in candidates), reverse=True)
        if not ranked or ranked[0][0] < 0.82:
            return {"topic": None, "hits": []}
        ambiguous = len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.002
        shared_area = not red and re.search("면적|한구석|가장자리|화면 일부|일부분", question)
        if not ambiguous and not shared_area:
            labels = [ranked[0][1]]
    ranked_hits = []
    for p in passages:
        match = set(json.loads(p["labels"])).intersection(labels)
        if match or not labels:
            ranked_hits.append((score(p), dict(p), match))
    ranked_hits.sort(key=lambda x: x[0], reverse=True)
    # Include evidence for each selected label before filling the remaining places.
    picked = {}
    for label in labels:
        first = next((p for _, p, match in ranked_hits if label in match), None)
        if first:
            picked[first["id"]] = first
    for _, p, _ in ranked_hits:
        if len(picked) >= max(3, len(labels)):
            break
        picked[p["id"]] = p
    for p in picked.values():
        del p["vector"]
    return {"topic": labels[0] if labels else None, "hits": list(picked.values())}
