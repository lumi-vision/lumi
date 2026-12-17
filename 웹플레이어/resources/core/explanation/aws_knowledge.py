"""Knowledge requests use the same encrypted, time-limited relay as visual observations."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import time

from shared.paths import APP_ROOT, REPO_ROOT
from .contracts import SegmentRecord, SkipSubtitle
from .store import _record_json
from .hazard_subtitles.openai_client import OpenAIError, relay_config, relay_post

log = logging.getLogger("lumi.knowledge")
SETTINGS = REPO_ROOT / "relay.json"
_retry_at = 0.0


def configured(pipeline):
    # Only the configured player's own store participates. Never export test or custom stores.
    root = APP_ROOT if REPO_ROOT.name == "resources" else REPO_ROOT
    folder = getattr(getattr(pipeline, "settings", None), "data_dir", None)
    return SETTINGS.is_file() and folder is not None and Path(folder).resolve() == (root / "data").resolve()


async def _invoke(payload: bytes):
    config = relay_config()
    if config is None:
        raise OSError("Relay configuration unavailable")
    response = await relay_post(config, "knowledge", payload.decode("utf8"), [], 52)
    return response.json()


async def ask(record: SegmentRecord, job_id: str, question: str, *, caption=False):
    global _retry_at
    if not SETTINGS.is_file() or time.monotonic() < _retry_at:
        return None
    try:
        data = json.loads(_record_json(record))
        # No local diagnostics, transcripts, neighbouring scenes, paths or frame images.
        data.update(agent=None, errors={})
        data["evidence"].update(adjacent=None, transcript=None, gradcam=None)
        payload = json.dumps(dict(record=data, job_id=job_id, question=question), ensure_ascii=False).encode()
        if len(payload) > 196608 or len(question) > 600:
            return None
        out = await _invoke(payload)
        segment = record.segment
        if out.get("segment_id") != segment.segment_id:
            raise ValueError("Mismatched segment")
        answer = out["answer"]
        info = answer["pipeline"]
        if (info.get("job_id") != job_id or info.get("scope") != "segment"
                or info.get("segment_id") != segment.segment_id
                or info.get("engine", {}).get("name") != segment.model.name
                or not isinstance(answer.get("text"), str) or not answer["text"].strip()):
            raise ValueError("Mismatched response")
        if caption:
            result = SkipSubtitle.model_validate(out["subtitle"])
            if len(result.scene_line) > 80:
                raise ValueError("Subtitle too long")
        else:
            # A knowledge-only response does not call a text generator.
            if answer.get("generation_error") == "저장된 관찰과 문헌을 사용합니다.":
                answer["generation_error"] = None
            result = answer
        log.info("Sydney knowledge relay %s OK", "caption" if caption else "chat")
        return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        if isinstance(exc, (OSError, OpenAIError)):
            _retry_at = time.monotonic() + 60
        log.warning("Sydney knowledge unavailable (%s), using local pipeline", type(exc).__name__)
        return None
