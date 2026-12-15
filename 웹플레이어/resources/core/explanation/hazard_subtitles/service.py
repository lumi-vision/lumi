"""Local files -> one still per detector interval -> short hazard subtitles.

The source video is never copied, uploaded or deleted. Only a representative
JPEG and hazard types are sent to the explicitly configured Gemini provider.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shared.config import Settings
from shared.media_identity import MediaIdentity, identify_media
from shared.media import probe_video
from .contracts import DescribedHazard, Hazard, SubtitleResult, build_cues, clean_description, to_srt
from .gemini import CaptionError, GeminiCaptioner, PROMPT_VERSION
from .media import MediaError, extract_jpeg
from .detector import DetectorError, REVISION, detect_hazards, detector_ready
from .rag import HazardRag
from .rag_generator import GeminiRagGenerator

VIDEO_SUFFIXES = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".wmv",
    ".mpg", ".mpeg", ".ts", ".mts", ".m2ts", ".ogv",
}


MEDIA_CHANGED = ("영상 파일이 바뀌었거나, 영상 식별 방식이 바뀌기 전(2026-12-11)에 저장된 기록이에요. "
                 "영상을 다시 분석해 주세요.")


class MediaMissingError(ValueError):
    """영상 파일이 그 경로에 없다(옮겨졌거나 지워졌다)."""


def resolve_media(video_path: str | Path, allowed_dirs, expected: str | None = None) -> MediaIdentity:
    """허용 폴더 안의 일반 영상 파일만 식별한다. expected가 있으면 파일이 바뀌지 않았는지도 확인한다."""
    try:
        path = Path(video_path).expanduser().resolve(strict=True)
        roots = tuple(Path(root).expanduser().resolve() for root in allowed_dirs)
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError("영상이 LUMI_ALLOWED_DIRS의 허용 폴더 밖에 있습니다.")
        if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError("지원하는 일반 영상 파일을 선택하세요.")
        identity = identify_media(path)
    except FileNotFoundError as exc:
        raise MediaMissingError("영상 파일이 그 위치에 없습니다(옮겨졌거나 지워졌을 수 있어요).") from exc
    except (OSError, RuntimeError) as exc:
        raise ValueError("로컬 영상 파일을 읽을 수 없습니다.") from exc
    if expected is not None and identity.media_id != expected:
        # 2026-12-11부터 media_id는 영상 내용의 sha256이다(백로그 15). 그 전의 기록(경로·크기·수정 시각 기준)도
        # 여기서 다르게 나온다. 옛 기록은 옮기지 않고 다시 분석하도록 안내한다.
        raise ValueError(MEDIA_CHANGED)
    return identity


class LocalSubtitleService:
    def __init__(self, root_settings: Settings, *, captioner: Any = None,
                 free_project_confirmed: bool | None = None, daily_requests: int | None = None,
                 rag_generator: Any = None) -> None:
        self.settings = root_settings
        self.model = root_settings.gemini_model
        self.daily_requests = (int(os.getenv("LUMI_DAILY_CAPTION_REQUESTS", "20"))
                               if daily_requests is None else daily_requests)
        if not 1 <= self.daily_requests <= 10000:
            raise ValueError("일일 자막 요청 제한은 1~10000이어야 합니다.")
        confirmed = (os.getenv("LUMI_GEMINI_FREE_PROJECT_CONFIRMED", "false").lower() == "true"
                     if free_project_confirmed is None else free_project_confirmed)
        key = os.getenv("LUMI_GEMINI_API_KEY", "") or root_settings.gemini_api_key
        self.captioner = captioner
        self.configuration_message: str | None = None
        if not confirmed:
            self.configuration_message = "결제가 연결되지 않은 Gemini 무료 프로젝트인지 확인한 뒤 설정하세요."
        elif not key and captioner is None:
            self.configuration_message = "Gemini API 키를 로컬 .env에 설정한 뒤 서버를 재시작하세요."
        elif captioner is None:
            self.captioner = GeminiCaptioner(key, self.model)
        self.data_dir = root_settings.data_dir / "hazard_subtitles"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.data_dir / "subtitles.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, media_id TEXT, source_path TEXT, status TEXT,
                stage TEXT, progress INTEGER, error TEXT, result TEXT
            );
            CREATE TABLE IF NOT EXISTS captions (id TEXT PRIMARY KEY, description TEXT);
            CREATE TABLE IF NOT EXISTS usage (day TEXT PRIMARY KEY, requests INTEGER);
        """)
        self.db.execute("UPDATE jobs SET status='failed', stage='interrupted', error=? WHERE status IN ('queued','running')",
                        ("서버가 재시작되어 작업이 중단되었습니다. 명시적으로 다시 시도하세요.",))
        self.db.commit()
        self.tasks: dict[str, asyncio.Task] = {}
        self.job_slots = asyncio.Semaphore(1)
        self.start_lock = asyncio.Lock()
        self.closed = False
        if rag_generator is None and isinstance(self.captioner, GeminiCaptioner) and not self.configuration_message:
            rag_generator = GeminiRagGenerator(key, self.model)
        self.rag = HazardRag(self.data_dir, self.model, self._consume_request,
                             generator=rag_generator, configuration_message=self.configuration_message)

    def _row(self, query: str, values: tuple = ()) -> sqlite3.Row | None:
        with self.lock:
            return self.db.execute(query, values).fetchone()

    def _write(self, query: str, values: tuple = ()) -> None:
        with self.lock, self.db:
            self.db.execute(query, values)

    def _identity(self, video_path: str | Path, expected: str | None = None) -> MediaIdentity:
        return resolve_media(video_path, self.settings.allowed_dirs, expected)

    @staticmethod
    def _job_id(value: str) -> str:
        if not re.fullmatch(r"[a-f0-9]{64}", value):
            raise ValueError("서버가 발급한 자막 작업 ID를 사용하세요.")
        return value

    def capabilities(self) -> dict[str, Any]:
        row = self._row("SELECT requests FROM usage WHERE day=?", (datetime.now(timezone.utc).date().isoformat(),))
        return {
            "feature": "hazard_subtitles", "ready": self.configuration_message is None,
            "configuration_message": self.configuration_message, "provider": "gemini",
            "model": self.model, "lead_ms": 3000, "description_max_chars": 30,
            "input": "allowed_local_video_path", "uploads_required": False,
            "auto_detection": detector_ready(), "detector_revision": REVISION,
            "detector_device": os.getenv("LUMI_DETECTOR_DEVICE", "cpu"),
            "daily_request_limit": self.daily_requests,
            "daily_requests_used": row["requests"] if row else 0,
            "billing_verification": "operator_confirmation_required; not verified by API key",
            "rag_enabled": self.rag.generator is not None and not self.configuration_message,
            "rag_mode": "graph_retrieval_augmented_generation",
            "rag_scope": "type_meaning", "rag_explanation_max_chars": 180,
            "rag_max_output_tokens": 256,
        }

    async def start(self, video_path: str, hazards: list[Hazard] | None = None, retry_failed: bool = False) -> dict[str, Any]:
        if self.closed:
            raise ValueError("자막 서버가 종료 중입니다.")
        if hazards is not None and len(hazards) > 100:
            raise ValueError("한 번에 위험 구간은 최대 100개입니다.")
        validated = [Hazard.model_validate(h) for h in hazards] if hazards is not None else []
        normalized = sorted({h.model_dump_json(): h for h in validated}.values(),
                            key=lambda h: (h.start_ms, h.end_ms, h.risk_types))
        if hazards is None:
            if not detector_ready():
                raise DetectorError("로컬 루미 검출 환경이 없습니다. 설치 설정을 확인하세요.")
            normalized = None
        identity = await asyncio.to_thread(self._identity, video_path)
        payload = {"media_id": identity.media_id, "hazards": [h.model_dump() for h in normalized] if normalized is not None else None,
                   "detector_revision": REVISION if normalized is None else "manual",
                   "model": self.model, "prompt": PROMPT_VERSION, "pipeline": "local-hazard-subtitles-v2-evidence" if normalized is None else "local-hazard-subtitles-v1"}
        job_id = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        async with self.start_lock:
            if self.closed:
                raise ValueError("자막 서버가 종료 중입니다.")
            existing = self._row("SELECT * FROM jobs WHERE id=?", (job_id,))
            if existing and existing["status"] == "completed":
                try:
                    cached_result = self.result(job_id)
                except (ValueError, TypeError):
                    self._write("UPDATE jobs SET status='failed', stage='failed', result=NULL, error=? WHERE id=?",
                                ("저장된 자막이 유효하지 않습니다. 명시적으로 다시 분석하세요.", job_id))
                    existing = self._row("SELECT * FROM jobs WHERE id=?", (job_id,))
                else:
                    risk_types = [name for event in cached_result["events"] for name in event["risk_types"]]
                    if self.rag.needs_generation(risk_types, retry_failed):
                        if sum(not task.done() for task in self.tasks.values()) >= 4:
                            raise ValueError("분석 대기열이 가득 찼습니다.")
                        self._write("UPDATE jobs SET status='queued', stage='rag_generation', progress=95 WHERE id=?", (job_id,))
                        task = asyncio.create_task(self._rag_only(job_id, identity, risk_types, retry_failed))
                        self.tasks[job_id] = task
                        task.add_done_callback(lambda finished: self.tasks.pop(job_id, None)
                                               if self.tasks.get(job_id) is finished else None)
                        return {"job_id": job_id, "media_id": identity.media_id, "status": "queued", "cached": True}
            if existing and not (retry_failed and existing["status"] in ("failed", "cancelled")):
                return {"job_id": job_id, "media_id": identity.media_id, "status": existing["status"],
                        "cached": existing["status"] == "completed"}
            if normalized and self.configuration_message:
                raise ValueError(self.configuration_message)
            if sum(not task.done() for task in self.tasks.values()) >= 4:
                raise ValueError("분석 대기열이 가득 찼습니다. 진행 중인 작업이 끝난 뒤 다시 요청하세요.")
            if not existing and self._row("SELECT COUNT(*) AS n FROM jobs")["n"] >= 1000:
                raise ValueError("자막 작업 저장 한도에 도달했습니다.")
            self._write("INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, 'queued', 'queued', 0, NULL, NULL)",
                        (job_id, identity.media_id, str(Path(video_path).expanduser().absolute())))
            task = asyncio.create_task(self._run(job_id, identity, normalized, retry_failed))
            self.tasks[job_id] = task
            task.add_done_callback(lambda finished: self.tasks.pop(job_id, None)
                                   if self.tasks.get(job_id) is finished else None)
        return {"job_id": job_id, "media_id": identity.media_id, "status": "queued", "cached": False}

    def _consume_request(self) -> None:
        day = datetime.now(timezone.utc).date().isoformat()
        with self.lock, self.db:
            self.db.execute("INSERT OR IGNORE INTO usage VALUES (?, 0)", (day,))
            used = self.db.execute("SELECT requests FROM usage WHERE day=?", (day,)).fetchone()[0]
            if used >= self.daily_requests:
                raise CaptionError("서버의 일일 AI 설명 요청 한도에 도달했습니다.")
            self.db.execute("UPDATE usage SET requests=requests+1 WHERE day=?", (day,))

    async def _run(self, job_id: str, identity: MediaIdentity, hazards: list[Hazard] | None, retry_failed: bool = False) -> None:
        try:
            async with self.job_slots:
                row = self._row("SELECT source_path FROM jobs WHERE id=?", (job_id,))
                source = row["source_path"]
                current = await asyncio.to_thread(self._identity, source, identity.media_id)
                self._write("UPDATE jobs SET status='running', stage='probe' WHERE id=?", (job_id,))
                metadata = await probe_video(Path(current.path), self.settings.ffmpeg_path, self.settings.ffprobe_path)
                measurements = {}
                if hazards is None:
                    self._write("UPDATE jobs SET stage='detecting_risks', progress=5 WHERE id=?", (job_id,))
                    hazards, detector_info = await detect_hazards(Path(current.path))
                    measurements = detector_info.get('measurements', {})
                    await asyncio.to_thread(self._identity, source, identity.media_id)
                if hazards and self.configuration_message:
                    raise CaptionError(self.configuration_message)
                if len(hazards) > 100:
                    raise CaptionError("루미가 검출한 위험 구간이 100개를 초과했습니다. 영상을 나누어 분석하세요.")
                if any(h.end_ms > metadata.duration_ms for h in hazards):
                    raise CaptionError("위험 구간이 원본 영상의 길이를 초과했습니다.")
                events = []
                for index, hazard in enumerate(hazards):
                    await asyncio.to_thread(self._identity, source, identity.media_id)
                    self._write("UPDATE jobs SET stage='extracting' WHERE id=?", (job_id,))
                    requested_ms = (hazard.start_ms + hazard.end_ms) // 2
                    image = await extract_jpeg(Path(current.path), requested_ms, self.settings.ffmpeg_path)
                    await asyncio.to_thread(self._identity, source, identity.media_id)
                    fingerprint = json.dumps({"image": hashlib.sha256(image).hexdigest(), "risk_types": hazard.risk_types,
                                              "model": self.model, "prompt": PROMPT_VERSION}, sort_keys=True)
                    caption_key = hashlib.sha256(fingerprint.encode()).hexdigest()
                    cached = self._row("SELECT description FROM captions WHERE id=?", (caption_key,))
                    if cached:
                        description = clean_description(cached["description"])
                    else:
                        self._write("UPDATE jobs SET stage='describing' WHERE id=?", (job_id,))
                        self._consume_request()
                        description = clean_description(await self.captioner.describe(image, hazard.risk_types))
                        await asyncio.to_thread(self._identity, source, identity.media_id)
                        self._write("INSERT OR REPLACE INTO captions VALUES (?, ?)", (caption_key, description))
                        self._write("DELETE FROM captions WHERE rowid NOT IN (SELECT rowid FROM captions ORDER BY rowid DESC LIMIT 2000)")
                    events.append(DescribedHazard(**hazard.model_dump(),
                                                 measurements=measurements.get(f"{hazard.start_ms}-{hazard.end_ms}", {}),
                                                 event_id=f"event-{index + 1}",
                                                 warning_start_ms=max(0, hazard.start_ms - 3000),
                                                 representative_ms=requested_ms, description=description))
                    self._write("UPDATE jobs SET progress=? WHERE id=?", (int((index + 1) / len(hazards) * 95), job_id))
                await asyncio.to_thread(self._identity, source, identity.media_id)
                result = SubtitleResult(media_id=identity.media_id, model=self.model, duration_ms=metadata.duration_ms,
                                        metadata=metadata, events=events, subtitles=build_cues(events))
                self._write("UPDATE jobs SET stage='rag_generation', progress=97 WHERE id=?", (job_id,))
                await self.rag.generate([name for event in events for name in event.risk_types], retry_failed)
                await asyncio.to_thread(self._identity, source, identity.media_id)
                self._write("UPDATE jobs SET status='completed', stage='completed', progress=100, result=? WHERE id=?",
                            (result.model_dump_json(), job_id))
        except asyncio.CancelledError:
            self._write("UPDATE jobs SET status='cancelled', stage='cancelled' WHERE id=?", (job_id,))
            raise
        except Exception as exc:
            message = str(exc) if isinstance(exc, (CaptionError, MediaError, DetectorError)) else "자막 생성 중 영상 변경 또는 처리 오류가 발생했습니다."
            self._write("UPDATE jobs SET status='failed', stage='failed', error=? WHERE id=?", (message, job_id))

    async def _rag_only(self, job_id: str, identity: MediaIdentity, risk_types: list[str], retry_failed: bool) -> None:
        """Upgrade a completed video result without decoding/detecting/captioning it again."""
        try:
            async with self.job_slots:
                self._write("UPDATE jobs SET status='running', stage='rag_generation' WHERE id=?", (job_id,))
                await asyncio.to_thread(self._identity, identity.path, identity.media_id)
                await self.rag.generate(risk_types, retry_failed)
                await asyncio.to_thread(self._identity, identity.path, identity.media_id)
                self._write("UPDATE jobs SET status='completed', stage='completed', progress=100 WHERE id=?", (job_id,))
        except asyncio.CancelledError:
            self._write("UPDATE jobs SET status='cancelled', stage='cancelled' WHERE id=?", (job_id,))
            raise
        except Exception:
            self._write("UPDATE jobs SET status='failed', stage='failed', error=? WHERE id=?",
                        ("RAG 설명 갱신 중 오류가 발생했습니다.", job_id))

    def status(self, job_id: str) -> dict[str, Any]:
        row = self._row("SELECT * FROM jobs WHERE id=?", (self._job_id(job_id),))
        if row is None:
            raise ValueError("자막 작업을 찾을 수 없습니다.")
        return {"job_id": job_id, "media_id": row["media_id"], "status": row["status"],
                "stage": row["stage"], "progress": row["progress"], "error_message": row["error"]}

    def result(self, job_id: str, format: str = "json") -> dict[str, Any]:
        row = self._row("SELECT * FROM jobs WHERE id=?", (self._job_id(job_id),))
        if row is None or row["status"] != "completed":
            raise ValueError("완료된 자막 작업의 결과만 조회할 수 있습니다.")
        self._identity(row["source_path"], row["media_id"])
        result = SubtitleResult.model_validate_json(row["result"])
        if result.media_id != row["media_id"] or result.model != self.model:
            raise ValueError("저장된 결과의 영상 또는 모델이 일치하지 않습니다.")
        if format == "srt":
            return {"media_id": result.media_id, "format": "srt", "text": to_srt(result.subtitles)}
        if format != "json":
            raise ValueError("format은 json 또는 srt여야 합니다.")
        payload = result.model_dump(mode="json")
        knowledge = self.rag.read([risk_type for event in result.events for risk_type in event.risk_types])
        payload["hazard_explanations"] = knowledge["explanations"]
        payload["hazard_knowledge_version"] = knowledge["knowledge_version"]
        return payload

    async def generate_type_explanations(self, risk_types: list[str], retry_failed: bool = False) -> dict:
        return await self.rag.generate(risk_types, retry_failed)

    def rag_trace(self, trace_id: str) -> dict:
        return self.rag.trace(trace_id)

    async def cancel(self, job_id: str) -> dict[str, Any]:
        self.status(job_id)
        task = self.tasks.get(job_id)
        cancelled = task is not None and not task.done()
        if cancelled:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self._write("UPDATE jobs SET status='cancelled', stage='cancelled' WHERE id=? AND status IN ('queued','running')", (job_id,))
        return {**self.status(job_id), "cancelled": cancelled}

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        tasks = list(self.tasks.items())
        for _, task in tasks:
            task.cancel()
        await asyncio.gather(*(task for _, task in tasks), return_exceptions=True)
        for job_id, _ in tasks:
            self._write("UPDATE jobs SET status='cancelled', stage='cancelled' WHERE id=? AND status IN ('queued','running')", (job_id,))
        self.rag.close()
        self.db.close()
