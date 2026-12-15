"""Persistent, cancellable background analysis jobs.

All expensive work and SQLite I/O run outside the MCP request's event loop.
Only completed jobs are eligible for the persistent cache.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shared.config import Settings
from shared.media_identity import identify_media
from shared.schemas import (
    AnalysisOptions, AnalysisResult, CancelAnalysisResponse,
    JobStatusResponse, StartAnalysisResponse,
)
from apps.mcp_server.features.scene_caption import MockCaptionProvider, SceneCaptionProvider
from shared.media import extract_frames, probe_video
from apps.mcp_server.agent import AnalysisAgent, create_provider
from apps.mcp_server.mcp_registry import ExternalToolRegistry


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    """Short-lived connections allow safe worker-thread SQLite access."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "lumi.sqlite3"
        self._lock = threading.RLock()
        with self._connect() as conn:
            conn.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS media (
                    media_id TEXT PRIMARY KEY, path TEXT NOT NULL,
                    size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY, media_id TEXT NOT NULL,
                    feature TEXT NOT NULL, model_version TEXT NOT NULL,
                    options_json TEXT NOT NULL, cache_key TEXT NOT NULL,
                    status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0,
                    error_message TEXT, result_json TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS jobs_cache ON jobs(cache_key, status);
            """)
            if "stage" not in {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}:
                conn.execute("ALTER TABLE jobs ADD COLUMN stage TEXT")
            # A process restart cannot safely resume an arbitrary provider call.
            conn.execute(
                "UPDATE jobs SET status='failed', error_message=?, updated_at=? "
                "WHERE status IN ('queued','running')",
                ("Server restarted before analysis finished. Please retry.", _now()),
            )

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown analysis job: {job_id}")
        return dict(row)

    def cached(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE cache_key=? AND status='completed' "
                "AND result_json IS NOT NULL ORDER BY created_at DESC LIMIT 1",
                (cache_key,),
            ).fetchone()
        return dict(row) if row else None

    def invalidate_cache(self, job_id: str, error: str) -> None:
        """Explicit recovery transition for a formerly completed cache record."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status='failed', progress=0, error_message=?, "
                "result_json=NULL, updated_at=? WHERE job_id=? AND status='completed'",
                (f"Cached artifacts are invalid: {error}", _now(), job_id),
            )

    def artifact_directory(self, *components: str) -> Path:
        root = self.data_dir.resolve()
        directory = root.joinpath(*components).resolve()
        if not directory.is_relative_to(root):
            raise ValueError("Analysis artifact directory escapes the configured data directory.")
        return directory

    def validate_cached(self, row: dict[str, Any], media_id: str, feature: str,
                        model_version: str, options: AnalysisOptions) -> AnalysisResult:
        result = AnalysisResult.model_validate_json(row["result_json"])
        if (result.media_id != media_id or result.feature != feature
                or result.model_version != model_version
                or row["media_id"] != media_id or row["feature"] != feature
                or row["model_version"] != model_version):
            raise ValueError("Cached result identity, feature or model version does not match.")
        if not options.extract_frames and result.frames:
            raise ValueError("Cached frames do not match the requested extraction settings.")
        if options.extract_frames:
            if not result.frames:
                raise ValueError("Cached result has no representative frames.")
            frame_root = self.artifact_directory("frames", row["cache_key"])
            for sample in result.frames:
                # Reject lexical escapes before following a possibly remote path.
                path = Path(os.path.abspath(sample.path))
                if not path.is_relative_to(frame_root):
                    raise ValueError("Cached frame path escapes its analysis artifact directory.")
                resolved = path.resolve(strict=True)
                if not resolved.is_relative_to(frame_root):
                    raise ValueError("Cached frame symlink escapes its analysis artifact directory.")
                if not resolved.is_file() or resolved.stat().st_size == 0:
                    raise ValueError("Cached representative frame is missing or empty.")
        return result

    def add(self, identity: Any, feature: str, model_version: str,
            options: AnalysisOptions, cache_key: str) -> str:
        job_id, now = uuid.uuid4().hex, _now()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO media VALUES (?,?,?,?,?)",
                (identity.media_id, str(identity.path), identity.size, identity.mtime_ns, now),
            )
            conn.execute(
                "INSERT INTO jobs (job_id,media_id,feature,model_version,options_json,"
                "cache_key,status,progress,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (job_id, identity.media_id, feature, model_version,
                 options.model_dump_json(), cache_key, "queued", 0, now, now),
            )
        return job_id

    def update(self, job_id: str, status: str, progress: float,
               error: str | None = None, result: AnalysisResult | None = None,
               stage: str | None = None) -> None:
        serialized = result.model_dump_json() if result is not None else None
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, progress=?, error_message=?, "
                "result_json=COALESCE(?,result_json), stage=COALESCE(?,stage), updated_at=? WHERE job_id=? "
                "AND status IN ('queued','running')",
                (status, progress, error, serialized, stage, _now(), job_id),
            )

    def write_json(self, cache_key: str, result: AnalysisResult) -> None:
        folder = self.artifact_directory("results")
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{cache_key}.json"
        temporary = target.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(result.model_dump_json(indent=2), encoding="utf-8")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


class JobManager:
    def __init__(self, settings: Settings, provider: SceneCaptionProvider | None = None):
        self.settings = settings
        self.registry = ExternalToolRegistry(settings.mcp_servers_file)
        self.provider = provider or create_provider(settings, self.registry)
        self.agent = AnalysisAgent(settings, self.provider, self.registry)
        if settings.model_version and settings.model_version != self.provider.model_version:
            raise ValueError(
                f"Configured model version {settings.model_version!r} does not match "
                f"provider version {self.provider.model_version!r}."
            )
        self.store = JobStore(settings.data_dir)
        self._tasks: dict[str, asyncio.Task] = {}
        self._inflight: dict[str, str] = {}
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_jobs)
        self._closed = False

    def _validate_path(self, video_path: str) -> Any:
        try:
            path = Path(video_path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"Video file does not exist or cannot be resolved: {video_path}") from exc
        roots = tuple(Path(root).expanduser().resolve() for root in self.settings.allowed_dirs)
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError("Video path is outside LUMI_ALLOWED_DIRS. Add its containing directory to .env.")
        if not path.is_file():
            raise ValueError("Video path must refer to a regular file.")
        if path.suffix.lower() not in {
            ".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".wmv",
            ".mpg", ".mpeg", ".ts", ".mts", ".m2ts", ".ogv",
        }:
            raise ValueError(f"Unsupported video extension: {path.suffix or '(none)'}")
        return identify_media(path)

    def _cache_key(self, media_id: str, feature: str, options: AnalysisOptions) -> str:
        payload = {
            "media_id": media_id, "feature": feature,
            "model_version": self.provider.model_version,
            "options": options.model_dump(mode="json"), "pipeline_version": 2,
            "provider_config": getattr(self.provider, "cache_identity", {}),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    async def start(self, video_path: str, feature: str = "scene_caption",
                    options: AnalysisOptions | None = None) -> StartAnalysisResponse:
        if feature != "scene_caption":
            raise ValueError(f"Unsupported feature: {feature}. Available: scene_caption")
        if not getattr(self.provider, "ready", True):
            raise ValueError(self.provider.configuration_message)
        options = options or AnalysisOptions(scene_detection=self.settings.scene_detection)
        identity = await asyncio.to_thread(self._validate_path, video_path)
        key = self._cache_key(identity.media_id, feature, options)
        async with self._lock:
            if self._closed:
                raise ValueError("Analysis server is shutting down.")
            cached = await asyncio.to_thread(self.store.cached, key)
            if cached:
                try:
                    result = await asyncio.to_thread(
                        self.store.validate_cached, cached, identity.media_id, feature,
                        self.provider.model_version, options,
                    )
                except (ValueError, OSError) as exc:
                    await asyncio.to_thread(self.store.invalidate_cache, cached["job_id"], str(exc))
                else:
                    # SQLite is authoritative. Re-export atomically so deleted or
                    # edited JSON copies heal without re-running video analysis.
                    await asyncio.to_thread(self.store.write_json, key, result)
                    return StartAnalysisResponse(job_id=cached["job_id"], media_id=identity.media_id,
                                                 status="completed", cached=True)
            if key in self._inflight:
                row = await asyncio.to_thread(self.store.get, self._inflight[key])
                return StartAnalysisResponse(job_id=row["job_id"], media_id=identity.media_id,
                                             status=row["status"], cached=False)
            job_id = await asyncio.to_thread(
                self.store.add, identity, feature, self.provider.model_version, options, key,
            )
            task = asyncio.create_task(self._run(job_id, identity, options, key),
                                       name=f"lumi-analysis-{job_id}")
            self._tasks[job_id] = task
            self._inflight[key] = job_id
            # A task cancelled before its first instruction never reaches the
            # coroutine's finally block. Always remove its in-memory cache entry.
            task.add_done_callback(lambda finished: self._discard_job(job_id, key))
            return StartAnalysisResponse(job_id=job_id, media_id=identity.media_id,
                                         status="queued", cached=False)

    def _discard_job(self, job_id: str, cache_key: str) -> None:
        self._tasks.pop(job_id, None)
        if self._inflight.get(cache_key) == job_id:
            self._inflight.pop(cache_key, None)

    async def _run(self, job_id: str, identity: Any,
                   options: AnalysisOptions, cache_key: str) -> None:
        progress = 0
        try:
            async with self._semaphore:
                progress = 5
                await asyncio.to_thread(self.store.update, job_id, "running", progress)
                current = await asyncio.to_thread(self._validate_path, str(identity.path))
                if current.media_id != identity.media_id:
                    raise ValueError("Video file changed before analysis started. Please retry.")
                metadata = await probe_video(Path(identity.path), self.settings.ffmpeg_path,
                                             self.settings.ffprobe_path)
                progress = 20
                await asyncio.to_thread(self.store.update, job_id, "running", progress)
                async def report(stage, percent):
                    nonlocal progress
                    progress = percent
                    await asyncio.to_thread(self.store.update, job_id, "running", progress, stage=stage)
                output = await self.agent.run(
                    Path(identity.path), metadata, options,
                    self.store.artifact_directory("frames", cache_key), extract_frames, report,
                )
                current = await asyncio.to_thread(self._validate_path, str(identity.path))
                if current.media_id != identity.media_id:
                    raise ValueError("Video file changed during analysis. Please retry.")
                result = AnalysisResult(
                    media_id=identity.media_id, feature="scene_caption",
                    model_version=self.provider.model_version, results=output.captions,
                    metadata=metadata, frames=output.frames,
                    is_mock=isinstance(self.provider, MockCaptionProvider),
                    scenes=output.scenes, agent_trace=output.trace,
                )
                # Serialize finalization with cancellation: a cancelled job cannot
                # subsequently be overwritten as completed by a worker-thread write.
                async with self._lock:
                    progress = 95
                    await asyncio.to_thread(self.store.write_json, cache_key, result)
                    await asyncio.to_thread(self.store.update, job_id, "completed", 100, None, result)
        except asyncio.CancelledError:
            await asyncio.to_thread(self.store.update, job_id, "cancelled", progress)
        except Exception as exc:
            await asyncio.to_thread(self.store.update, job_id, "failed", progress, str(exc))
        finally:
            self._discard_job(job_id, cache_key)

    async def status(self, job_id: str) -> JobStatusResponse:
        row = await asyncio.to_thread(self.store.get, job_id)
        return JobStatusResponse(job_id=job_id, media_id=row["media_id"],
                                 status=row["status"], progress=row["progress"],
                                 error_message=row["error_message"], stage=row.get("stage"))

    async def result(self, job_id: str) -> AnalysisResult:
        row = await asyncio.to_thread(self.store.get, job_id)
        if row["status"] != "completed" or not row["result_json"]:
            raise ValueError(f"Analysis result is unavailable: job status is {row['status']}.")
        return AnalysisResult.model_validate_json(row["result_json"])

    async def cancel(self, job_id: str) -> CancelAnalysisResponse:
        async with self._lock:
            row = await asyncio.to_thread(self.store.get, job_id)
            if row["status"] in {"completed", "failed", "cancelled"}:
                return CancelAnalysisResponse(job_id=job_id, status=row["status"],
                                              cancelled=row["status"] == "cancelled")
            task = self._tasks.get(job_id)
            if task:
                task.cancel()
            await asyncio.to_thread(self.store.update, job_id, "cancelled", row["progress"])
        if task:
            await asyncio.gather(task, return_exceptions=True)
        final = await asyncio.to_thread(self.store.get, job_id)
        return CancelAnalysisResponse(job_id=job_id, status=final["status"],
                                      cancelled=final["status"] == "cancelled")

    async def close(self) -> None:
        self._closed = True
        for job_id in list(self._tasks):
            await self.cancel(job_id)
