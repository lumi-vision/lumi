"""SQLite 구간 캐시와 작업 상태 (기존 service.py의 작업 저장·재시작 복구 방식을 따른다).

- 작업 ID = 캐시 키 = sha256(media_id + model_version + config_hash + source_path). 모델·설정이 바뀌면 새 작업이 된다.
- 결과는 경고 자막(SubtitleResult) 1행 + 구간(SegmentRecord) 여러 행으로 저장하고, 읽을 때 PipelineResult로 묶는다.
  근거 조회형 도구가 비어 있던 근거를 나중에 채우면 해당 구간 행만 갱신한다.
- 서버가 재시작되면 대기·실행 중이던 작업은 실패(interrupted)로 바꾸고 자동으로 다시 돌리지 않는다.
- 원본 영상은 저장하지 않는다. 경로는 같은 파일인지 다시 확인하는 데만 쓴다.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from core.explanation.hazard_subtitles.contracts import SubtitleResult

from .contracts import PipelineResult, SegmentRecord

MAX_JOBS = 1000
JOB_COLUMNS = ("status", "stage", "progress", "error", "model_version")


def cache_key(media_id: str, model_version: str, config_hash: str, *, source_path: str | None = None) -> str:
    key = {"media_id": media_id, "model_version": model_version, "config_hash": config_hash}
    if source_path is not None:
        key["source_path"] = source_path
    payload = json.dumps(key, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _record_json(record: SegmentRecord) -> str:
    data = record.model_dump(mode="json", by_alias=True)
    observation = record.evidence.pattern_observation
    if observation is not None:
        data["evidence"]["pattern_observation"] = observation.model_dump(mode="json", exclude_unset=True)
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class PipelineStore:
    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(folder / "pipeline.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, media_id TEXT, source_path TEXT, model_version TEXT, config_hash TEXT,
                status TEXT, stage TEXT, progress INTEGER, error TEXT, warning TEXT
            );
            CREATE TABLE IF NOT EXISTS segments (
                job_id TEXT, segment_id TEXT, record TEXT, PRIMARY KEY (job_id, segment_id)
            );
        """)
        with self.db:
            self.db.execute("UPDATE jobs SET status='failed', stage='interrupted', error=? "
                            "WHERE status IN ('queued','running')",
                            ("서버가 재시작되어 작업이 중단되었습니다. 명시적으로 다시 시도하세요.",))

    def job(self, job_id: str) -> sqlite3.Row | None:
        with self.lock:
            return self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()

    def job_count(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]

    def completed_jobs(self) -> list[sqlite3.Row]:
        """캘리브레이션 내보내기용: 완료된 작업(id, media_id, source_path)을 영상 경로 순으로."""
        with self.lock:
            return self.db.execute("SELECT id, media_id, source_path FROM jobs WHERE status='completed' "
                                   "ORDER BY source_path, id").fetchall()

    def create(self, job_id: str, media_id: str, source_path: str, model_version: str, config_hash: str) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM segments WHERE job_id=?", (job_id,))
            self.db.execute("INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?, 'queued', 'queued', 0, NULL, NULL)",
                            (job_id, media_id, source_path, model_version, config_hash))

    def update(self, job_id: str, *, only_active: bool = False, **fields: Any) -> None:
        if not fields or any(name not in JOB_COLUMNS for name in fields):
            raise ValueError("갱신할 수 없는 작업 필드입니다.")
        assignments = ", ".join(f"{name}=?" for name in fields)
        condition = " AND status IN ('queued','running')" if only_active else ""
        with self.lock, self.db:
            self.db.execute(f"UPDATE jobs SET {assignments} WHERE id=?{condition}", (*fields.values(), job_id))

    def complete(self, job_id: str, result: PipelineResult) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM segments WHERE job_id=?", (job_id,))
            self.db.executemany("INSERT INTO segments VALUES (?, ?, ?)", [
                (job_id, record.segment.segment_id, _record_json(record))
                for record in result.segments
            ])
            self.db.execute("UPDATE jobs SET status='completed', stage='completed', progress=100, error=NULL, "
                            "warning=? WHERE id=?", (result.warning.model_dump_json(), job_id))

    def result(self, job_id: str) -> PipelineResult:
        with self.lock:
            row = self.job(job_id)
            if row is None or row["status"] != "completed" or row["warning"] is None:
                raise ValueError("완료된 파이프라인 작업의 결과만 조회할 수 있습니다.")
            rows = self.db.execute("SELECT record FROM segments WHERE job_id=?", (job_id,)).fetchall()
        try:
            warning = SubtitleResult.model_validate_json(row["warning"])
            records = [SegmentRecord.model_validate_json(item["record"]) for item in rows]
            return PipelineResult.assemble(warning, records)
        except (ValidationError, ValueError) as exc:
            raise ValueError("저장된 파이프라인 결과가 유효하지 않습니다. 명시적으로 다시 분석하세요.") from exc

    def record(self, job_id: str, segment_id: str) -> SegmentRecord:
        with self.lock:
            row = self.db.execute("SELECT record FROM segments WHERE job_id=? AND segment_id=?",
                                  (job_id, segment_id)).fetchone()
        if row is None:
            raise ValueError("이 작업에서 해당 구간을 찾을 수 없습니다.")
        try:
            return SegmentRecord.model_validate_json(row["record"])
        except ValidationError as exc:
            raise ValueError("저장된 구간 기록이 유효하지 않습니다.") from exc

    def save_record(self, job_id: str, record: SegmentRecord, *, warning: SubtitleResult | None = None) -> None:
        """구간 행을 갱신한다. warning을 주면(에이전트 보강 후) 경고 자막도 같은 트랜잭션으로 바꾼다."""
        with self.lock, self.db:
            updated = self.db.execute("UPDATE segments SET record=? WHERE job_id=? AND segment_id=?",
                                      (_record_json(record), job_id, record.segment.segment_id))
            if updated.rowcount != 1:
                raise ValueError("이 작업에서 해당 구간을 찾을 수 없습니다.")
            if warning is not None:
                self.db.execute("UPDATE jobs SET warning=? WHERE id=? AND status='completed'",
                                (warning.model_dump_json(), job_id))

    def close(self) -> None:
        with self.lock:
            self.db.close()
