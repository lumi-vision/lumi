"""웹 작업 큐에서 판정과 보정을 실행하고 설명 파이프라인과 진행 상태를 공유한다."""

import asyncio
import logging
from datetime import datetime, timedelta
from time import monotonic

from apps.web_player.backend import (
    b2_runtime,
    integrations,
)
from apps.web_player.backend.contracts import (
    RUNNER_MODELS,
)
from apps.web_player.backend.db import now
from apps.web_player.backend.hazard_display import display_types
from apps.web_player.backend.pipeline_adapter import PipelineLink, correction_record

from core.engine.run import job_timeout

from .library import MediaLibrary

logger = logging.getLogger(__name__)


class JobWorker:
    def __init__(self, library: MediaLibrary, pipelines: PipelineLink, engine_cache):
        self.library = library
        self.pipelines = pipelines
        self.engine_cache = engine_cache
        self.queue = asyncio.Queue()
        self.active = {}

    def recover(self):
        for job in self.library.store.all("jobs"):
            if job["status"] in ("queued", "running"):
                interrupted = (
                    {
                        "correction": correction_record(
                            job["model_id"], job.get("analysis_mode", "verify"), "failed"
                        )
                    }
                    if job.get("correction")
                    else {}
                )
                self.library.store.patch(
                    "jobs",
                    job["id"],
                    status="failed",
                    stage="처리 중단",
                    error="서버가 재시작되었습니다. 다시 실행해 주세요.",
                    estimated_finish_at=None,
                    updated_at=now(),
                    **interrupted,
                )
        self.pipelines.recover(self.library.data / "results")

    async def execute(self, job):
        job_id = job["id"]
        analysis_mode = job.get("analysis_mode", "verify")
        hazard_types = job.get("hazard_types")
        is_analysis = job["kind"] == "analysis"
        lumi = RUNNER_MODELS.get(job.get("model_id")) if is_analysis else None
        local_lumi = bool(lumi and b2_runtime.local_python())
        stage = "모델 분석 중" if is_analysis else "자막 생성 중"
        if lumi:
            detail = "원본 검사 중" if analysis_mode == "detect" else "보정 및 재검사 중"
            stage = f"{lumi['name']} · {detail}"
        progress = 0 if local_lumi else None
        estimated_finish_at = None
        start_time = monotonic()
        started_at = now()

        def correction(status, result=None):
            """`correction` follows a LUMI job from here on; other models have none."""
            record = correction_record(job["model_id"], analysis_mode, status, result) if lumi else None
            return {"correction": record} if record else {}

        self.library.store.patch(
            "jobs",
            job_id,
            status="running",
            progress=progress,
            stage=stage,
            started_at=started_at,
            updated_at=started_at,
            estimated_finish_at=None,
            **correction("running"),
        )

        def update_progress(percent, detail):
            nonlocal progress, estimated_finish_at
            if progress is not None and percent < progress:
                return
            if percent >= 97:
                estimated_finish_at = None
            elif percent != progress:
                elapsed = monotonic() - start_time
                if elapsed >= 5 and percent >= 8:
                    remaining = elapsed * (100 - percent) / percent
                    estimated_finish_at = (
                        datetime.fromisoformat(now()) + timedelta(seconds=remaining)
                    ).isoformat()
            progress = percent
            self.library.store.patch(
                "jobs",
                job_id,
                preserve_order=True,
                progress=percent,
                estimated_finish_at=estimated_finish_at,
                stage=f"{lumi['name']} · {detail}",
            )

        out = self.library.data / "results" / job_id
        out.mkdir(exist_ok=True)
        try:
            timeout = job_timeout(job.get("model_id") if local_lumi else None, analysis_mode)
            async with asyncio.timeout(timeout):
                if job["kind"] == "analysis":
                    model = self.library.analysis_model(job["model_id"])
                    source = self.library.asset_path(
                        "videos", self.library.get_item("videos", job["video_id"])
                    )
                    if local_lumi:
                        analysis = asyncio.create_task(
                            b2_runtime.infer(
                                source,
                                out / "processed.mp4",
                                model["id"],
                                analysis_mode=analysis_mode,
                                hazard_types=hazard_types,
                                on_progress=update_progress,
                                cache=self.engine_cache,
                            )
                        )
                        # Skip captions come from the explanation pipeline; nothing describes frames here.
                        self.pipelines.begin(job, analysis, out, source)
                        result = await analysis
                    else:
                        payload = {
                            "source_url": self.library.source_url("videos", job["video_id"]),
                            "weights_url": None
                            if model.get("builtin")
                            else self.library.source_url("models", model["id"]),
                            "model_id": model["id"],
                            "format": model["format"],
                            "input_range": model["input_range"],
                            "job_id": job_id,
                        }
                        if analysis_mode == "detect":
                            payload["analysis_mode"] = analysis_mode
                        if hazard_types:
                            payload["hazard_types"] = hazard_types
                        result = await integrations.infer(payload, out)
                    if result["kind"] == "video":
                        result["url"] = f"/api/results/{job_id}/processed.mp4"
                        result.pop("filename", None)
                    for choice in result.get("verified_strengths", []):
                        choice["url"] = f"/api/results/{job_id}/{choice.pop('filename')}"
                else:
                    vtt = await integrations.subtitles(
                        {
                            "source_url": self.library.source_url("videos", job["video_id"]),
                            "language": job["language"],
                        }
                    )
                    (out / "subtitles.vtt").write_text(vtt, encoding="utf-8", newline="\n")
                    result = {"kind": "subtitles", "url": f"/api/results/{job_id}/subtitles.vtt"}
            stage = "완료"
            if analysis_mode == "detect":
                stage = f"원본 검사 완료 · 위험 구간 {len(result.get('danger_segments', []))}개"
            elif job.get("model_id") in RUNNER_MODELS:
                choices = result.get("verified_strengths", [])
                stage = (
                    f"재검사 통과 · 보정본 {len(choices)}개"
                    if choices
                    else "검사 완료 · 재검사를 통과한 보정본 없음"
                )
            if hazard_types:
                stage += f" · 선택 {len(display_types(hazard_types, job['model_id']))}유형"
            # No await between these two: a pipeline that finished first is attached exactly once.
            result = self.pipelines.explain_result(job_id, result, out)
            self.library.store.patch(
                "jobs",
                job_id,
                status="completed",
                progress=100,
                stage=stage,
                result=result,
                estimated_finish_at=None,
                updated_at=now(),
                **correction("completed", result),
            )
        except asyncio.CancelledError:
            self.library.store.patch(
                "jobs",
                job_id,
                status="cancelled",
                stage="취소됨",
                estimated_finish_at=None,
                updated_at=now(),
                **correction("cancelled"),
            )
            await self.pipelines.stop(job_id)
            raise
        except Exception as exc:
            await self.pipelines.stop(job_id)
            logger.warning("Job %s failed (%s)", job_id, type(exc).__name__)
            if isinstance(exc, TimeoutError):
                error = "처리 시간이 초과되었습니다. 더 짧은 영상으로 다시 시도해 주세요."
            elif isinstance(exc, RuntimeError):
                error = str(exc)
            else:
                error = "처리 서버에 연결할 수 없거나 결과 형식이 올바르지 않습니다."
            self.library.store.patch(
                "jobs",
                job_id,
                status="failed",
                stage="처리 실패",
                error=error,
                estimated_finish_at=None,
                updated_at=now(),
                **correction("failed"),
            )

    async def run(self):
        while True:
            job_id = await self.queue.get()
            try:
                job = self.library.store.get("jobs", job_id)
                if not job or job["status"] != "queued":
                    continue
                task = asyncio.create_task(self.execute(job))
                self.active[job_id] = task
                try:
                    await task
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                finally:
                    self.active.pop(job_id, None)
            finally:
                self.queue.task_done()
