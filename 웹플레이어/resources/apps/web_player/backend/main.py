import asyncio
import mimetypes
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from apps.web_player.backend import (
    b2_runtime,
    hazard_chat,
    hazard_display,
    skip_captions,
    youtube_import,
)
from apps.web_player.backend.contracts import (
    HAZARD_TYPES,
    RUNNER_HAZARD_TYPES,
    RUNNER_MODELS,
    JobRequest,
)
from apps.web_player.backend.db import Store, now
from apps.web_player.backend.engine_link import lumi_engine
from apps.web_player.backend.hazard_chat import HazardQuestion
from apps.web_player.backend.job_progress import job_phases
from apps.web_player.backend.pipeline_adapter import PipelineLink
from apps.web_player.backend.subtitles import normalize
from shared.paths import WEB_DATA_DIR, repo_path

from .job_worker import JobWorker
from .library import MediaLibrary
from .middleware import install_middleware

ROOT = Path(__file__).resolve().parent.parent  # apps/web_player: .env와 화면 파일(web/)
load_dotenv(ROOT / ".env")


def create_app(data_dir=None):
    # 기본 data/web_player. 상대 경로는 실행 위치가 아니라 저장소 루트 기준이다(shared.paths).
    data = (
        Path(data_dir).resolve()
        if data_dir
        else (repo_path(os.environ["LUMI_DATA_DIR"]) if os.getenv("LUMI_DATA_DIR") else WEB_DATA_DIR)
    )
    data.mkdir(parents=True, exist_ok=True)
    for folder in ("videos", "models", "results"):
        (data / folder).mkdir(exist_ok=True)
    # One LUMI engine run per (video content sha256, model, hazard types, mode). MCP shares it via the env.
    engine_cache = lumi_engine.EngineCache(os.getenv("LUMI_ENGINE_CACHE_DIR") or data / "engine-cache")
    store = Store(data / "lumi.sqlite3")
    pipelines = PipelineLink(store)
    library = MediaLibrary(data, store, engine_cache)
    worker = JobWorker(library, pipelines, engine_cache)

    @asynccontextmanager
    async def lifespan(app):
        if os.getenv("LUMI_PUBLIC", "0") == "1" and len(os.getenv("LUMI_PASSWORD", "")) < 12:
            raise RuntimeError("공개 배포에는 12자 이상의 LUMI_PASSWORD가 필요합니다.")
        worker.recover()
        task = asyncio.create_task(worker.run())
        try:
            yield
        finally:
            await pipelines.close()
            task.cancel()
            await asyncio.gather(task, *worker.active.values(), return_exceptions=True)

    app = FastAPI(title="LUMI", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = store

    install_middleware(app)

    def public_job(job):
        """A job as the API sends it: the stored record plus its progress tracks (`job_progress`)."""
        if job.get("model_id") in RUNNER_MODELS:
            job = dict(job)
            for field in ("stage", "error", "pipeline_stage", "pipeline_error"):
                if isinstance(job.get(field), str):
                    job[field] = hazard_display.user_text(job[field], job["model_id"])
            # Keep raw types and IDs for matching. Saved display strings can predate the current terminology.
            result = job.get("result")
            if isinstance(result, dict):
                job["result"] = dict(result)
                for field in ("danger_segments", "processed_danger_segments"):
                    if isinstance(result.get(field), list):
                        job["result"][field] = [
                            {**seg, **{k: hazard_display.user_text(seg[k], job["model_id"])
                                      for k in ("reason", "scene") if k in seg}}
                            for seg in result[field]
                        ]
        expected = pipelines.applies(job) and bool(b2_runtime.local_python())
        return {**job, "phases": job_phases(job, expected)}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/api/config")
    async def config():
        # explanation_notice: what the explanation pipeline sends to an outside AI service, or None.
        return {
            "explanation_notice": await pipelines.explanation_notice(),
            "inference_configured": b2_runtime.available(),
            "subtitles_configured": bool(os.getenv("SUBTITLE_HANDLER") or os.getenv("SUBTITLE_MCP_URL")),
            "subtitle_language": "und"
            if os.getenv("SUBTITLE_HANDLER") == "apps.web_player.subtitle_mcp.lecture_stt:transcribe"
            and not os.getenv("SUBTITLE_MCP_URL")
            else "ko",
            "hazard_chat_configured": pipelines.enabled,
            "lumi_analysis_modes": True,
            "lumi_hazard_types": RUNNER_HAZARD_TYPES,
            "hazard_types": HAZARD_TYPES,
            "hazard_display": hazard_display.tables(),
            "video_limit_mb": int(os.getenv("LUMI_VIDEO_LIMIT_MB", "300")),
        }

    chat_slots = asyncio.Semaphore(2)

    @app.post("/api/hazard-chat")
    async def ask_hazard_chat(body: HazardQuestion):
        """ask the root MCP server (`hazard_chat`). Failures come back as `mode: "error"` answers."""
        if body.video_id is not None:
            library.get_item("videos", body.video_id)
        if body.at_seconds is not None and not body.video_id:
            raise HTTPException(422, "먼저 영상을 선택해 주세요.")
        # The chatbot answers from the result the player shows (`analysis_job_id`) and never picks another one
        # itself; the other completed results of this video and model are only named (hazard_chat.no_result_plan).
        job, completed = None, []
        if body.video_id and body.model_id:
            completed = [
                job
                for job in store.all("jobs")
                if job["video_id"] == body.video_id
                and job["model_id"] == body.model_id
                and job["kind"] == "analysis"
                and job["status"] == "completed"
                and isinstance(job.get("result"), dict)
            ]
            job = next((job for job in completed if job["id"] == body.analysis_job_id), None)
        experimental = bool(completed) and body.model_id not in RUNNER_MODELS
        if experimental:
            job = None  # experimental models are not LUMI verdicts (V05): type questions only
        available = (
            [] if job or experimental else [item for item in completed if not item.get("history_hidden")]
        )
        plan = hazard_chat.plan_question(body, job, available, experimental)
        try:
            async with asyncio.timeout(hazard_chat.CHAT_SECONDS):
                async with chat_slots:
                    return await hazard_chat.ask(pipelines.client, plan, pipelines.config_error)
        except TimeoutError:
            return hazard_chat.error_response(
                "timeout",
                f"챗봇 응답이 {hazard_chat.CHAT_SECONDS}초 안에 오지 않았어요. 잠시 후 다시 물어봐 주세요.",
                plan,
            )

    @app.get("/api/videos")
    async def videos():
        return store.all("videos")

    @app.post("/api/videos", status_code=201)
    async def upload_video(file: UploadFile = File(...)):
        item = await library.save_upload(
            "videos",
            file,
            int(os.getenv("LUMI_VIDEO_LIMIT_MB", "300")) * 1024 * 1024,
            {".mp4", ".webm", ".mov", ".m4v"},
        )
        item["url"] = f"/api/videos/{item['id']}/media"
        return store.put("videos", item)

    youtube_slot = asyncio.Lock()

    @app.post("/api/videos/youtube", status_code=201)
    async def import_youtube(body: youtube_import.YouTubeImport, request: Request):
        if youtube_slot.locked():
            raise HTTPException(429, "다른 YouTube 영상을 가져오는 중입니다. 잠시 후 다시 시도해 주세요.")
        async with youtube_slot:
            limit = int(os.getenv("LUMI_VIDEO_LIMIT_MB", "300")) * 1024 * 1024
            return await youtube_import.import_video(request, body.video_id, limit, upload_video)

    @app.get("/api/videos/{video_id}/media")
    async def video_media(video_id: str):
        item = library.get_item("videos", video_id)
        return FileResponse(
            library.asset_path("videos", item),
            media_type=mimetypes.guess_type(item["name"])[0] or "video/mp4",
        )

    @app.delete("/api/videos/{video_id}")
    async def delete_video(video_id: str):
        await library.remove_saved_videos([video_id], worker.active, pipelines)
        return {"deleted": True}

    @app.post("/api/videos/bulk-delete")
    async def delete_library_videos(video_ids: list[str]):
        return {"removed": await library.remove_saved_videos(video_ids, worker.active, pipelines)}

    @app.get("/api/models")
    async def models():
        return [{**entry, "runnable": b2_runtime.available()} for entry in RUNNER_MODELS.values()]

    @app.get("/worker-media/{collection}/{item_id}")
    async def worker_media(collection: str, item_id: str, expires: int, sig: str):
        if (
            collection not in {"videos", "models"}
            or expires < int(time.time())
            or not secrets.compare_digest(sig, library.signature(collection, item_id, expires))
        ):
            raise HTTPException(403, "파일 접근 권한이 만료되었거나 올바르지 않습니다.")
        item = library.get_item(collection, item_id)
        return FileResponse(library.asset_path(collection, item))

    @app.post("/api/videos/{video_id}/subtitles", status_code=201)
    async def import_subtitles(video_id: str, file: UploadFile = File(...)):
        library.get_item("videos", video_id)
        raw = await file.read(2 * 1024 * 1024 + 1)
        await file.close()
        try:
            vtt = normalize(raw.decode("utf-8-sig"))
        except (ValueError, UnicodeError) as exc:
            raise HTTPException(
                422, str(exc) if isinstance(exc, ValueError) else "UTF-8 자막 파일을 사용해 주세요."
            )
        library.get_item("videos", video_id)
        job_id = uuid.uuid4().hex
        out = data / "results" / job_id
        out.mkdir()
        (out / "subtitles.vtt").write_text(vtt, encoding="utf-8", newline="\n")
        return public_job(
            store.put(
                "jobs",
                {
                    "id": job_id,
                    "video_id": video_id,
                    "model_id": None,
                    "kind": "subtitles",
                    "status": "completed",
                    "stage": "완료",
                    "created_at": now(),
                    "result": {"kind": "subtitles", "url": f"/api/results/{job_id}/subtitles.vtt"},
                },
            )
        )

    @app.post("/api/videos/{video_id}/history/clear")
    async def clear_job_history(video_id: str, job_ids: list[str]):
        library.get_item("videos", video_id)
        selected = set(job_ids)
        jobs = [
            job
            for job in store.all("jobs")
            if job["id"] in selected
            and job.get("video_id") == video_id
            and job["status"] in ("completed", "failed", "cancelled")
        ]
        if jobs:
            await library.remove_saved_files([], jobs, worker.active, pipelines)
        return {"removed": len(jobs)}

    @app.get("/api/jobs")
    async def jobs(video_id: str | None = None):
        rows = [job for job in store.all("jobs") if video_id is None or job["video_id"] == video_id]
        # 이전 엔진의 저장 자료는 그대로 두되 현재 모델의 처리 내역과 섞지 않는다.
        return [public_job(job) for job in rows
                if job["kind"] != "analysis" or job.get("model_id") in RUNNER_MODELS]

    @app.post("/api/jobs", status_code=202)
    async def create_job(body: JobRequest):
        library.get_item("videos", body.video_id)
        hazard_types = None
        if body.hazard_types is not None:
            supported = RUNNER_HAZARD_TYPES.get(body.model_id, ())
            if body.kind != "analysis" or not set(body.hazard_types).issubset(supported):
                raise HTTPException(422, "선택한 위험 유형을 검사할 수 있는 루미 모델을 선택해 주세요.")
            unique = [label for label in supported if label in body.hazard_types]
            hazard_types = unique if len(unique) < len(supported) else None
        if body.analysis_mode == "detect" and (body.kind != "analysis" or body.model_id not in RUNNER_MODELS):
            raise HTTPException(422, "원본만 검사는 내장 루미 판별기에서 선택할 수 있어요.")
        if body.kind == "analysis":
            if body.model_id not in RUNNER_MODELS:
                raise HTTPException(422, "현재 제공하는 탐지 모델을 선택해 주세요.")
            if not b2_runtime.available():
                raise HTTPException(503, "루미 분석 환경이 아직 연결되지 않았습니다.")
        elif not (os.getenv("SUBTITLE_HANDLER") or os.getenv("SUBTITLE_MCP_URL")):
            raise HTTPException(503, "자동 자막 기능이 아직 연결되지 않았습니다.")
        for existing in store.all("jobs"):
            if (
                existing["status"] in ("queued", "running")
                and existing["video_id"] == body.video_id
                and existing["model_id"] == body.model_id
                and existing["kind"] == body.kind
                and existing.get("analysis_mode", "verify") == body.analysis_mode
                and existing.get("hazard_types") == hazard_types
            ):
                return public_job(existing)
        if sum(j["status"] in ("queued", "running") for j in store.all("jobs")) >= 20:
            raise HTTPException(429, "처리 대기 중인 작업이 많습니다. 잠시 후 다시 시도해 주세요.")
        exclude = {"hazard_types"} if body.kind == "analysis" else {"analysis_mode", "hazard_types"}
        fields = body.model_dump(exclude=exclude)
        if hazard_types:
            fields["hazard_types"] = hazard_types
        job = store.put(
            "jobs",
            {
                "id": uuid.uuid4().hex,
                **fields,
                "status": "queued",
                "progress": 0,
                "stage": "대기 중",
                "created_at": now(),
            },
        )
        await worker.queue.put(job["id"])
        return public_job(job)

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel(job_id: str):
        job = library.get_item("jobs", job_id)
        if job["status"] in ("queued", "running"):
            store.patch(
                "jobs", job_id, status="cancelled", stage="취소됨", estimated_finish_at=None, updated_at=now()
            )
            if job_id in worker.active:
                worker.active[job_id].cancel()
        return public_job(store.get("jobs", job_id))

    @app.post("/api/jobs/{job_id}/skip-scene")
    async def skip_scene(job_id: str, selection: skip_captions.SkipSceneRequest):
        job = library.get_item("jobs", job_id)
        if job["kind"] != "analysis" or job["status"] != "completed":
            raise HTTPException(404, "위험 구간 분석 결과가 없습니다.")
        result = job["result"]
        match = skip_captions.matching_segments(result, selection)
        if match is None:
            raise HTTPException(404, "선택한 재생 화면의 위험 구간을 찾을 수 없습니다.")
        original, segments = match
        # Only the pipeline's saved subtitle (MCP get_segment_evidence); no description is made here (W03).
        caption = await pipelines.describe_skip(job, original, segments)
        for key in ("reason", "scene"):
            if key in caption:
                caption[key] = hazard_display.user_text(caption[key], job["model_id"])
        return caption

    @app.get("/api/results/{job_id}/{filename}")
    async def result_file(job_id: str, filename: str):
        job = library.get_item("jobs", job_id)
        allowed = {"processed.mp4", "subtitles.vtt"}
        allowed.update(
            choice["url"].rsplit("/", 1)[-1]
            for choice in (job.get("result") or {}).get("verified_strengths", [])
        )
        if job["status"] != "completed" or filename not in allowed:
            raise HTTPException(404, "결과를 찾을 수 없습니다.")
        path = data / "results" / job_id / filename
        if not path.is_file():
            raise HTTPException(404, "결과 파일이 없습니다.")
        return FileResponse(path, media_type="text/vtt" if filename.endswith(".vtt") else "video/mp4")

    app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")

    @app.get("/")
    async def index():
        return FileResponse(ROOT / "web" / "index.html")

    return app


app = create_app()
