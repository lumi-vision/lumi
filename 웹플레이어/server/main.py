import asyncio
import base64
import hashlib
import hmac
import json
import logging
import mimetypes
import os
import secrets
import shutil
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from server import b2_runtime, integrations, skip_captions
from server.contracts import REFERENCE_MODELS, RUNNER_HAZARD_TYPES, RUNNER_MODELS, LUMI20_ID, JobRequest, ROI_ID, ROI_MODEL
from server.db import Store, now
from server.hazard_chat import HazardQuestion, playback_event
from server.subtitles import normalize

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
logger = logging.getLogger("lumi")


def create_app(data_dir=None):
    data = Path(data_dir or os.getenv("LUMI_DATA_DIR", str(ROOT / "data"))).resolve()
    data.mkdir(parents=True, exist_ok=True)
    for folder in ("videos", "models", "results"):
        (data / folder).mkdir(exist_ok=True)
    secret_path = data / ".signing-key"
    if not secret_path.exists():
        secret_path.write_text(secrets.token_hex(32), encoding="utf-8")
        try:
            secret_path.chmod(0o600)
        except OSError:
            pass
    signing_key = secret_path.read_text(encoding="utf-8").strip().encode()
    store = Store(data / "lumi.sqlite3")
    queue = asyncio.Queue()
    active = {}
    scene_model = skip_captions.LocalSceneModel()
    scene_slot = asyncio.Semaphore(1)

    def signature(collection, item_id, expires):
        return hmac.new(signing_key, f"{collection}:{item_id}:{expires}".encode(), hashlib.sha256).hexdigest()

    def source_url(collection, item_id):
        port = os.getenv("UVICORN_PORT", "8765")
        base = os.getenv("LUMI_PUBLIC_URL", f"http://127.0.0.1:{port}").rstrip("/")
        expires = int(time.time()) + int(os.getenv("LUMI_JOB_TIMEOUT", "1800")) + 600
        return f"{base}/worker-media/{collection}/{item_id}?expires={expires}&sig={signature(collection, item_id, expires)}"

    async def describe_scene(directory, source, view, start, end, *, sample=None):
        key = hashlib.sha256(f"{skip_captions.SCENE_FORMAT_VERSION}:{source.name}:{view}:{start!r}:{end!r}".encode()).hexdigest()
        cache = directory / f"skip-scene-{key}.txt"
        try:
            async with scene_slot:
                if cache.is_file():
                    return cache.read_text(encoding="utf-8")
                async with asyncio.timeout(25):
                    scene = await scene_model.describe(source, *(sample or (start, end)))
                if scene and directory.is_dir():
                    cache.write_text(scene, encoding="utf-8")
                return scene
        except (TimeoutError, OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError,
                ImportError, httpx.HTTPError) as exc:
            logger.info("Skip scene caption unavailable (%s)", type(exc).__name__)
            return ""

    async def prepare_original(analysis, directory, source):
        preview = directory / "original-intervals.json"
        while not analysis.done():
            try:
                segments = json.loads(preview.read_text(encoding="utf-8"))
                if isinstance(segments, list):
                    break
            except (OSError, ValueError):
                pass
            await asyncio.wait({analysis}, timeout=.25)
        else:
            segments = (await asyncio.shield(analysis)).get("danger_segments")
        if segments is None:
            return None
        return await skip_captions.annotate_segments(
            segments, lambda start, end: describe_scene(directory, source, "original", start, end),
        )

    async def prepare_result(result, directory, source, prepared_original=None):
        result = dict(result)
        original = result.get("danger_segments")
        processed = result.get("processed_danger_segments")
        if isinstance(original, list):
            if prepared_original is None:
                result["danger_segments"] = await skip_captions.annotate_segments(
                    original, lambda start, end: describe_scene(directory, source, "original", start, end),
                )
            else:
                scenes = {
                    (segment["start"], segment["end"], segment["risk"]): segment["scene"]
                    for segment in prepared_original if segment.get("scene")
                }
                result["danger_segments"] = [
                    {**segment, "scene": segment.get("scene") or scenes.get(
                        (segment["start"], segment["end"], segment["risk"]), "",
                    )}
                    for segment in original
                ]
        if isinstance(processed, list):
            target = directory / "processed.mp4" if result["kind"] == "video" else source
            result["processed_danger_segments"] = await skip_captions.annotate_segments(
                processed, lambda start, end: describe_scene(directory, target, "result", start, end),
            )
        result["scene_captions_version"] = skip_captions.SCENE_FORMAT_VERSION
        return result

    async def backfill_scenes():
        if not scene_model.paths():
            return
        for job in store.all("jobs"):
            result = job.get("result") or {}
            if (job["kind"] != "analysis" or job["status"] != "completed"
                    or result.get("scene_captions_version") == skip_captions.SCENE_FORMAT_VERSION
                    or not (result.get("danger_segments") or result.get("processed_danger_segments"))):
                continue
            video = store.get("videos", job["video_id"])
            directory = data / "results" / job["id"]
            if not video or not directory.is_dir():
                continue
            prepared = await prepare_result(result, directory, asset_path("videos", video))
            if store.get("jobs", job["id"]):
                store.patch("jobs", job["id"], preserve_order=True, result=prepared)

    async def execute(job):
        job_id = job["id"]
        analysis_mode = job.get("analysis_mode", "verify")
        hazard_types = job.get("hazard_types")
        is_analysis = job["kind"] == "analysis"
        lumi = RUNNER_MODELS.get(job.get("model_id")) if is_analysis else None
        local_lumi = bool(lumi and b2_runtime.local_python())
        stage = "모델 분석 중" if is_analysis else "자막 생성 중"
        if lumi:
            detail = "원본 검사 중" if analysis_mode == "detect" else "보정 및 재검사 중"
            stage = f'{lumi["name"]} · {detail}'
        progress = 0 if local_lumi else None
        estimated_finish_at = None
        start_time = monotonic()
        started_at = now()
        store.patch("jobs", job_id, status="running", progress=progress, stage=stage,
                    started_at=started_at, updated_at=started_at, estimated_finish_at=None)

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
                    estimated_finish_at = (datetime.fromisoformat(now()) + timedelta(seconds=remaining)).isoformat()
            progress = percent
            store.patch("jobs", job_id, preserve_order=True, progress=percent,
                        estimated_finish_at=estimated_finish_at, stage=f'{lumi["name"]} · {detail}')

        out = data / "results" / job_id
        out.mkdir(exist_ok=True)
        caption_task = None
        try:
            async with asyncio.timeout(float(os.getenv("LUMI_JOB_TIMEOUT", "1800"))):
                if job["kind"] == "analysis":
                    model = analysis_model(job["model_id"])
                    source = asset_path("videos", get_item("videos", job["video_id"]))
                    captions_enabled = bool(scene_model.paths())
                    if local_lumi:
                        analysis = asyncio.create_task(
                            b2_runtime.infer(
                                source, out / "processed.mp4", model["id"],
                                analysis_mode=analysis_mode, hazard_types=hazard_types, on_progress=update_progress,
                            )
                        )
                        if captions_enabled:
                            caption_task = asyncio.create_task(prepare_original(analysis, out, source))
                        result = await analysis
                    else:
                        payload = {"source_url": source_url("videos", job["video_id"]), "weights_url": None if model.get("builtin") else source_url("models", model["id"]), "model_id": model["id"], "format": model["format"], "input_range": model["input_range"], "job_id": job_id}
                        if analysis_mode == "detect":
                            payload["analysis_mode"] = analysis_mode
                        if hazard_types:
                            payload["hazard_types"] = hazard_types
                        result = await integrations.infer(payload, out)
                    if result["kind"] == "video":
                        result["url"] = f"/api/results/{job_id}/processed.mp4"
                        result.pop("filename", None)
                    for choice in result.get("verified_strengths", []):
                        choice["url"] = f'/api/results/{job_id}/{choice.pop("filename")}'
                else:
                    vtt = await integrations.subtitles({"source_url": source_url("videos", job["video_id"]), "language": job["language"]})
                    (out / "subtitles.vtt").write_text(vtt, encoding="utf-8", newline="\n")
                    result = {"kind": "subtitles", "url": f"/api/results/{job_id}/subtitles.vtt"}
            if job["kind"] == "analysis" and captions_enabled:
                if (caption_task and not caption_task.done()) or (
                    not caption_task and result.get("danger_segments")
                ) or result.get("processed_danger_segments"):
                    store.patch("jobs", job_id, preserve_order=True, progress=98,
                                estimated_finish_at=None, stage="위험 구간 자막 저장 중")
                original = await caption_task if caption_task else None
                result = await prepare_result(result, out, source, original)
            stage = "완료"
            if analysis_mode == "detect":
                stage = f'원본 검사 완료 · 위험 구간 {len(result.get("danger_segments", []))}개'
            elif lumi and lumi["format"] == "reference":
                stage = "보정본 재검사 통과" if result["kind"] == "video" else "보정본에 점멸 남음"
            elif job.get("model_id") in RUNNER_MODELS:
                choices = result.get("verified_strengths", [])
                stage = f'재검사 통과 · 보정본 {len(choices)}개' if choices else "검사 완료 · 재검사를 통과한 보정본 없음"
            if hazard_types:
                stage += f" · 선택 {len(hazard_types)}유형"
            store.patch("jobs", job_id, status="completed", progress=100, stage=stage, result=result,
                        estimated_finish_at=None, updated_at=now())
        except asyncio.CancelledError:
            store.patch("jobs", job_id, status="cancelled", stage="취소됨", estimated_finish_at=None, updated_at=now())
            raise
        except Exception as exc:
            logger.warning("Job %s failed (%s)", job_id, type(exc).__name__)
            if isinstance(exc, TimeoutError):
                error = "처리 시간이 초과되었습니다. 더 짧은 영상으로 다시 시도해 주세요."
            elif isinstance(exc, RuntimeError):
                error = str(exc)
            else:
                error = "처리 서버에 연결할 수 없거나 결과 형식이 올바르지 않습니다."
            store.patch("jobs", job_id, status="failed", stage="처리 실패", error=error,
                        estimated_finish_at=None, updated_at=now())
        finally:
            if caption_task:
                if not caption_task.done():
                    caption_task.cancel()
                await asyncio.gather(caption_task, return_exceptions=True)
            (out / "original-intervals.json").unlink(missing_ok=True)

    async def worker():
        while True:
            job_id = await queue.get()
            try:
                job = store.get("jobs", job_id)
                if not job or job["status"] != "queued":
                    continue
                task = asyncio.create_task(execute(job))
                active[job_id] = task
                try:
                    await task
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                finally:
                    active.pop(job_id, None)
            finally:
                queue.task_done()

    @asynccontextmanager
    async def lifespan(app):
        if os.getenv("LUMI_PUBLIC", "0") == "1" and len(os.getenv("LUMI_PASSWORD", "")) < 12:
            raise RuntimeError("공개 배포에는 12자 이상의 LUMI_PASSWORD가 필요합니다.")
        for job in store.all("jobs"):
            if job["status"] in ("queued", "running"):
                store.patch("jobs", job["id"], status="failed", stage="처리 중단",
                            error="서버가 재시작되었습니다. 다시 실행해 주세요.",
                            estimated_finish_at=None, updated_at=now())
        task = asyncio.create_task(worker())
        backfill = asyncio.create_task(backfill_scenes())
        yield
        task.cancel()
        backfill.cancel()
        await asyncio.gather(task, backfill, *active.values(), return_exceptions=True)
        await scene_model.close()

    app = FastAPI(title="LUMI", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = store

    @app.exception_handler(sqlite3.OperationalError)
    async def database_error(request: Request, exc: sqlite3.OperationalError):
        logger.error("Database operation failed", exc_info=exc)
        code = getattr(exc, "sqlite_errorcode", 0) & 255
        if code in (sqlite3.SQLITE_IOERR, sqlite3.SQLITE_CANTOPEN):
            return JSONResponse({"detail": "영상 저장소에 접근할 수 없습니다. 드라이브 연결을 확인한 뒤 다시 시도해 주세요."}, status_code=503)
        return JSONResponse({"detail": "영상 데이터베이스 요청을 처리하지 못했습니다."}, status_code=500)

    @app.middleware("http")
    async def protect(request: Request, call_next):
        path = request.url.path
        if request.method in ("POST", "PUT", "DELETE", "PATCH"):
            origin = request.headers.get("origin")
            if origin and urlparse(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "허용되지 않은 요청입니다."}, status_code=403)
        password = os.getenv("LUMI_PASSWORD", "")
        if password and path != "/health" and not path.startswith("/worker-media/"):
            auth = request.headers.get("authorization", "")
            valid = False
            try:
                if auth.startswith("Basic "):
                    decoded = base64.b64decode(auth[6:], validate=True).decode("utf-8")
                    user, supplied = decoded.split(":", 1)
                    valid = secrets.compare_digest(user, os.getenv("LUMI_USERNAME", "lumi")) and secrets.compare_digest(supplied, password)
            except (ValueError, UnicodeError):
                pass
            if not valid:
                return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="LUMI", charset="UTF-8"'})
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; font-src 'self'; frame-ancestors 'none'"
        if path.startswith(("/api/", "/worker-media/")):
            response.headers["Cache-Control"] = "no-store"
        return response

    def get_item(collection, item_id):
        item = store.get(collection, item_id)
        if not item:
            raise HTTPException(404, "파일을 찾을 수 없습니다.")
        return item

    def analysis_model(model_id):
        if model_id in RUNNER_MODELS:
            return RUNNER_MODELS[model_id]
        return ROI_MODEL if model_id == ROI_ID else get_item("models", model_id)

    def asset_path(collection, item):
        return data / collection / (item["id"] + item["extension"])

    async def save_upload(collection, file, limit, extensions):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in extensions:
            raise HTTPException(415, "지원하지 않는 파일 형식입니다.")
        item_id = uuid.uuid4().hex
        path = data / collection / (item_id + suffix)
        temp = path.with_suffix(path.suffix + ".part")
        count = 0
        try:
            with temp.open("wb") as output:
                while chunk := await file.read(1024 * 1024):
                    count += len(chunk)
                    if count > limit:
                        raise HTTPException(413, f"파일은 {limit // (1024 * 1024)} MB 이하로 올려 주세요.")
                    output.write(chunk)
            if not count:
                raise HTTPException(400, "빈 파일은 올릴 수 없습니다.")
            temp.replace(path)
        finally:
            await file.close()
            temp.unlink(missing_ok=True)
        return {"id": item_id, "name": Path(file.filename or "file").name[:200], "extension": suffix, "size": count, "created_at": now()}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/api/config")
    async def config():
        return {"inference_configured": bool(os.getenv("COLAB_API_URL") or b2_runtime.local_python()), "subtitles_configured": bool(os.getenv("SUBTITLE_HANDLER") or os.getenv("SUBTITLE_MCP_URL")), "subtitle_language": "und" if os.getenv("SUBTITLE_HANDLER") == "subtitle_mcp.lecture_stt:transcribe" and not os.getenv("SUBTITLE_MCP_URL") else "ko", "scene_captions_configured": scene_model.paths() is not None, "hazard_chat_configured": True, "lumi_analysis_modes": True, "lumi_hazard_types": RUNNER_HAZARD_TYPES, "video_limit_mb": int(os.getenv("LUMI_VIDEO_LIMIT_MB", "300")), "model_limit_mb": int(os.getenv("LUMI_MODEL_LIMIT_MB", "1024"))}

    chat_slots = asyncio.Semaphore(2)

    @app.get("/api/reference-papers/{model_id}.pdf")
    async def reference_paper(model_id: str):
        if model_id not in REFERENCE_MODELS:
            raise HTTPException(404, "선행모델 논문을 찾지 못했어요.")
        for package in (ROOT.parent / "RAG" / "hazard_rag", ROOT / "hazard_rag"):
            path = package / "papers" / f"{model_id}.pdf"
            if path.is_file():
                return FileResponse(path, media_type="application/pdf")
        raise HTTPException(404, "선행모델 논문 파일을 찾지 못했어요.")

    @app.post("/api/hazard-chat")
    async def ask_hazard_chat(body: HazardQuestion):
        payload = {"question": body.question, "previous_topic": body.previous_topic}
        reference = body.model_id in REFERENCE_MODELS
        if reference:
            payload["model_id"] = body.model_id
        message = None
        if body.video_id is not None:
            get_item("videos", body.video_id)
        if body.at_seconds is not None:
            if not body.video_id:
                raise HTTPException(422, "먼저 영상을 선택해 주세요.")
            job = next((job for job in store.all("jobs") if job["video_id"] == body.video_id
                        and job["model_id"] == body.model_id and job["kind"] == "analysis"
                        and job["status"] == "completed"
                        and (body.analysis_job_id is None or job["id"] == body.analysis_job_id)), None)
            event, message = playback_event(
                job["result"] if job else None, body.at_seconds, body.view,
            )
            if message and not reference:
                return {"text": message, "sources": [], "mode": "no_event", "topic": None}
            if event:
                payload["event"] = event
        try:
            async with asyncio.timeout(80):
                async with chat_slots:
                    answer = await integrations.hazard_chat(payload, data)
                    if message:
                        answer["text"] = message + "\n\n" + answer["text"]
                    return answer
        except TimeoutError as exc:
            raise HTTPException(504, "챗봇 응답 시간이 초과됐어요. 다시 시도해 주세요.") from exc
        except Exception as exc:
            logger.exception("Hazard MCP failed")
            raise HTTPException(502, "챗봇에 연결하지 못했어요. 잠시 후 다시 시도해 주세요.") from exc

    @app.get("/api/videos")
    async def videos():
        return store.all("videos")

    @app.post("/api/videos", status_code=201)
    async def upload_video(file: UploadFile = File(...)):
        item = await save_upload("videos", file, int(os.getenv("LUMI_VIDEO_LIMIT_MB", "300")) * 1024 * 1024, {".mp4", ".webm", ".mov", ".m4v"})
        item["url"] = f'/api/videos/{item["id"]}/media'
        return store.put("videos", item)

    @app.get("/api/videos/{video_id}/media")
    async def video_media(video_id: str):
        item = get_item("videos", video_id)
        return FileResponse(asset_path("videos", item), media_type=mimetypes.guess_type(item["name"])[0] or "video/mp4")

    def remove_saved_videos(video_ids):
        selected = set(video_ids)
        items = [item for item in store.all("videos") if item["id"] in selected]
        if not items:
            return 0
        jobs = [job for job in store.all("jobs") if job["video_id"] in selected]
        if any(job["status"] in ("queued", "running") or job["id"] in active for job in jobs):
            raise HTTPException(409, "진행 중인 분석이나 자막 생성이 끝난 뒤 삭제해 주세요.")

        paths = [asset_path("videos", item) for item in items]
        paths.extend(data / "results" / job["id"] for job in jobs)
        if any(path.parent not in (data / "videos", data / "results")
               or not path.resolve().is_relative_to(data) for path in paths):
            raise RuntimeError("삭제할 파일의 저장 경로가 올바르지 않습니다.")
        staging = Path(mkdtemp(prefix=".deleted-video-", dir=data))
        moved = []
        try:
            # Rename within the same volume so a busy file cannot leave half a deletion.
            for index, original in enumerate(paths):
                if original.exists():
                    staged = staging / str(index)
                    original.rename(staged)
                    moved.append((original, staged))
            store.remove_videos([item["id"] for item in items], [job["id"] for job in jobs])
        except Exception as error:
            for original, staged in reversed(moved):
                staged.rename(original)
            staging.rmdir()
            if isinstance(error, OSError):
                raise HTTPException(409, "영상 파일을 사용 중입니다. 재생을 멈춘 뒤 다시 시도해 주세요.") from error
            raise
        try:
            shutil.rmtree(staging)
        except OSError:
            logger.warning("Could not clean up staged files in %s", staging)
        return len(items)

    @app.delete("/api/videos/{video_id}")
    async def delete_video(video_id: str):
        remove_saved_videos([video_id])
        return {"deleted": True}

    @app.post("/api/videos/bulk-delete")
    async def delete_library_videos(video_ids: list[str]):
        return {"removed": remove_saved_videos(video_ids)}

    @app.get("/api/models")
    async def models():
        configured = bool(os.getenv("COLAB_API_URL"))
        custom = bool(os.getenv("COLAB_CUSTOM_READY"))
        items = store.all("models")
        for item in items:
            item["runnable"] = configured and (item["format"] == "onnx" or custom)
        if configured:
            items.append({**ROI_MODEL, "runnable": True})
        builtins = [{**entry, "runnable": b2_runtime.available()} for entry in RUNNER_MODELS.values()]
        return [*builtins, *items]

    @app.post("/api/models", status_code=201)
    async def upload_model(file: UploadFile = File(...), name: str = Form(""), input_range: str = Form("0_1")):
        if input_range not in {"0_1", "minus1_1"}:
            raise HTTPException(422, "입력 범위가 올바르지 않습니다.")
        item = await save_upload("models", file, int(os.getenv("LUMI_MODEL_LIMIT_MB", "1024")) * 1024 * 1024, {".onnx", ".pt", ".pth", ".keras", ".h5"})
        item["filename"] = item["name"]
        item["name"] = name.strip()[:80] or Path(item["name"]).stem
        item["format"] = item["extension"][1:]
        item["input_range"] = input_range
        return store.put("models", item)

    @app.get("/worker-media/{collection}/{item_id}")
    async def worker_media(collection: str, item_id: str, expires: int, sig: str):
        if collection not in {"videos", "models"} or expires < int(time.time()) or not secrets.compare_digest(sig, signature(collection, item_id, expires)):
            raise HTTPException(403, "파일 접근 권한이 만료되었거나 올바르지 않습니다.")
        item = get_item(collection, item_id)
        return FileResponse(asset_path(collection, item))

    @app.post("/api/videos/{video_id}/subtitles", status_code=201)
    async def import_subtitles(video_id: str, file: UploadFile = File(...)):
        get_item("videos", video_id)
        raw = await file.read(2 * 1024 * 1024 + 1)
        await file.close()
        try:
            vtt = normalize(raw.decode("utf-8-sig"))
        except (ValueError, UnicodeError) as exc:
            raise HTTPException(422, str(exc) if isinstance(exc, ValueError) else "UTF-8 자막 파일을 사용해 주세요.")
        get_item("videos", video_id)
        job_id = uuid.uuid4().hex
        out = data / "results" / job_id
        out.mkdir()
        (out / "subtitles.vtt").write_text(vtt, encoding="utf-8", newline="\n")
        return store.put("jobs", {"id": job_id, "video_id": video_id, "model_id": None, "kind": "subtitles", "status": "completed", "stage": "완료", "created_at": now(), "result": {"kind": "subtitles", "url": f"/api/results/{job_id}/subtitles.vtt"}})

    @app.post("/api/videos/{video_id}/history/clear")
    async def clear_job_history(video_id: str, job_ids: list[str]):
        get_item("videos", video_id)
        return {"removed": store.clear_job_history(video_id, job_ids)}

    @app.get("/api/jobs")
    async def jobs(video_id: str | None = None):
        rows = [job for job in store.all("jobs") if video_id is None or job["video_id"] == video_id]
        for job in rows:
            if job.get("model_id") == LUMI20_ID:
                for field in ("stage", "error"):
                    if job.get(field):
                        job[field] = job[field].replace("루미 1.2", RUNNER_MODELS[LUMI20_ID]["name"])
        return rows

    @app.post("/api/jobs", status_code=202)
    async def create_job(body: JobRequest):
        get_item("videos", body.video_id)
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
            if not body.model_id:
                raise HTTPException(422, "모델을 선택해 주세요.")
            model = analysis_model(body.model_id)
            if model["id"] in RUNNER_MODELS:
                if not b2_runtime.available():
                    raise HTTPException(503, "B2 실행 환경이 아직 연결되지 않았습니다.")
            else:
                if not os.getenv("COLAB_API_URL"):
                    raise HTTPException(503, "모델 실행 서버가 아직 연결되지 않았습니다.")
                if model["format"] not in {"onnx", "roi"} and not os.getenv("COLAB_CUSTOM_READY"):
                    raise HTTPException(503, "이 모델의 실행 코드가 아직 연결되지 않았습니다.")
        elif not (os.getenv("SUBTITLE_HANDLER") or os.getenv("SUBTITLE_MCP_URL")):
            raise HTTPException(503, "자동 자막 기능이 아직 연결되지 않았습니다.")
        for existing in store.all("jobs"):
            if (existing["status"] in ("queued", "running") and existing["video_id"] == body.video_id
                    and existing["model_id"] == body.model_id and existing["kind"] == body.kind
                    and existing.get("analysis_mode", "verify") == body.analysis_mode
                    and existing.get("hazard_types") == hazard_types):
                return existing
        if sum(j["status"] in ("queued", "running") for j in store.all("jobs")) >= 20:
            raise HTTPException(429, "처리 대기 중인 작업이 많습니다. 잠시 후 다시 시도해 주세요.")
        exclude = {"hazard_types"} if body.kind == "analysis" else {"analysis_mode", "hazard_types"}
        fields = body.model_dump(exclude=exclude)
        if hazard_types:
            fields["hazard_types"] = hazard_types
        job = store.put("jobs", {"id": uuid.uuid4().hex, **fields, "status": "queued", "progress": 0, "stage": "대기 중", "created_at": now()})
        await queue.put(job["id"])
        return job

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel(job_id: str):
        job = get_item("jobs", job_id)
        if job["status"] in ("queued", "running"):
            store.patch("jobs", job_id, status="cancelled", stage="취소됨", estimated_finish_at=None, updated_at=now())
            if job_id in active:
                active[job_id].cancel()
        return store.get("jobs", job_id)

    @app.post("/api/jobs/{job_id}/skip-scene")
    async def skip_scene(job_id: str, selection: skip_captions.SkipSceneRequest):
        job = get_item("jobs", job_id)
        if job["kind"] != "analysis" or job["status"] != "completed":
            raise HTTPException(404, "위험 구간 분석 결과가 없습니다.")
        result = job["result"]
        match = skip_captions.matching_segments(result, selection)
        if match is None:
            raise HTTPException(404, "선택한 재생 화면의 위험 구간을 찾을 수 없습니다.")
        original, segments = match
        saved = list(dict.fromkeys(segment.scene for segment in segments if segment.scene))
        fallback = " / ".join(saved[:2])
        if all(segment.scene for segment in segments):
            return {"scene": fallback}

        directory = data / "results" / job_id
        if original or result["kind"] == "regions":
            source = asset_path("videos", get_item("videos", job["video_id"]))
        else:
            choices = result.get("verified_strengths") or []
            name = "processed.mp4"
            if choices:
                if selection.strength >= len(choices):
                    raise HTTPException(404, "선택한 보정본을 찾을 수 없습니다.")
                name = choices[selection.strength]["url"].rsplit("/", 1)[-1]
            source = directory / name
        scene = await describe_scene(
            directory, source, selection.view, selection.start, selection.end,
            sample=(min(segment.start for segment in segments), max(segment.end for segment in segments)),
        )
        return {"scene": scene or fallback}

    @app.get("/api/results/{job_id}/{filename}")
    async def result_file(job_id: str, filename: str):
        job = get_item("jobs", job_id)
        allowed = {"processed.mp4", "subtitles.vtt"}
        allowed.update(choice["url"].rsplit("/", 1)[-1] for choice in (job.get("result") or {}).get("verified_strengths", []))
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
