import asyncio
import importlib
import os
import re
import secrets
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from apps.web_player.backend import b2_runtime
from apps.web_player.backend.contracts import RUNNER_MODELS, PredictRequest, Prediction, ROI_ID

ROOT = Path(os.getenv("LUMI_WORKER_DATA", "/content/lumi-worker-data")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
gpu_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app):
    if len(os.getenv("COLAB_API_TOKEN", "")) < 24:
        raise RuntimeError("COLAB_API_TOKEN에 24자 이상의 비밀 키를 설정해 주세요.")
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def authenticate(request: Request, call_next):
    expected = os.getenv("COLAB_API_TOKEN", "")
    supplied = request.headers.get("authorization", "").removeprefix("Bearer ")
    if not expected or not secrets.compare_digest(supplied, expected):
        return JSONResponse({"detail": "인증이 필요합니다."}, status_code=401)
    return await call_next(request)


async def download(url, path, limit):
    parsed = urlparse(url)
    allowed = {x.strip().lower() for x in os.getenv("LUMI_MEDIA_HOSTS", "").split(",") if x.strip()}
    if parsed.scheme != "https" or parsed.hostname not in allowed or parsed.username or parsed.password:
        raise ValueError("LUMI_MEDIA_HOSTS에 등록된 HTTPS 주소만 내려받을 수 있습니다.")
    total = 0
    async with httpx.AsyncClient(timeout=120, follow_redirects=False, trust_env=False) as client:
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            with path.open("wb") as output:
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > limit:
                        raise ValueError("허용한 파일 크기를 초과했습니다.")
                    output.write(chunk)


@app.get("/health")
async def health():
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
    except ImportError:
        providers = []
    return {"status": "ok", "cuda_provider_available": "CUDAExecutionProvider" in providers, "busy": gpu_lock.locked()}


@app.post("/predict")
async def predict(body: PredictRequest):
    async with gpu_lock:
        run_id = uuid.uuid4().hex
        output = ROOT / run_id
        output.mkdir()
        source = output / "input.mp4"
        weights = output / ("weights." + (body.format if body.format in {"onnx", "pt", "pth", "keras", "h5"} else "bin"))
        try:
            await download(body.source_url, source, 1024 * 1024 * 1024)
            if body.weights_url:
                await download(body.weights_url, weights, 2 * 1024 * 1024 * 1024)
            custom = os.getenv("LUMI_CUSTOM_PREDICT", "")
            if body.model_id in RUNNER_MODELS and body.format == RUNNER_MODELS[body.model_id]["format"]:
                raw = await b2_runtime.run_prediction(
                    sys.executable, source, output / "result.mp4", body.model_id,
                    analysis_mode=body.analysis_mode, hazard_types=body.hazard_types,
                )
            elif body.hazard_types is not None:
                raise ValueError("위험 유형 선택은 규칙 기반 탐지 모델과 딥러닝 기반 탐지 모델에서 지원합니다.")
            elif body.analysis_mode == "detect":
                raise ValueError("원본만 검사는 규칙 기반 탐지 모델과 딥러닝 기반 탐지 모델에서 지원합니다.")
            elif body.model_id == ROI_ID and body.format == "roi":
                from apps.web_player.colab.roi.video import process_roi
                raw = await asyncio.to_thread(process_roi, source, output)
            elif custom:
                module, function = custom.split(":", 1)
                handler = getattr(importlib.import_module(module), function)
                raw = await asyncio.to_thread(handler, input_path=str(source), weights_path=str(weights), output_dir=str(output), model_id=body.model_id)
            elif body.format == "onnx":
                from apps.web_player.colab.onnx.video import process_video
                raw = await asyncio.to_thread(process_video, source, weights, output, body.input_range)
            else:
                raise ValueError("이 모델은 기존 추론 함수를 LUMI_CUSTOM_PREDICT로 연결해야 합니다.")
            result = Prediction.model_validate(raw)
            if result.kind == "video":
                result_path = Path(result.output_path).resolve()
                if not result_path.is_relative_to(output.resolve()) or not result_path.is_file():
                    raise ValueError("결과 영상은 output_dir 안에 저장해 주세요.")
                target = output / "result.mp4"
                if result_path != target:
                    result_path.replace(target)
                result.output_path = f"/outputs/{run_id}.mp4"
                for index, choice in enumerate(result.verified_strengths or []):
                    path = Path(choice.output_path).resolve()
                    expected = (target if not index else output / f"strength-{choice.reduction_percent}.mp4").resolve()
                    if path != expected or not path.is_file():
                        raise ValueError("검증된 감광 후보 영상이 작업 폴더에 없습니다.")
                    choice.output_path = result.output_path if not index else f"/outputs/{run_id}/{path.name}"
            return result.model_dump()
        except Exception as exc:
            raise HTTPException(422, str(exc) if isinstance(exc, ValueError) else "모델 실행에 실패했습니다. 런타임 로그와 모델 형식을 확인해 주세요.")
        finally:
            source.unlink(missing_ok=True)
            weights.unlink(missing_ok=True)


@app.get("/outputs/{filename}")
async def output_file(filename: str):
    if len(filename) != 36 or not filename.endswith(".mp4"):
        raise HTTPException(404)
    run_id = filename[:-4]
    if not all(c in "0123456789abcdef" for c in run_id):
        raise HTTPException(404)
    path = ROOT / run_id / "result.mp4"
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="video/mp4")


@app.get("/outputs/{run_id}/{filename}")
async def strength_file(run_id: str, filename: str):
    if not re.fullmatch(r"[0-9a-f]{32}", run_id) or not re.fullmatch(r"strength-(?:[0-9]|[1-8][0-9]|90)\.mp4", filename):
        raise HTTPException(404)
    path = ROOT / run_id / filename
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="video/mp4")
