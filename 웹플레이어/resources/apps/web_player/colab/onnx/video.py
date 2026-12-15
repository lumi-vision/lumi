import gc
import hashlib
import os
import shutil
import subprocess
import time
from pathlib import Path

_cache = {"digest": None, "session": None}


def process_video(source: Path, weights: Path, output_dir: Path, input_range: str):
    import cv2
    import numpy as np
    import onnxruntime as ort

    if not shutil.which("ffmpeg"):
        raise ValueError("FFmpeg가 필요합니다.")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise ValueError("CUDA 실행 환경을 찾을 수 없습니다.")
    with weights.open("rb") as weights_file:
        digest = hashlib.file_digest(weights_file, "sha256").hexdigest()
    if _cache["digest"] != digest:
        _cache.update(digest=None, session=None)
        gc.collect()
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        session = ort.InferenceSession(str(weights), providers=["CUDAExecutionProvider"])
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise ValueError("모델의 CUDA 실행을 시작하지 못했습니다.")
        _cache.update(digest=digest, session=session)
    session = _cache["session"]
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("기본 실행기는 입력 1개, 출력 1개인 이미지 변환 ONNX 모델만 지원합니다.")
    spec = inputs[0]
    if len(spec.shape) != 4 or spec.shape[1] != 3 or spec.type not in {"tensor(float)", "tensor(float16)"}:
        raise ValueError("입력은 [1, 3, H, W] RGB float32 또는 float16 형식이어야 합니다.")
    if isinstance(spec.shape[0], int) and spec.shape[0] != 1:
        raise ValueError("배치 크기 1 모델을 사용해 주세요.")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError("영상을 읽을 수 없습니다.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not 0 < fps <= 240 or width < 1 or height < 1:
        cap.release()
        raise ValueError("영상 크기 또는 프레임 속도를 읽지 못했습니다.")
    in_h = spec.shape[2] if isinstance(spec.shape[2], int) else height
    in_w = spec.shape[3] if isinstance(spec.shape[3], int) else width
    if max(in_h, in_w) > 4096:
        cap.release()
        raise ValueError("입력 해상도가 너무 큽니다.")
    temporary = output_dir / "frames.mp4"
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise ValueError("결과 영상 인코더를 열지 못했습니다.")
    start = time.monotonic()
    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if time.monotonic() - start > float(os.getenv("LUMI_JOB_TIMEOUT", "1800")):
                raise ValueError("최대 모델 처리 시간을 초과했습니다.")
            image = cv2.cvtColor(cv2.resize(frame, (in_w, in_h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            if input_range == "minus1_1":
                image = image * 2 - 1
            tensor = np.transpose(image, (2, 0, 1))[None].astype(np.float16 if spec.type == "tensor(float16)" else np.float32)
            result = session.run(None, {spec.name: tensor})[0]
            if result.ndim != 4 or result.shape[:2] != (1, 3):
                raise ValueError("출력은 [1, 3, H, W] RGB 이미지여야 합니다.")
            rgb = np.transpose(result[0], (1, 2, 0)).astype(np.float32)
            if not np.isfinite(rgb).all():
                raise ValueError("모델 결과에 유효하지 않은 값이 있습니다.")
            if input_range == "minus1_1":
                rgb = (rgb + 1) / 2
            rgb = (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
            writer.write(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (width, height)))
            frames += 1
    finally:
        cap.release()
        writer.release()
    if frames == 0:
        raise ValueError("처리할 프레임이 없습니다.")
    target = output_dir / "result.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(temporary), "-i", str(source), "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:a", "aac", "-movflags", "+faststart", str(target)], check=True, timeout=600, capture_output=True)
    temporary.unlink(missing_ok=True)
    return {"kind": "video", "output_path": str(target)}
