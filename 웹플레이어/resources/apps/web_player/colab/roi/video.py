"""Render LUMI ROI 1.2 correction and preserve the source audio."""
import json
import os
import subprocess
import time
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .core import ANALYSIS_WIDTH, CausalAnalyzer, correct_frame


def process_roi(source: Path, output_dir: Path):
    meta = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate:stream_side_data=rotation", "-of", "json", str(source)
    ], capture_output=True, check=True, timeout=30)
    stream = json.loads(meta.stdout)["streams"][0]
    width, height = stream["width"], stream["height"]
    rotation = next((s["rotation"] for s in stream.get("side_data_list", []) if "rotation" in s), 0)
    if abs(rotation) % 180 == 90:
        width, height = height, width
    rate = Fraction(stream["avg_frame_rate"])
    if min(width, height) < 1 or width * height > 4096 * 4096 or not 0 < rate <= 240:
        raise ValueError("영상 크기 또는 프레임 속도를 확인해 주세요.")
    scale = min(1, ANALYSIS_WIDTH / max(width, height))
    analysis_size = tuple(max(16, round(n * scale)) for n in (width, height))
    analyzer = CausalAnalyzer(float(rate))
    target = output_dir / "result.mp4"
    partial = output_dir / "roi.partial.mp4"
    decoder_args = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(source),
                    "-map", "0:v:0", "-vf", f"fps={rate},scale={width}:{height}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    encoder_args = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{width}x{height}", "-r", str(rate), "-i", "-", "-i", str(source),
                    "-map", "0:v", "-map", "1:a:0?", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-movflags", "+faststart", str(partial)]
    end = time.monotonic() + float(os.getenv("LUMI_JOB_TIMEOUT", "1800"))
    size = width * height * 3
    count = 0
    try:
        with subprocess.Popen(decoder_args, stdout=subprocess.PIPE) as reader:
            try:
                with subprocess.Popen(encoder_args, stdin=subprocess.PIPE) as writer:
                    try:
                        while raw := reader.stdout.read(size):
                            if len(raw) != size or time.monotonic() > end:
                                raise ValueError("영상 프레임을 시간 안에 처리하지 못했습니다.")
                            frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                            small = cv2.resize(frame, analysis_size, interpolation=cv2.INTER_AREA)
                            temporal, spatial, residual, _ = analyzer.step(small)
                            writer.stdin.write(correct_frame(frame, temporal, spatial, residual).tobytes())
                            count += 1
                        writer.stdin.close()
                        if writer.wait(timeout=120) or reader.wait(timeout=30) or not count:
                            raise ValueError("결과 영상 인코딩에 실패했습니다.")
                    finally:
                        if writer.poll() is None:
                            writer.kill()
            finally:
                if reader.poll() is None:
                    reader.kill()
        partial.replace(target)
        return {"kind": "video", "output_path": str(target)}
    finally:
        partial.unlink(missing_ok=True)
