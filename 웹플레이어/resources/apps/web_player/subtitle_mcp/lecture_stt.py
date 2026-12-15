"""Segment output from the standard transcription mode in lecture_stt_enhanced.py."""
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=1)
def load_model(name, device, compute_type):
    from faster_whisper import WhisperModel

    return WhisperModel(name, device=device, compute_type=compute_type)


def recognize(input_path, language):
    device = os.getenv("LUMI_STT_DEVICE", "cuda")
    model = load_model(
        os.getenv("LUMI_STT_MODEL", "large-v3-turbo"),
        device,
        os.getenv("LUMI_STT_COMPUTE", "int8" if device == "cpu" else "float16"),
    )
    segments, info = model.transcribe(
        input_path, language=None if language == "und" else language, beam_size=5,
        vad_filter=True, condition_on_previous_text=True,
    )
    cues = []
    for segment in segments:
        start = max(0.0, float(segment.start))
        end = min(float(info.duration), float(segment.end))
        text = segment.text.strip()
        if text and end > start:
            cues.append({"start": start, "end": end, "text": text})
    if not cues:
        raise ValueError("영상에서 자막으로 변환할 음성을 찾지 못했습니다.")
    return cues

def transcribe(*, input_path, language, output_dir):
    interpreter = os.getenv("LUMI_STT_PYTHON")
    if not interpreter or Path(interpreter).resolve() == Path(sys.executable).resolve():
        return recognize(input_path, language)
    result = subprocess.run(
        [interpreter, "-X", "utf8", str(Path(__file__).resolve()), input_path, language],
        capture_output=True, encoding="utf-8", errors="replace",
        timeout=float(os.getenv("LUMI_JOB_TIMEOUT", "1800")),
    )
    if result.returncode:
        logging.getLogger(__name__).error("Transcription failed: %s", result.stderr[-2000:])
        raise RuntimeError("전사 환경과 모델 경로를 확인해 주세요.")
    return json.loads(result.stdout)


if __name__ == "__main__":
    print(json.dumps(recognize(sys.argv[1], sys.argv[2]), ensure_ascii=False))


