"""faster-whisper 음성 인식(대사 추출 작업자). 표준 라이브러리와 faster_whisper만 쓴다.

출처: lumi-lab-kim-gwanuk 웹플레이어/subtitle_mcp/lecture_stt.py(이 저장소 apps/web_player/subtitle_mcp/lecture_stt.py)의
load_model·recognize를 옮겼다. 다른 점: 기본 장치는 cpu(int8), 음성이 없으면 오류가 아니라 빈 목록이다
(위험 구간은 몇 초짜리라 대사가 없는 것이 흔하다).

LUMI_STT_PYTHON이 있으면 그 환경에서 `python stt_worker.py <wav> <언어>`로 실행되어 JSON 큐 목록을 출력한다.
"""
import json
import os
import sys
from functools import lru_cache


@lru_cache(maxsize=1)
def load_model(name, device, compute_type):
    from faster_whisper import WhisperModel

    return WhisperModel(name, device=device, compute_type=compute_type)


def recognize(input_path, language):
    """[{start, end, text}] (초, 이 오디오 기준). 음성이 없으면 []."""
    device = os.getenv("LUMI_STT_DEVICE", "cpu")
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
    return cues


if __name__ == "__main__":
    print(json.dumps(recognize(sys.argv[1], sys.argv[2]), ensure_ascii=False))
