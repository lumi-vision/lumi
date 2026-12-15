"""정적 패턴 측정 워커. 검출 전용 Python(detector_python(): 기본은 루미 엔진 환경 LUMI_B2_PYTHON)에서 ``-m``으로 실행한다.

위험 구간의 프레임만 sample_fps 격자 시각으로 vendor 엔진(analyze_frame_stream)에 넣어
프레임별 공간 측정값(pattern_area·pattern_pairs·pattern_cpd)을 JSON으로 출력한다.
판정(구간)은 출력하지 않는다. 기존 detector_worker와 같은 시청 설정을 써서 같은 기준의 값을 얻는다.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ENGINE = "lumi-lab-rockrovks/vdcorefs"
REVISION = "8f70d413b7cece00bf310158c836dff6dc46359f"  # 메인 환경이 detector.REVISION과 대조한다
VIEW_PROFILE = "laptop"     # detector_worker의 ViewingConfig와 같게
ANALYSIS_MAX_WIDTH = 640    # detector.py가 detector_worker에 넘기는 --max-width와 같게


def segment_frames(capture, start_ms: int, end_ms: int, sample_fps: float):
    import cv2

    if start_ms > 0:
        capture.set(cv2.CAP_PROP_POS_MSEC, start_ms)
    step_ms = 1000.0 / sample_fps
    next_ms, last_ms, index = float(start_ms), None, 0
    while capture.grab():
        ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
        if ms >= end_ms:
            break
        if last_ms is not None and ms <= last_ms:
            continue
        last_ms = ms
        if ms + 1e-6 < next_ms:
            continue
        ok, frame = capture.retrieve()
        if not ok:
            continue
        yield index, ms, frame
        index += 1
        while next_ms <= ms + 1e-6:
            next_ms += step_ms


def run(args: argparse.Namespace) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "vendor" / "lumi"))   # 저장소 루트의 vendor/lumi(vdcorefs)
    import cv2
    import torch
    from vdcorefs import ViewingConfig, analyze_frame_stream

    torch.set_num_threads(4)
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise ValueError("영상을 열 수 없습니다.")
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frames = segment_frames(capture, args.start_ms, args.end_ms, args.sample_fps)
        first = next(frames, None)
        if first is None:
            raise ValueError("위험 구간 안에서 읽은 프레임이 없습니다.")
        result = analyze_frame_stream(
            itertools.chain([first], frames), args.sample_fps, width, height, video_name="segment",
            viewing=ViewingConfig(profile=VIEW_PROFILE, analysis_max_width=ANALYSIS_MAX_WIDTH),
            device=None if args.device == "auto" else args.device,
        )
    finally:
        capture.release()
    return {
        "engine": ENGINE, "revision": REVISION, "device": str(result.device),
        "frames": [{"ms": int(round(row.timestamp_ms)), "area": float(row.pattern_area),
                    "pairs": int(row.pattern_pairs), "cpd": float(row.pattern_cpd)}
                   for row in result.frame_metrics_df.itertuples()],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--start-ms", type=int, required=True)
    parser.add_argument("--end-ms", type=int, required=True)
    parser.add_argument("--sample-fps", type=float, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        payload = run(args)
    except Exception as exc:  # 워커 경계: 원인만 한 줄로 남긴다
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
