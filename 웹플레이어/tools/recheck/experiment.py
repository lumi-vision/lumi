"""Offline experiment. Run in the player's CUDA environment with FFmpeg on PATH."""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from planner import evaluate, fit

HERE = Path(__file__).resolve().parent
PLAYER = HERE.parents[1]
sys.path.insert(0, str(PLAYER / "colab"))
from lumi12 import engine

# Source IDs assigned before measurements. All renditions of a source stay together.
TRAIN = (1, 2, 4, 5, 6, 7, 8, 10)
HOLDOUT = (3, 11, 12, 14)


def metadata(path):
    video = cv2.VideoCapture(str(path))
    try:
        n = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS)
        if n <= 0 or fps <= 0:
            raise ValueError(f"Invalid video: {path}")
        return n, fps
    finally:
        video.release()


def clip(source, target):
    n, fps = metadata(source)
    start = max(0.0, (n / fps - 4.0) / 2.0)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                    "-ss", str(start), "-i", str(source), "-t", "4", "-an", "-vf",
                    "scale=w='min(256,iw)':h=-2", "-c:v", "libx264", "-threads", "2",
                    "-pix_fmt", "yuv420p", str(target)], check=True)


def features(path, coverage):
    cap = cv2.VideoCapture(str(path))
    means = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (24, 16), interpolation=cv2.INTER_AREA)
            means.append(small.mean(axis=(0, 1)))
    finally:
        cap.release()
    if len(means) < 2:
        raise ValueError("Too few decoded frames")
    changes = np.diff(means, axis=0)
    red_excess = changes[:, 2] - (changes[:, 0] + changes[:, 1]) / 2
    return dict(coverage=coverage, temporal_change=float(np.abs(changes).mean()),
                red_change=float(np.abs(red_excess).mean()))


def measure(path, n, fps, ranges=None):
    torch.cuda.synchronize()
    start = time.perf_counter()
    res = engine.analyze(path, fps, engine.LABELS, "cuda", ranges=ranges, total=n)
    if ranges is None and res["T"] != n:
        raise ValueError("Incomplete full inspection")
    ok = bool(engine.passes(res, engine.LABELS))
    torch.cuda.synchronize()
    return ok, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path, help="New directory for results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    engine._device("cuda")
    rows = []
    with tempfile.TemporaryDirectory() as work:
        target = Path(work) / "excerpt.mp4"
        for index, source_id in enumerate(TRAIN + HOLDOUT):
            original = next(p for p in args.dataset.glob(f"{source_id}.*") if p.is_file())
            edited = args.dataset / "out" / str(source_id) / "concatenated_video.mp4"
            for version, source in enumerate((original, edited)):
                clip(source, target)
                n, fps = metadata(target)
                # Two screening-window widths, balanced across versions.
                fraction = (0.5, 0.8)[(index + version) % 2]
                length = max(1, round(fraction * n))
                a = (n - length) // 2
                ranges = [(a, a + length)]
                if not rows:
                    measure(target, n, fps)  # CUDA initialization, outside timed examples
                start = time.perf_counter()
                row = features(target, length / n)
                row["feature_seconds"] = time.perf_counter() - start
                # Alternate the order to reduce warm-cache timing bias.
                for region in ([True, False] if (index + version) % 2 else [False, True]):
                    ok, sec = measure(target, n, fps, ranges if region else None)
                    name = "region" if region else "full"
                    row[name + "_pass"] = ok
                    row[name + "_seconds"] = sec
                row.update(source=source_id, version=("original", "author_edit")[version],
                           frames=n, fps=fps, ranges=ranges)
                rows.append(row)
                with (args.output / "observations.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(source_id, version, row["region_pass"], row["full_pass"], flush=True)
    training = [r for r in rows if r["source"] in TRAIN]
    testing = [r for r in rows if r["source"] in HOLDOUT]
    model = fit(training)
    report = dict(model=model, train_sources=TRAIN, test_sources=HOLDOUT,
                  training=evaluate(training, model), held_out=evaluate(testing, model))
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
