"""Isolated entry point for the original GitHub LUMI engine (no cloud calls)."""

import argparse
import json
import sys
from pathlib import Path


CHANNELS = {
    "휘도 플래시": ("lum",), "빠른 장면 전환": ("scene",),
    "교집합": ("lum", "scene"), "적색 플래시": ("red",),
    "휘도 연장": ("lum_extended",), "적색 연장": ("red_extended",),
}


def interval_evidence(result, interval, windows, ends):
    from bisect import bisect_left
    start, end = interval.start_frame, interval.end_frame
    if interval.label == "정적 공간 패턴":
        row = result.frame_metrics_df.iloc[start]
        return [{"channel": "pattern", "timestamp_ms": float(row.timestamp_ms),
                 "area_pct": round(100 * float(row.pattern_area), 2),
                 "pairs": int(row.pattern_pairs), "cpd": float(row.pattern_cpd),
                 "run_frames": end - start + 1, "min_frames": result.fps_spec.n_static_0p5s}]
    records = []
    for channel in CHANNELS[interval.label]:
        items = windows[channel]
        idx = bisect_left(ends[channel], start)
        if idx < len(items) and items[idx]["first_frame"] <= end:
            sample = items[idx]
            relation = "overlap"
        else:
            # Short gaps between accepted flash windows can belong to a merged mask.
            nearby = items[max(0, idx - 1):idx + 1]
            if not nearby:
                continue
            sample = min(nearby, key=lambda w: max(start - w["last_frame"], w["first_frame"] - end, 0))
            relation = "adjacent"
        records.append({"channel": channel, "relation": relation, **sample})
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-width", type=int, default=640)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "vendor" / "lumi"))   # 저장소 루트의 vendor/lumi(vdcorefs)
    import torch
    from vdcorefs import ViewingConfig, analyze_video

    torch.set_num_threads(4)
    result = analyze_video(
        args.video, viewing=ViewingConfig(profile="laptop", analysis_max_width=args.max_width),
        device=None if args.device == "auto" else args.device,
        use_container_timestamps=True, collect_evidence=True,
    )
    groups = {}
    measurements = {}
    windows = result.evidence_windows
    ends = {key: [w['last_frame'] for w in values] for key, values in windows.items()}
    for interval in result.intervals:
        start = max(0, round(interval.start_sec * 1000))
        end = round(interval.end_sec * 1000)
        if end > start:
            groups.setdefault((start, end), []).append(interval.label)
            measurements.setdefault(f'{start}-{end}', {})[interval.label] = interval_evidence(result, interval, windows, ends)
    print(json.dumps({
        "engine": "lumi-lab-rockrovks/vdcorefs",
        "revision": "8f70d413b7cece00bf310158c836dff6dc46359f",
        "measurements": measurements,
        "device": str(result.device), "frames": result.total_frames,
        "hazards": [{"start_ms": start, "end_ms": end, "risk_types": sorted(set(labels))}
                    for (start, end), labels in sorted(groups.items())],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
