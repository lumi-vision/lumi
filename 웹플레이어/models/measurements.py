"""검사 결과에서 구간 시각, 위험도 그래프와 설명용 측정 기록을 만든다."""

import hashlib
import json
import math
import sys
from dataclasses import asdict


def intervals(result, boundaries=None, *, offset=0.0):
    """Translate frame-relative spans to the media clock used by the player."""
    def seconds(index):
        return offset + (index / result.fps if boundaries is None else boundaries[index] - boundaries[0])

    # B2's end frame is inclusive, while the player uses an exclusive end time.
    return [
        {"start": seconds(item.start_frame), "end": seconds(item.end_frame + 1), "risk": item.label}
        for item in result.intervals
    ]


# 엔진이 이미 계산한 프레임 측정·기준값·마스크 요약을 원본 검사 직후 파일로 남긴다.
# 판정·보정은 바꾸지 않고, 실패해도 분석 결과를 막지 않는다(실패는 파일에 기록).
MEASUREMENTS_FILE = "lumi-measurements.json"
MEASUREMENTS_FORMAT = "lumi-measurements/1"
ENGINES = {  # apps/web_player/backend/contracts.py B2_VERSIONS와 같은 대응
    "r2": {
        "model_id": "lumi-stft-1-1",
        "name": "lumi-r2",
        "upstream": "규칙 기반 탐지 모델 · 시간 규칙 + 공간 패턴 STFT",
    },
    "1.1": {
        "model_id": "lumi-partial-1-1",
        "name": "lumi-1.1",
        "upstream": "딥러닝 기반 탐지 모델 · 시간 규칙 + RegNet 공간 패턴",
    },
}
PATTERN_TYPES = ("정적 공간 패턴", "동적 공간 패턴", "공간 패턴")
# The engines skip a measuring step and write 0 unless one of these types is checked
# (the check_* flags in both vdcoreps/pipeline.py and the shared temporal.py).
SCENE_TYPES = ("휘도 플래시", "빠른 장면 전환", "교집합")
LUM_TYPES = (*SCENE_TYPES, "휘도 연장")
RED_TYPES = ("적색 플래시", "적색 연장")
COLUMN_TYPES = {
    "lum_step_area": LUM_TYPES,
    "lum_transitions_1s": LUM_TYPES,
    "diag_transitions_25pct": LUM_TYPES,
    "scene_transitions_1s": SCENE_TYPES,
    "red_step_area": RED_TYPES,
    "red_transitions_1s": RED_TYPES,
}


def column_types(name):
    """Hazard types that make the engine measure this column (None: always computed)."""
    return PATTERN_TYPES if name.startswith("pattern_") else COLUMN_TYPES.get(name)


def engine_version(source, settings):
    """Fingerprint the engine source and run settings for a reproducible analysis record."""
    digest = hashlib.sha256()
    for folder in (source, source.parent / "lumi_common"):
        for item in sorted(folder.rglob("*.py")):
            digest.update(item.relative_to(source.parent).as_posix().encode() + b"\0")
            # Windows and Linux checkouts must yield the same fingerprint.
            digest.update(hashlib.sha256(item.read_bytes().replace(b"\r\n", b"\n")).digest())
    weights = source / "pattern_regnet.pt"
    if weights.is_file():
        digest.update(hashlib.sha256(weights.read_bytes()).digest())
    digest.update(json.dumps(settings, sort_keys=True, ensure_ascii=False).encode())
    return digest.hexdigest()[:12]


def measurement_values(values):
    import numpy as np

    if values.dtype.kind == "f":
        return [
            round(value, 6) if math.isfinite(value) else None for value in values.astype(np.float64).tolist()
        ]
    if values.dtype.kind in "biu":
        return values.tolist()
    return [str(value) for value in values.tolist()]


def frame_measurements(result, checked, *, offset=0.0):
    """Copy `frame_metrics_df` column by column; times become integer ms."""
    import numpy as np

    table = result.frame_metrics_df
    columns = {}
    for name in table:
        values = np.asarray(table[name])
        if values.shape != (result.total_frames,):
            raise ValueError(f"프레임 측정 {name} 열의 길이가 프레임 수와 다릅니다.")
        if name == "timestamp_ms":
            frame_ms = np.rint(values.astype(np.float64) + offset * 1000).astype(np.int64)
            if frame_ms[0] < 0 or np.any(np.diff(frame_ms) <= 0):
                raise ValueError("프레임 시각이 0 이상으로 증가하지 않습니다.")
            columns = {"frame_ms": frame_ms.tolist(), **columns}
        elif name != "frame":
            columns[name] = measurement_values(values)
    if "frame_ms" not in columns:
        raise ValueError("프레임 측정에 시각(timestamp_ms)이 없습니다.")
    # "Not measured" must not read as "measured 0": a 0 stays only where its types were checked.
    unmeasured = [
        name
        for name in columns
        if (types := column_types(name)) is not None and not any(label in types for label in checked)
    ]
    for name in unmeasured:
        columns[name] = [None] * result.total_frames
    return columns, unmeasured


def mask_summaries(result, spans):
    """Summarize the confirmed correction mask (all checked types together) per segment."""
    import numpy as np

    packed = getattr(result, "packed_hazards", None)
    core = None if packed is None else packed.confirmed_core_packed
    if core is None:
        return None
    width = result.analysis_width
    if core.ndim != 3 or len(core) != result.total_frames or core.shape[2] != (width + 7) // 8:
        raise ValueError("루미 마스크 크기가 분석 결과와 다릅니다.")
    height = core.shape[1]
    valid = np.packbits(np.ones(width, dtype=bool))
    popcount = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
    summaries = []
    for start, stop in spans:
        union = np.zeros_like(core[0])
        pixels = []
        for frame in core[start:stop]:
            frame = frame & valid
            union |= frame
            pixels.append(int(popcount[frame].sum()))
        bits = np.unpackbits(union, axis=-1)[:, :width].astype(bool)
        rows, cols = np.flatnonzero(bits.any(axis=1)), np.flatnonzero(bits.any(axis=0))
        box = None
        if rows.size:
            box = {
                "x": round(int(cols[0]) / width, 4),
                "y": round(int(rows[0]) / height, 4),
                "width": round(int(cols[-1] + 1 - cols[0]) / width, 4),
                "height": round(int(rows[-1] + 1 - rows[0]) / height, 4),
            }
        summaries.append(
            {
                "frames_with_mask": sum(1 for count in pixels if count),
                "area_mean": round(sum(pixels) / len(pixels) / (width * height), 4),
                "area_max": round(max(pixels) / (width * height), 4),
                "bbox": box,
            }
        )
    return summaries


def measurement_record(result, version, options, source, supported, checked, boundaries=None, *, offset=0.0):
    engine = ENGINES[version]
    settings = {key: asdict(options[key]) for key in ("viewing", "pse", "mask_config")}
    threshold = getattr(result.frame_metrics_df, "attrs", {}).get("pattern_score_min")
    if threshold is not None:
        settings["pse"]["pattern_score_min"] = float(threshold)
    measurements, unmeasured = frame_measurements(result, checked, offset=offset)
    masks = mask_summaries(result, [(item.start_frame, item.end_frame + 1) for item in result.intervals])
    segments = []
    # Same time axis as the player's danger_segments (1.1 reads variable frame times from `boundaries`).
    for index, (item, segment) in enumerate(zip(result.intervals, intervals(result, boundaries, offset=offset))):
        peak_risk = {
            "calibrated": item.peak_risk_calibrated,
            "ppr_pct": item.peak_risk_ppr_pct,
            "nomura": item.peak_risk_nomura,
            "vfm_weibull": item.peak_risk_vfm_weibull,
        }
        segments.append(
            {
                "hazard_type": item.label,
                "start": segment["start"],
                "end": segment["end"],
                # Frame range of the original video, end excluded (the engine's end_frame + 1).
                "start_frame": int(item.start_frame),
                "end_frame": int(item.end_frame) + 1,
                "peak_risk": {key: float(value) for key, value in peak_risk.items() if math.isfinite(value)},
                "mask": None if masks is None else masks[index],
            }
        )
    return {
        "format": MEASUREMENTS_FORMAT,
        "status": "completed",
        "engine": {
            "model_id": engine["model_id"],
            "name": engine["name"],
            "version": engine_version(source, settings),
            "hazard_types_supported": list(supported),
            "viewing": {key: value for key, value in settings["viewing"].items() if value is not None},
        },
        "engine_source": engine["upstream"],
        "hazard_types_checked": list(checked),
        "device": str(result.device),
        "fps": float(result.fps),
        "frames": int(result.total_frames),
        "analysis_size": [int(result.analysis_width), int(result.analysis_height)],
        "original_size": [int(result.orig_width), int(result.orig_height)],
        "criteria": settings["pse"],
        "mask_config": settings["mask_config"],
        "measurements": measurements,
        "unmeasured": unmeasured,
        "masks": None if masks is None else "confirmed_core",
        "segments": segments,
    }


def export_measurements(result, path, version, options, source, supported, checked, boundaries=None, *, offset=0.0):
    try:
        record = measurement_record(result, version, options, source, supported, checked, boundaries, offset=offset)
        text = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except Exception as exc:  # 측정 저장 실패가 탐지·보정을 멈추지 않게 한다.
        error = f"{type(exc).__name__}: {exc}"[:500]
        print(f"루미 측정 저장 실패 · {error}", file=sys.stderr)
        text = json.dumps(
            {"format": MEASUREMENTS_FORMAT, "status": "failed", "error": error}, ensure_ascii=False
        )
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        print(f"루미 측정 파일을 쓰지 못했습니다 · {type(exc).__name__}", file=sys.stderr)


def risk_curve(analysis, offset):
    """Calibrated B2 score, reduced to chronological extrema per time bin."""
    metrics = analysis.frame_metrics_df
    times = metrics["timestamp_ms"]
    scores = metrics["risk_calibrated"]
    points = [
        (round(float(t) / 1000 + offset, 6), round(float(v), 3))
        for t, v in zip(times, scores)
        if math.isfinite(t) and math.isfinite(v)
    ]
    return thin_curve(points)


def thin_curve(points):
    if len(points) <= 1024:
        return points
    first, last = points[0][0], points[-1][0]
    width = (last - first) / 510
    if width <= 0:
        return points[:1]
    selected = {0, len(points) - 1}
    low = high = 0
    previous = 0
    for i, (t, score) in enumerate(points):
        bucket = min(509, int((t - first) / width))
        if bucket != previous:
            selected.update((low, high))
            previous = bucket
            low = high = i
        if score < points[low][1]:
            low = i
        if score > points[high][1]:
            high = i
    selected.update((low, high))
    return [points[i] for i in sorted(selected)]
