"""Adapt the upstream B2 detector and its correction to browser-ready video."""
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

SOURCE = Path(__file__).resolve().parent / "b2_source"


def probe(path):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise ValueError("B2 분석에는 FFmpeg와 ffprobe가 필요합니다.")
    process = subprocess.run([
        ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_frames",
        "-show_entries", "stream=avg_frame_rate,color_transfer,color_primaries:frame=best_effort_timestamp_time",
        "-of", "json", str(path),
    ], capture_output=True, text=True, encoding="utf-8", check=False)
    if process.returncode:
        raise ValueError("B2에서 영상 프레임 정보를 읽을 수 없습니다.")
    data = json.loads(process.stdout)
    try:
        stream = data["streams"][0]
        fps = float(Fraction(stream["avg_frame_rate"]))
        timestamps = [float(frame["best_effort_timestamp_time"]) for frame in data["frames"]]
    except (KeyError, ValueError, ZeroDivisionError, IndexError) as exc:
        raise ValueError("B2에서 영상 FPS와 시간 정보를 확인할 수 없습니다.") from exc
    if not timestamps or fps <= 0:
        raise ValueError("B2에서 분석할 영상 프레임이 없습니다.")
    if stream.get("color_transfer") in {"smpte2084", "arib-std-b67"} or stream.get("color_primaries") == "bt2020":
        raise ValueError("B2는 SDR 영상을 지원합니다.")
    period = 1 / fps
    # Use the original B2 app's CFR tolerance for rounded container timestamps.
    if any(b <= a or abs(b - a - period) > max(.0015, .02 * period)
           for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("B2는 고정 프레임률 영상을 지원합니다.")
    return len(timestamps), fps


def intervals(result):
    # B2's end frame is inclusive, while the player uses an exclusive end time.
    return [{"start": item.start_frame / result.fps, "end": (item.end_frame + 1) / result.fps,
             "risk": item.label} for item in result.intervals]


STRENGTHS = range(0, 91, 10)


class AnalysisProgress:
    def __init__(self, report):
        self.report = report
        self.last = None

    def update(self, value, stage):
        current = (value, stage)
        if self.report is not None and current != self.last:
            self.report(value, stage)
            self.last = current

    def frames(self, total, start, end, stage):
        if self.report is None:
            return None
        self.update(start, stage)

        def frame_done(count):
            self.update(start + (end - start) * min(count, total) // total, stage)

        return frame_done


def dimming_schedule(has_masks, version, deadline):
    if not has_masks:
        yield 0
        return
    if version != "1.1":
        yield from STRENGTHS
        return

    longest = 0.0
    for index, strength in enumerate(STRENGTHS[:-1]):
        candidate_started = monotonic()
        yield strength
        now = monotonic()
        longest = max(longest, now - candidate_started)
        remaining = deadline - now
        outstanding = len(STRENGTHS) - index - 1
        # Masked candidates can take longer to recheck than the 0% candidate.
        if longest * (outstanding + 4) + 30 > remaining:
            if strength < 60 and longest * 6 + 30 < remaining:
                yield 60
            break
    yield STRENGTHS[-1]


@dataclass(frozen=True)
class MediaTiming:
    start: float
    video_delay: float
    audio_codec: str


def source_timing(path):
    process = subprocess.run([
        shutil.which("ffprobe"), "-v", "error", "-show_entries",
        "format=start_time:stream=codec_type,codec_name,start_time", "-of", "json", str(path),
    ], capture_output=True, text=True, encoding="utf-8", check=False)
    if process.returncode:
        raise ValueError("원본 오디오와 영상의 시작 시각을 확인할 수 없습니다.")
    media = json.loads(process.stdout)
    start = float(media.get("format", {}).get("start_time", "0").replace("N/A", "0"))
    video = next(stream for stream in media["streams"] if stream["codec_type"] == "video")
    video_start = float(video.get("start_time", str(start)).replace("N/A", str(start)))
    audio = next((stream for stream in media["streams"] if stream["codec_type"] == "audio"), {})
    # Preserve the original AAC packets. Other audio codecs use a browser-compatible AAC track.
    return MediaTiming(start, video_start - start, "copy" if audio.get("codec_name") == "aac" else "aac")


@lru_cache(maxsize=1)
def passthrough_option(ffmpeg):
    help_text = subprocess.check_output([ffmpeg, "-hide_banner", "-h", "full"])
    return "-fps_mode:v" if b"-fps_mode" in help_text else "-vsync"


@contextmanager
def candidate_encoder(audio_source, target, width, height, fps, ffmpeg, timing, *, on_frame=None):
    filters = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    video_options = []
    if timing.video_delay:
        filters += f",settb=AVTB,setpts=PTS+({timing.video_delay:.9f})/TB"
        # Retain offsets smaller than a single frame period when encoding the raw video.
        video_options = [passthrough_option(ffmpeg), "passthrough", "-enc_time_base:v", "1:90000"]
    with subprocess.Popen([
        ffmpeg, "-nostdin", "-y", "-v", "error", "-copyts", "-f", "rawvideo", "-pixel_format", "bgr24",
        "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
        "-itsoffset", f"{-timing.start:.9f}", "-i", str(audio_source),
        "-map", "0:v:0", "-map", "1:a:0?", "-vf", filters, *video_options,
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "2",
        "-c:a", timing.audio_codec, "-avoid_negative_ts", "disabled", "-movflags", "+faststart", str(target),
    ], stdin=subprocess.PIPE) as encoder:
        try:
            with encoder.stdin:
                frames_written = 0

                def write_frame(frame):
                    nonlocal frames_written
                    encoder.stdin.write(frame.tobytes())
                    frames_written += 1
                    if on_frame is not None:
                        on_frame(frames_written)

                yield write_frame
        except BrokenPipeError as exc:
            raise ValueError("B2 후보 영상을 인코딩하지 못했습니다.") from exc
        if encoder.wait():
            raise ValueError("B2 후보 영상을 인코딩하지 못했습니다.")


def render_candidate(source, target, fps, analysis, percent, ffmpeg, *, timing,
                     use_model_weights=False, on_frame=None):
    """Apply the existing desktop app's inward-only, linear-light dimming rule."""
    import cv2
    import numpy as np

    width, height = analysis.orig_width, analysis.orig_height
    values = np.arange(256, dtype=np.float32) / 255
    linear = np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)
    packed = analysis.packed_hazards.confirmed_core_packed
    cap = cv2.VideoCapture(str(source))
    try:
        with candidate_encoder(source, target, width, height, fps, ffmpeg, timing, on_frame=on_frame) as write_frame:
            for index in range(analysis.total_frames):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("감광 후보를 만들 때 원본 프레임을 읽을 수 없습니다.")
                if percent:
                    small = np.unpackbits(packed[index], axis=-1)[..., :analysis.analysis_width]
                    if small.any():
                        mask = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
                        inside = mask.astype(bool)
                        if use_model_weights:
                            weights = analysis.get_frame_weight_mask(index, orig_resolution=True)[inside]
                        else:
                            distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                            weights = np.minimum(distance[inside] / 3, 1)
                        alpha = weights * (percent / 100)
                        corrected = linear[frame[inside]] * (1 - alpha[:, None])
                        encoded = np.where(corrected <= .0031308, corrected * 12.92,
                                           1.055 * corrected ** (1 / 2.4) - .055)
                        frame[inside] = np.rint(np.clip(encoded, 0, 1) * 255).astype(np.uint8)
                write_frame(frame)
    finally:
        cap.release()


def recheck(path, analyze_video, options, frame_count, fps, *, on_frame=None):
    encoded_frames, encoded_fps = probe(path)
    if encoded_frames != frame_count or abs(encoded_fps - fps) > .001:
        raise ValueError("B2 후보의 시간축이 원본과 일치하지 않습니다.")
    callbacks = {"on_frame": on_frame} if on_frame is not None else {}
    checked = analyze_video(path, **options, **callbacks, collect_physical_stats=False, collect_masks=False)
    if checked.total_frames != frame_count or abs(checked.fps - fps) > .001:
        raise ValueError("B2 후보 재검사에서 일부 프레임 또는 시간축을 확인하지 못했습니다.")
    return checked


def passes(checked, hazard_labels):
    return not (
        checked.is_dangerous or checked.intervals or any(checked.frame_masks[label].any() for label in hazard_labels)
    )


def try_residual(source, base_path, work, count, fps, ffmpeg, check, is_verified, profiles, size,
                 *, timing, progress, start, end):
    from lumi11.residual_correction import correction_profiles, render_residual

    current = base_path
    applied = {}
    for attempt in range(3):
        if not profiles:
            break
        target = work / f"{base_path.stem}-refine-{attempt}.mp4"
        first = start + (end - start) * attempt // 3
        last = start + (end - start) * (attempt + 1) // 3
        middle = (first + last) // 2
        renderer = progress.frames(count, first, middle, "추가 보정 중")
        with candidate_encoder(source, target, *size, fps, ffmpeg, timing, on_frame=renderer) as write_frame:
            render_residual(current, count, fps, profiles, write_frame, strong=attempt > 0)
        current.unlink()
        current = target
        applied.update(dict.fromkeys(profiles))
        checked = check(current, progress.frames(count, middle, last, "추가 보정본 재검사 중"))
        if is_verified(checked):
            return current, list(applied)
        profiles = correction_profiles(checked, fps)
    current.unlink(missing_ok=True)
    return None


def process_b2(source, destination, version="1.0", analysis_mode="verify", hazard_types=None, *, report=None):
    if analysis_mode not in {"detect", "verify"}:
        raise ValueError("지원하지 않는 루미 분석 모드입니다.")
    verify = analysis_mode == "verify"
    deadline = monotonic() + float(os.getenv("LUMI_JOB_TIMEOUT", "1800"))
    source, destination = Path(source), Path(destination)
    ffmpeg = shutil.which("ffmpeg") if verify else None
    if verify and not ffmpeg:
        raise ValueError("B2 보정 영상 인코딩에는 FFmpeg가 필요합니다.")
    progress = AnalysisProgress(report)
    progress.update(0, "원본 영상 확인 중")
    frame_count, fps = probe(source)
    timing = source_timing(source) if verify else None
    device = os.getenv("LUMI_B2_DEVICE", "auto")
    if version == "1.1":
        from lumi11.lumi11_masks import load_engine, save_masks
        analyze_video, options, hazard_labels = load_engine(device)
    elif version == "1.0":
        if str(SOURCE) not in sys.path:
            sys.path.insert(0, str(SOURCE))
        import torch
        from partial_coreops_1112 import B2PartialConfig
        from vdcoreps import ALL_HAZARD_LABELS, PSEConfig, ViewingConfig, analyze_video

        torch.set_num_threads(4)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in {"cuda", "cpu"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("B2에 지정된 연산 장치를 사용할 수 없습니다.")
        viewing = ViewingConfig(profile="laptop", diagonal_inch=15.6, viewing_distance_cm=56,
                                l_max_cd_m2=200, analysis_max_width=640)
        options = {"viewing": viewing, "pse": PSEConfig(),
                   "mask_config": B2PartialConfig().to_mask_config(), "device": device}
        hazard_labels = ALL_HAZARD_LABELS
    else:
        raise ValueError("지원하지 않는 루미 모델 버전입니다.")
    scope = {}
    if hazard_types is not None:
        if not isinstance(hazard_types, (list, tuple)) or not hazard_types or not set(hazard_types).issubset(hazard_labels):
            raise ValueError("선택한 위험 유형을 이 루미 모델에서 검사할 수 없어요.")
        hazard_labels = tuple(dict.fromkeys(hazard_types))
        options["hazard_types"] = hazard_labels
        scope["hazard_types"] = list(hazard_labels)
    on_frame = progress.frames(frame_count, 2, 18 if verify else 94, "원본 검사 중")
    callbacks = {"on_frame": on_frame} if on_frame is not None else {}
    original = analyze_video(source, **options, **callbacks, collect_physical_stats=False, collect_masks=verify)
    if original.total_frames != frame_count or abs(original.fps - fps) > .001:
        raise ValueError("B2 원본 분석의 시간축을 확인할 수 없습니다.")

    original_segments = intervals(original)
    if os.getenv("LUMI_SCENE_PREPASS") == "1":
        preview = destination.parent / "original-intervals.json"
        temporary = preview.with_suffix(".tmp")
        temporary.write_text(json.dumps(original_segments, ensure_ascii=False), encoding="utf-8")
        temporary.replace(preview)
    if not verify:
        progress.update(97, "원본 검사 결과 정리 중")
        return {"kind": "detection", "danger_segments": original_segments, "verified_strengths": [], **scope}
    progress.update(20, "부분 보정 마스크 준비 중")
    if original.packed_hazards is None:
        raise ValueError("B2 원본 분석의 부분 마스크를 확인할 수 없습니다.")
    if version == "1.1":
        save_masks(original, destination.parent / "lumi11-masks", source, options, png=False)

    def check(path, on_frame):
        return recheck(path, analyze_video, options, frame_count, fps, on_frame=on_frame)

    def is_verified(checked):
        return passes(checked, hazard_labels)

    if version == "1.1":
        from lumi11.residual_correction import correction_cost, correction_profiles

    candidates = {}
    pending = []
    strongest = None
    verified = []
    has_masks = original.packed_hazards.confirmed_core_packed.any()
    strengths = dimming_schedule(has_masks, version, deadline)
    candidate_slots = len(STRENGTHS) if has_masks else 1
    checked_candidates = 0
    longest_check = 0.0
    with TemporaryDirectory(prefix="candidates-", dir=destination.parent) as directory:
        work = Path(directory)
        for strength in strengths:
            started = monotonic()
            path = work / f"strength-{strength}.mp4"
            slot = STRENGTHS.index(strength)
            first = 22 + 58 * slot // candidate_slots
            last = 22 + 58 * (slot + 1) // candidate_slots
            middle = (first + last) // 2
            renderer = progress.frames(frame_count, first, middle, f"감광 {strength}% 후보 생성 중")
            render_candidate(source, path, fps, original, strength, ffmpeg,
                             timing=timing, use_model_weights=version == "1.1", on_frame=renderer)
            checked = check(path, progress.frames(frame_count, middle, last, f"감광 {strength}% 후보 재검사 중"))
            checked_candidates += 1
            longest_check = max(longest_check, monotonic() - started)
            if is_verified(checked):
                candidates[strength] = (path, [])
            elif version == "1.1" and not candidates and (profiles := correction_profiles(checked, fps)):
                # Keep the two bases with the lowest estimated intervention.
                cost = correction_cost(profiles) + .25 * strength / 90
                size = (checked.orig_width, checked.orig_height)
                entry = (cost, strength, path, profiles, size)
                if strength == STRENGTHS[-1]:
                    strongest = entry
                pending.append(entry)
                pending.sort(key=lambda candidate: candidate[:2])
                if len(pending) > 2:
                    discarded = pending.pop()
                    if discarded is not strongest:
                        discarded[2].unlink()
            else:
                path.unlink()

        if strongest is not None and all(entry is not strongest for entry in pending):
            pending.append(strongest)

        if strongest is not None and checked_candidates < len(STRENGTHS):
            # Try a different residual profile early when the strength sweep had to shorten.
            pending.sort(key=lambda entry: entry is not strongest)

        for position, entry in enumerate(pending):
            if candidates and deadline - monotonic() < 3 * longest_check + 30:
                break
            _, strength, path, profiles, size = entry
            if entry is strongest and candidates and strength > min(candidates):
                used_effects = {effect for _, corrections in candidates.values() for effect in corrections}
                if not used_effects or profiles.keys() <= used_effects:
                    continue
            first = 80 + 16 * position // len(pending)
            last = 80 + 16 * (position + 1) // len(pending)
            refined = try_residual(source, path, work, frame_count, fps, ffmpeg, check, is_verified,
                                   profiles, size, timing=timing, progress=progress, start=first, end=last)
            if refined is not None:
                candidates[strength] = refined

        progress.update(97, "검증 결과 저장 중")
        for index, (strength, (path, corrections)) in enumerate(sorted(candidates.items())):
            target = destination if index == 0 else destination.with_name(f"strength-{strength}.mp4")
            path.replace(target)
            choice = {"reduction_percent": strength, "output_path": str(target)}
            if corrections:
                choice["corrections"] = corrections
            verified.append(choice)

    result = {"danger_segments": original_segments, "verified_strengths": verified, **scope}
    if verified:
        return {"kind": "video", "output_path": str(destination), "processed_danger_segments": [], **result}
    return {"kind": "detection", **result}


def report_progress(percent, stage):
    print("LUMI_PROGRESS " + json.dumps({"percent": percent, "stage": stage}, ensure_ascii=False),
          file=sys.stderr, flush=True)


if __name__ == "__main__":
    try:
        with redirect_stdout(sys.stderr):
            arguments = sys.argv[1:]
            if len(arguments) == 5:
                arguments[-1] = json.loads(arguments[-1])
            report = report_progress if os.getenv("LUMI_ANALYSIS_PROGRESS") == "1" else None
            payload = process_b2(*arguments, report=report)
        json.dump(payload, sys.stdout, ensure_ascii=False)
    except ValueError as exc:
        json.dump({"error": str(exc)}, sys.stdout, ensure_ascii=False)
        sys.exit(1)
