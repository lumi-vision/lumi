"""원본의 프레임 시각과 오디오 길이를 보존하는 영상 입출력."""

import json
import math
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory


def probe_timeline(path, *, allow_short_lead=False, allow_vfr=False):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise ValueError("영상 분석에는 FFmpeg와 ffprobe가 필요합니다.")
    process = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-show_frames",
            "-show_entries",
            "stream=avg_frame_rate,color_transfer,color_primaries,duration:frame=best_effort_timestamp_time,duration_time,pkt_duration_time",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if process.returncode:
        raise ValueError("B2에서 영상 프레임 정보를 읽을 수 없습니다.")
    data = json.loads(process.stdout)
    try:
        stream = data["streams"][0]

        timestamps = [float(frame["best_effort_timestamp_time"]) for frame in data["frames"]]
    except (KeyError, ValueError, ZeroDivisionError, IndexError) as exc:
        raise ValueError("B2에서 영상 FPS와 시간 정보를 확인할 수 없습니다.") from exc
    if not timestamps or not all(math.isfinite(t) for t in timestamps):
        raise ValueError("영상에 유효한 프레임 표시 시각이 없습니다.")
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("원본 프레임 표시 시각이 겹치거나 역행합니다.")
    if (
        stream.get("color_transfer") in {"smpte2084", "arib-std-b67"}
        or stream.get("color_primaries") == "bt2020"
    ):
        raise ValueError("B2는 SDR 영상을 지원합니다.")
    try:
        fps = float(Fraction(stream["avg_frame_rate"]))
    except (ValueError, KeyError, ZeroDivisionError):
        fps = 0
    if allow_vfr:
        # Stream duration includes the last displayed frame (including MP4 edits).
        duration = stream.get("duration")
        last = data["frames"][-1]
        if duration not in (None, "N/A"):
            end = timestamps[0] + float(duration)
        else:
            tail = last.get("duration_time") or last.get("pkt_duration_time")
            if tail in (None, "N/A"):
                raise ValueError("원본의 마지막 프레임 표시 시간을 확인할 수 없습니다.")
            end = timestamps[-1] + float(tail)
        if not math.isfinite(end) or end <= timestamps[-1]:
            raise ValueError("마지막 프레임의 종료 시각이 올바르지 않습니다.")
        bounds = [*timestamps, end]
        mean_fps = len(timestamps) / (end - timestamps[0])
        # Keep the established CFR path only for a genuinely uniform timeline.
        if fps <= 0 or any(abs(t - timestamps[0] - i / fps) > 0.000002 for i, t in enumerate(bounds)):
            return len(timestamps), mean_fps, bounds
    if fps <= 0:
        raise ValueError("영상의 프레임률을 확인할 수 없습니다.")
    period = 1 / fps
    # Use the original B2 app's CFR tolerance for rounded container timestamps.
    if all(
        b > a and abs(b - a - period) <= max(0.0015, 0.02 * period)
        for a, b in zip(timestamps, timestamps[1:])
    ):
        return len(timestamps), fps, None

    # Some MP4 edit lists shorten only the first displayed frame. Keep that frame
    # in the detector input; use the steady cadence for the model's frame windows.
    if allow_short_lead and len(timestamps) >= 4:
        step = (timestamps[-1] - timestamps[1]) / (len(timestamps) - 2)
        tolerance = max(0.0015, 0.02 * step)
        if 0 < timestamps[1] - timestamps[0] < step and all(
            b > a and abs((b - a) - step) <= tolerance and abs(b - (timestamps[1] + i * step)) <= tolerance
            for i, (a, b) in enumerate(zip(timestamps[1:], timestamps[2:]), 1)
        ):
            end = timestamps[-1] + step
            if stream.get("duration") not in (None, "N/A"):
                stream_end = timestamps[0] + float(stream["duration"])
                if stream_end > timestamps[-1]:
                    end = stream_end
            return len(timestamps), 1 / step, [*timestamps, end]
    raise ValueError("프레임 표시 간격이 일정하지 않아 이 검사 모드에서 시간축을 확인할 수 없습니다.")


def probe(path):
    count, fps, _ = probe_timeline(path)
    return count, fps


@dataclass(frozen=True)
class MediaTiming:
    start: float
    video_delay: float
    audio_codec: str
    audio_delay: float | None = None
    audio_duration: float | None = None
    boundaries: list[float] | None = None


def source_timing(path):
    process = subprocess.run(
        [
            shutil.which("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "format=start_time:stream=codec_type,codec_name,start_time,duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if process.returncode:
        raise ValueError("원본 오디오와 영상의 시작 시각을 확인할 수 없습니다.")
    media = json.loads(process.stdout)
    start = float(media.get("format", {}).get("start_time", "0").replace("N/A", "0"))
    video = next(stream for stream in media["streams"] if stream["codec_type"] == "video")
    video_start = float(video.get("start_time", str(start)).replace("N/A", str(start)))
    audio = next((stream for stream in media["streams"] if stream["codec_type"] == "audio"), {})
    # Preserve the original AAC packets. Other audio codecs use a browser-compatible AAC track.
    delay = float(audio.get("start_time", start)) - start if audio else None
    duration = audio.get("duration")
    return MediaTiming(
        start,
        video_start - start,
        "copy" if audio.get("codec_name") == "aac" else "aac",
        delay,
        None if duration in (None, "N/A") else float(duration),
    )


@lru_cache(maxsize=1)
def passthrough_option(ffmpeg):
    help_text = subprocess.check_output([ffmpeg, "-hide_banner", "-h", "full"])
    return "-fps_mode:v" if b"-fps_mode" in help_text else "-vsync"


@contextmanager
def vfr_encoder(audio_source, target, width, height, fps, ffmpeg, timing, on_frame):
    import av

    # MP4 sample durations come from packet timestamps; set the last duration too.
    # Disable B frames so encoded DTS/PTS refer to the same input sample.
    base = Fraction(1, 1000000)
    bounds = [round((t - timing.boundaries[0]) * 1000000) for t in timing.boundaries]
    durations = dict(zip(bounds, (b - a for a, b in zip(bounds, bounds[1:]))))
    with TemporaryDirectory(prefix="vfr-", dir=Path(target).parent) as temp:
        track = Path(temp) / "video.mp4"
        with av.open(str(track), "w", options={"movie_timescale": "1000000"}) as output:
            stream = output.add_stream("libx264", rate=Fraction(fps).limit_denominator(100000))
            stream.width, stream.height = width + width % 2, height + height % 2
            stream.pix_fmt = "yuv420p"
            stream.time_base = stream.codec_context.time_base = base
            stream.options = {"bf": "0", "crf": "18", "threads": "2"}
            count = 0

            def mux(packets):
                for packet in packets:
                    packet.duration = durations[packet.pts]
                    output.mux(packet)

            def write(frame):
                nonlocal count
                if width % 2 or height % 2:
                    import cv2

                    frame = cv2.copyMakeBorder(frame, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT)
                sample = av.VideoFrame.from_ndarray(frame, format="bgr24")
                sample.pts, sample.time_base = bounds[count], base
                mux(stream.encode(sample))
                count += 1
                if on_frame:
                    on_frame(count)

            yield write
            if count != len(bounds) - 1:
                raise ValueError("보정본 프레임 수가 원본과 다릅니다.")
            mux(stream.encode(None))
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-copyts",
                "-itsoffset",
                str(timing.video_delay),
                "-i",
                str(track),
                "-itsoffset",
                str(-timing.start),
                "-i",
                str(audio_source),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c:v",
                "copy",
                "-c:a",
                timing.audio_codec,
                "-avoid_negative_ts",
                "disabled",
                "-movie_timescale",
                "1000000",
                "-video_track_timescale",
                "1000000",
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
        )


class EncoderError(ValueError):
    """FFmpeg stopped accepting frames or failed to finalize the candidate."""


@contextmanager
def candidate_encoder(audio_source, target, width, height, fps, ffmpeg, timing, *, on_frame=None, codec=None):
    if timing.boundaries is not None:
        with vfr_encoder(audio_source, target, width, height, fps, ffmpeg, timing, on_frame) as write:
            yield write
        return
    filters = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    video_options = []
    if timing.video_delay:
        filters += f",settb=AVTB,setpts=PTS+({timing.video_delay:.9f})/TB"
        # Retain offsets smaller than a single frame period when encoding the raw video.
        video_options = [passthrough_option(ffmpeg), "passthrough", "-enc_time_base:v", "1:90000"]
    with subprocess.Popen(
        [
            ffmpeg,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-copyts",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-itsoffset",
            f"{-timing.start:.9f}",
            "-i",
            str(audio_source),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-vf",
            filters,
            *video_options,
            *(codec or ("-c:v", "libx264", "-crf", "18", "-threads", "2")),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            timing.audio_codec,
            "-avoid_negative_ts",
            "disabled",
            "-movflags",
            "+faststart",
            str(target),
        ],
        stdin=subprocess.PIPE,
    ) as encoder:
        try:
            with encoder.stdin:
                frames_written = 0

                def write_frame(frame):
                    nonlocal frames_written
                    # A contiguous BGR frame can go straight to the pipe.
                    # Non-contiguous views and frame wrappers still use tobytes().
                    try:
                        pixels = memoryview(frame).cast("B")
                    except TypeError:
                        pixels = frame.tobytes()
                    encoder.stdin.write(pixels)
                    frames_written += 1
                    if on_frame is not None:
                        on_frame(frames_written)

                yield write_frame
        except BrokenPipeError as exc:
            raise EncoderError("보정 후보 영상을 인코딩하지 못했습니다.") from exc
        if encoder.wait():
            raise EncoderError("보정 후보 영상을 인코딩하지 못했습니다.")
