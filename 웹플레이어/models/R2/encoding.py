"""Select an encoder for R2 adaptive correction without requiring a GPU."""
import os
import subprocess
from functools import lru_cache

NVENC = ("-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq", "-rc", "constqp", "-qp", "14")


def cpu_options():
    # Leave capacity for decoding and the player, including on small laptops.
    cores = getattr(os, "process_cpu_count", os.cpu_count)() or 2
    threads = max(1, min(8, cores // 2))
    return ("-c:v", "libx264", "-crf", "17", "-threads", str(threads))


@lru_cache(maxsize=8)
def _can_encode(ffmpeg, width, height):
    # An encoder can be listed in FFmpeg even without a compatible driver.
    # Test an actual frame at the output dimensions before rendering.
    try:
        probe = subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
             f"color=size={width}x{height}:rate=24", "-frames:v", "1",
             *NVENC, "-pix_fmt", "yuv420p", "-f", "null", "-"],
            stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=8,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def use_nvenc(ffmpeg, width, height, timing):
    if timing.boundaries is not None or os.getenv("LUMI_B2_DEVICE", "auto").lower() == "cpu":
        return False
    return _can_encode(ffmpeg, width + width % 2, height + height % 2)
