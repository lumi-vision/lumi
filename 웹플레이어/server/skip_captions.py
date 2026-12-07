"""Describe the saved interval being skipped using a loopback vision model."""

import asyncio
import base64
import math
import os
import secrets
import socket
import subprocess
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError, model_validator

from server.contracts import DangerSegment


SCENE_FORMAT_VERSION = 3


class SkipSceneRequest(BaseModel):
    view: Literal["original", "result", "compare"]
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    strength: int = Field(default=0, ge=0, le=9)

    @model_validator(mode="after")
    def valid_range(self):
        if self.end <= self.start:
            raise ValueError("건너뛰기 구간 종료가 시작보다 늦어야 합니다.")
        return self


def matching_segments(result, selection):
    fields = {
        "original": ("danger_segments",),
        "result": ("processed_danger_segments",),
        "compare": ("danger_segments", "processed_danger_segments"),
    }
    intervals = []
    for field in fields[selection.view]:
        for value in result.get(field) or []:
            try:
                segment = DangerSegment.model_validate(value)
            except ValidationError:
                continue
            intervals.append((segment, field == "danger_segments"))
    for start, end, entries in interval_groups(intervals):
        if math.isclose(start, selection.start, rel_tol=0, abs_tol=1e-6) and math.isclose(
            end, selection.end, rel_tol=0, abs_tol=1e-6
        ):
            original = any(flag for _, flag in entries)
            return original, [segment for segment, flag in entries if flag == original]
    return None


def interval_groups(intervals):
    groups = []
    for segment, tag in sorted(intervals, key=lambda pair: pair[0].start):
        if groups and segment.start <= groups[-1][1]:
            start, end, entries = groups[-1]
            entries.append((segment, tag))
            groups[-1] = start, max(end, segment.end), entries
        else:
            groups.append((segment.start, segment.end, [(segment, tag)]))
    return groups


async def annotate_segments(values, describe):
    output = list(values)
    valid = []
    for index, value in enumerate(values):
        try:
            valid.append((DangerSegment.model_validate(value), index))
        except ValidationError:
            continue
    for start, end, entries in interval_groups(valid):
        if all(segment.scene for segment, _ in entries):
            continue
        scene = await describe(start, end)
        if scene:
            for segment, index in entries:
                if not segment.scene:
                    output[index] = {**values[index], "scene": scene}
    return output


async def extract_frame(source, time):
    import imageio_ffmpeg

    proc = await asyncio.create_subprocess_exec(
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{time:.6f}", "-i", str(source), "-map", "0:v:0", "-frames:v", "1",
        "-vf", "scale=448:448:force_original_aspect_ratio=decrease", "-q:v", "4",
        "-f", "image2pipe", "-c:v", "mjpeg", "-",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}),
    )
    try:
        image, _ = await proc.communicate()
    except asyncio.CancelledError:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.wait()
        raise
    return image if proc.returncode == 0 and image.startswith(b"\xff\xd8") else b""


class LocalSceneModel:
    def __init__(self):
        self.process = None
        self.url = ""
        self.headers = {}

    def paths(self):
        paths = tuple(Path(os.getenv(name, "")).expanduser() for name in
                      ("LUMI_SCENE_SERVER", "LUMI_SCENE_MODEL", "LUMI_SCENE_PROJECTOR"))
        return paths if all(path.is_file() for path in paths) else None

    async def start(self, paths, client):
        binary, model, projector = (path.resolve() for path in paths)
        if self.process is None or self.process.returncode is not None:
            with socket.socket() as reserve:
                reserve.bind(("127.0.0.1", 0))
                port = reserve.getsockname()[1]
            key = secrets.token_urlsafe(24)
            self.url = f"http://127.0.0.1:{port}"
            self.headers = {"Authorization": f"Bearer {key}"}
            def argument(path):
                return os.path.relpath(path, binary.parent) if path.drive == binary.drive else str(path)
            device = os.getenv("LUMI_SCENE_DEVICE", "").strip()
            device_args = ["--device", device] if device else []
            self.process = await asyncio.create_subprocess_exec(
                str(binary), "--model", argument(model), "--mmproj", argument(projector),
                "--host", "127.0.0.1", "--port", str(port), "--api-key", key, "--alias", "lumi-scene",
                "--parallel", "1", "--ctx-size", "2048", "--n-gpu-layers", os.getenv("LUMI_SCENE_GPU_LAYERS", "99"),
                *device_args, cwd=binary.parent, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}),
            )
        while self.process.returncode is None:
            try:
                response = await client.get(self.url + "/health", timeout=1)
                if response.is_success:
                    return
            except httpx.RequestError:
                pass
            await asyncio.sleep(0.2)
        raise RuntimeError("로컬 장면 설명 모델을 시작하지 못했습니다.")

    async def close(self):
        if self.process is not None and self.process.returncode is None:
            try:
                self.process.kill()
            except ProcessLookupError:
                pass
            await self.process.wait()

    async def describe(self, source, start, end):
        paths = self.paths()
        if paths is None:
            return ""
        instruction = (
            "Caption this single still image in one short Korean sentence ending with 장면. Describe the visible background "
            "and the main figures or objects in their static positions. Describe their appearance only when clear. "
            "Do not infer movement, speech, emotions, identity, or the location beyond what is directly visible. "
            "Use at most 55 Korean characters and return only the caption."
        )
        image = await extract_frame(source, start + min(0.2, (end - start) * 0.2))
        if not image:
            return ""
        url = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
        parts = [{"type": "text", "text": instruction},
                 {"type": "image_url", "image_url": {"url": url}}]
        async with httpx.AsyncClient(timeout=18, trust_env=False, follow_redirects=False) as client:
            await self.start(paths, client)
            result = await client.post(self.url + "/v1/chat/completions", headers=self.headers, json={
                "model": "lumi-scene",
                "messages": [{"role": "user", "content": parts}],
                "temperature": 0, "max_tokens": 95, "stream": False,
            })
            result.raise_for_status()
            text = result.json()["choices"][0]["message"]["content"]
        details = " ".join(text.split()).strip(chr(34) + chr(39) + "“”. ")
        if any(word in details for word in ("대화", "말하는", "흔들", "움직", "달리는", "싸우는")):
            return ""
        if details.endswith("있다. 장면"):
            details = details.removesuffix("있다. 장면") + "있는 장면"
        return details if len(details) <= 110 else ""
