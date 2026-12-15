"""파일 보관함과 원격 분석용 임시 링크를 관리한다."""

import asyncio
import hashlib
import subprocess
import hmac
import logging
import os
import secrets
import shutil
import time
import uuid
from pathlib import Path
from tempfile import mkdtemp

from fastapi import HTTPException

from apps.web_player.backend.contracts import ROI_ID, ROI_MODEL, RUNNER_MODELS
from apps.web_player.backend.db import Store, now

logger = logging.getLogger(__name__)


def check_video_stream(path: Path) -> None:
    """Probe before committing the upload. V excludes cover art and thumbnails."""
    probe = shutil.which("ffprobe")
    if not probe:
        raise HTTPException(503, "영상 검사 도구를 찾을 수 없습니다.")
    try:
        result = subprocess.run(
            [probe, "-v", "error", "-protocol_whitelist", "file", "-format_whitelist",
             "mov,matroska,webm", "-select_streams", "V:0", "-show_entries",
             "stream=width,height", "-of", "csv=p=0", str(path)],
            timeout=20, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(422, "영상 정보를 시간 안에 확인하지 못했습니다.") from exc
    except OSError as exc:
        raise HTTPException(503, "영상 검사 도구를 실행할 수 없습니다.") from exc
    size = result.stdout.strip().split(b",")
    if result.returncode or len(size) != 2 or not all(v.isdigit() and int(v) > 0 for v in size):
        raise HTTPException(422, "재생할 영상이 없거나 파일이 손상되었습니다. 다른 파일을 선택해 주세요.")


class MediaLibrary:
    def __init__(self, data: Path, store: Store):
        self.data = data
        self.store = store
        secret_path = data / ".signing-key"
        if not secret_path.exists():
            secret_path.write_text(secrets.token_hex(32), encoding="utf-8")
            try:
                secret_path.chmod(0o600)
            except OSError:
                pass
        self.signing_key = secret_path.read_text(encoding="utf-8").strip().encode()

    def signature(self, collection, item_id, expires):
        return hmac.new(
            self.signing_key, f"{collection}:{item_id}:{expires}".encode(), hashlib.sha256
        ).hexdigest()

    def source_url(self, collection, item_id):
        port = os.getenv("UVICORN_PORT", "8765")
        base = os.getenv("LUMI_PUBLIC_URL", f"http://127.0.0.1:{port}").rstrip("/")
        expires = int(time.time()) + int(os.getenv("LUMI_JOB_TIMEOUT", "1800")) + 600
        return f"{base}/worker-media/{collection}/{item_id}?expires={expires}&sig={self.signature(collection, item_id, expires)}"

    def get_item(self, collection, item_id):
        item = self.store.get(collection, item_id)
        if not item:
            raise HTTPException(404, "파일을 찾을 수 없습니다.")
        return item

    def analysis_model(self, model_id):
        if model_id in RUNNER_MODELS:
            return RUNNER_MODELS[model_id]
        return ROI_MODEL if model_id == ROI_ID else self.get_item("models", model_id)

    def asset_path(self, collection, item):
        return self.data / collection / (item["id"] + item["extension"])

    async def save_upload(self, collection, file, limit, extensions):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in extensions:
            raise HTTPException(415, "지원하지 않는 파일 형식입니다.")
        item_id = uuid.uuid4().hex
        path = self.data / collection / (item_id + suffix)
        temp = path.with_suffix(path.suffix + ".part")
        count = 0
        try:
            with temp.open("wb") as output:
                while chunk := await file.read(1024 * 1024):
                    count += len(chunk)
                    if count > limit:
                        raise HTTPException(413, f"파일은 {limit // (1024 * 1024)} MB 이하로 올려 주세요.")
                    output.write(chunk)
            if not count:
                raise HTTPException(400, "빈 파일은 올릴 수 없습니다.")
            if collection == "videos":
                await asyncio.to_thread(check_video_stream, temp)
            temp.replace(path)
        finally:
            await file.close()
            temp.unlink(missing_ok=True)
        return {
            "id": item_id,
            "name": Path(file.filename or "file").name[:200],
            "extension": suffix,
            "size": count,
            "created_at": now(),
        }

    async def remove_saved_videos(self, video_ids, active, pipelines):
        selected = set(video_ids)
        items = [item for item in self.store.all("videos") if item["id"] in selected]
        if not items:
            return 0
        jobs = [job for job in self.store.all("jobs") if job["video_id"] in selected]
        await self.remove_saved_files(items, jobs, active, pipelines)
        return len(items)

    async def remove_saved_files(self, items, jobs, active, pipelines):
        if any(job["status"] in ("queued", "running") or job["id"] in active for job in jobs):
            raise HTTPException(409, "진행 중인 분석이나 자막 생성이 끝난 뒤 삭제해 주세요.")
        for job in jobs:  # an explanation still being prepared must not write into the removed folder (M3)
            await pipelines.stop(job["id"])
        paths = [self.asset_path("videos", item) for item in items]
        paths.extend(self.data / "results" / job["id"] for job in jobs)
        if any(
            path.parent not in (self.data / "videos", self.data / "results")
            or not path.resolve().is_relative_to(self.data)
            for path in paths
        ):
            raise RuntimeError("삭제할 파일의 저장 경로가 올바르지 않습니다.")
        staging = Path(mkdtemp(prefix=".deleted-video-", dir=self.data))
        moved = []
        try:
            # Rename within the same volume so a busy file cannot leave half a deletion.
            for index, original in enumerate(paths):
                if original.exists():
                    staged = staging / str(index)
                    original.rename(staged)
                    moved.append((original, staged))
            self.store.remove_saved_items([item["id"] for item in items], [job["id"] for job in jobs])
        except Exception as error:
            for original, staged in reversed(moved):
                staged.rename(original)
            staging.rmdir()
            if isinstance(error, OSError):
                raise HTTPException(
                    409, "영상 파일을 사용 중입니다. 재생을 멈춘 뒤 다시 시도해 주세요."
                ) from error
            raise
        try:
            shutil.rmtree(staging)
        except OSError:
            logger.warning("Could not clean up staged files in %s", staging)
