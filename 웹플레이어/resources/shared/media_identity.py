"""Stable identity shared by player and server: the sha256 of the video's content (backlog 15).

The same video keeps its media_id after a folder move or a copy to another PC. A large video is read in full only
once: while its path, size and modification time stay the same the recorded digest is reused (core.engine.digest).
The record lives in LUMI_MEDIA_DIGESTS, else <data>/media-digests.json.
"""

from dataclasses import dataclass
import os
from pathlib import Path

from core.engine.digest import DigestMemo
from shared.config import project_path

_MEMOS: dict[Path, DigestMemo] = {}


@dataclass(frozen=True)
class MediaIdentity:
    media_id: str
    path: str
    size: int
    mtime_ns: int


def digest_memo() -> DigestMemo:
    path = Path(os.getenv("LUMI_MEDIA_DIGESTS") or project_path(os.getenv("LUMI_DATA_DIR", "data")) / "media-digests.json")
    return _MEMOS.setdefault(path.resolve(), DigestMemo(path))


def identify_media(path: str | Path) -> MediaIdentity:
    resolved = Path(path).expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise ValueError("미디어 경로가 일반 파일이 아닙니다.")
    stat = resolved.stat()
    return MediaIdentity(
        media_id=digest_memo().sha256(resolved),
        path=str(resolved), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
    )
