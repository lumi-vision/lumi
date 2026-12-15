"""영상 내용 sha256과 그 기록(백로그 15, 명세 12 §2.1 엔진 결과 캐시 키).

큰 영상은 처음 한 번만 끝까지 읽는다. 경로·크기·수정 시각이 기록과 같으면 저장된 값을 다시 쓴다.
기록 파일은 JSON 하나다. 여러 프로세스가 같은 파일을 써도 원자적으로 바꾸므로 깨지지 않는다(겹치면 다시 계산될 뿐이다).
"""
import hashlib
import json
import os
from pathlib import Path
import threading
import uuid

FORMAT = "lumi-media-digests/1"


def hash_file(path: Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class DigestMemo:
    """파일 내용 sha256 기록. path가 None이면 이 프로세스 안에서만 기억한다."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._entries: dict | None = None

    def _read(self) -> dict:
        if self.path is None:
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        files = data.get("files") if isinstance(data, dict) and data.get("format") == FORMAT else None
        return {key: value for key, value in (files or {}).items() if isinstance(value, dict)}

    def _write(self, entries: dict) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps({"format": FORMAT, "files": entries}, ensure_ascii=False, indent=1),
                             encoding="utf-8")
        os.replace(temporary, self.path)

    def sha256(self, file: str | Path) -> str:
        """파일 내용의 sha256(64자 16진수). 경로·크기·수정 시각이 기록과 같으면 파일을 읽지 않는다."""
        resolved = Path(file).expanduser().resolve(strict=True)
        stat = resolved.stat()
        key, stamp = str(resolved), (stat.st_size, stat.st_mtime_ns)
        with self._lock:
            if self._entries is None:
                self._entries = self._read()
            entry = self._entries.get(key)
            if entry and (entry.get("size"), entry.get("mtime_ns")) == stamp and isinstance(entry.get("sha256"), str):
                return entry["sha256"]
        digest = hash_file(resolved)
        after = resolved.stat()
        if (after.st_size, after.st_mtime_ns) != stamp:   # 읽는 동안 바뀌었다: 기록하지 않는다
            return digest
        with self._lock:
            entries = {**self._read(), **self._entries}   # 다른 프로세스가 더한 기록을 잃지 않는다
            entries[key] = {"size": stamp[0], "mtime_ns": stamp[1], "sha256": digest}
            self._entries = entries
            try:
                self._write(entries)
            except OSError:
                pass   # 기록을 못 남겨도 값은 맞다. 다음에 다시 계산한다
        return digest
