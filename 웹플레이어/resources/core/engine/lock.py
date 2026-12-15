"""엔진 작업 잠금: 웹과 MCP 서버가 루미 엔진을 동시에 하나만 돌린다(명세 12 §3, T03x).

잠금은 엔진 결과 캐시 폴더의 `engine.lock` 파일이다. 운영체제 파일 잠금이라 프로세스가 죽으면 저절로 풀린다.
다른 작업이 잡고 있으면 기다린다(취소할 수 있게 짧게 쉬며 다시 시도한다).
"""
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path

WAITING = "다른 루미 분석이 끝나기를 기다리는 중"

if os.name == "nt":
    import msvcrt

    def _try_lock(fd: int) -> bool:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class EngineLock:
    def __init__(self, path: str | Path, *, poll_seconds: float = 0.5):
        self.path = Path(path)
        self.poll_seconds = poll_seconds

    def try_acquire(self) -> int | None:
        """잡으면 파일 번호, 다른 쪽이 잡고 있으면 None."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        if _try_lock(fd):
            return fd
        os.close(fd)
        return None

    @staticmethod
    def release(fd: int) -> None:
        try:
            _unlock(fd)
        finally:
            os.close(fd)

    @asynccontextmanager
    async def hold(self, on_wait=None):
        """잠금을 잡을 때까지 기다린다. 처음 기다리게 되면 on_wait()을 한 번 부른다."""
        fd = await asyncio.to_thread(self.try_acquire)
        if fd is None and on_wait is not None:
            on_wait()
        while fd is None:
            await asyncio.sleep(self.poll_seconds)
            fd = await asyncio.to_thread(self.try_acquire)
        try:
            yield
        finally:
            await asyncio.to_thread(self.release, fd)
