"""엔진 결과 캐시(명세 12 §2.1, P2).

키 = 영상 내용 sha256 + model_id + 검사 유형 + 모드 + 공통·모델별 코드 버전. 같은 요청이면 엔진을 한 번만 돌리고, 다음 요청은 저장된 결과
(출력 JSON, 측정 기록, 보정본)를 요청한 결과 폴더로 꺼내 준다. 같은 키의 요청이 동시에 오면 뒤 요청은 앞 요청을 기다린다.

폴더 구조: <캐시>/<키>/entry.json + 실행기가 만든 파일들. 실행 중에는 <키>.part-<임의값>/에 쓰고 끝나면 이름을 바꾼다.
실패·취소된 실행은 남기지 않는다.
"""
import asyncio
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

from .catalog import ModelInfo
from .digest import DigestMemo, hash_file
from .lock import WAITING, EngineLock

FORMAT = "lumi-engine-cache/2"
ENTRY = "entry.json"
MAIN_OUTPUT = "processed.mp4"   # 캐시 안에서 보정본(첫 후보)의 이름. 꺼낼 때 요청한 output_path 이름이 된다
FILE_MARK = "lumi-cache-file:"  # 출력 JSON 안의 결과 폴더 경로를 캐시 안에서 상대 경로로 적는 표시


@lru_cache(maxsize=2)
def lumi11_revision(module="DL"):
    package = Path(__file__).resolve().parents[3] / "models" / module
    digest = hashlib.sha256()
    for source in sorted(package.rglob("*.py")):
        digest.update(source.relative_to(package).as_posix().encode())
        digest.update(source.read_bytes().replace(b"\r\n", b"\n"))
    if module == "DL":
        digest.update((package / "pattern_regnet.pt").read_bytes())
        digest.update((package / "partial" / "student.pt").read_bytes())
        digest.update((package / "partial" / "boundary.pt").read_bytes())
        digest.update((package / "partial" / "person.pt").read_bytes())
    return digest.hexdigest()


def shared_revision():
    """두 모델이 같이 사용하는 실행·인코딩·측정 파일은 실행 중 교체해도 키가 바뀐다."""
    digest = hashlib.sha256()
    models = Path(__file__).resolve().parents[3] / "models"
    for name in ("b2_video.py", "media_io.py", "measurements.py"):
        digest.update(name.encode())
        digest.update((models / name).read_bytes().replace(b"\r\n", b"\n"))
    for helper in sorted((models / "lumi_common").glob("*.py")):
        digest.update(helper.name.encode())
        digest.update(helper.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def manifest_digest(entry):
    encoded = json.dumps(entry, sort_keys=True, ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def request_scope(record):
    return (record.get("model_id"), record.get("analysis_mode", "verify"),
            tuple(record.get("hazard_types") or ()))


class EngineCache:
    def __init__(self, directory: str | Path, *, memo: DigestMemo | None = None):
        self.directory = Path(directory)
        self.memo = memo or DigestMemo(self.directory / "media-digests.json")
        self.lock = EngineLock(self.directory / "engine.lock")   # 웹·MCP 서버가 함께 쓰는 엔진 작업 잠금
        # 캐시 복사·교체·삭제에만 사용한다. 다른 영상의 분석 완료를 기다리지 않는다.
        self.entries_lock = EngineLock(self.directory / "entries.lock", poll_seconds=0.05)
        self._locks: dict[str, list] = {}   # 키 → [잠금, 쓰는 요청 수]

    @staticmethod
    def key(video_sha256: str, model_id: str, hazard_types, analysis_mode: str) -> str:
        material = {"format": FORMAT, "shared": shared_revision(), "video_sha256": video_sha256, "model_id": model_id,
                    "hazard_types": hazard_types, "analysis_mode": analysis_mode}
        if model_id == "lumi-partial-1-1":
            material["pattern_model"] = lumi11_revision()
        elif model_id == "lumi-stft-1-1":
            material["pattern_model"] = lumi11_revision("R2")
        return hashlib.sha256(json.dumps(material, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

    # --- 저장된 결과 --------------------------------------------------------------------------------------------

    @staticmethod
    def _index(folder: Path):
        try:
            entry = json.loads((folder / ENTRY).read_text(encoding="utf-8"))
        except (FileNotFoundError, NotADirectoryError, ValueError, RecursionError):
            return None
        return entry if isinstance(entry, dict) else None

    def load(self, key: str) -> dict | None:
        """조회는 파일을 지우지 않는다. 손상된 항목은 새 결과가 완성된 뒤에만 교체한다."""
        folder = self.directory / key
        entry = self._index(folder)
        if not entry or entry.get("format") != FORMAT:
            return None
        if entry.pop("checksum", None) != manifest_digest(entry) or entry.get("key") != key:
            return None
        files, hashes, payload = entry.get("files"), entry.get("hashes"), entry.get("payload")
        if (not isinstance(files, list) or not all(isinstance(name, str) for name in files)
                or not isinstance(hashes, dict) or sorted(hashes) != files
                or not isinstance(payload, dict) or payload.get("kind") not in ("detection", "video")):
            return None
        if payload["kind"] == "video" and (MAIN_OUTPUT not in files
                or payload.get("output_path") != FILE_MARK + MAIN_OUTPUT):
            return None
        try:
            for name in files:
                path = folder / name
                if (Path(name).is_absolute() or ".." in Path(name).parts
                        or not path.resolve().is_relative_to(folder.resolve())
                        or not path.is_file() or hash_file(path) != hashes[name]):
                    return None
        except (FileNotFoundError, ValueError):
            return None
        return entry

    def store(self, key: str, work: Path, payload: dict, request: dict) -> None:
        files = sorted(path.relative_to(work).as_posix() for path in work.rglob("*") if path.is_file())
        hashes = {name: hash_file(work / name) for name in files}
        entry = {"format": FORMAT, **request, "payload": relative(payload, work), "files": files, "hashes": hashes, "key": key}
        entry["checksum"] = manifest_digest(entry)
        (work / ENTRY).write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        target = self.directory / key
        displaced = None
        if target.exists():
            if self.load(key) is not None:
                shutil.rmtree(work)
                return
            displaced = self.directory / f"{key}.invalid-{uuid.uuid4().hex}"
            os.replace(target, displaced)
        try:
            os.replace(work, target)
        except OSError:
            if displaced is not None:
                os.replace(displaced, target)
            raise
        if displaced is not None:
            if displaced.is_dir() and not displaced.is_symlink():
                shutil.rmtree(displaced)
            else:
                displaced.unlink()

    def released_entries(self, deleted, retained, removed_media):
        """호출하는 쪽에서 entries_lock을 보유한다. 이전 코드 버전의 같은 요청도 정리한다."""
        candidates = {self.key(sha, model, list(types) or None, mode)
                      for sha, (model, mode, types) in deleted - retained}
        selected = []
        for folder in self.directory.iterdir():
            if (len(folder.name) != 64 or any(c not in "0123456789abcdef" for c in folder.name)
                    or folder.is_symlink() or folder.is_junction() or not folder.is_dir()):
                continue
            if folder.name in candidates:
                selected.append(folder)
                continue
            entry = self._index(folder)
            if not entry or entry.get("format") not in (FORMAT, "lumi-engine-cache/1"):
                continue
            sha = entry.get("video_sha256")
            if not isinstance(sha, str):
                continue
            if sha in removed_media:
                selected.append(folder)
                continue
            try:
                scope = (sha, request_scope(entry))
                if scope in deleted and scope not in retained:
                    selected.append(folder)
            except TypeError:
                continue
        return selected

    def materialize(self, key: str, entry: dict, output_path: Path) -> dict:
        """저장된 파일을 요청한 결과 폴더에 놓고, 그 경로로 바꾼 출력 JSON을 돌려준다."""
        folder, target_dir = self.directory / key, output_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in entry["files"]:
            target = output_path if name == MAIN_OUTPUT else target_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.unlink(missing_ok=True)
            source = folder / name
            if source.suffix.lower() == ".mp4":
                try:   # 같은 디스크면 영상은 하드 링크로(공간을 더 쓰지 않는다). 결과 쪽 파일은 고쳐 쓰지 않는다
                    os.link(source, target)
                    continue
                except OSError:
                    pass
            shutil.copy2(source, target)
        return absolute(entry["payload"], output_path)

    # --- 실행 ---------------------------------------------------------------------------------------------------

    async def run(self, video_path, model: ModelInfo, analysis_mode: str, hazard_types, output_path: Path, execute,
                  progress=None):
        """(출력 JSON, 캐시에서 꺼냈는가). execute(work_output_path)는 엔진을 한 번 돌려 출력 JSON을 준다.

        캐시에 없으면 엔진 작업 잠금을 잡고(다른 프로세스의 엔진 작업이 끝나기를 기다린다) 캐시를 한 번 더 본다.
        그 사이 다른 프로세스가 같은 요청을 끝냈으면 엔진을 돌리지 않는다(E01x).
        """
        video_sha256 = await asyncio.to_thread(self.memo.sha256, video_path)
        key = await asyncio.to_thread(self.key, video_sha256, model.model_id, hazard_types, analysis_mode)
        slot = self._locks.setdefault(key, [asyncio.Lock(), 0])
        slot[1] += 1
        try:
            async with slot[0]:
                hit = await self._read_into(key, output_path)
                if hit is not None:
                    return hit, True
                wait = (lambda: progress(0, WAITING)) if progress is not None else None
                async with self.lock.hold(on_wait=wait):
                    hit = await self._read_into(key, output_path)
                    if hit is not None:
                        return hit, True
                    request = work_request(video_sha256, model, hazard_types, analysis_mode)
                    return await self._execute(key, request, execute, output_path), False
        finally:
            slot[1] -= 1
            if not slot[1]:
                self._locks.pop(key, None)

    async def _read_into(self, key, output_path):
        async with self.entries_lock.hold():
            entry = await asyncio.to_thread(self.load, key)
            if entry is not None:
                return await asyncio.to_thread(self.materialize, key, entry, output_path)
        return None

    async def _execute(self, key: str, request: dict, execute, output_path: Path) -> dict:
        work = self.directory / f"{key}.part-{uuid.uuid4().hex}"
        work.mkdir(parents=True)
        try:
            payload = await execute(work / MAIN_OUTPUT)
            async with self.entries_lock.hold():
                await asyncio.to_thread(self.store, key, work, payload, request)
                entry = await asyncio.to_thread(self.load, key)
                if entry is None:
                    raise RuntimeError("루미 결과를 캐시에 저장하지 못했습니다.")
                return await asyncio.to_thread(self.materialize, key, entry, output_path)
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise


# 저장소 루트(core/engine의 두 단계 위). 이 패키지는 표준 라이브러리만 쓰므로(웹 환경에서도 불러온다) shared.paths를
# import하지 않고 같은 위치(shared.paths.ENGINE_CACHE_DIR)를 직접 계산한다.
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "web_player" / "engine-cache"


def work_request(video_sha256: str, model: ModelInfo, hazard_types, analysis_mode: str) -> dict:
    return {"video_sha256": video_sha256, "model_id": model.model_id, "hazard_types": hazard_types,
            "analysis_mode": analysis_mode}


def default_cache_dir() -> Path:
    """웹과 MCP 서버가 함께 쓰는 엔진 결과 캐시 폴더. LUMI_ENGINE_CACHE_DIR, 없으면 웹 데이터 폴더의 engine-cache.

    웹 백엔드의 기본 데이터 폴더(data/web_player)와 같은 곳(shared.paths.ENGINE_CACHE_DIR)이라 따로 설정하지 않아도
    두 서버가 같은 결과를 쓴다. 상대 경로는 저장소 루트 기준이다(두 서버 모두 저장소 루트에서 실행한다).
    """
    value = os.getenv("LUMI_ENGINE_CACHE_DIR", "").strip()
    if not value:
        return DEFAULT_CACHE_DIR
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def relative(value, work: Path):
    """출력 JSON 안의 작업 폴더 경로 → 표시가 붙은 상대 경로."""
    if isinstance(value, dict):
        return {key: relative(item, work) for key, item in value.items()}
    if isinstance(value, list):
        return [relative(item, work) for item in value]
    if isinstance(value, str) and value:
        try:
            return FILE_MARK + Path(value).resolve().relative_to(work.resolve()).as_posix()
        except (ValueError, OSError):
            return value
    return value


def absolute(value, output_path: Path):
    """표시가 붙은 상대 경로 → 요청한 결과 폴더의 경로(보정본 첫 후보는 output_path)."""
    if isinstance(value, dict):
        return {key: absolute(item, output_path) for key, item in value.items()}
    if isinstance(value, list):
        return [absolute(item, output_path) for item in value]
    if isinstance(value, str) and value.startswith(FILE_MARK):
        name = value[len(FILE_MARK):]
        return str(output_path if name == MAIN_OUTPUT else output_path.parent / name)
    return value
