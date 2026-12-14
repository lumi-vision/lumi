"""엔진 결과 캐시(명세 12 §2.1, P2).

키 = 영상 내용 sha256 + model_id + 검사 유형 + 모드. 같은 요청이면 엔진을 한 번만 돌리고, 다음 요청은 저장된 결과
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
from .digest import DigestMemo
from .lock import WAITING, EngineLock

FORMAT = "lumi-engine-cache/1"
ENTRY = "entry.json"
MAIN_OUTPUT = "processed.mp4"   # 캐시 안에서 보정본(첫 후보)의 이름. 꺼낼 때 요청한 output_path 이름이 된다
FILE_MARK = "lumi-cache-file:"  # 출력 JSON 안의 결과 폴더 경로를 캐시 안에서 상대 경로로 적는 표시


@lru_cache(maxsize=2)
def lumi11_revision(module="lumi11"):
    package = Path(__file__).resolve().parents[3] / "models" / module
    digest = hashlib.sha256()
    for source in sorted(package.rglob("*.py")):
        digest.update(source.relative_to(package).as_posix().encode())
        digest.update(source.read_bytes().replace(b"\r\n", b"\n"))
    if module == "lumi11":
        digest.update((package / "pattern_regnet.pt").read_bytes())
        digest.update((package / "partial" / "student.pt").read_bytes())
        digest.update((package / "partial" / "boundary.pt").read_bytes())
        digest.update((package / "partial" / "person.pt").read_bytes())
    return digest.hexdigest()


class EngineCache:
    def __init__(self, directory: str | Path, *, memo: DigestMemo | None = None):
        self.directory = Path(directory)
        self.memo = memo or DigestMemo(self.directory / "media-digests.json")
        self.lock = EngineLock(self.directory / "engine.lock")   # 웹·MCP 서버가 함께 쓰는 엔진 작업 잠금
        self._locks: dict[str, list] = {}   # 키 → [잠금, 쓰는 요청 수]

    @staticmethod
    def key(video_sha256: str, model_id: str, hazard_types, analysis_mode: str) -> str:
        material = {"format": FORMAT, "video_sha256": video_sha256, "model_id": model_id,
                    "hazard_types": hazard_types, "analysis_mode": analysis_mode}
        if model_id == "lumi-partial-1-1":
            material["pattern_model"] = lumi11_revision()
        elif model_id == "lumi-stft-1-1":
            material["pattern_model"] = lumi11_revision("lumi_r2")
        return hashlib.sha256(json.dumps(material, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

    # --- 저장된 결과 --------------------------------------------------------------------------------------------

    def load(self, key: str) -> dict | None:
        folder = self.directory / key
        try:
            entry = json.loads((folder / ENTRY).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (not isinstance(entry, dict) or entry.get("format") != FORMAT or not isinstance(entry.get("payload"), dict)
                or not all(isinstance(name, str) and (folder / name).is_file() for name in entry.get("files", []))):
            shutil.rmtree(folder, ignore_errors=True)   # 깨진 기록은 버리고 다시 실행한다
            return None
        return entry

    def store(self, key: str, work: Path, payload: dict, request: dict) -> None:
        files = sorted(path.relative_to(work).as_posix() for path in work.rglob("*") if path.is_file())
        entry = {"format": FORMAT, **request, "payload": relative(payload, work), "files": files}
        (work / ENTRY).write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        try:
            os.replace(work, self.directory / key)
        except OSError:   # 다른 프로세스가 먼저 저장했다: 그쪽을 쓴다
            shutil.rmtree(work, ignore_errors=True)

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
        key = self.key(video_sha256, model.model_id, hazard_types, analysis_mode)
        slot = self._locks.setdefault(key, [asyncio.Lock(), 0])
        slot[1] += 1
        try:
            async with slot[0]:
                entry = await asyncio.to_thread(self.load, key)
                cached = entry is not None
                if entry is None:
                    wait = (lambda: progress(0, WAITING)) if progress is not None else None
                    async with self.lock.hold(on_wait=wait):
                        entry = await asyncio.to_thread(self.load, key)
                        cached = entry is not None
                        if entry is None:
                            await self._execute(key, work_request(video_sha256, model, hazard_types, analysis_mode),
                                                execute)
                            entry = await asyncio.to_thread(self.load, key)
                            if entry is None:
                                raise RuntimeError("루미 결과를 캐시에 저장하지 못했습니다.")
                payload = await asyncio.to_thread(self.materialize, key, entry, output_path)
        finally:
            slot[1] -= 1
            if not slot[1]:
                self._locks.pop(key, None)
        return payload, cached

    async def _execute(self, key: str, request: dict, execute) -> None:
        work = self.directory / f"{key}.part-{uuid.uuid4().hex}"
        work.mkdir(parents=True)
        try:
            payload = await execute(work / MAIN_OUTPUT)
            await asyncio.to_thread(self.store, key, work, payload, request)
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
