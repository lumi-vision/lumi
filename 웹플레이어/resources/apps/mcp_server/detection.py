"""MCP 서버의 루미 검출 작업(명세 12 P3): start_detection · get_detection_status · get_detection_result.

검출은 웹과 같은 `core.engine`(같은 엔진·같은 버전·같은 결과)으로 한다. 엔진 결과 캐시와 엔진 작업 잠금을 웹과
함께 쓰므로, 같은 영상·model_id·검사 유형·모드면 엔진은 한 번만 돌고, 웹이 분석 중이면 이 작업은 기다린다(T03x).

작업 기록은 서버 데이터 폴더의 `detections/<작업 ID>/`에 둔다. 보정본(verify 모드)은 전용 폴더
`data/lumi-corrected/<작업 ID>/`(Settings.corrected_dir, 기본 허용 폴더)에 만들어 결과의 경로를 플레이어·다른 Tool이
그대로 열 수 있게 한다. 웹 업로드 폴더와 섞지 않는다. 원본 영상은 복사하지 않는다.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any
import uuid

from core import engine as lumi_engine
from core.engine.lock import WAITING
from core.explanation.hazard_subtitles import display as hazard_display
from core.explanation.hazard_subtitles.service import resolve_media
from shared.config import Settings

JOB_FILE = "job.json"
MAX_ACTIVE = 4
ACTIVE = ("queued", "running")


def shown_name(hazard_type: str, engine: str | None = None) -> str:
    """사용자에게 보이는 유형 이름(config/hazard_display.json). 예: 교집합 → "휘도 플래시 + 빠른 장면 전환"."""
    return " + ".join(hazard_display.display_types([hazard_type], engine))


def display_names(types: list[str], engine: str | None = None) -> dict[str, str]:
    """엔진 유형(hazard_types 그대로) → 표시 이름. 판정·요청에는 엔진 유형을 쓰고, 화면 문장에만 이 이름을 쓴다."""
    return {name: shown_name(name, engine) for name in types}


def public_models() -> list[dict[str, Any]]:
    """판정 권한이 있는 모델만(규칙 기반 탐지 모델과 딥러닝 기반 탐지 모델). 실험 모델은 내놓지 않는다."""
    return [{"model_id": model.model_id, "name": model.name, "engine": model.engine,
             "hazard_types": list(model.hazard_types), "display": display_names(list(model.hazard_types), model.engine),
             "analysis_modes": list(lumi_engine.ANALYSIS_MODES), "decision_authority": model.decision_authority}
            for model in lumi_engine.list_models()]


def judged_model(model_id: str):
    model = lumi_engine.model_info(model_id)
    if not model.decision_authority:
        raise ValueError("판정 권한이 있는 규칙 기반 탐지 모델과 딥러닝 기반 탐지 모델만 쓸 수 있어요.")
    return model


class DetectionService:
    def __init__(self, settings: Settings, *, cache: lumi_engine.EngineCache | None = None) -> None:
        self.settings = settings
        self.root = Path(settings.data_dir) / "detections"
        self.cache = cache or lumi_engine.EngineCache(lumi_engine.default_cache_dir())
        self.tasks: dict[str, asyncio.Task] = {}
        # 작업 기록 읽기(조회 Tool, 스레드)와 바꾸기(작업, 이벤트 루프)를 겹치지 않게 한다. Windows는 열려 있는 파일을
        # os.replace로 바꾸지 못한다.
        self._io = threading.RLock()
        self.closed = False
        self._recover()

    # --- 기록 --------------------------------------------------------------------------------------------------

    def _folder(self, job_id: str) -> Path:
        if not isinstance(job_id, str) or len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            raise ValueError("서버가 발급한 검출 작업 ID를 사용하세요.")
        return self.root / job_id

    def _read(self, job_id: str) -> dict[str, Any]:
        path = self._folder(job_id) / JOB_FILE
        try:
            with self._io:
                return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise ValueError("검출 작업을 찾을 수 없습니다.") from None

    def _write(self, record: dict[str, Any]) -> None:
        folder = self._folder(record["job_id"])
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder / f".{JOB_FILE}.{uuid.uuid4().hex}.tmp"
        with self._io:
            temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, folder / JOB_FILE)

    def _update(self, job_id: str, **values: Any) -> dict[str, Any]:
        with self._io:
            record = {**self._read(job_id), **values}
            self._write(record)
        return record

    def _recover(self) -> None:
        """서버가 꺼질 때 진행 중이던 작업은 실패로 남긴다(다시 요청하면 캐시나 엔진으로 다시 만든다)."""
        if not self.root.is_dir():
            return
        for path in self.root.glob(f"*/{JOB_FILE}"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("status") in ACTIVE:
                    self._write({**record, "status": "failed", "stage": "failed",
                                 "error": "서버가 다시 시작되어 검출이 중단됐어요. 다시 요청해 주세요."})
            except (OSError, ValueError, KeyError):
                continue

    # --- 작업 --------------------------------------------------------------------------------------------------

    async def start(self, video_path: str, model_id: str, hazard_types: list[str] | None = None,
                    analysis_mode: str = "detect") -> dict[str, Any]:
        if self.closed:
            raise ValueError("검출 서버가 종료 중입니다.")
        model = judged_model(model_id)
        lumi_engine.catalog.check_request(model_id, analysis_mode, hazard_types)
        identity = await asyncio.to_thread(resolve_media, video_path, self.settings.allowed_dirs)
        if analysis_mode == "verify":
            self._corrected_root()
        if not lumi_engine.engine_python():
            raise ValueError("루미 실행 환경(LUMI_B2_PYTHON)이 연결되지 않아 검출을 시작할 수 없어요.")
        if sum(not task.done() for task in self.tasks.values()) >= MAX_ACTIVE:
            raise ValueError("검출 대기열이 가득 찼어요. 진행 중인 작업이 끝난 뒤 다시 요청해 주세요.")
        job_id = uuid.uuid4().hex
        record = {"job_id": job_id, "status": "queued", "stage": "queued", "progress": 0, "error": None,
                  "media_id": identity.media_id, "source_path": identity.path, "model_id": model.model_id,
                  "analysis_mode": analysis_mode, "hazard_types": hazard_types, "result": None}
        self._write(record)
        task = asyncio.create_task(self._run(job_id))
        self.tasks[job_id] = task
        task.add_done_callback(lambda finished: self.tasks.pop(job_id, None)
                               if self.tasks.get(job_id) is finished else None)
        return {"job_id": job_id, "media_id": identity.media_id, "status": "queued"}

    async def _run(self, job_id: str) -> None:
        record = self._read(job_id)
        output = self._output_folder(record)

        def progress(percent: int, stage: str) -> None:
            waiting = stage == WAITING
            self._update(job_id, status="queued" if waiting else "running", stage=stage,
                         progress=0 if waiting else max(1, min(99, percent)))

        try:
            self._update(job_id, status="running", stage="루미 검출 준비", progress=1)
            await asyncio.to_thread(resolve_media, record["source_path"], self.settings.allowed_dirs,
                                    record["media_id"])
            result = await lumi_engine.run_engine(
                record["source_path"], record["model_id"], record["analysis_mode"], record["hazard_types"],
                progress, output_path=output / "processed.mp4", cache=self.cache,
            )
            self._update(job_id, status="completed", stage="completed", progress=100,
                         result=detection_result(result))
        except asyncio.CancelledError:
            self._update(job_id, status="cancelled", stage="cancelled")
            raise
        except (ValueError, RuntimeError, OSError) as exc:
            known = (ValueError, lumi_engine.EngineError, lumi_engine.EngineResultError)
            message = str(exc) if isinstance(exc, known) else "루미 검출 중 오류가 발생했어요."
            self._update(job_id, status="failed", stage="failed", error=message)

    def _output_folder(self, record: dict[str, Any]) -> Path:
        """보정본은 전용 폴더(data/lumi-corrected/<작업 ID>), 원본만 검사할 때는 작업 폴더(영상을 만들지 않는다)."""
        if record["analysis_mode"] == "detect":
            return self._folder(record["job_id"])
        return self._corrected_root() / record["job_id"]

    def _corrected_root(self) -> Path:
        root = Path(self.settings.corrected_dir).resolve()
        if not any(root.is_relative_to(Path(item).resolve()) for item in self.settings.allowed_dirs):
            raise ValueError("보정본 폴더(data/lumi-corrected)가 LUMI_ALLOWED_DIRS에 없어 보정본을 만들 수 없어요. "
                             ".env의 LUMI_ALLOWED_DIRS에 추가해 주세요.")
        return root

    def status(self, job_id: str) -> dict[str, Any]:
        record = self._read(job_id)
        result = record.get("result") or {}
        return {"job_id": job_id, "media_id": record["media_id"], "model_id": record["model_id"],
                "status": record["status"], "stage": record["stage"], "progress": record["progress"],
                "error_message": record["error"], "decision_authority": authority(record["model_id"]),
                "engine_version": result.get("engine_version")}

    def result(self, job_id: str) -> dict[str, Any]:
        record = self._read(job_id)
        if record["status"] != "completed" or not isinstance(record.get("result"), dict):
            raise ValueError("검출이 아직 끝나지 않았거나 실패했어요. get_detection_status로 상태를 확인해 주세요.")
        resolve_media(record["source_path"], self.settings.allowed_dirs, record["media_id"])
        return {"job_id": job_id, "media_id": record["media_id"], "model_id": record["model_id"],
                "analysis_mode": record["analysis_mode"], "decision_authority": authority(record["model_id"]),
                **record["result"]}

    async def pipeline_detections(self, video_path: Path, model_id: str, progress=None) -> dict[str, Any]:
        """설명 파이프라인 입력 detections(02 §4)를 엔진(core/engine) 결과(캐시)로 만든다. 모든 유형, 원본 검사."""
        judged_model(model_id)
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="pipeline-", dir=self.root) as folder:
            try:
                result = await lumi_engine.run_engine(video_path, model_id, "detect", None, progress,
                                                      output_path=Path(folder) / "processed.mp4", cache=self.cache)
                return result.detections()
            except (lumi_engine.EngineError, lumi_engine.EngineResultError) as exc:
                raise ValueError(str(exc)) from exc

    async def close(self) -> None:
        self.closed = True
        tasks = [task for task in self.tasks.values() if not task.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def detection_result(result: lumi_engine.EngineResult) -> dict[str, Any]:
    """EngineResult → 검출 결과(구간은 정수 ms, [start, end)). 보정본은 이 작업 폴더의 파일이다."""
    engine = result.engine
    detections = result.detections()   # 판정 권한이 있는 규칙 기반 탐지 모델과 딥러닝 기반 탐지 모델은 측정 기록을 남긴다(없으면 실패로 기록)
    name = engine.get("name")
    segments = [{**{key: item[key] for key in ("start_ms", "end_ms", "hazard_type")},
                 "display": shown_name(item["hazard_type"], name)} for item in detections["segments"]]
    checked = detections["hazard_types_checked"]
    videos = [{"reduction_percent": choice.get("reduction_percent"), "path": choice.get("output_path")}
              for choice in result.verified_strengths]
    if result.analysis_mode == "detect":
        correction = {"status": "not_requested", "videos": []}
    else:
        correction = {"status": "verified" if videos else "not_verified", "videos": videos}
    return {"engine": engine, "engine_version": engine_version(engine), "hazard_types_checked": checked,
            "display": display_names(checked, name), "segments": segments, "correction": correction,
            "cached": result.cached}


def authority(model_id: str) -> str:
    """판정 소스(명세 12 P5): 위험 구간을 정한 엔진 이름. 설명·질의응답은 판정을 바꾸지 않는다."""
    return lumi_engine.model_info(model_id).engine


def engine_version(engine: dict[str, Any]) -> str:
    """엔진 이름@기준 버전(예: lumi-1.1@260f170). 버전을 모르면 이름만."""
    name, version = engine.get("name"), engine.get("version")
    return f"{name}@{version}" if version else str(name)
