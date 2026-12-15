"""Environment configuration; paths resolve relative to the project root."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv


from shared.paths import APP_ROOT, REPO_ROOT as PROJECT_ROOT
# 기본 허용 영상 폴더: 이 저장소의 media와 웹플레이어 업로드 폴더(data/web_player/videos).
# 웹플레이어 결과 폴더(data/web_player/results)는 보정본이라 넣지 않는다. 설명·측정 대상은 원본 영상이다.
# data/lumi-corrected: MCP start_detection(verify)의 보정본 전용 폴더. 결과 경로를 외부 클라이언트·플레이어가 열 수 있게
# 허용 폴더에 둔다(명세 12 P3). 웹 업로드 폴더와 섞지 않는다.
CORRECTED_DIR = "data/lumi-corrected"
DEFAULT_ALLOWED_DIRS = f"data/media;data/web_player/videos;{CORRECTED_DIR}"


def project_path(value: str) -> Path:
    return (APP_ROOT / value).resolve()


@dataclass(frozen=True)
class Settings:
    server_url: str = "http://127.0.0.1:8000/mcp"
    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = APP_ROOT / "data"
    allowed_dirs: tuple[Path, ...] = (APP_ROOT / "data" / "media", APP_ROOT / "data" / "web_player" / "videos",
                                      APP_ROOT / CORRECTED_DIR)
    corrected_dir: Path = APP_ROOT / CORRECTED_DIR   # MCP 검출 보정본(허용 폴더 안이어야 한다)
    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
    model_version: str = "mock-v1"
    max_concurrent_jobs: int = 2
    caption_backend: str = "mock"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_api_key: str = field(default="", repr=False)
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    ai_timeout: float = 60.0
    mcp_servers_file: Path | None = None
    remote_model_version: str = "remote-v1"
    scene_detection: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(APP_ROOT / ".env", override=False)
        host = os.getenv("LUMI_HOST", "127.0.0.1")
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("MVP 서버는 로컬 loopback 주소만 허용합니다.")
        port = int(os.getenv("LUMI_PORT", "8000"))
        concurrent = int(os.getenv("LUMI_MAX_CONCURRENT_JOBS", "2"))
        if not 1 <= port <= 65535 or not 1 <= concurrent <= 8:
            raise ValueError("포트 또는 동시 작업 수 설정이 유효하지 않습니다.")
        url = os.getenv("LUMI_MCP_URL", f"http://{host if host != '::1' else '[::1]'}:{port}/mcp")
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("LUMI_MCP_URL은 HTTP(S) URL이어야 합니다.")
        directories = os.getenv("LUMI_ALLOWED_DIRS", DEFAULT_ALLOWED_DIRS).split(";")
        allowed = tuple(project_path(item.strip()) for item in directories if item.strip())
        if not allowed:
            raise ValueError("LUMI_ALLOWED_DIRS에 허용할 영상 폴더가 필요합니다.")
        backend = os.getenv("LUMI_CAPTION_BACKEND", "gemini").strip()
        if backend not in {"mock", "gemini"} and not backend.startswith("mcp:"):
            raise ValueError("LUMI_CAPTION_BACKEND는 gemini, mock 또는 mcp:서버:도구 형식이어야 합니다.")
        timeout = float(os.getenv("LUMI_AI_TIMEOUT", "60"))
        if not 5 <= timeout <= 300:
            raise ValueError("LUMI_AI_TIMEOUT은 5~300초여야 합니다.")
        return cls(
            server_url=url, host=host, port=port,
            data_dir=project_path(os.getenv("LUMI_DATA_DIR", "data")),
            allowed_dirs=allowed,
            ffmpeg_path=os.getenv("LUMI_FFMPEG") or None,
            ffprobe_path=os.getenv("LUMI_FFPROBE") or None,
            model_version=os.getenv("LUMI_MODEL_VERSION", "mock-v1" if backend == "mock" else ""),
            max_concurrent_jobs=concurrent,
            caption_backend=backend,
            gemini_model=os.getenv("LUMI_GEMINI_MODEL", "gemini-3.5-flash-lite"),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", ""),
            gemini_base_url=os.getenv("LUMI_GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
            ai_timeout=timeout,
            mcp_servers_file=project_path(os.environ["LUMI_MCP_SERVERS_FILE"]) if os.getenv("LUMI_MCP_SERVERS_FILE") else None,
            remote_model_version=os.getenv("LUMI_REMOTE_MODEL_VERSION", "remote-v1"),
            scene_detection=os.getenv("LUMI_SCENE_DETECTION", "true").lower() in {"1", "true", "yes"},
        )
