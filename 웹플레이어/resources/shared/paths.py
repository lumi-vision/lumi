"""저장소 경로를 한곳에서 정한다(표준 라이브러리만 쓴다).

웹 환경(apps/web_player/.venv), 루트 환경(lumi-venv), 엔진 환경(lumi-engine-venv) 어디서 불러와도 되도록
다른 패키지를 import하지 않는다. 상대 경로 설정값은 실행 위치(cwd)가 아니라 저장소 루트를 기준으로 푼다.
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# A macOS application bundle is read-only. Keep user data outside its signed resources.
APP_ROOT = REPO_ROOT.parent
if sys.platform == "darwin" and os.environ.get("LUMI_MAC_HOME"):
    APP_ROOT = Path(os.environ["LUMI_MAC_HOME"]).resolve()

CONFIG_DIR = REPO_ROOT / "config"
KNOWLEDGE_SOURCES_DIR = REPO_ROOT / "knowledge" / "sources"
VENDOR_LUMI_DIR = REPO_ROOT / "vendor" / "lumi"
ENGINE_DIR = REPO_ROOT / "core" / "engine"
WEB_PLAYER_DIR = REPO_ROOT / "apps" / "web_player"

# 실행 중에 생기는 데이터(git에 넣지 않는다). MCP 서버는 DATA_DIR, 웹 백엔드는 WEB_DATA_DIR을 기본으로 쓴다.
MEDIA_DIR = APP_ROOT / "data" / "media"
DATA_DIR = APP_ROOT / "data"
WEB_DATA_DIR = DATA_DIR / "web_player"
WEB_VIDEOS_DIR = WEB_DATA_DIR / "videos"
# 웹과 MCP 서버가 함께 쓰는 엔진 결과 캐시·엔진 작업 잠금(LUMI_ENGINE_CACHE_DIR로 바꿀 수 있다).
# 웹 백엔드의 기본 캐시(웹 데이터 폴더의 engine-cache)와 같은 곳이라 따로 설정하지 않아도 두 서버가 같은 결과를 쓴다.
ENGINE_CACHE_DIR = WEB_DATA_DIR / "engine-cache"   # core/engine/cache.py DEFAULT_CACHE_DIR와 같은 곳

ROOT_ENV_FILE = APP_ROOT / ".env"
WEB_ENV_FILE = WEB_PLAYER_DIR / ".env"


def repo_path(value) -> Path:
    """설정값 경로: 절대 경로는 그대로, 상대 경로는 저장소 루트 기준으로 푼다."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()
