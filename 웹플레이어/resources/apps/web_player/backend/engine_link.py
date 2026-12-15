"""웹 백엔드가 공용 루미 엔진 패키지(`core/engine`)를 불러오는 한 곳(명세 12 §2.1 P1).

웹 백엔드는 저장소 루트에서 `python -m uvicorn apps.web_player.backend.main:app`으로 실행한다(scripts/run).
웹 백엔드(`apps.web_player.backend`)와 MCP 서버(`apps.mcp_server`)의 패키지 이름이 겹치지 않으므로 루트 경로에서
바로 불러온다. 엔진 패키지는 표준 라이브러리만 쓰므로 웹 가상환경에서 불러와도 되고, 엔진 코드 자체는 엔진 환경
(LUMI_B2_PYTHON)의 별도 프로세스에서 돈다.
"""
from core import engine as lumi_engine

__all__ = ["lumi_engine"]
