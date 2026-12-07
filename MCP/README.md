# 루미 위험 구간 MCP

재생 중인 장면이 왜 위험한지 물으면 챗봇이 해당 구간의 판정 기록을 바탕으로 답할 수 있도록 돕습니다.

`hazard_mcp/server.py`가 웹플레이어 챗봇에서 호출하는 두 도구를 제공합니다.

- `ask_hazard_question`은 위험 유형과 현재 재생 구간의 판정 기록에 맞춰 답변과 출처를 반환합니다.
- `get_hazard_type_explanations`는 위험 유형의 일반 정의와 출처를 반환합니다.

웹플레이어가 stdio MCP를 자동으로 실행합니다. 외부 MCP 클라이언트에 등록하려면 실행 파일을 `E:\루미\웹플레이어\.venv\Scripts\python.exe`로, 인수를 `-m hazard_mcp.server`로 지정하고, 환경 변수 `PYTHONPATH`에 `E:\루미\MCP;E:\루미\RAG`를 설정합니다.
