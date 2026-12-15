"""근거 수집 Tool. 고정 파이프라인과 에이전트(MCP Tool)가 같은 함수를 호출한다(설계 원칙 2).

Tool은 위험 판정을 바꾸지 않고 근거만 모은다. 이 패키지 초기화는 가볍게 유지한다
(cnn_worker·pattern_worker가 검출 전용 Python에서 core.explanation.tools.cam을 import한다).
"""


class EvidenceError(ValueError):
    """근거를 수집하지 못했다. 호출부는 해당 근거를 null로 기록하고 지어내지 않는다."""


class DescriberError(EvidenceError):
    """장면 설명 모델(VLM) 호출 자체가 실패했다: 키 없음, 일일 한도, 시간 초과, HTTP 오류, 형식 오류(M7).

    키프레임이 없는 것 같은 근거 부족과 구분한다. 고정 파이프라인은 이 실패로 장면 설명이 없으면 건너뛰기 자막을
    만들지 않는다(화면에는 위험 유형만). 정보 부족 자막은 모델이 실제로 보고 "확인하기 어렵다"고 답했을 때만 쓴다.
    """
