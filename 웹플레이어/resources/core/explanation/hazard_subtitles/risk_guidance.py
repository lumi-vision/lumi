"""등록된 위험 이유가 없는 경우에만 원문을 확인한 표시 지침을 별도로 제공한다."""

from .display import display_types

# 심리·생리 기전이나 개별 장면의 판정 원인을 추론하지 않는다.
# 본문 요약과 이를 뒷받침하는 출처를 한 쌍으로 관리한다.
GUIDANCE = {
    "휘도 플래시": (
        "화면이 밝아졌다가 어두워지는 변화가 넓은 영역에서 짧은 시간에 반복되면 점멸 자극이 됩니다. "
        "그래서 밝기 차이와 함께 동시에 변하는 면적과 반복 횟수를 살펴봅니다.",
        ("ITU-1", "ITU-2", "F25-1"),
    ),
    "빠른 장면 전환": (
        "밝은 장면과 어두운 장면이 빠르게 교차하면 편집만으로도 점멸이 생길 수 있어요. "
        "짧은 컷이라도 실제 밝기 변화가 점멸을 만드는지가 중요합니다.",
        ("ITU-7", "ITU-1"),
    ),
    "교집합": (
        "빠른 장면 전환과 밝기 점멸이 같은 구간에서 겹쳤다는 뜻입니다. "
        "밝고 어두운 장면이 번갈아 나오면 화면의 넓은 부분이 한꺼번에 깜박일 수 있습니다.",
        ("ITU-7", "ITU-2"),
    ),
    "적색 플래시": (
        "강한 빨강이 나타났다 사라지는 색 변화가 반복되면 밝기만 비교해서는 점멸을 놓칠 수 있어요. "
        "그래서 포화 적색으로 바뀌고 다시 돌아오는 변화는 별도로 살펴봅니다.",
        ("ITU-2", "W3C-1", "F25-1"),
    ),
    "휘도/적색 경계": (
        "짧은 구간에서 점멸 횟수가 기준을 넘지 않아도 밝기나 적색 변화가 계속 이어질 수 있어요. "
        "지침은 이런 지속 노출을 주의 대상으로 다루며, 누적 위험의 크기는 확정되지 않았습니다.",
        ("ITU-5", "JOR-6", "ITU-2"),
    ),
    "동적 공간 패턴": (
        "반복 무늬가 흔들리거나 밝고 어두운 부분이 뒤바뀌면 같은 위치에서 명암 변화가 반복될 수 있습니다. "
        "한 방향으로 매끄럽게 이동하는 경우와 구분해 봅니다.",
        ("ITU-4", "W05-2", "F25-1"),
    ),
}


def guidance(kg, labels, found, engine):
    """누락된 유형에만 해당하는 참고 자료를 찾고, 확인할 수 없는 출처는 인용하지 않는다."""
    missing = [label for label in labels if not found[label]]
    if not missing:
        return {}
    result = {}
    research = None
    for label in missing:
        shown = display_types([label], engine)
        key = label if label in GUIDANCE else shown[0]
        if key not in GUIDANCE:
            continue
        text, ids = GUIDANCE[key]
        if research is None:
            research = kg.research()
        if not all(cid in research.answer_cards for cid in ids):
            continue
        try:
            sources = {cid: research.source_link(cid) for cid in ids}
        except (KeyError, ValueError, IndexError):
            continue
        if all(link.get("url") for link in sources.values()):
            result[label] = (text, sources)
    return result
