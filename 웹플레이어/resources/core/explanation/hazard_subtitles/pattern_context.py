"""공간 패턴 연구 근거와 학습 모델의 구현 기준을 구분한다."""

PATTERN = "공간 패턴"
LEARNED = "lumi-1.1"
# 줄무늬 자극 가설과 면적 연구만 공유한다. 규칙 모델의 판정값은 가져오지 않는다.
STRIPE_STUDIES = frozenset({"RR-O07-1", "RR-O07-5"})


def risk_evidence(kg, labels, engine):
    found = {label: [r for r in kg.kg_risk_reasons(label) if r["claims"]] for label in labels}
    if engine != LEARNED or PATTERN not in found or found[PATTERN]:
        return found, False
    found[PATTERN] = [r for r in kg.kg_risk_reasons("정적 공간 패턴")
                      if r["id"] in STRIPE_STUDIES and r["claims"]]
    return found, bool(found[PATTERN])


def criteria_only(context, engine, labels, rules):
    """단일 유형의 수치 기준은 이미 확정했다. 보충 설명에 필요한 구현 카드만 전달한다."""
    if engine != LEARNED or list(labels) != [PATTERN] or not context.get("fixed_answer"):
        return context
    key = rules[PATTERN]["id"]
    if key not in context["sources"]:
        return context
    fact = context["sources"][key]
    compact = {k: fact[k] for k in ("유형", "정의", "구현", "한계") if k in fact}
    if not compact:
        return context
    return {**context, "sources": {key: compact},
            "requested_summary": "확정된 수치와 출처는 이미 표시됩니다. 판정의 의미만 쉬운 한 문장으로 설명하세요."}
