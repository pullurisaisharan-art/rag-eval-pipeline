import re
from dataclasses import dataclass

@dataclass
class EvalCase:
    query: str
    expected_ids: list[str]
    retrieved_ids: list[str]
    answer: str
    context: str
    latency_ms: float

def _tokens(text: str) -> set[str]:
    tokens = set()
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if len(t) <= 2:
            continue
        t = re.sub(r"(ing|ed|s)$", "", t) if len(t) > 4 else t
        tokens.add(t)
    return tokens

def recall_at_k(expected_ids: list[str], retrieved_ids: list[str], k: int = 3) -> float:
    if not expected_ids:
        return 1.0
    top_k = set(retrieved_ids[:k])
    hits = sum(1 for doc_id in expected_ids if doc_id in top_k)
    return hits / len(expected_ids)

def groundedness_score(answer: str, context: str) -> float:
    ans_tokens = _tokens(answer)
    if not ans_tokens:
        return 0.0
    ctx_tokens = _tokens(context)
    return len(ans_tokens & ctx_tokens) / len(ans_tokens)

def evaluate_cases(cases: list[EvalCase], k: int = 3, max_latency_ms: float = 500.0) -> dict[str, object]:
    if not cases:
        return {"count": 0, "recall_at_k": 0.0, "groundedness": 0.0, "p95_latency_ms": 0.0, "passed": False}

    recalls = [recall_at_k(c.expected_ids, c.retrieved_ids, k=k) for c in cases]
    grounds = [groundedness_score(c.answer, c.context) for c in cases]
    latencies = sorted(c.latency_ms for c in cases)
    p95 = latencies[max(0, int(0.95 * (len(latencies) - 1)))]

    avg_recall = sum(recalls) / len(recalls)
    avg_ground = sum(grounds) / len(grounds)
    passed = avg_recall >= 0.8 and avg_ground >= 0.5 and p95 <= max_latency_ms

    return {
        "count": len(cases),
        "k": k,
        "recall_at_k": round(avg_recall, 4),
        "groundedness": round(avg_ground, 4),
        "p95_latency_ms": round(p95, 2),
        "max_latency_ms": max_latency_ms,
        "passed": passed,
    }
