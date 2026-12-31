from src.evaluator import EvalCase, evaluate_cases

def test_eval_passes_on_grounded_retrieval():
    cases = [
        EvalCase(
            query="q1",
            expected_ids=["d1"],
            retrieved_ids=["d1", "d2"],
            answer="Retry failed jobs with exponential backoff.",
            context="Retry failed jobs with exponential backoff and jitter.",
            latency_ms=120.0,
        )
    ]
    res = evaluate_cases(cases, k=2, max_latency_ms=300.0)
    assert res["recall_at_k"] == 1.0
    assert res["groundedness"] > 0.7
    assert res["passed"] is True

def test_eval_fails_on_missing_retrieval():
    cases = [
        EvalCase(
            query="q2",
            expected_ids=["d9"],
            retrieved_ids=["d1"],
            answer="Unrelated response.",
            context="Completely different context.",
            latency_ms=900.0,
        )
    ]
    res = evaluate_cases(cases, k=1, max_latency_ms=300.0)
    assert res["passed"] is False
