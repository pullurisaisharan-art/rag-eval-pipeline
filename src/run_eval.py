import json
import sys
from pathlib import Path
from src.evaluator import EvalCase, evaluate_cases

def main() -> int:
    dataset_path = Path("data/sample_eval.json")
    raw = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    cases = [EvalCase(**item) for item in raw]
    summary = evaluate_cases(cases, k=3, max_latency_ms=500.0)
    Path("data/report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8-sig")
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1

if __name__ == "__main__":
    sys.exit(main())

