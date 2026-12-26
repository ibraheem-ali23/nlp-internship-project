"""
benchmark.py — Task 10: score the agent on questions with known answers.

Runs every question of `data/benchmark_questions.json` (joins, grouping, date
filters, aggregations) through the agent and compares the returned rows with
those of a hand-written reference query ("execution accuracy").

Usage:
    python benchmark.py                    # needs an LLM key, see .env.example
    python benchmark.py --provider groq
    python benchmark.py --allow-demo       # demo mode: only shows which questions it declines

The score of an LLM run is written to `results/benchmark_<provider>.json`.
"""

import argparse
import json
import os
import sys
from collections import Counter
from typing import Dict, List, Tuple

from sql_agent import MODE_DEMO, MODE_LLM, SQLAgent

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
QUESTIONS_PATH = os.path.join(CURRENT_DIR, "data", "benchmark_questions.json")
RESULTS_DIR = os.path.join(CURRENT_DIR, "results")

sys.path.append(os.path.dirname(CURRENT_DIR))  # repository root
from shared.llm import PROVIDER_CHOICES  # noqa: E402


def load_questions(path: str = QUESTIONS_PATH) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def same_rows(left: List[Tuple], right: List[Tuple]) -> bool:
    """Compare two results, ignoring row order and differences beyond two decimals."""

    def canonical(rows):
        return Counter(tuple(round(v, 2) if isinstance(v, float) else v for v in row) for row in rows)

    return canonical(left) == canonical(right)


def run_benchmark(agent: SQLAgent, questions: List[Dict]) -> Dict:
    details = []
    for item in questions:
        gold_rows, _ = agent.execute(item["gold_sql"])
        result = agent.run(item["question"])
        correct = result["status"] == "answered" and same_rows(result["rows"], gold_rows)
        details.append({"id": item["id"], "skills": item["skills"], "status": result["status"], "correct": correct,
                        "failed_attempts": result["failed_attempts"], "sql": result["sql"]})
        print(f"{'PASS' if correct else 'MISS'}  {item['id']:<26} {result['status']}")
    return {
        "mode": agent.mode,
        "provider": agent.provider,
        "model": agent.model_name,
        "n_questions": len(details),
        "n_correct": sum(d["correct"] for d in details),
        "n_self_corrected": sum(d["correct"] and d["failed_attempts"] > 0 for d in details),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 10: Text-to-SQL benchmark")
    parser.add_argument("--provider", type=str, default="auto", choices=PROVIDER_CHOICES)
    parser.add_argument("--allow-demo", action="store_true", help="Run without an LLM key. Not a measure of accuracy.")
    args = parser.parse_args()

    agent = SQLAgent(llm_provider=args.provider)
    if agent.mode == MODE_DEMO and not args.allow_demo:
        raise SystemExit("The benchmark measures an LLM, but no API key is configured. See .env.example.")
    print(f"[mode] {agent.mode_label}\n")

    report = run_benchmark(agent, load_questions())
    print(f"\nCorrect: {report['n_correct']}/{report['n_questions']} "
          f"({report['n_self_corrected']} after self-correction)")

    if agent.mode == MODE_LLM:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, f"benchmark_{agent.provider}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(f"Saved to {path}")


if __name__ == "__main__":
    main()
