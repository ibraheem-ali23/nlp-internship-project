"""
main.py — Task 10: Autonomous Text-to-SQL Agent (CLI entry point)

Usage:
    python main.py --question "What is the total revenue per category?" --chart
    python main.py --question "What was the monthly revenue in 2025?" --chart --chart-type line
    python main.py --interactive
"""

import argparse
import json
import os
import sys

from sql_agent import MODE_DEMO, SQLAgent

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
from shared.llm import PROVIDER_CHOICES  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 10: Text-to-SQL Agent")
    parser.add_argument("--question", type=str, default=None, help="Natural language question about the database.")
    parser.add_argument("--chart", action="store_true", help="BONUS: generate a chart alongside the text answer.")
    parser.add_argument("--chart-type", type=str, default="bar", choices=["bar", "line"])
    parser.add_argument("--interactive", action="store_true", help="Start an interactive query loop.")
    parser.add_argument("--max-retries", type=int, default=3, help="Failed queries allowed per question.")
    parser.add_argument("--provider", type=str, default="auto", choices=PROVIDER_CHOICES,
                        help="LLM provider; 'auto' uses the first one with an API key.")
    parser.add_argument("--require-llm", action="store_true",
                        help="Fail instead of using demo mode when no API key is configured.")
    return parser.parse_args()


def print_result(result: dict) -> None:
    print(f"\nStatus: {result['status']}")
    if result["sql"]:
        print(f"SQL: {result['sql']}")
    if result["status"] == "answered" and result["failed_attempts"]:
        print(f"(Self-corrected after {result['failed_attempts']} failed attempt(s))")
    print(f"Summary: {result['summary']}")
    if "chart_path" in result:
        print(f"Chart saved to: {result['chart_path']}")
    if "chart_error" in result:
        print(f"No chart: {result['chart_error']}")
    if "error" in result:
        print(f"Error: {result['error']}")


def main() -> None:
    args = parse_args()
    if not args.question and not args.interactive:
        print("Provide --question '...' or use --interactive. See --help for options.")
        return

    agent = SQLAgent(max_retries=args.max_retries, llm_provider=args.provider)
    if agent.mode == MODE_DEMO and args.require_llm:
        raise SystemExit("No LLM API key configured. See .env.example in the repository root.")
    print(f"[mode] {agent.mode_label}")

    if args.interactive:
        print("Text-to-SQL Agent — interactive mode. Type 'exit' to quit.")
        print(f"Schema:\n{agent.schema}\n")
        while True:
            question = input("\nAsk a question about the database > ").strip()
            if question.lower() in ("exit", "quit"):
                break
            if question:
                print_result(agent.run(question, want_chart=args.chart, chart_type=args.chart_type))
        return

    result = agent.run(args.question, want_chart=args.chart, chart_type=args.chart_type)
    print_result(result)
    print("\nFull result (JSON):")
    print(json.dumps(result, indent=2, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
