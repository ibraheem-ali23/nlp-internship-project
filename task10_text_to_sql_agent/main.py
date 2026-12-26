"""
main.py — Task 10: Autonomous Text-to-SQL Agent (CLI entry point)

Usage:
    python main.py --question "What is the total revenue per category?"
    python main.py --question "What was the monthly revenue in 2025?" --chart
    python main.py --interactive
"""

import argparse
import json

from sql_agent import SQLAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 10: Text-to-SQL Agent")
    parser.add_argument("--question", type=str, default=None, help="Natural language question about the database.")
    parser.add_argument("--chart", action="store_true", help="BONUS: generate a chart instead of / alongside text.")
    parser.add_argument("--chart-type", type=str, default="bar", choices=["bar", "line"])
    parser.add_argument("--interactive", action="store_true", help="Start an interactive query loop.")
    parser.add_argument("--max-retries", type=int, default=3, help="Self-correction retry budget.")
    return parser.parse_args()


def print_result(result: dict) -> None:
    print(f"\nSQL: {result['sql']}")
    if len(result["attempts"]) > 1:
        print(f"(Self-corrected after {len(result['attempts']) - 1} failed attempt(s))")
    print(f"Summary: {result['summary']}")
    if "chart_path" in result:
        print(f"Chart saved to: {result['chart_path']}")
    if "error" in result:
        print(f"Error: {result['error']}")


def main() -> None:
    args = parse_args()
    agent = SQLAgent(max_retries=args.max_retries)

    if args.interactive:
        print("Text-to-SQL Agent — interactive mode. Type 'exit' to quit.")
        print(f"Schema:\n{agent.schema}\n")
        while True:
            question = input("\nAsk a question about the database > ").strip()
            if question.lower() in ("exit", "quit"):
                break
            if not question:
                continue
            result = agent.run(question, want_chart=args.chart, chart_type=args.chart_type)
            print_result(result)
        return

    if not args.question:
        print("Provide --question '...' or use --interactive. See --help for options.")
        return

    result = agent.run(args.question, want_chart=args.chart, chart_type=args.chart_type)
    print_result(result)
    print("\nFull result (JSON):")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"} | {"rows": [list(r) for r in result.get("rows", [])]}, indent=2, default=str))


if __name__ == "__main__":
    main()
