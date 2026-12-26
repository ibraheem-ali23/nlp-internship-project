"""
main.py — Task 8: RAG-Powered Talent Search Engine (CLI entry point)

Usage:
    python main.py --build-index                 # (re)build the FAISS vector store
    python main.py --query "Find a backend engineer with fintech experience"
    python main.py --query "..." --provider groq   # openai, gemini or groq; default: first configured key
"""

import argparse
import json

from ingest import build_vector_store
from rag_search import MODE_DEMO, PROVIDER_CHOICES, TalentSearchEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 8: RAG Talent Search Engine")
    parser.add_argument("--build-index", action="store_true", help="(Re)build the FAISS vector index from resumes.")
    parser.add_argument("--query", type=str, default=None, help="Natural language recruiter query.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top candidates to retrieve.")
    parser.add_argument("--provider", type=str, default="auto", choices=PROVIDER_CHOICES,
                        help="LLM provider; 'auto' uses the first one with an API key.")
    parser.add_argument("--output", type=str, default=None, help="Also write the result to this JSON file.")
    parser.add_argument("--require-llm", action="store_true",
                        help="Fail instead of using the demo fallback when no API key is configured.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.build_index:
        build_vector_store()

    if args.query:
        engine = TalentSearchEngine(llm_provider=args.provider)
        evaluation = engine.evaluation_info
        if evaluation["mode"] == MODE_DEMO and args.require_llm:
            raise SystemExit("No LLM API key configured. See .env.example in the repository root.")
        print(f"[mode] {evaluation['label']}")

        result = engine.search(args.query, top_k=args.top_k)
        for candidate in result["candidates"]:
            del candidate["resume_text"]
        text = json.dumps(result, indent=2, ensure_ascii=False)
        print(text)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(text + "\n")
    elif not args.build_index:
        print("Nothing to do. Use --build-index and/or --query '...'. See --help for options.")


if __name__ == "__main__":
    main()
