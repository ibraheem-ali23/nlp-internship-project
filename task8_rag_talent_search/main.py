"""
main.py — Task 8: RAG-Powered Talent Search Engine (CLI entry point)

Usage:
    python main.py --build-index                 # (re)build the FAISS vector store
    python main.py --query "Find a backend engineer with fintech experience"
"""

import argparse
import json

from ingest import build_vector_store
from rag_search import TalentSearchEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 8: RAG Talent Search Engine")
    parser.add_argument("--build-index", action="store_true", help="(Re)build the FAISS vector index from resumes.")
    parser.add_argument("--query", type=str, default=None, help="Natural language recruiter query.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top candidates to retrieve.")
    parser.add_argument("--provider", type=str, default="openai", choices=["openai", "gemini"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.build_index:
        build_vector_store()

    if args.query:
        engine = TalentSearchEngine(llm_provider=args.provider)
        result = engine.search(args.query, top_k=args.top_k)
        print(json.dumps(
            {
                "query": result["query"],
                "candidates": [
                    {k: v for k, v in c.items() if k != "resume_text"} for c in result["candidates"]
                ],
                "llm_explanation": result["llm_explanation"],
                "bias_check": result["bias_check"],
            },
            indent=2,
        ))
    elif not args.build_index:
        print("Nothing to do. Use --build-index and/or --query '...'. See --help for options.")


if __name__ == "__main__":
    main()
