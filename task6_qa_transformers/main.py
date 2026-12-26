"""
main.py — Task 6: Question Answering with Transformers (Level 3)
====================================================================
Usage:
    python main.py                                   # quick check on the 5 bundled questions
    python main.py --dataset squad --limit 1000      # SQuAD v1.1 validation (all 10,570 without --limit)
    python main.py --compare --dataset squad --limit 500    # BONUS: BERT / DistilBERT / RoBERTa / ALBERT
    python main.py --compare --dataset squad2 --limit 500   # adds unanswerable questions, scored separately
    python main.py --context "..." --question "..."  # ask a single ad-hoc question

Runs on SQuAD are saved to `results/` with their example count.
"""

import argparse
import json
import os
from typing import Dict, Optional

from evaluate import DATASETS, compare_models_on_dataset, evaluate_model, load_eval_set
from qa_system import DEFAULT_MODELS, QASystem

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 6: Transformer QA")
    parser.add_argument("--model", type=str, default=DEFAULT_MODELS["DistilBERT"], help="HF model repo id to use for extractive QA.")
    parser.add_argument("--dataset", choices=DATASETS, default="sample",
                        help="'sample' is a 5-question functional check; 'squad' and 'squad2' measure quality.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate a fixed random subset of this size.")
    parser.add_argument("--compare", action="store_true",
                        help="BONUS: compare BERT, DistilBERT, RoBERTa and ALBERT on the same questions.")
    parser.add_argument("--context", type=str, default=None, help="Ad-hoc context passage.")
    parser.add_argument("--question", type=str, default=None, help="Ad-hoc question about the context.")
    return parser.parse_args()


def print_table(reports: Dict[str, Dict]) -> None:
    has_no_answer = any("unanswerable" in r for r in reports.values())
    header = f"{'Model':<12} {'Examples':>9} {'Exact Match':>12} {'F1':>8}"
    print(header + (f" {'F1 answerable':>14} {'No-answer acc.':>15}" if has_no_answer else ""))
    for label, r in reports.items():
        if "error" in r:
            print(f"{label:<12} ERROR: {r['error'][:80]}")
            continue
        line = f"{label:<12} {r['n_examples']:>9} {r['exact_match']:>12} {r['f1']:>8}"
        if "unanswerable" in r:
            answerable_f1 = r.get("answerable", {}).get("f1", "-")
            line += f" {answerable_f1:>14} {r['unanswerable']['no_answer_accuracy']:>15}"
        print(line)


def save_results(name: str, dataset: str, limit: Optional[int], reports: Dict[str, Dict]) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}_{dataset}_{limit or 'full'}.json")
    summary = {
        "dataset": dataset,
        "split": "validation",
        "subset_seed": 42 if limit else None,
        "models": {label: {k: v for k, v in r.items() if k != "per_example"} for label, r in reports.items()},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(f"\nSaved to {path}")


def main() -> None:
    args = parse_args()

    if args.context and args.question:
        print(json.dumps(QASystem(args.model).answer(args.context, args.question), indent=2))
        return

    examples = load_eval_set(args.dataset, limit=args.limit)
    print(f"Dataset: {args.dataset} | examples: {len(examples)}\n")

    if args.compare:
        print("Running BONUS model comparison (the first run downloads four checkpoints)...\n")
        reports = compare_models_on_dataset(dataset=examples)
    else:
        reports = {"model": evaluate_model(QASystem(args.model), examples)}
        print(f"Model: {args.model}")
    print_table(reports)

    if args.dataset == "sample":
        print("\nNOTE: five questions are a functional check, not a performance estimate.")
        if not args.compare:
            for ex in reports["model"]["per_example"]:
                print(f"Q: {ex['question']}")
                print(f"   Predicted: {ex['prediction']!r} | Gold: {ex['gold']} | "
                      f"EM={ex['exact_match']} F1={ex['f1']:.2f}")
    elif all("error" not in r for r in reports.values()):
        save_results("comparison" if args.compare else args.model.split("/")[-1], args.dataset, args.limit, reports)
    else:
        raise SystemExit("\nNot saved: at least one model could not be evaluated.")


if __name__ == "__main__":
    main()
