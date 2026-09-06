"""
main.py — Task 6: Question Answering with Transformers (Level 3)
====================================================================
Usage:
    python main.py                          # run default model on sample_qa.json
    python main.py --model distilbert-base-cased-distilled-squad
    python main.py --compare                # BONUS: compare BERT / RoBERTa / ALBERT / DistilBERT
    python main.py --context "..." --question "..."   # ask a single ad-hoc question
"""

import argparse
import json

from evaluate import compare_models_on_dataset, evaluate_model, load_sample_qa
from qa_system import DEFAULT_MODELS, QASystem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 6: Transformer QA")
    parser.add_argument("--model", type=str, default=DEFAULT_MODELS["DistilBERT"],
                         help="HF model repo id to use for extractive QA.")
    parser.add_argument("--compare", action="store_true",
                         help="BONUS: compare BERT, RoBERTa, ALBERT, DistilBERT on the sample dataset.")
    parser.add_argument("--context", type=str, default=None, help="Ad-hoc context passage.")
    parser.add_argument("--question", type=str, default=None, help="Ad-hoc question about the context.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.context and args.question:
        qa = QASystem(args.model)
        result = qa.answer(args.context, args.question)
        print(json.dumps(result, indent=2))
        return

    if args.compare:
        print("Running BONUS model comparison (this downloads several checkpoints, may take a while)...\n")
        results = compare_models_on_dataset()
        print(f"{'Model':<12} {'Exact Match':>12} {'F1':>8}")
        print("-" * 34)
        for label, res in results.items():
            if "error" in res:
                print(f"{label:<12} {'ERROR':>12} {res['error'][:40]}")
            else:
                print(f"{label:<12} {res['exact_match']:>12} {res['f1']:>8}")
        return

    print(f"Evaluating single model: {args.model}\n")
    qa = QASystem(args.model)
    report = evaluate_model(qa, load_sample_qa())
    print(f"Exact Match: {report['exact_match']}")
    print(f"F1 Score   : {report['f1']}\n")
    for ex in report["per_example"]:
        print(f"Q: {ex['question']}")
        print(f"   Predicted: {ex['prediction']!r} | Gold: {ex['gold']} | EM={ex['exact_match']} F1={ex['f1']}")


if __name__ == "__main__":
    main()
