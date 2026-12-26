"""
evaluate.py — SQuAD-style evaluation for Task 6.

Implements the normalization, Exact Match (EM) and token-level F1 of the
official SQuAD evaluation script, and three evaluation sets:

    * "sample" - the five bundled questions in `data/sample_qa.json`; a quick
                 functional check, far too small to estimate model quality.
    * "squad"  - the SQuAD v1.1 validation set (10,570 answerable questions).
    * "squad2" - the SQuAD v2.0 validation set, which adds unanswerable
                 questions. Answerable and unanswerable questions are scored
                 separately, because one average would hide which of the two
                 abilities a model lacks.

`--limit N` draws a random subset with a fixed seed, so every model is scored
on the same questions. Every report carries its example count.
"""

import json
import os
import re
import string
from collections import Counter
from typing import Dict, List, Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_QA_PATH = os.path.join(CURRENT_DIR, "data", "sample_qa.json")
HF_DATASETS = {"squad": "rajpurkar/squad", "squad2": "rajpurkar/squad_v2"}
DATASETS = ("sample", *HF_DATASETS)


def normalize_answer(s: str) -> str:
    """Lower text, remove punctuation, articles, and extra whitespace (official SQuAD normalization)."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match_score(prediction: str, ground_truths: List[str]) -> int:
    return int(any(normalize_answer(prediction) == normalize_answer(gt) for gt in ground_truths))


def f1_score(prediction: str, ground_truths: List[str]) -> float:
    def _f1(pred: str, gt: str) -> float:
        pred_tokens = normalize_answer(pred).split()
        gt_tokens = normalize_answer(gt).split()
        if not pred_tokens or not gt_tokens:
            # Official SQuAD 2.0 rule: "no answer" is right only if both sides say so.
            return float(pred_tokens == gt_tokens)
        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gt_tokens)
        return (2 * precision * recall) / (precision + recall)

    return max(_f1(prediction, gt) for gt in ground_truths)


def load_sample_qa(path: str = SAMPLE_QA_PATH) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_squad(name: str = "squad", limit: Optional[int] = None, seed: int = 42) -> List[Dict]:
    """
    Load a SQuAD validation set as {"id", "context", "question", "answers"} records.
    Unanswerable SQuAD 2.0 questions get the empty string as their only gold answer.
    """
    from datasets import load_dataset

    data = load_dataset(HF_DATASETS[name], split="validation")
    if limit and limit < len(data):
        data = data.shuffle(seed=seed).select(range(limit))
    return [
        {
            "id": row["id"],
            "context": row["context"],
            "question": row["question"],
            "answers": sorted(set(row["answers"]["text"])) or [""],
        }
        for row in data
    ]


def load_eval_set(name: str = "sample", limit: Optional[int] = None) -> List[Dict]:
    if name == "sample":
        return load_sample_qa()[:limit]
    return load_squad(name, limit=limit)


def _average(examples: List[Dict]) -> Dict:
    n = len(examples)
    return {
        "n_examples": n,
        "exact_match": round(100 * sum(e["exact_match"] for e in examples) / n, 2),
        "f1": round(100 * sum(e["f1"] for e in examples) / n, 2),
    }


def evaluate_model(qa_system, dataset: Optional[List[Dict]] = None) -> Dict:
    """
    Run a QASystem over the dataset and compute average EM / F1.

    If the dataset contains unanswerable questions, the model may return an empty
    answer, and the report adds separate scores for the two kinds of question.
    """
    dataset = dataset or load_sample_qa()
    has_unanswerable = any(item["answers"] == [""] for item in dataset)

    per_example = []
    predictions = qa_system.answer_batch(dataset, allow_no_answer=has_unanswerable)
    for item, prediction in zip(dataset, predictions):
        per_example.append({
            "id": item["id"],
            "question": item["question"],
            "prediction": prediction["answer"],
            "gold": item["answers"],
            "exact_match": exact_match_score(prediction["answer"], item["answers"]),
            "f1": f1_score(prediction["answer"], item["answers"]),
        })

    report = {"model": getattr(qa_system, "model_name", "unknown"), **_average(per_example)}
    if has_unanswerable:
        answerable = [e for e in per_example if e["gold"] != [""]]
        unanswerable = [e for e in per_example if e["gold"] == [""]]
        if answerable:
            report["answerable"] = _average(answerable)
        report["unanswerable"] = {
            "n_examples": len(unanswerable),
            "no_answer_accuracy": round(100 * sum(e["exact_match"] for e in unanswerable) / len(unanswerable), 2),
        }
    report["per_example"] = per_example
    return report


def compare_models_on_dataset(model_map: Optional[Dict[str, str]] = None,
                              dataset: Optional[List[Dict]] = None) -> Dict[str, Dict]:
    """BONUS: Evaluate multiple base architectures on exactly the same examples and compare EM/F1."""
    from qa_system import COMPARISON_MODELS, QASystem

    model_map = model_map or COMPARISON_MODELS
    dataset = dataset or load_sample_qa()
    results = {}
    for label, model_name in model_map.items():
        try:
            results[label] = evaluate_model(QASystem(model_name), dataset)
        except Exception as exc:  # pragma: no cover - network / disk dependent
            results[label] = {"model": model_name, "error": str(exc)}
    return results


if __name__ == "__main__":
    from qa_system import QASystem

    summary = evaluate_model(QASystem())
    print(f"Model: {summary['model']} | examples: {summary['n_examples']}")
    print(f"Exact Match: {summary['exact_match']}")
    print(f"F1 Score   : {summary['f1']}")
