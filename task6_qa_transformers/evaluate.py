"""
evaluate.py — SQuAD-style evaluation metrics for Task 6.

Implements the standard normalization + Exact Match (EM) and token-level F1
scoring used by the official SQuAD evaluation script, plus a runner that
evaluates the QA system (and, as a BONUS, compares multiple base models)
against `data/sample_qa.json`.
"""

import json
import os
import re
import string
from collections import Counter
from typing import Dict, List

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_QA_PATH = os.path.join(CURRENT_DIR, "data", "sample_qa.json")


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


def evaluate_model(qa_system, dataset: List[Dict] = None) -> Dict:
    """Run a QASystem instance over the dataset and compute average EM / F1."""
    dataset = dataset or load_sample_qa()
    em_total, f1_total = 0.0, 0.0
    per_example = []

    for item in dataset:
        pred = qa_system.answer(item["context"], item["question"])["answer"]
        em = exact_match_score(pred, item["answers"])
        f1 = f1_score(pred, item["answers"])
        em_total += em
        f1_total += f1
        per_example.append({
            "id": item["id"],
            "question": item["question"],
            "prediction": pred,
            "gold": item["answers"],
            "exact_match": em,
            "f1": round(f1, 4),
        })

    n = len(dataset)
    return {
        "model": getattr(qa_system, "model_name", "unknown"),
        "exact_match": round(100 * em_total / n, 2),
        "f1": round(100 * f1_total / n, 2),
        "per_example": per_example,
    }


def compare_models_on_dataset(model_map: Dict[str, str] = None, dataset: List[Dict] = None) -> Dict[str, Dict]:
    """BONUS: Evaluate multiple base architectures on the same dataset and compare EM/F1."""
    from qa_system import QASystem, DEFAULT_MODELS

    model_map = model_map or DEFAULT_MODELS
    dataset = dataset or load_sample_qa()
    results = {}
    for label, model_name in model_map.items():
        try:
            qa = QASystem(model_name)
            results[label] = evaluate_model(qa, dataset)
        except Exception as exc:  # pragma: no cover - network / disk dependent
            results[label] = {"error": str(exc)}
    return results


if __name__ == "__main__":
    from qa_system import QASystem

    qa = QASystem()
    report = evaluate_model(qa)
    print(f"Model: {report['model']}")
    print(f"Exact Match: {report['exact_match']}")
    print(f"F1 Score   : {report['f1']}")
