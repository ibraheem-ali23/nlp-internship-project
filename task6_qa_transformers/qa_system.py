"""
qa_system.py — Task 6: Question Answering with Transformers (Level 3)
=======================================================================
Wraps HuggingFace pre-trained extractive-QA models (BERT, DistilBERT,
RoBERTa, ALBERT, ...) behind a single, simple interface:

    qa = QASystem("distilbert/distilbert-base-cased-distilled-squad")
    result = qa.answer(context, question)
    # -> {"answer": ..., "score": ..., "start": ..., "end": ...}

The answer span is decoded here, directly from the model's start/end logits,
because transformers 5 removed the ready-made "question-answering" pipeline.
Long passages are split into overlapping windows, as in the original BERT
SQuAD setup.

BONUS: `compare_models()` runs the same context/question pairs through
several base models so their outputs can be compared side by side.
"""

from typing import Dict, List, Optional

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

# Default for single questions: trained on SQuAD v1.1, always returns a span.
DEFAULT_MODEL = "distilbert/distilbert-base-cased-distilled-squad"

# One checkpoint per architecture, all fine-tuned on SQuAD 2.0. Mixing SQuAD 1.1
# and 2.0 checkpoints would compare training data, not architectures.
COMPARISON_MODELS = {
    "BERT": "deepset/bert-base-cased-squad2",
    "DistilBERT": "twmkn9/distilbert-base-uncased-squad2",
    "RoBERTa": "deepset/roberta-base-squad2",
    "ALBERT": "twmkn9/albert-base-v2-squad2",
}

# These repositories only publish their weights as an old-format pickle on the main
# branch, which current PyTorch does not load safely. These commits hold the
# same weights as safetensors (converted by Hugging Face's SFconvertbot).
SAFETENSORS_REVISIONS = {
    "twmkn9/albert-base-v2-squad2": "7627518e2c76d633adbf833bf99b6e07e993979e",
    "twmkn9/distilbert-base-uncased-squad2": "a9e4040300b0a2d802ae7c7cf6719e22f0fe79f8",
}

MAX_WINDOW_TOKENS = 384
WINDOW_OVERLAP_TOKENS = 128
MAX_ANSWER_TOKENS = 30


def best_span(start_logits: np.ndarray, end_logits: np.ndarray, is_context: np.ndarray,
              max_answer_tokens: int = MAX_ANSWER_TOKENS) -> tuple:
    """Return (start, end, score) of the best context span with start <= end and a bounded length."""
    scores = start_logits[:, None] + end_logits[None, :]
    valid = np.triu(np.outer(is_context, is_context))
    valid &= ~np.triu(np.ones_like(valid), k=max_answer_tokens)
    scores = np.where(valid, scores, -np.inf)
    start, end = np.unravel_index(np.argmax(scores), scores.shape)
    return int(start), int(end), float(scores[start, end])


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()


class QASystem:
    """A thin wrapper around a HuggingFace extractive-QA model."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu"):
        """
        Args:
            model_name: any HF model repo id fine-tuned for extractive QA.
            device: a torch device, e.g. "cpu" or "cuda".
        """
        self.model_name = model_name
        self.device = device
        revision = SAFETENSORS_REVISIONS.get(model_name)  # None means the main branch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model = AutoModelForQuestionAnswering.from_pretrained(model_name, revision=revision)
        self.model = model.to(device).eval()
        # BERT-style models need segment ids to tell the question from the passage. Ask for
        # them explicitly: not every tokenizer returns them by default. RoBERTa has none.
        self.uses_segment_ids = getattr(model.config, "type_vocab_size", 0) > 1

    def answer(self, context: str, question: str, allow_no_answer: bool = False) -> Dict:
        """Return the extracted answer span plus confidence score and character offsets."""
        return self.answer_batch([{"context": context, "question": question}], allow_no_answer=allow_no_answer)[0]

    def answer_batch(self, qa_pairs: List[Dict], allow_no_answer: bool = False, batch_size: int = 8) -> List[Dict]:
        """
        Args:
            qa_pairs: list of {"context": ..., "question": ...} dicts.
            allow_no_answer: return an empty answer when the model scores "no answer" above
                every span. Only meaningful for checkpoints trained on SQuAD 2.0.
        """
        results: List[Optional[Dict]] = [None] * len(qa_pairs)
        # Similar lengths share a batch, which keeps padding (wasted compute) low.
        order = sorted(range(len(qa_pairs)), key=lambda i: len(qa_pairs[i]["context"]))
        for offset in range(0, len(order), batch_size):
            indexes = order[offset:offset + batch_size]
            for i, result in zip(indexes, self._answer_pairs([qa_pairs[i] for i in indexes], allow_no_answer)):
                results[i] = result
        return results

    def _answer_pairs(self, pairs: List[Dict], allow_no_answer: bool) -> List[Dict]:
        encoded = self.tokenizer(
            [pair["question"].strip() for pair in pairs],
            [pair["context"] for pair in pairs],
            truncation="only_second",
            max_length=MAX_WINDOW_TOKENS,
            stride=WINDOW_OVERLAP_TOKENS,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            return_token_type_ids=self.uses_segment_ids,
            padding=True,
            return_tensors="pt",
        )
        window_to_pair = encoded.pop("overflow_to_sample_mapping").tolist()
        offsets = encoded.pop("offset_mapping").tolist()
        with torch.inference_mode():
            output = self.model(**encoded.to(self.device))
        start_logits, end_logits = output.start_logits.cpu().numpy(), output.end_logits.cpu().numpy()

        best: List[Optional[Dict]] = [None] * len(pairs)
        no_answer_scores = [np.inf] * len(pairs)
        for window, pair_index in enumerate(window_to_pair):
            is_context = np.array([part == 1 for part in encoded.sequence_ids(window)])
            # The first token ([CLS] / <s>) is where SQuAD 2.0 models put "no answer".
            no_answer = float(start_logits[window][0] + end_logits[window][0])
            no_answer_scores[pair_index] = min(no_answer_scores[pair_index], no_answer)
            if not is_context.any():
                continue

            start, end, span_score = best_span(start_logits[window], end_logits[window], is_context)
            if best[pair_index] is None or span_score > best[pair_index]["span_score"]:
                allowed = is_context.copy()
                allowed[0] = True
                start_probs = _softmax(np.where(allowed, start_logits[window], -np.inf))
                end_probs = _softmax(np.where(allowed, end_logits[window], -np.inf))
                best[pair_index] = {
                    "span_score": span_score,
                    "start": offsets[window][start][0],
                    "end": offsets[window][end][1],
                    "score": float(start_probs[start] * end_probs[end]),
                    "no_answer_probability": float(start_probs[0] * end_probs[0]),
                }

        return [self._to_result(pair, span, null_score, allow_no_answer)
                for pair, span, null_score in zip(pairs, best, no_answer_scores)]

    def _to_result(self, pair: Dict, span: Optional[Dict], no_answer_score: float, allow_no_answer: bool) -> Dict:
        if span is None:  # the passage is empty
            return {"model": self.model_name, "answer": "", "score": 0.0, "start": 0, "end": 0}
        if allow_no_answer and no_answer_score > span["span_score"]:
            return {"model": self.model_name, "answer": "", "score": span["no_answer_probability"], "start": 0, "end": 0}
        return {
            "model": self.model_name,
            "answer": pair["context"][span["start"]:span["end"]],
            "score": span["score"],
            "start": span["start"],
            "end": span["end"],
        }


def compare_models(context: str, question: str, model_map: Optional[Dict[str, str]] = None) -> Dict[str, Dict]:
    """
    BONUS: Run the same (context, question) through several base architectures
    and return each model's prediction for side-by-side comparison.
    """
    results = {}
    for label, model_name in (model_map or COMPARISON_MODELS).items():
        try:
            results[label] = QASystem(model_name).answer(context, question)
        except Exception as exc:  # pragma: no cover - network / disk dependent
            results[label] = {"error": str(exc)}
    return results


if __name__ == "__main__":
    demo_context = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
        "It was designed by the engineer Gustave Eiffel and completed in 1889."
    )
    demo_question = "Who designed the Eiffel Tower?"

    print(QASystem().answer(demo_context, demo_question))
