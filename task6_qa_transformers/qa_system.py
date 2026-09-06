"""
qa_system.py — Task 6: Question Answering with Transformers (Level 3)
=======================================================================
Wraps HuggingFace pre-trained extractive-QA models (BERT, DistilBERT,
RoBERTa, ALBERT, ...) behind a single, simple interface:

    qa = QASystem("distilbert-base-cased-distilled-squad")
    result = qa.answer(context, question)
    # -> {"answer": ..., "score": ..., "start": ..., "end": ...}

BONUS: `compare_models()` runs the same context/question pairs through
several base models so their outputs can be compared side by side.
"""

from typing import Dict, List

from transformers import pipeline

# A handful of well-known extractive QA checkpoints fine-tuned on SQuAD,
# each representing a different base transformer architecture.
DEFAULT_MODELS = {
    "BERT": "deepset/bert-base-cased-squad2",
    "DistilBERT": "distilbert-base-cased-distilled-squad",
    "RoBERTa": "deepset/roberta-base-squad2",
    "ALBERT": "twmkn9/albert-base-v2-squad2",
}


class QASystem:
    """A thin, cache-friendly wrapper around a HuggingFace extractive-QA pipeline."""

    def __init__(self, model_name: str = DEFAULT_MODELS["DistilBERT"], device: int = -1):
        """
        Args:
            model_name: any HF model repo id fine-tuned for extractive QA.
            device: -1 for CPU, or a CUDA device index (0, 1, ...) for GPU.
        """
        self.model_name = model_name
        self.pipe = pipeline("question-answering", model=model_name, tokenizer=model_name, device=device)

    def answer(self, context: str, question: str) -> Dict:
        """Return the extracted answer span plus confidence score and character offsets."""
        result = self.pipe(question=question, context=context)
        return {
            "model": self.model_name,
            "answer": result["answer"],
            "score": float(result["score"]),
            "start": result["start"],
            "end": result["end"],
        }

    def answer_batch(self, qa_pairs: List[Dict]) -> List[Dict]:
        """qa_pairs: list of {"context": ..., "question": ...} dicts."""
        return [self.answer(pair["context"], pair["question"]) for pair in qa_pairs]


def compare_models(context: str, question: str, model_map: Dict[str, str] = None) -> Dict[str, Dict]:
    """
    BONUS: Run the same (context, question) through several base architectures
    and return each model's prediction for side-by-side comparison.
    """
    model_map = model_map or DEFAULT_MODELS
    results = {}
    for label, model_name in model_map.items():
        try:
            qa = QASystem(model_name)
            results[label] = qa.answer(context, question)
        except Exception as exc:  # pragma: no cover - network / disk dependent
            results[label] = {"error": str(exc)}
    return results


if __name__ == "__main__":
    demo_context = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
        "It was designed by the engineer Gustave Eiffel and completed in 1889."
    )
    demo_question = "Who designed the Eiffel Tower?"

    qa = QASystem()
    print(qa.answer(demo_context, demo_question))
