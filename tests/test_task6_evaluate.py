"""Task 6: SQuAD metrics and reporting, checked without downloading a model."""

import evaluate


class ScriptedQA:
    """Stands in for QASystem: returns prepared answers and records the no-answer setting."""

    model_name = "scripted"

    def __init__(self, answers):
        self.answers = answers
        self.allow_no_answer = None

    def answer_batch(self, qa_pairs, allow_no_answer=False):
        self.allow_no_answer = allow_no_answer
        return [{"answer": self.answers[pair["id"]]} for pair in qa_pairs]


def _item(item_id, *answers):
    return {"id": item_id, "context": "c", "question": "q", "answers": list(answers) or [""]}


def test_exact_match_ignores_case_articles_and_punctuation():
    assert evaluate.exact_match_score("The Eiffel Tower!", ["eiffel tower"]) == 1
    assert evaluate.exact_match_score("Eiffel", ["Eiffel Tower"]) == 0


def test_f1_uses_the_best_gold_answer():
    assert evaluate.f1_score("Gustave Eiffel", ["Paris", "Gustave Eiffel"]) == 1.0
    assert round(evaluate.f1_score("Eiffel", ["Gustave Eiffel"]), 4) == 0.6667


def test_no_answer_only_matches_no_answer():
    assert evaluate.f1_score("", [""]) == 1.0
    assert evaluate.f1_score("Paris", [""]) == 0.0
    assert evaluate.f1_score("", ["Paris"]) == 0.0


def test_report_contains_the_example_count():
    qa = ScriptedQA({"1": "Paris", "2": "wrong"})
    report = evaluate.evaluate_model(qa, [_item("1", "Paris"), _item("2", "Rome")])
    assert (report["n_examples"], report["exact_match"], report["f1"]) == (2, 50.0, 50.0)
    assert qa.allow_no_answer is False
    assert "unanswerable" not in report


def test_unanswerable_questions_are_scored_separately():
    qa = ScriptedQA({"1": "Paris", "2": "", "3": "invented"})
    report = evaluate.evaluate_model(qa, [_item("1", "Paris"), _item("2"), _item("3")])
    assert qa.allow_no_answer is True
    assert report["answerable"] == {"n_examples": 1, "exact_match": 100.0, "f1": 100.0}
    assert report["unanswerable"] == {"n_examples": 2, "no_answer_accuracy": 50.0}


def test_bundled_sample_is_well_formed():
    sample = evaluate.load_eval_set("sample")
    assert len(sample) == 5
    assert all(any(answer.lower() in item["context"].lower() for answer in item["answers"]) for item in sample)
