"""Task 6: span decoding on hand-made logits, and the model input on a tiny untrained BERT."""

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertForQuestionAnswering, PreTrainedTokenizerFast

import qa_system
from qa_system import QASystem, best_span


def _logits(size, **peaks):
    values = np.zeros(size)
    for position, score in peaks.items():
        values[int(position[1:])] = score
    return values


def test_best_span_picks_the_highest_scoring_pair():
    start, end, score = best_span(_logits(6, p2=5), _logits(6, p4=3), np.ones(6, dtype=bool))
    assert (start, end, score) == (2, 4, 8.0)


def test_span_never_ends_before_it_starts():
    # The highest-scoring pair, start 4 with end 1, is not a span; the best valid one is 4-5.
    start, end, _ = best_span(_logits(6, p4=5), _logits(6, p1=6, p5=2), np.ones(6, dtype=bool))
    assert (start, end) == (4, 5)


def test_question_tokens_cannot_be_the_answer():
    is_context = np.array([False, False, False, True, True, True])
    start, end, _ = best_span(_logits(6, p1=9, p3=1), _logits(6, p2=9, p4=1), is_context)
    assert (start, end) == (3, 4)


def test_answer_length_is_bounded():
    start, end, _ = best_span(_logits(10, p0=5), _logits(10, p9=5, p2=1), np.ones(10, dtype=bool), max_answer_tokens=3)
    assert end - start < 3


@pytest.fixture
def tiny_qa(monkeypatch):
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "who", "built", "it", "ada", "?"]
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]")
    tokenizer.model_input_names = ["input_ids", "attention_mask"]  # like ALBERT's: no segment ids by default
    model = BertForQuestionAnswering(BertConfig(vocab_size=len(words), hidden_size=8, num_hidden_layers=1,
                                                num_attention_heads=1, intermediate_size=8))
    monkeypatch.setattr(qa_system.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(qa_system.AutoModelForQuestionAnswering, "from_pretrained", lambda *args, **kwargs: model)
    return QASystem("tiny")


def test_question_and_passage_are_marked_as_different_segments(tiny_qa):
    seen = {}
    tiny_qa.model.register_forward_pre_hook(lambda module, args, kwargs: seen.update(kwargs), with_kwargs=True)
    tiny_qa.answer("ada built it", "who built it ?")
    assert seen["token_type_ids"].tolist() == [[0] * 6 + [1] * 4]


def test_answers_are_exact_slices_of_a_long_passage(tiny_qa):
    passages = ["ada built it", "ada " * 1000]  # the second one needs several windows
    results = tiny_qa.answer_batch([{"context": c, "question": "who ?"} for c in passages])
    for passage, result in zip(passages, results):
        assert result["answer"] and result["answer"] == passage[result["start"]:result["end"]]
