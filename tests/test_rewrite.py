import pytest

from medcite.llm import LLMUnavailable
from medcite.rewrite import shorten

LONG = "Hello, my father has gout and we have tried many things. " * 5


def test_short_question_costs_no_model_call(llm):
    assert shorten("What causes gout?", llm) == "What causes gout?"
    assert llm.calls == 0


def test_long_message_becomes_one_question(llm):
    llm.reply = 'Question: "What are the treatments for gout?"\nI hope this helps.'
    assert shorten(LONG, llm) == "What are the treatments for gout?"


@pytest.mark.parametrize("reply", ["", "Gout", "word " * 60, LLMUnavailable("down")])
def test_bad_rewrite_falls_back_to_the_message(llm, reply):
    llm.reply = reply
    assert shorten(LONG, llm) == LONG


def test_answer_says_what_was_searched(pipeline, llm):
    llm.reply = "How to treat gout with colchicine?"
    assert pipeline.ask(LONG).searched_for == llm.reply
    assert pipeline.ask("How to treat gout?").searched_for is None
