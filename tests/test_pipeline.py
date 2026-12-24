from medcite.llm import LLMUnavailable


def test_answer_is_returned_with_its_citation(pipeline, llm):
    llm.reply = "Gout is caused by uric acid crystals in the joints [1]."
    answer = pipeline.ask("What causes gout?")
    assert answer.status == "answered"
    assert answer.text == "Gout is caused by uric acid crystals in the joints. [1]"
    assert answer.passages[0].section_id == "NIDDK_1_Sec1"


def test_off_topic_question_is_refused_without_calling_the_model(pipeline, llm):
    answer = pipeline.ask("cheapest laptop price")
    assert answer.status == "refused" and llm.calls == 0


def test_model_can_decline(pipeline):
    answer = pipeline.ask("What causes gout?")
    assert (answer.status, answer.reason) == ("refused", "the passages do not answer the question")


def test_only_the_unsupported_sentence_is_removed(pipeline, llm):
    llm.reply = (
        "Gout is caused by uric acid crystals in the joints [1]. Garlic cures it overnight [1]."
    )
    answer = pipeline.ask("What causes gout?")
    assert [s.text for s in answer.sentences] == [
        "Gout is caused by uric acid crystals in the joints."
    ]
    assert [s.text for s in answer.removed] == ["Garlic cures it overnight."]


def test_fully_unsupported_answer_becomes_a_refusal(pipeline, llm):
    llm.reply = "Garlic cures it overnight [1]."
    assert pipeline.ask("What causes gout?").status == "refused"


def test_passages_are_still_returned_when_the_model_is_down(pipeline, llm):
    llm.reply = LLMUnavailable("connection refused")
    answer = pipeline.ask("What causes gout?")
    assert answer.status == "llm_unavailable" and answer.passages


def test_emergency_wording_adds_a_notice(pipeline):
    assert pipeline.ask("I have chest pain and gout").notice
    assert pipeline.ask("What causes gout?").notice is None


def test_model_can_decline_in_its_own_words(pipeline, llm):
    llm.reply = "Unfortunately, the passages do not say. Gout is caused by uric acid crystals [1]."
    assert pipeline.ask("What causes gout?").status == "refused"


def test_a_refusal_quotes_the_page_about_the_named_condition(pipeline, llm):
    llm.reply = "NO_ANSWER"
    result = pipeline.ask("Where can I buy a book about head lice?")
    assert result.status == "refused"
    assert result.related.title == "Head Lice"
    assert result.related.text.startswith("Head lice are small insects")
