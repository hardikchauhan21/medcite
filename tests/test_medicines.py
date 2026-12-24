"""Medicine pages: how they are made from labels, when they are searched, and the dose rule."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

from medcite.answer import DOSE_REPLY, PARTIAL_NOTICE, US_LABEL_NOTICE, Pipeline, asks_for_dose
from medcite.corpus import MEDICINE, Section
from medcite.retrieve import Retriever
from medcite.store import Store, build
from medcite.verify import copied_list, names_match

from .conftest import SECTIONS

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from build_medicines import split_leaflet, tidy

LABEL = Section(
    "FDA_1_Sec1",
    "FDA drug label of Colcrys, made by Example, 2025",
    "https://example.org/colchicine",
    "Colchicine (taken by mouth)",
    "What are the side effects of colchicine?",
    MEDICINE,
    "Colchicine often causes diarrhea. It is used for gout attacks in the joints.",
    "colchicine; colcrys",
)

OTHER_LABEL = replace(
    LABEL,
    id="FDA_2_Sec1",
    title="Colestipol (taken by mouth)",
    heading="What are the side effects of colestipol?",
    text="Colestipol often causes constipation. These are the most common side effects.",
    synonyms="colestipol; colestid",
)


@pytest.fixture
def pipeline(tmp_path, embedder, entailment, llm):
    build(tmp_path / "m.db", [*SECTIONS, LABEL, OTHER_LABEL], embedder)
    return Pipeline(Retriever(Store(tmp_path / "m.db"), embedder), embedder, entailment, llm)


def test_labels_are_searched_only_when_a_medicine_is_named(pipeline):
    def titles(question):
        return [p.title for p in pipeline.retriever.search(question, 5)]

    assert LABEL.title not in titles("What helps gout attacks in the joints?")
    assert titles("What are the side effects of Colcrys?")[0] == LABEL.title


def test_the_label_of_another_medicine_is_never_used(pipeline):
    found = pipeline.retriever.search("What are the most common side effects of colchicine?", 5)
    assert [p.title for p in found if p.is_medicine] == [LABEL.title]


def test_a_question_about_two_medicines_finds_both_labels(pipeline):
    found = pipeline.retriever.search("Do colchicine and Colestid cause constipation?", 2)
    assert {p.title for p in found} == {LABEL.title, OTHER_LABEL.title}


def test_a_dose_question_never_reaches_the_model(pipeline, llm):
    answer = pipeline.ask("What is the maximum daily dose of colchicine?")
    assert (answer.status, answer.text, llm.calls) == ("refused", DOSE_REPLY, 0)
    assert answer.passages  # the label is still offered as a source


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What are dosage guidelines for Daytrana?", True),
        ("How many tablets of ibuprofen can I take?", True),
        ("What is the right dose of cetirizine for a child?", True),
        ("What should I do if I missed a dose of metformin?", False),
        ("What are the side effects of a high dose of aspirin?", False),
        ("How much does metformin cost?", False),
    ],
)
def test_dose_questions_are_recognised(question, expected):
    assert asks_for_dose(question) is expected


def test_an_answer_from_a_label_says_that_the_label_is_american(pipeline, llm):
    llm.reply = "Colchicine often causes diarrhea [1]."
    answer = pipeline.ask("What are the side effects of colchicine?")
    assert answer.status == "answered" and answer.notice == US_LABEL_NOTICE.format(
        "Colcrys, made by Example"
    )


def test_doses_and_section_numbers_are_removed_from_label_text():
    text = "6 ADVERSE REACTIONS Nausea is common [see Warnings (5.1)]. Take 500 mg twice daily."
    assert tidy(text) == "Nausea is common."


def test_a_quoted_question_in_a_leaflet_does_not_start_a_new_answer():
    leaflet = (
        'What are the possible side effects of X? See "What is the most important information '
        'about X?" Nausea. How should I store X? In a dry place.'
    )
    parts = split_leaflet(leaflet)
    assert "Nausea" in parts["side_effects"] and parts["storage"].strip() == "In a dry place."


def test_an_unanswered_part_of_the_question_is_not_hidden(pipeline, llm):
    llm.reply = "Colchicine often causes diarrhea [1]. The passages do not mention gluten."
    answer = pipeline.ask("Does colchicine cause diarrhea, and is it gluten free?")
    assert answer.status == "answered" and answer.notice.startswith(PARTIAL_NOTICE)


def test_a_copied_list_needs_every_item_and_the_same_negation():
    page = ["Do not take it with alcohol, aspirin, iron, zinc and antacids."]
    assert copied_list("Do not take it with alcohol, aspirin, iron, zinc and antacids", page)
    assert not copied_list("Take it with alcohol, aspirin, iron, zinc and antacids", page)
    assert not copied_list("Do not take it with alcohol, aspirin, iron, zinc and milk", page)


def test_list_items_go_when_their_introduction_goes(pipeline, llm):
    llm.reply = "The zebra stripes of the moon include:\n- gout attacks in the joints\n- diarrhea"
    answer = pipeline.ask("What are the side effects of colchicine?")
    assert answer.status == "refused" and len(answer.removed) == 3


def test_an_allergy_word_must_be_on_the_page(pipeline, llm):
    llm.reply = "Colchicine is not gluten-free and often causes diarrhea [1]."
    assert pipeline.ask("Is colchicine gluten free?").status == "refused"


def test_a_fact_about_one_medicine_is_not_given_for_another(pipeline):
    [passage] = [p for p in pipeline.retriever.search("colchicine", 5) if p.is_medicine]
    medicines_in = pipeline.retriever.store.medicines_in
    for text, expected in (("Colcrys is safe", True), ("Colestipol is safe", False)):
        assert names_match(text, passage, medicines_in(text)) is expected


def test_a_brand_name_in_the_answer_matches_its_own_label(pipeline, llm):
    llm.reply = "Colcrys often causes diarrhea [1]."
    assert pipeline.ask("Does colcrys cause diarrhea?").status == "answered"
