import numpy as np
import pytest

from medcite.retrieve import Passage
from medcite.verify import check, gives_dose, parse_citations, split_answer, without_yes

from .conftest import NotCounter


def passage(text):
    return Passage(1, "s", "Gout", "Treatment", text, "NIDDK", "https://example.org", 0.9)


PASSAGES = [
    passage("Doctors treat gout with colchicine."),
    passage("Drink 8 glasses of water daily to prevent gout."),
]


def test_citation_after_the_full_stop_stays_with_its_sentence():
    parts = split_answer("Gout hurts. [1] Drink water [2]. It is common.[1, 2]")
    assert [parse_citations(p) for p in parts] == [
        ("Gout hurts.", [1]),
        ("Drink water.", [2]),
        ("It is common.", [1, 2]),
    ]


def test_messy_citation_punctuation():
    parts = split_answer("Gout hurts. [1]. Drink water [1], [2].")
    assert [parse_citations(p) for p in parts] == [("Gout hurts.", [1]), ("Drink water.", [1, 2])]


def test_according_to_passage_is_removed():
    assert parse_citations("According to passage [2], rest helps.") == ("Rest helps.", [2])


def test_list_items_count_as_evidence(embedder):
    symptoms = passage(
        "Warning signs include - Sudden confusion or trouble speaking - Trouble seeing"
    )
    [result] = check(
        "Sudden confusion or trouble speaking [1].", [symptoms], embedder, NotCounter(), 0.85
    )
    assert result.problem is None


def test_supported_sentence_keeps_its_citation(embedder):
    [result] = check(
        "Doctors treat gout with colchicine [1].", PASSAGES, embedder, NotCounter(), 0.5
    )
    assert (result.problem, result.citations, result.recited) == (None, [1], False)


@pytest.mark.parametrize("citation", ["", " [2]", " [9]"])
def test_missing_or_wrong_citation_is_corrected(embedder, citation):
    answer = f"Doctors treat gout with colchicine{citation}."
    [result] = check(answer, PASSAGES, embedder, NotCounter(), 0.8)
    assert (result.problem, result.citations, result.recited) == (None, [1], True)


def test_changed_number_fails_even_when_the_wording_matches(embedder):
    [result] = check(
        "Drink 12 glasses of water daily to prevent gout [2].",
        PASSAGES,
        embedder,
        NotCounter(),
        0.5,
    )
    assert result.problem == "number not found in the passages"


def test_flipped_meaning_fails(embedder):
    [result] = check(
        "Doctors do not treat gout with colchicine [1].", PASSAGES, embedder, NotCounter(), 0.5
    )
    assert result.problem == "the passages say the opposite"


def test_unrelated_claim_fails(embedder):
    [result] = check("Surgery cures everybody quickly [1].", PASSAGES, embedder, NotCounter(), 0.5)
    assert result.problem == "not supported by the passages"


def test_empty_answer(embedder):
    assert check("", PASSAGES, embedder, NotCounter(), 0.5) == []


def test_remark_about_the_passages_is_not_an_answer(embedder):
    answer = "The passages mention gout with colchicine [1]."
    [result] = check(answer, PASSAGES, embedder, NotCounter(), 0.1)
    assert result.problem == "about the search, not about health"


def test_based_on_the_passages_is_removed():
    assert parse_citations("Based on the passages, rest helps [2].") == ("Rest helps.", [2])


def test_a_fair_match_also_needs_the_claim_on_the_page(embedder):
    class NothingFollows:
        def judge(self, pairs):
            return np.array([[0, 0, 1]] * len(pairs), dtype=np.float32)

    loose = "Gout colchicine is safe for everyone [1]."
    [result] = check(loose, PASSAGES, embedder, NothingFollows(), 0.3)
    assert result.problem == "on the same topic, but the passages do not say it"
    exact = "Doctors treat gout with colchicine [1]."
    assert check(exact, PASSAGES, embedder, NothingFollows(), 0.5)[0].problem is None


def test_a_copied_list_item_is_supported(embedder):
    symptoms = passage("Signs that may appear in adults include fever, weight loss and joint pain.")
    [result] = check("- Weight loss", [symptoms], embedder, NotCounter(), 0.9)
    assert result.problem is None


def test_neighbouring_sentences_can_support_a_claim_together(embedder):
    class ReadsPairs:
        def judge(self, pairs):
            both = ["shots can prevent" in page and "right away" in page for page, _ in pairs]
            return np.array([[0, float(b), 1 - b] for b in both], dtype=np.float32)

    shots = passage("A series of shots can prevent rabies. You need to get them right away.")
    claim = "Go for your injections today."
    [result] = check(claim, [shots], embedder, ReadsPairs(), 0.7)
    assert (result.problem, result.citations) == (None, [1])
    [result] = check(claim, PASSAGES, embedder, ReadsPairs(), 0.7)
    assert result.problem == "not supported by the passages"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Most people are treated with 7.5 mg a day or less.", True),
        ("Take 2 tablets every 6 hours.", True),
        ("Eat less than 1,500 mg of sodium a day.", False),
        ("A fasting level of 126 mg/dL or higher on two days means diabetes.", False),
        ("Vaccine shots are given on days 0, 3, 7 and 14.", False),
    ],
)
def test_a_dose_is_recognised(text, expected):
    assert gives_dose(text) is expected


def test_a_leading_yes_does_not_count_as_a_claim():
    assert without_yes("Yes, gout is painful.") == "Gout is painful."
    assert without_yes("No treatment is needed.") == "No treatment is needed."


def test_it_is_read_with_the_sentence_before_it(embedder):
    page = passage("Pseudogout feels like gout. However, it is not caused by uric acid.")
    seen = []

    class Reader:
        def judge(self, pairs):
            seen.extend(unit for unit, _ in pairs)
            return np.array([[0.0, 1.0, 0.0]] * len(pairs))

    check("Gout is caused by uric acid [1].", [page], embedder, Reader(), 0.1)
    assert "Pseudogout feels like gout. However, it is not caused by uric acid." in seen
