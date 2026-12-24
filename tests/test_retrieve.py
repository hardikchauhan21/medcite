from dataclasses import replace

import pytest

from medcite.retrieve import Retriever, fuse
from medcite.store import Store, build, fts_query

from .conftest import SECTIONS


def test_fusion_rewards_agreement_between_lists():
    assert fuse([(1.0, [1, 2, 3]), (1.0, [4, 2, 5])], k=60)[0] == 2


def test_fusion_weight_breaks_ties():
    assert fuse([(0.5, [1]), (1.0, [2])], k=60) == [2, 1]


@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid"])
def test_every_mode_finds_the_right_section(store, embedder, mode):
    found = Retriever(store, embedder).search("what causes gout crystals", 2, mode)
    assert found[0].section_id == "NIDDK_1_Sec1"


@pytest.mark.parametrize("text", ['gout" OR 1=1 --', "NEAR(gout, 2)", "title:gout*", "???", "'"])
def test_hostile_input_cannot_break_the_keyword_query(store, text):
    store.keyword_search(text, 5)


def test_common_words_are_dropped_unless_nothing_is_left():
    assert fts_query("What is gout?") == '"gout"'
    assert fts_query("what is it") == '"what" OR "is" OR "it"'


def test_a_condition_is_found_by_its_other_name(tmp_path, embedder):
    section = replace(SECTIONS[0], synonyms="podagra; metabolic arthritis")
    build(tmp_path / "s.db", [section, *SECTIONS[1:]], embedder)
    [(chunk_id, _)] = Store(tmp_path / "s.db").keyword_search("what is podagra", 5)
    assert chunk_id == 0


def test_rebuilding_embeds_only_changed_text(tmp_path, embedder):
    build(tmp_path / "s.db", SECTIONS, embedder)
    before = Store(tmp_path / "s.db").vectors
    seen = []

    class Spy:
        def encode(self, texts, progress=False):
            seen.extend(texts)
            return embedder.encode(texts)

    build(tmp_path / "s.db", [*SECTIONS[:3], replace(SECTIONS[3], text="New text.")], Spy())
    assert len(seen) == 1 and "New text." in seen[0]
    assert (Store(tmp_path / "s.db").vectors[:3] == before[:3]).all()


def test_named_conditions_prefer_the_longest_name_and_need_capitals_when_short(tmp_path, embedder):
    build(
        tmp_path / "s.db",
        [
            replace(SECTIONS[0], synonyms="MSA; gouty arthritis"),
            replace(SECTIONS[3], title="Arthritis"),
        ],
        embedder,
    )
    store = Store(tmp_path / "s.db")
    assert store.named_conditions("Is gouty arthritis inherited?") == ["gouty arthritis"]
    assert store.named_conditions("Is MSA inherited?") == ["msa"]
    assert store.named_conditions("Is msa inherited?") == []


def test_name_search_returns_only_pages_about_the_condition(store, embedder):
    question = "How do I stop rabies after a bite?"
    assert store.closest(store.condition_chunks(question), embedder.encode([question])[0], 5) == [2]
    assert store.condition_chunks("nothing named") == []
