import re

from medcite.corpus import chunk, clean, read_medicines, read_sections

XML = """<?xml version="1.0"?>
<Document id="7" source="CDC" url="https://example.org"><Focus>Flu</Focus><QAPairs>
<QAPair pid="1"><Question qtype="causes">What causes Flu ?</Question><Answer>A  virus .</Answer></QAPair>
<QAPair pid="2"><Question qtype="treatment">How to treat Flu ?</Question><Answer></Answer></QAPair>
</QAPairs></Document>"""


def test_chunks_respect_the_limit_and_keep_every_word():
    text = " ".join(f"Sentence {n} has exactly six words." for n in range(100))
    chunks = chunk(text, size=50, overlap=12)
    assert all(len(c.split()) <= 50 for c in chunks)
    assert all(any(f"Sentence {n} " in c for c in chunks) for n in range(100))
    assert "Sentence 6 " in chunks[0] and "Sentence 6 " in chunks[1]  # overlap


def test_text_without_sentence_breaks_is_still_cut():
    assert [len(c.split()) for c in chunk("word " * 120, size=50, overlap=10)] == [50, 50, 20]


def test_clean_fixes_spacing():
    assert clean("What is\n  Gout ?") == "What is Gout?"


def test_sections_without_an_answer_are_skipped_and_repeated_ids_are_numbered(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "1.xml").write_text(XML)
    (tmp_path / "a" / "2.xml").write_text(XML)
    sections = list(read_sections(tmp_path))
    assert [s.id for s in sections] == ["CDC_7_Sec1", "CDC_7_Sec1~2"]
    assert sections[0].text == "A virus."


def test_every_medicine_page_can_be_read_and_gives_no_amount_to_take():
    sections = list(read_medicines())
    assert len({s.title for s in sections}) > 1500
    assert len({s.id for s in sections}) == len(sections)
    assert not [s.id for s in sections if re.search(r"\btake \d+ (?:mg|tablets?)\b", s.text)]
