"""Turn MedQuAD XML files into sections, and sections into search-sized chunks."""

import gzip
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from defusedxml import ElementTree

SOURCE_NAMES = {
    "CancerGov": "National Cancer Institute",
    "GARD": "Genetic and Rare Diseases Information Center",
    "GHR": "Genetics Home Reference",
    "MPlusHealthTopics": "MedlinePlus Health Topics",
    "NIDDK": "National Institute of Diabetes and Digestive and Kidney Diseases",
    "NINDS": "National Institute of Neurological Disorders and Stroke",
    "NIHSeniorHealth": "NIH SeniorHealth",
    "NHLBI": "National Heart, Lung, and Blood Institute",
    "CDC": "Centers for Disease Control and Prevention",
}

MEDICINES_FILE = Path(__file__).parent / "medicines.jsonl.gz"  # made by scripts/build_medicines.py
MEDICINE = "medicine"

CHUNK_WORDS = 150  # with title and heading this fits MiniLM's 256-token window
OVERLAP_WORDS = 30


@dataclass(frozen=True)
class Section:
    id: str  # e.g. "NIDDK_0000099_Sec6", the same id the public relevance judgments use
    source: str
    url: str
    title: str
    heading: str
    kind: str  # treatment, symptoms, causes...
    text: str
    synonyms: str = ""  # other names, such as "MSA" for multiple system atrophy


def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([?.,;:])", r"\1", text)


def read_sections(root: Path) -> Iterator[Section]:
    used: dict[str, int] = {}
    for path in sorted(root.glob("*/*.xml")):
        doc = ElementTree.parse(path).getroot()
        source, doc_id = doc.get("source"), doc.get("id")
        title = clean(doc.findtext("Focus") or "")
        synonyms = "; ".join(dict.fromkeys(clean(s.text or "") for s in doc.iter("Synonym")))
        for pair in doc.iter("QAPair"):
            text = clean(pair.findtext("Answer") or "")
            question = pair.find("Question")
            # Three copyrighted subsets ship with empty answers. They are skipped here.
            if not text or question is None:
                continue
            # A few cancer pages cover several diseases under one id, so number the repeats.
            section_id = f"{source}_{doc_id}_Sec{pair.get('pid')}"
            used[section_id] = used.get(section_id, 0) + 1
            if used[section_id] > 1:
                section_id += f"~{used[section_id]}"
            yield Section(
                id=section_id,
                source=source,
                url=doc.get("url") or "",
                title=title,
                heading=clean(question.text or ""),
                kind=question.get("qtype") or "",
                text=text,
                synonyms=synonyms,
            )


def read_medicines(path: Path = MEDICINES_FILE) -> Iterator[Section]:
    """FDA drug labels, one page per medicine and form, such as a tablet or a skin patch."""
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            page = json.loads(line)
            for n, (heading, text) in enumerate(page["sections"].items(), start=1):
                yield Section(
                    id=f"FDA_{page['id']}_Sec{n}",
                    source=f"FDA drug label of {page['product']}, {page['date'][:4]}",
                    url=f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={page['id']}",
                    title=page["title"],
                    heading=heading,
                    kind=MEDICINE,
                    text=text,
                    synonyms="; ".join(page["names"]),
                )


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\-\"(])", text) if s.strip()]


def chunk(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Pack whole sentences up to `size` words, repeating the last few for context."""
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in split_sentences(text):
        words = sentence.split()
        # A list or table can be one huge "sentence", so cut it to fit.
        for start in range(0, len(words), size):
            piece = words[start : start + size]
            if current and count + len(piece) > size:
                chunks.append(" ".join(current))
                tail: list[str] = []
                for previous in reversed(current):
                    if sum(len(t.split()) for t in tail) + len(previous.split()) > overlap:
                        break
                    tail.insert(0, previous)
                # The overlap must never push the next chunk over the limit.
                tail_words = sum(len(t.split()) for t in tail)
                current = tail if tail_words + len(piece) <= size else []
                count = tail_words if current else 0
            current.append(" ".join(piece))
            count += len(piece)
    if current:
        chunks.append(" ".join(current))
    return chunks
