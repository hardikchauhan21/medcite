"""Hybrid retrieval: keyword (BM25), vector and condition-name search, merged by rank."""

from dataclasses import dataclass, replace

from .config import settings
from .corpus import split_sentences
from .store import Store

MODES = ("keyword", "vector", "hybrid")
INTRODUCTION = 3  # sentences


@dataclass(frozen=True)
class Passage:
    chunk_id: int
    section_id: str
    title: str
    heading: str
    text: str
    source: str
    url: str
    similarity: float  # cosine similarity to the question, used by the refusal gate
    is_medicine: bool = False


def fuse(rankings: list[tuple[float, list[int]]], k: int) -> list[int]:
    """RRF: each list votes weight/(k+rank). It uses ranks only, so BM25 and cosine can mix."""
    votes: dict[int, float] = {}
    for weight, ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            votes[item] = votes.get(item, 0.0) + weight / (k + rank)
    return sorted(votes, key=votes.get, reverse=True)


class Retriever:
    def __init__(self, store: Store, embedder):
        self.store = store
        self.embedder = embedder

    def search(
        self, question: str, limit: int, mode: str = "hybrid", original: str | None = None
    ) -> list[Passage]:
        """Best chunk of each section, so one long page cannot fill every slot.

        `original` is the full message when `question` is a shortened version of it. Both are
        searched, so a detail lost in shortening can still find its page.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        queries = [(1.0, question)]
        if original and original != question:
            queries.append((settings.original_weight, original))
        vectors = self.embedder.encode([text for _, text in queries])
        vector = vectors[0]
        rankings = []
        for (weight, text), text_vector in zip(queries, vectors, strict=True):
            if mode != "vector":
                found = self.store.keyword_search(text, settings.candidates)
                rankings.append((weight * settings.keyword_weight, [i for i, _ in found]))
            if mode != "keyword":
                found = self.store.vector_search(text_vector, settings.candidates)
                rankings.append((weight, [i for i, _ in found]))
            if mode == "hybrid":
                named = self.store.condition_chunks(text)
                found = self.store.closest(named, text_vector, settings.candidates)
                rankings.append((weight * settings.name_weight, found))
                # Only labels of a medicine the person named, never of one that sounds like it.
                # One ranking for each, so a question about two medicines finds both.
                for label in self.store.named_medicines(text):
                    found = self.store.closest(label, text_vector, settings.candidates)
                    rankings.append((weight * settings.medicine_weight, found))
        order = fuse(rankings, settings.rrf_k)
        rows = self.store.get_chunks(order)

        passages: list[Passage] = []
        seen: set[str] = set()
        for chunk_id in order:
            row = rows[chunk_id]
            # NIH pages repeat some paragraphs word for word, so also skip duplicate text.
            if row["section_id"] in seen or row["text"] in seen:
                continue
            seen.update((row["section_id"], row["text"]))
            passages.append(self._passage(chunk_id, row, vector))
            if len(passages) == limit:
                break
        return passages

    def introduction(self, question: str) -> Passage | None:
        """How the page about the named condition begins, for when there is no direct answer."""
        chunk_id = self.store.introduction(question)
        if chunk_id is None:
            return None
        row = self.store.get_chunks([chunk_id])[chunk_id]
        found = self._passage(chunk_id, row, self.embedder.encode([question])[0])
        return replace(found, text=" ".join(split_sentences(found.text)[:INTRODUCTION]))

    def _passage(self, chunk_id: int, row, vector) -> Passage:
        return Passage(
            chunk_id=chunk_id,
            section_id=row["section_id"],
            title=row["title"],
            heading=row["heading"],
            text=row["text"],
            source=row["source"],
            url=row["url"],
            similarity=float(self.store.vectors[chunk_id] @ vector),
            is_medicine=chunk_id >= self.store.first_medicine,
        )
