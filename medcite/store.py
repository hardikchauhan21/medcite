"""One SQLite file holds sections, chunks, the keyword index and the vectors."""

import re
import sqlite3
from pathlib import Path

import numpy as np

from .corpus import MEDICINE, Section, chunk
from .embed import DIM

MAX_NAME_WORDS = 8

SCHEMA = """
CREATE TABLE sections (
    id TEXT PRIMARY KEY, source TEXT NOT NULL, url TEXT NOT NULL,
    title TEXT NOT NULL, heading TEXT NOT NULL, kind TEXT NOT NULL, synonyms TEXT NOT NULL
);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY, section_id TEXT NOT NULL REFERENCES sections(id),
    position INTEGER NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL
);
CREATE INDEX chunks_section ON chunks(section_id);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    title, heading, text, synonyms, tokenize='porter unicode61'
);
"""

# Common words add noise and slow the keyword query down.
STOPWORDS = frozenset(
    "a an and are as at be been by can could do does for from had has have how i if in is it its "
    "me my of on or should so that the their them there these they this to was we were what when "
    "where which who why will with would you your am im get got any about".split()
)


def fts_query(question: str) -> str:
    """Quote every word so user input can never be read as FTS5 syntax."""
    words = re.findall(r"[a-z0-9]+", question.lower())
    kept = [w for w in words if w not in STOPWORDS] or words
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(kept))


def _saved_vectors(path: Path) -> dict[str, bytes]:
    if not path.exists():
        return {}
    db = sqlite3.connect(path)
    rows = db.execute(
        "SELECT s.title || '. ' || s.heading || ' ' || c.text, c.vector "
        "FROM chunks c JOIN sections s ON s.id = c.section_id"
    ).fetchall()
    db.close()
    return dict(rows)


def build(path: Path, sections: list[Section], embedder) -> int:
    """Build into a temporary file and swap it in, so a crash never leaves half an index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    rows = [(s, i, text) for s in sections for i, text in enumerate(chunk(s.text))]
    texts = [f"{s.title}. {s.heading} {text}" for s, _, text in rows]
    # Embedding is the slow part, so text that has not changed keeps its old vector.
    old = _saved_vectors(path)
    new = [n for n, text in enumerate(texts) if text not in old]
    vectors = np.zeros((len(texts), DIM), dtype=np.float32)
    for n, text in enumerate(texts):
        if text in old:
            vectors[n] = np.frombuffer(old[text], dtype=np.float32)
    if new:
        vectors[new] = embedder.encode([texts[n] for n in new], progress=True)
    db = sqlite3.connect(tmp)
    with db:
        db.executescript(SCHEMA)
        db.executemany(
            "INSERT INTO sections VALUES (?,?,?,?,?,?,?)",
            [(s.id, s.source, s.url, s.title, s.heading, s.kind, s.synonyms) for s in sections],
        )
        db.executemany(
            "INSERT INTO chunks VALUES (?,?,?,?,?)",
            [(n, s.id, i, text, vectors[n].tobytes()) for n, (s, i, text) in enumerate(rows)],
        )
        # Labels are found by the name of the medicine, so they are not in the keyword index. There
        # they would also change how rare a word looks, and with it the order of the NIH pages.
        db.executemany(
            "INSERT INTO chunks_fts(rowid, title, heading, text, synonyms) VALUES (?,?,?,?,?)",
            [
                (n, s.title, s.heading, text, s.synonyms)
                for n, (s, _, text) in enumerate(rows)
                if s.kind != MEDICINE
            ],
        )
    db.close()
    tmp.replace(path)
    return len(rows)


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text)


class Store:
    def __init__(self, path: Path):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found. Run `python -m medcite ingest` first.")
        self.uri = f"file:{Path(path).resolve()}?mode=ro"
        with self._connect() as db:
            rows = db.execute("SELECT vector FROM chunks ORDER BY id").fetchall()
            # NIH chunks come first and medicine chunks after them.
            self.first_medicine = db.execute(
                "SELECT count(*) FROM chunks c JOIN sections s ON s.id = c.section_id "
                "WHERE s.kind != ?",
                (MEDICINE,),
            ).fetchone()[0]
        self.vectors = np.frombuffer(b"".join(r[0] for r in rows), dtype=np.float32).reshape(
            -1, DIM
        )
        self.names = self._load_names()

    def _load_names(self) -> dict[str, list[int]]:
        """Every page title and synonym, pointing at the chunks of the pages that carry it."""
        names: dict[str, list[int]] = {}
        with self._connect() as db:
            rows = db.execute(
                "SELECT c.id, s.title, s.synonyms FROM chunks c JOIN sections s "
                "ON s.id = c.section_id ORDER BY c.id"
            )
            for chunk_id, title, synonyms in rows:
                for name in {" ".join(words(n.lower())) for n in [title, *synonyms.split("; ")]}:
                    if len(name) >= 3:
                        names.setdefault(name, []).append(chunk_id)
        return names

    def named_conditions(self, question: str) -> list[str]:
        """Titles and synonyms that appear in the question, longest first, without overlaps."""
        asked = words(question)
        found, used = [], set()
        for size in range(min(MAX_NAME_WORDS, len(asked)), 0, -1):
            for start in range(len(asked) - size + 1):
                span = set(range(start, start + size))
                raw = " ".join(asked[start : start + size])
                # A short name such as MSA or ALL must be in capitals, or "all" would match.
                if used & span or (len(raw) <= 4 and not raw.isupper()):
                    continue
                if raw.lower() in self.names:
                    used |= span
                    found.append(raw.lower())
        return list(dict.fromkeys(found))

    def named_medicines(self, question: str) -> list[list[int]]:
        """The label chunks of each medicine that the question names."""
        return [sorted(chunks) for chunks in self.medicines_in(question).values()]

    def medicines_in(self, text: str) -> dict[str, set[int]]:
        """Each medicine named in the text, with the chunks of its labels."""
        return {
            name: {c for c in self.names[name] if c >= self.first_medicine}
            for name in self.named_conditions(text)
            if self.names[name][-1] >= self.first_medicine
        }

    def condition_chunks(self, question: str) -> list[int]:
        """The NIH chunks of every condition that the question names."""
        named = self.named_conditions(question)
        return sorted({c for name in named for c in self.names[name] if c < self.first_medicine})

    def introduction(self, question: str) -> int | None:
        """The first chunk of the page that explains the condition the question names."""
        for name in self.named_conditions(question):
            chunks = [c for c in self.names[name] if c < self.first_medicine]
            for chunk_id, row in sorted(self.get_chunks(chunks).items()) if chunks else []:
                if row["kind"] == "information" and row["position"] == 0:
                    return chunk_id
        return None

    def closest(self, chunks: list[int], vector: np.ndarray, limit: int) -> list[int]:
        """The given chunks, the closest in meaning first."""
        ids = np.array(chunks, dtype=np.int64)
        return ids[np.argsort(-(self.vectors[ids] @ vector), kind="stable")[:limit]].tolist()

    def _connect(self) -> sqlite3.Connection:
        # A short-lived read-only connection per call keeps this safe across API threads.
        db = sqlite3.connect(self.uri, uri=True)
        db.row_factory = sqlite3.Row
        return db

    def keyword_search(self, question: str, limit: int) -> list[tuple[int, float]]:
        query = fts_query(question)
        if not query:
            return []
        with self._connect() as db:
            rows = db.execute(
                # Column weights: title, heading, text, synonyms. bm25() is lower-is-better.
                "SELECT rowid, -bm25(chunks_fts, 3.0, 1.5, 1.0, 3.0) AS score FROM chunks_fts "
                "WHERE chunks_fts MATCH ? ORDER BY score DESC LIMIT ?",
                (query, limit),
            ).fetchall()
        return [(r["rowid"], r["score"]) for r in rows]

    def vector_search(self, vector: np.ndarray, limit: int) -> list[tuple[int, float]]:
        scores = self.vectors[: self.first_medicine] @ vector  # NIH pages only
        limit = min(limit, len(scores))
        top = np.argpartition(-scores, limit - 1)[:limit]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

    def get_chunks(self, ids: list[int]) -> dict[int, sqlite3.Row]:
        marks = ",".join("?" * len(ids))
        with self._connect() as db:
            rows = db.execute(
                "SELECT c.id, c.text, c.section_id, s.source, s.url, s.title, s.heading, s.kind, "
                f"c.position FROM chunks c JOIN sections s ON s.id = c.section_id WHERE c.id IN ({marks})",
                ids,
            ).fetchall()
        return {r["id"]: r for r in rows}

    def counts(self) -> dict[str, int]:
        with self._connect() as db:
            sections = db.execute("SELECT count(*) FROM sections").fetchone()[0]
        return {"sections": sections, "chunks": len(self.vectors)}
