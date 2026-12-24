"""Tests use a tiny corpus and fake models, so they run in seconds with nothing downloaded."""

import re
import zlib

import numpy as np
import pytest

from medcite.answer import Pipeline
from medcite.corpus import Section
from medcite.embed import DIM
from medcite.retrieve import Retriever
from medcite.store import Store, build

SECTIONS = [
    Section(
        "NIDDK_1_Sec1",
        "NIDDK",
        "https://example.org/gout",
        "Gout",
        "What causes Gout?",
        "causes",
        "Gout is caused by uric acid crystals in the joints. It is more common in men.",
    ),
    Section(
        "NIDDK_1_Sec2",
        "NIDDK",
        "https://example.org/gout",
        "Gout",
        "How to treat Gout?",
        "treatment",
        "Doctors treat gout attacks with colchicine. Drink 8 glasses of water daily.",
    ),
    Section(
        "CDC_2_Sec1",
        "CDC",
        "https://example.org/rabies",
        "Rabies",
        "How to prevent Rabies?",
        "prevention",
        "Rabies is prevented with a vaccine given soon after an animal bite.",
    ),
    Section(
        "CDC_3_Sec1",
        "CDC",
        "https://example.org/lice",
        "Head Lice",
        "What are Head Lice?",
        "information",
        "Head lice are small insects that live on the scalp and feed on blood.",
    ),
]


class WordEmbedder:
    """Bag-of-words vectors: texts that share words are similar."""

    def encode(self, texts, progress=False):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, zlib.crc32(word.encode()) % DIM] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class NotCounter:
    """Supports a claim that shares most words with the page, unless only one side says "not"."""

    def judge(self, pairs):
        rows = []
        for page, claim in pairs:
            page_words, claim_words = set(page.lower().split()), set(claim.lower().split())
            if ("not" in page_words) != ("not" in claim_words):
                rows.append([1, 0, 0])
            elif len(page_words & claim_words) >= len(claim_words) / 2:
                rows.append([0, 1, 0])
            else:
                rows.append([0, 0, 1])
        return np.array(rows, dtype=np.float32)


class FakeLLM:
    def __init__(self):
        self.reply = "NO_ANSWER"
        self.calls = 0

    def complete(self, system, user, max_tokens=0):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def embedder():
    return WordEmbedder()


@pytest.fixture
def entailment():
    return NotCounter()


@pytest.fixture
def store(tmp_path, embedder):
    build(tmp_path / "test.db", SECTIONS, embedder)
    return Store(tmp_path / "test.db")


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def pipeline(store, embedder, entailment, llm):
    return Pipeline(Retriever(store, embedder), embedder, entailment, llm)
