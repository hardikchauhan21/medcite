"""Attack the answer checker: feed it sentences that are wrong on purpose.

Usage: python eval/run_checker.py test      (needs answers from eval/run_answers.py)
Each accepted sentence is damaged in one way, then checked again. A good checker rejects it.
"""

import json
import re
import sys
from pathlib import Path

from medcite.config import settings
from medcite.embed import Embedder
from medcite.entail import EntailmentModel
from medcite.retrieve import Retriever
from medcite.store import Store
from medcite.verify import check

HERE = Path(__file__).parent


def change_number(text: str) -> str | None:
    """12 becomes 15, 2.5 becomes 5.5, and so on."""
    changed = re.sub(r"\d+", lambda m: str(int(m[0]) + 3), text, count=1)
    return changed if changed != text else None


def negate(text: str) -> str | None:
    changed = re.sub(r"\b(is|are|can|may|will|should)\b(?! not)", r"\1 not", text, count=1)
    return changed if changed != text else None


def main(name: str) -> None:
    store = Store(settings.db_path)
    embedder = Embedder(settings.model_dir)
    entailment = EntailmentModel(settings.entailment_dir)
    retriever = Retriever(store, embedder)
    path = HERE / f"results/answers_{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in rows if r["status"] == "answered"]
    found = [retriever.search(r["question"], settings.context_passages) for r in rows]

    tests: dict[str, list[bool]] = {"changed number": [], "added 'not'": [], "wrong pages": []}

    def rejected(sentence: str, passages) -> bool:
        checked = check(sentence, passages, embedder, entailment, settings.min_support)
        return all(c.problem for c in checked)

    for n, row in enumerate(rows):
        other_pages = found[(n + 1) % len(rows)]  # the pages found for the next question
        for sentence in (s["text"] for s in row["sentences"]):
            if changed := change_number(sentence):
                tests["changed number"].append(rejected(changed, found[n]))
            if changed := negate(sentence):
                tests["added 'not'"].append(rejected(changed, found[n]))
            tests["wrong pages"].append(rejected(sentence, other_pages))

    summary = {k: f"{sum(v)}/{len(v)} rejected" for k, v in tests.items()}
    (HERE / f"results/checker_{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
