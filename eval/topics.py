"""Is the page about the right condition? Used for the real questions from MeQSum.

`title_pattern` names the page titles that are on topic. Two scores for the top five results:
  found   at least one page is about the right condition
  share   the fraction of pages about the right condition, since one wrong page can mislead
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).parent


def load(name: str) -> list[dict]:
    rows = [json.loads(line) for line in (HERE / f"{name}.jsonl").read_text().splitlines()]
    return [r for r in rows if "title_pattern" in r]


def shortened(name: str) -> dict[str, str]:
    """What each message was shortened to, taken from the saved run of run_answers.py."""
    path = HERE / f"results/answers_{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return {r["id"]: r["searched_for"] or r["question"] for r in rows}


def score(records: list[dict], search) -> tuple[float, float]:
    found, share = [], []
    for r in records:
        pattern = re.compile(r["title_pattern"], re.IGNORECASE)
        hits = [bool(pattern.search(p.title)) for p in search(r)]
        found.append(any(hits))
        share.append(sum(hits) / 5)
    return sum(found) / len(found), sum(share) / len(share)
