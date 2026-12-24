"""Run the whole pipeline and measure answering and refusing.

Usage: python eval/run_answers.py SET [--label NAME] [--replay] [--summary] [--limit N]
--summary asks the short expert summary of a real question, not the message as written.
--label adds a name to the result files, to compare language models side by side.
--limit uses only the first N questions, for a quick comparison.
--replay reuses the saved model drafts, so changes to the checks can be measured in seconds.
It is only valid while the model, the prompt and the retrieval settings stay the same.
--reuse calls the model only for questions whose passages changed since the saved run. The model runs at
temperature 0, so the same prompt gives the same draft.
Raw outputs are saved next to the summary, so every number can be checked by reading.
"""

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from medcite.answer import build_pipeline

HERE = Path(__file__).parent
SETS = [
    "dev",
    "test",
    "liveqa",
    "real_dev",
    "real_test",
    "medicine_dev",
    "medicine_dev2",
    "medicine_test",
    "model_test",
    "final_test",
    "fresh_test",
]


class ReplayLLM:
    """Returns the draft saved for each question instead of calling the model."""

    def __init__(self, path: Path):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.replies = {}
        for r in rows:
            short = r["searched_for"] or r["question"]
            self.replies[f"Message: {r['question']}\nQuestion:"] = short
            self.replies[short] = r["draft"]

    def complete(self, system: str, user: str, max_tokens: int = 0) -> str:
        if user in self.replies:
            return self.replies[user]
        return self.replies[user.rsplit("Question: ", 1)[1]]


class ReuseLLM(ReplayLLM):
    """Returns the saved draft when the search found the same passages, or else asks the model."""

    def __init__(self, path: Path, pipeline):
        super().__init__(path)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.passages = {r["searched_for"] or r["question"]: r["passages"] for r in rows}
        self.originals = {r["searched_for"] or r["question"]: r["question"] for r in rows}
        self.pipeline, self.llm, self.reused = pipeline, pipeline.llm, 0

    def complete(self, system: str, user: str, max_tokens: int = 220) -> str:
        if user in self.replies:
            return self.replies[user]
        short = user.rsplit("Question: ", 1)[1]
        if self.replies.get(short):
            found = self.pipeline.retriever.search(
                short, len(self.passages[short]), original=self.originals[short]
            )
            if [p.section_id for p in found] == self.passages[short]:
                self.reused += 1
                return self.replies[short]
        return self.llm.complete(system, user, max_tokens)


def main(
    name: str, label: str, replay: bool, reuse: bool, summary: bool, limit: int | None
) -> None:
    results = HERE / f"results/answers_{name}{f'_{label}' if label else ''}.jsonl"
    pipeline = build_pipeline()
    if replay:
        pipeline.llm = ReplayLLM(results)
    if reuse:
        pipeline.llm = ReuseLLM(results, pipeline)
    records = [json.loads(line) for line in (HERE / f"{name}.jsonl").read_text().splitlines()][
        :limit
    ]
    (HERE / "results").mkdir(exist_ok=True)
    outputs = []
    with open(results, "w") as out:
        for n, record in enumerate(records, start=1):
            start = time.time()
            # The real questions are asked as people wrote them, not as the short summary.
            question = record["question"]
            if not summary:
                question = record.get("original", question)
            reused = pipeline.llm.reused if reuse else 0
            answer = pipeline.ask(question)
            if answer.status == "llm_unavailable":
                sys.exit("the language model is not reachable, so there is nothing to measure")
            row = {
                "id": record["id"],
                "question": question,
                "searched_for": answer.searched_for,
                "expected": record.get("unanswerable", "answerable"),
                "status": answer.status,
                "reason": answer.reason,
                "text": answer.text,
                "notice": answer.notice,
                "draft": answer.draft,
                "related": answer.related and [answer.related.title, answer.related.text],
                "removed": [asdict(s) for s in answer.removed],
                "sentences": [asdict(s) for s in answer.sentences],
                "passages": [p.section_id for p in answer.passages],
                "best_similarity": round(max(p.similarity for p in answer.passages), 3),
                # A replay does not run the model, so its timings would mean nothing.
                "timings_ms": None
                if replay or (reuse and pipeline.llm.reused > reused)
                else answer.timings_ms,
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            outputs.append(row)
            print(f"{n}/{len(records)} {time.time() - start:.0f}s {row['status']}", flush=True)

    groups = defaultdict(list)
    for row in outputs:
        groups[row["expected"]].append(row)
    totals = {
        "questions": len(outputs),
        "refused_by_group": {
            group: f"{sum(r['status'] == 'refused' for r in rows)}/{len(rows)}"
            for group, rows in groups.items()
        },
        "refusal_reasons": Counter(r["reason"] for r in outputs if r["reason"]),
        "sentences_kept": sum(len(r["sentences"]) for r in outputs),
        "citations_corrected": sum(s["recited"] for r in outputs for s in r["sentences"]),
        "sentences_removed": Counter(s["problem"] for r in outputs for s in r["removed"]),
    }
    results.with_suffix(".json").write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=SETS)
    parser.add_argument("--label", default="")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--limit", type=int)
    main(**vars(parser.parse_args()))
