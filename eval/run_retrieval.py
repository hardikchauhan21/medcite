"""Compare keyword, vector and hybrid search. Usage: python eval/run_retrieval.py"""

import json
import re
from pathlib import Path

import metrics
import topics

from medcite.config import settings
from medcite.embed import Embedder
from medcite.retrieve import MODES, Retriever
from medcite.store import Store

HERE = Path(__file__).parent


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / f"{name}.jsonl").read_text().splitlines()]


def pattern_grades(record: dict, passages, kinds: dict[str, str]) -> list[int]:
    """dev/test sets: a result is right if both its topic and its section type match."""
    pattern = re.compile(record["title_pattern"], re.IGNORECASE)
    return [
        int(bool(pattern.search(p.title)) and kinds[p.section_id] in record["kinds"])
        for p in passages
    ]


def summarise(rows: list[list[float]], names: list[str]) -> dict:
    out = {}
    for name, values in zip(names, zip(*rows, strict=True), strict=True):
        low, high = metrics.bootstrap_interval(list(values))
        out[name] = {
            "mean": round(metrics.mean(values), 3),
            "ci95": [round(low, 3), round(high, 3)],
        }
    return out


def main() -> None:
    store = Store(settings.db_path)
    retriever = Retriever(store, Embedder(settings.model_dir))
    with store._connect() as db:
        kinds = dict(db.execute("SELECT id, kind FROM sections").fetchall())

    results: dict = {}
    for name in ("dev", "test"):
        records = [r for r in load(name) if "unanswerable" not in r]
        results[name] = {"questions": len(records)}
        for mode in MODES:
            rows = []
            for r in records:
                grades = pattern_grades(r, retriever.search(r["question"], 10, mode), kinds)
                rows.append(
                    [
                        metrics.hit(grades, 1),
                        metrics.hit(grades, 5),
                        metrics.reciprocal_rank(grades, 10),
                    ]
                )
            results[name][mode] = summarise(rows, ["hit@1", "hit@5", "mrr@10"])

    # The LiveQA questions are not in the repository. eval/build_liveqa.py makes the file.
    records = load("liveqa") if (HERE / "liveqa.jsonl").exists() else []
    for field, name in (("question", "liveqa"), ("original", "liveqa_original_wording")):
        if not records:
            continue
        results[name] = {"questions": len(records)}
        for mode in MODES:
            rows, judged = [], []
            for r in records:
                found = [p.section_id for p in retriever.search(r[field], 10, mode)]
                judged += [float(s in r["grades"]) for s in found]
                # Unjudged results count as wrong, which makes these scores a lower bound.
                grades = [r["grades"].get(s, 1) for s in found]
                gains = [g - 1 for g in grades]
                ideal = [g - 1 for g in r["grades"].values()]
                rows.append(
                    [
                        metrics.hit(grades, 5, relevant=3),
                        metrics.reciprocal_rank(grades, 10, relevant=3),
                        metrics.ndcg(gains, ideal, 10),
                    ]
                )
            results[name][mode] = summarise(rows, ["hit@5", "mrr@10", "ndcg@10"])
            results[name][mode]["share_of_results_judged"] = round(metrics.mean(judged), 3)

    print("\nreal questions: a page on the right condition in the top 5, share of the top 5")
    for name in ("real_dev", "real_test"):
        records, short = topics.load(name), topics.shortened(name)
        ways = {
            "expert summary": lambda r: (r["question"], None),
            "message as written": lambda r: (r["original"], None),
            "message shortened (used here)": lambda r, short=short: (short[r["id"]], r["original"]),
        }
        results[name] = {"questions": len(records)}
        for way, query in ways.items():
            if "shortened" in way and len(short) < 60:
                continue
            found, share = topics.score(
                records,
                lambda r, query=query: retriever.search(query(r)[0], 5, original=query(r)[1]),
            )
            results[name][way] = {"found": round(found, 3), "share": round(share, 3)}
            print(f"  {name} {way:30} {found:.3f} {share:.3f}")

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/retrieval.json").write_text(json.dumps(results, indent=2) + "\n")
    for name, block in results.items():
        if name.startswith("real_"):
            continue
        print(f"\n{name} ({block['questions']} questions)")
        for mode in MODES:
            cells = [
                f"{m} {v['mean']:.3f} [{v['ci95'][0]:.2f}-{v['ci95'][1]:.2f}]"
                for m, v in block[mode].items()
                if isinstance(v, dict)
            ]
            print(f"  {mode:8}", "  ".join(cells), block[mode].get("share_of_results_judged", ""))


if __name__ == "__main__":
    main()
