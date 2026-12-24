"""Convert the public TREC LiveQA-Med judgments into eval/liveqa.jsonl.

The dataset authors graded MedQuAD answers by hand for real questions sent to the US National
Library of Medicine: 1 incorrect, 2 related, 3 incomplete, 4 excellent. Judgments that point at the
three copyrighted subsets are dropped because their text is not in our index.

Usage: python eval/build_liveqa.py <LiveQA_MedicalTask_TREC2017 dir> <qrels .txt file>
"""

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

from defusedxml import ElementTree

from medcite.config import settings

HERE = Path(__file__).parent


def main(liveqa_dir: str, qrels_file: str) -> None:
    db = sqlite3.connect(settings.db_path)
    indexed = {row[0] for row in db.execute("SELECT id FROM sections")}

    judgments: dict[str, dict[str, int]] = defaultdict(dict)
    for line in Path(qrels_file).read_text().splitlines():
        number, grade, answer_id = line.split()
        section_id = answer_id.removesuffix(".txt")
        if section_id in indexed:
            judgments[number][section_id] = int(grade[0])

    xml = Path(liveqa_dir) / "TestDataset/TREC-2017-LiveQA-Medical-Test-Questions-w-summaries.xml"
    with open(HERE / "liveqa.jsonl", "w") as out:
        kept = 0
        for item in ElementTree.parse(xml).getroot().iter("NLM-QUESTION"):
            number = item.get("qid").removeprefix("TQ")
            grades = judgments.get(number, {})
            # Without one useful answer in the index, no system could score above zero.
            if max(grades.values(), default=0) < 3:
                continue
            original = item.find("Original-Question")
            message = " ".join((original.findtext("MESSAGE") or "").split())
            record = {
                "id": f"liveqa-{number}",
                "question": " ".join(item.findtext("NLM-Summary").split()),
                "original": message or " ".join((original.findtext("SUBJECT") or "").split()),
                "grades": grades,
            }
            out.write(json.dumps(record) + "\n")
            kept += 1
    print(f"kept {kept} questions")


if __name__ == "__main__":
    main(*sys.argv[1:])
