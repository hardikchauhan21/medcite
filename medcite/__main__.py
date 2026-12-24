import argparse
import json
import time
from dataclasses import asdict

from . import download, store
from .config import settings
from .corpus import read_medicines, read_sections
from .embed import Embedder


def ingest() -> None:
    start = time.time()
    model_dir = download.fetch_model(settings.data_dir)
    download.fetch_entailment_model(settings.entailment_dir)
    # The medicines go last, so the store can leave them out by stopping early.
    sections = [*read_sections(download.fetch_corpus(settings.data_dir)), *read_medicines()]
    print(f"embedding {len(sections)} sections, this takes a few minutes on a CPU")
    chunks = store.build(settings.db_path, sections, Embedder(model_dir))
    print(f"indexed {len(sections)} sections as {chunks} chunks in {time.time() - start:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(prog="medcite")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="download the corpus and build the index")
    ask = commands.add_parser("ask", help="answer one question from the terminal")
    ask.add_argument("question")
    args = parser.parse_args()
    if args.command == "ingest":
        ingest()
    else:
        from .answer import build_pipeline

        print(json.dumps(asdict(build_pipeline().ask(args.question)), indent=2))


if __name__ == "__main__":
    main()
