# MedCite

Ask a health question in plain words. MedCite answers from 16,407 sections of public NIH and CDC
pages and the US drug labels of 1,876 medicines. It links every sentence to the page it came from, and
says so when the pages do not have the answer.

![A long message about MSA, shortened to one question and answered with two cited sentences](docs/screenshot.png)

## What makes it more than a basic RAG demo

- **The model is not trusted to cite.** Code checks each sentence it writes against the pages, fixes
  wrong citations, and removes sentences no page supports. A small entailment model catches sentences
  that say the opposite of the page.
- **It refuses.** Off-topic questions stop before the language model is called. For the rest, the
  model can decline, and an answer that fails every check becomes a refusal. If the question names a condition, the
  refusal quotes the start of the page about it.
- **Search is measured on somebody else's test.** Quality is scored on real questions sent to the US
  National Library of Medicine, with answers graded by the researchers who published the dataset.
- **It names whose drug label it used, and never gives a dose.** Labels are searched only for the medicines
  the person names, so an answer cannot mix up two drugs with similar names.
- **Each version was measured against the one before.** The test questions were kept out of tuning. See
  [docs/evaluation.md](docs/evaluation.md), including what did not work.

## Results

Search, on 38 real consumer questions with answers graded by the dataset's authors:

| Search method | Good answer in top 5 | nDCG@10 |
| --- | --- | --- |
| Keyword (BM25) with synonyms | 66% | 0.53 |
| Vector (MiniLM) | 61% | 0.46 |
| **Hybrid with condition names (used since 0.2)** | **76%** | **0.59** |
| Version 0.1 | 68% | 0.53 |

**Which language model?** Both answered 40 new real messages, with the same search and checks:

| Model | Correct | Partly | Wrong | Refused |
| --- | --- | --- | --- | --- |
| Llama 3.2 3B, used until version 0.3 | 6 | 11 | 5 | 18 |
| **Qwen3.5 4B, used now** | 7 | 7 | **1** | 25 |

On 100 more new messages, graded without knowing which version wrote the answer, it gave 21 correct, 19 partly correct and 3
wrong answers, and refused 57. Two attempts to refuse less were tested on those messages and
[rejected](docs/evaluation.md#trying-to-refuse-less-version-05), because they gave more wrong answers.

Llama 3.1 8B and Gemma 4 E4B were also tried on practice questions. The 8B model is twice the size and gave four wrong answers out of 20
where Qwen gave none, so bigger was not better.

Earlier versions, all with Llama 3.2 3B, on questions kept out of tuning:

| Questions | Version 0.1 | Version 0.2 | Version 0.3, with drug labels |
| --- | --- | --- | --- |
| 30 common health questions the pages can answer | answered 30 | answered 30 | answered 30 |
| 20 questions the pages should not answer | refused 19 | refused 19 | refused 18 * |
| 38 real questions: correct / partly / wrong / refused | 11 / 6 / 2 / 19 | 13 / 11 / 3 / 11 | 13 / 11 / 3 / 11 |
| 60 real messages, unfiltered | 7 / 14 / 4 / 35 | 9 / 16 / 4 / 31 | 10 / 17 / 6 / 27 |
| 39 real messages that name a medicine | | 1 / 4 / 2 / 32 | 3 / 8 / 4 / 24 |
| Sentences with an added "not", caught | 16 of 61 | 50 of 60 | 51 of 61 |

\* The extra answer is a good one: the metronidazole label says not to drink alcohol with it.

What the last column shows, honestly: with drug labels MedCite answers about twice as many medicine questions, but most of
those answers are only partly right, and on the 60 general messages two more answers were wrong. A 3B model often misses the exact
thing the person asked, which is why version 0.4 changed the model.

![A question about metformin, answered from a US drug label that is named above the answer](docs/medicine.png)

## How it works

```mermaid
flowchart LR
  Q[Question] --> S{Longer than<br>25 words?}
  S -- yes --> W[Qwen shortens it<br>to one question]
  S -- no --> K
  W --> K[Search three ways:<br>keywords, meaning,<br>names of conditions<br>and medicines]
  K --> D{Asks for a dose<br>of a medicine?}
  D -- yes --> N[Fixed reply:<br>ask a pharmacist]
  D -- no --> F[Merge the rankings]
  F --> G{Close enough<br>to the question?}
  G -- no --> R[Refuse]
  G -- yes --> L[Qwen3.5 4B writes<br>a short answer]
  L -- NO_ANSWER --> R
  L --> C{Does a page support<br>each sentence?}
  C -- none --> R
  C -- yes --> A[Answer with citations]
```

| Part | File |
| --- | --- |
| Read the pages and cut them into chunks | `medcite/corpus.py` |
| Turn FDA drug labels into medicine pages | `scripts/build_medicines.py` |
| Embeddings on ONNX Runtime, no PyTorch | `medcite/embed.py` |
| One SQLite file with text, keyword index and vectors | `medcite/store.py` |
| Shorten a long message | `medcite/rewrite.py` |
| Hybrid search | `medcite/retrieve.py` |
| Sentence checks | `medcite/verify.py`, `medcite/entail.py` |
| The pipeline from question to answer | `medcite/answer.py` |
| FastAPI service | `medcite/api.py` |
| React page | `web/src/App.jsx` |

The reasons behind the main choices are in [docs/design.md](docs/design.md).

## Run it

You need [Ollama](https://ollama.com) for the language model.

```bash
git clone https://github.com/hardikchauhan21/medcite.git
cd medcite
ollama pull qwen3.5:4b
```

**With Docker**

```bash
docker compose up --build
```

**Without Docker** (needs [uv](https://docs.astral.sh/uv/) and Node 22)

```bash
uv sync --extra dev
uv run python -m medcite ingest
(cd web && npm ci && npm run build)
uv run uvicorn medcite.api:app
```

Next time, `./start.sh` is enough. Open http://localhost:8000. The API documentation is at http://localhost:8000/docs.

The first start downloads the pages and two small models (80 MB and 96 MB), then builds the index. That took about 25
minutes on a 4-core cloud machine. Later starts take seconds, and a rebuild only embeds text that changed.

Any OpenAI-compatible model server works. Set `MEDCITE_LLM_URL`, `MEDCITE_LLM_MODEL` and
`MEDCITE_LLM_API_KEY`. If the server does not know the setting `reasoning_effort`, set `MEDCITE_LLM_REASONING=`
(empty).

## API

```bash
curl -s localhost:8000/api/ask -H 'Content-Type: application/json' \
  -d '{"question": "How is rabies prevented after an animal bite?"}'
```

| Endpoint | Purpose |
| --- | --- |
| `POST /api/ask` | Answer with sentences, citations, passages, removed sentences and timings |
| `GET /api/search?q=...&mode=hybrid` | Search only (`keyword`, `vector` or `hybrid`) |
| `GET /api/health` | Status and index size |

If the language model is down, `/api/ask` still returns the passages it found, with status
`llm_unavailable`. Question text is never written to the logs.

## Tests and evaluation

```bash
uv run pytest                              # tiny corpus and fake models, runs in seconds
uv run python eval/run_retrieval.py        # search quality
uv run python eval/run_answers.py test     # full pipeline (also dev, liveqa, real_test, model_test)
uv run python eval/run_checker.py test     # feeds the checker sentences that are wrong on purpose
```

## Limits

- General information only. It does not give medical advice.
- The pages were collected before 2019, so newer topics such as COVID-19 are missing and some advice
  may be out of date.
- The answers are not reliable enough for real patients. On 100 real messages, 3 of the 43 answers were wrong and 19 were only
  partly right. It refuses more than half of real messages.
- Each medicine has one label per form, from one US maker. Other makers use different inactive ingredients.
- It never gives doses.
- It can still use a page that does not fit the person. Asked about a child who took clonidine, it answered about
  pregnancy.
- English only.

## Data and licences

The pages come from [MedQuAD](https://github.com/abachaa/MedQuAD) (CC BY 4.0) by Asma Ben Abacha and
Dina Demner-Fushman, "A Question-Entailment Approach to Question Answering", BMC Bioinformatics, 2019.
The graded questions come from the
[TREC 2017 LiveQA medical task](https://github.com/abachaa/LiveQA_MedicalTask_TREC2017). That dataset has no licence that allows
sharing, so its questions are not in this repository, only the scores. `eval/build_liveqa.py` rebuilds the file from
the original. The real messages in `eval/real_*.jsonl` and
`eval/medicine_*.jsonl`, `eval/model_test.jsonl`, `eval/final_test.jsonl` and `eval/fresh_test.jsonl` are a sample of
[MeQSum](https://github.com/abachaa/MeQSum) (CC BY 4.0) by Asma Ben Abacha and Dina Demner-Fushman, "On the
Summarization of Consumer Health Questions", ACL 2019, with page-title patterns added to the `real_*` files. The entailment model is
[nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) (Apache 2.0). The medicine
pages come from the drug labels that the US Food and Drug Administration publishes through
[openFDA](https://open.fda.gov/data/downloads/) (public domain, CC0), as of July 2026. The FDA does not endorse this
project. No patient records are used. The code is under the MIT licence. The question files
from MeQSum keep their own licence, CC BY 4.0.

## Credits

Built by [Hardik Chauhan](https://github.com/hardikchauhan21) with help from Claude, an AI assistant by Anthropic.
