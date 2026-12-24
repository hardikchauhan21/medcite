# Design decisions

Each decision lists what was chosen, why, and what would change it.

## One SQLite file instead of a vector database

The index has 58,467 chunks. Comparing a question with every vector is one matrix multiplication, and
the whole search step takes about 25 ms on a 4-core CPU. A vector database would add a service to run
and would only return approximate matches. SQLite also provides BM25 keyword search and stores the
text and sources, so everything stays in one file that is easy to rebuild and copy.

**Change it when** there are millions of chunks, or pages must be added while people are searching.
PostgreSQL with pgvector would be the next step. Only `store.py` would need to be rewritten.

## Keyword and vector search together

Vector search matches meaning, such as "underactive thyroid" and "hypothyroidism". Keyword search
matches exact rare names. BM25 scores and cosine similarities are on different scales, so the code
merges the *positions* in the two lists (reciprocal rank fusion) and not the scores. Keyword results
count half as much as vector results. That weight was chosen on the practice questions.

## A third list: pages about the condition the person names

A treatment page for the wrong disease is worse than no page. MedQuAD lists other names for most
conditions, such as "MSA" for multiple system atrophy. `store.py` keeps a dictionary of all titles and
synonyms. When a question contains one of these names, the pages of that condition form a third ranking
in the merge. Longer names win over shorter ones, and names of up to four letters must be in capitals, so
"all" does not match ALL, a type of leukemia.

On 39 real practice questions, the share of results about the right condition rose from 64% to 73%.

A cross-encoder reranker (`ms-marco-MiniLM-L6-v2`) was tried for the same purpose. It scored slightly
worse than the plain merge on the practice questions and added about a second, so it was left out. It was
trained on general web searches, which may be why.

## Medicine labels are searched only when a medicine is named

Many real questions are about medicines, which the NIH pages barely cover. The US drug regulator (FDA) publishes
every drug label as public domain data. `scripts/build_medicines.py` turns about 82,000 labels into 1,876 short
pages, with headings such as "What are the side effects of ...?". The result is a 4 MB file in the repository, so
nobody has to download the 1.8 GB of labels.

- **One page per medicine and form.** A methylphenidate patch and a tablet have different side effects, storage
  and ingredients, so they are separate pages.
- **The label is chosen by a rule.** First a label with a leaflet written for patients, then one from the original
  maker, then the newest.
- **Only the labels of a medicine that the question names.** Labels mention hundreds of diseases, so they can
  crowd out the NIH pages. Each named medicine adds one more ranking, made of its own label only. A question about
  two medicines therefore finds both, and a question that names none gives exactly the same results as before.
- **Labels count 1.5 in the merge.** With 2.5, labels filled all five places, and a question about aspirin and
  ringing in the ears lost the NIH page on hearing. With 1.0, a label was almost never first.
- **Names from other countries.** US labels say acetaminophen. People in India and the UK say paracetamol, so a
  short list adds the international names.

The first version searched all labels as soon as one medicine was named. On a practice question about Tecfidera, a
medicine for multiple sclerosis, it listed side effects of Tecentriq, a cancer medicine. Every sentence
had a correct source, so the checks passed. The rule about named medicines fixes the cause in the search.

The weakness of one label per medicine is that makers use different inactive ingredients. The ingredient list
therefore names its product and maker, and every answer from a label comes with a warning to check the pack.

## No doses

The right dose depends on age, weight, kidneys and other medicines, and a small model can mix up two numbers. So
dose sentences are removed when the pages are built, and a question that asks for a dose of a known medicine gets a
fixed reply before the model is called: ask a doctor or pharmacist, or read the leaflet. A rule is easier to test
than an instruction in a prompt.

Sentences with a dose are removed from answers as well. This was added after a practice question about meloxicam. The 3B
model answered "7.5 mg a day or less", a number from a page about bromocriptine for prolactinoma. The page did
support the sentence, and 7.5 mg happens to be a real meloxicam strength, so only a rule against all doses catches it.

## Long messages become one short question

People write several sentences of background. If a message has more than 25 words, the language model first
turns it into one question. Both versions are searched, and the original counts half, so a detail lost in
the shortening can still find its page. The web page shows the short question, because the user should see
what was really answered. If the model returns something that is not a short question, the original is used.

This costs one more model call, about 4 seconds on the test machine. Short questions skip it.

It sometimes drops the second half of a two-part message. Keeping both halves was tried for version 0.5 and left out: the
questions became so exact that the model found no page good enough. "What happens if periodontitis is not treated"
got an answer, "for 7 months" did not.

## A refusal the prompt could not fix

The search knows that decubitus ulcers are pressure sores and finds the right page, but the language model sometimes refuses because
the names differ. Writing "also called decubitus ulcers" next to the title was tried on saved questions. It turned no
refusal into an answer and lost one answer that was there before, so it was left out.

## Chunks of 150 words, cut at sentence ends

The embedding model reads at most 256 tokens, and anything longer is silently ignored. A chunk of 150
words plus the page title and heading usually fits. The title and heading are embedded with each
chunk because many paragraphs say only "this condition". Search returns the best chunk from each
section, so one long page cannot fill all five places.

## Checks in code instead of trust in the prompt

The prompt asks for citations, but a small model often forgets one or gives the wrong number. For each
sentence, `verify.py` looks for a passage where:

1. every number in the sentence also appears, and
2. some sentence is close in meaning, with cosine similarity of at least 0.5.

Embeddings know the topic but not the claim, so a small entailment model (DeBERTa v3 xsmall, 87 MB) adds two
more rules. It reads a page sentence and an answer sentence together and says whether the first supports,
contradicts or says nothing about the second. A "Yes," or "No," at the start of the answer is left out of the comparison: it
belongs to the question, which the checker does not see, and it made the model call true sentences false.

A page sentence that opens with "it" or "however" is read together with the sentence before it. The page about gout says
"Pseudogout is sometimes confused with gout. However, it is caused by calcium phosphate, not uric acid." Alone, the second sentence
seemed to say that gout is not caused by uric acid.

3. The two closest page sentences must not contradict the answer. This catches an added "not".
4. If the best similarity is below 0.75, the model must also find some support for the claim in the passages.
   Otherwise the sentence is only on the same topic.

A sentence that fails rule 2 or 4 gets one more chance. Pages often spread a fact over two sentences: "A series of
shots can prevent rabies. You need to get them right away." So the entailment model also reads neighbouring
sentences as pairs.

If the cited passage passes, the citation stays. If another passage passes, the citation is corrected.
If none passes, the sentence is removed. Sentences about the passages themselves are removed too.

A long list, such as the ingredients of a tablet, skips rule 3 if every item is copied from one page sentence and
both have a "not" or neither has. The entailment model read a shortened list as a contradiction.

If the introduction of a list is removed, its items are removed too. "Side effects include:" can fail a check while
"tiredness" passes, and a list without its first line could belong to anything.

When the model writes that the passages do not say something, that sentence is removed, but the person sees "The
pages do not answer every part of your question". Hiding the gap could look like a "no".

Rule 4 is strict on purpose and also removes some true sentences. In a health tool, a shorter answer is
better than an invented one. A large language model as the judge could be more exact, but it would at least
double the waiting time.

## Three chances to refuse

1. **Before the model:** if the best passage has a similarity below 0.45, stop. This catches
   off-topic questions. A question that names a known condition always passes.
2. **The model:** it replies `NO_ANSWER` when the passages do not answer, or when the person only
   wants to know what they have or what their own test result means.
3. **After the model:** if no sentence passes the checks, refuse.

A refusal still shows something useful. If the question names a condition, the app quotes the first three
sentences of the page about it and links to it. They are copied from the page, not written by the model, so there is
nothing in them to check. The page may still not be what the person needs, so the answer keeps saying that it was not found.

The first threshold is set low on purpose. Among the practice questions, the lowest score with a real
answer was 0.56. The gap leaves room for questions that are worded unusually.

## A small local model, chosen by reading its answers

Qwen3.5 4B runs on a laptop with 8 GB of memory, costs nothing per question, and keeps health questions on the machine.
Four models were compared on the same practice questions with everything else unchanged. Llama 3.1 8B, twice the size,
answered more questions, but a third of those answers were wrong. Size mattered less than how well a model
admits that the pages do not have the answer. The table is in [evaluation.md](evaluation.md).

Qwen can think before it answers, which takes minutes on a laptop. `MEDCITE_LLM_REASONING=none` turns that off. The client
uses the OpenAI-compatible format, so another model needs only new settings.

## Rebuilding the index is quick

Computing the embeddings is the slow part, up to hours on a laptop that goes to sleep. A rebuild now keeps
the vector of every chunk whose text did not change. Adding the synonyms took 5 seconds instead of a full run.

## Privacy

Health questions are sensitive, so the logs record the path, status and time but not the question.
Uvicorn's own access log prints full URLs, which would include the text of `/api/search?q=...`, so it
is turned off, and a test checks that.
