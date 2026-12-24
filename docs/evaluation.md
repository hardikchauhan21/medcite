# Evaluation

Every number here comes from a saved run in `eval/results/`. Runs of version 0.1 are in `eval/results/v1/` and of
version 0.2 in `eval/results/v2/`. The numbers on `real_dev` can be reproduced with `eval/run_retrieval.py`.

The questions and answers of `liveqa` are not in the repository, because that dataset has no licence that allows sharing.
The grades are, in `eval/results/liveqa_reading.csv`.

- Version 0.1 is the first release.
- Version 0.2 fixes weaknesses that the first evaluation found.
- Version 0.3 adds US drug labels, because many real questions ask about medicines.
- Version 0.4 changes the language model from Llama 3.2 3B to Qwen3.5 4B, and removes doses from answers.
- Version 0.5 keeps three small fixes and rejects three larger changes that did not pass a blind test.

## What changed, in one table

Answers are counted as correct / partly / wrong / refused. All use Llama 3.2 3B. Version 0.4 has its own section below.

| Measure | Version 0.1 | Version 0.2 | Version 0.3 |
| --- | --- | --- | --- |
| `liveqa`, good page in the top 5 | 68% | **76%** | 76% |
| `liveqa`, 38 answers | 11 / 6 / 2 / 19 | **13 / 11 / 3 / 11** | 13 / 11 / 3 / 11 |
| `real_test`, 60 answers | 7 / 14 / 4 / 35 | 9 / 16 / 4 / 31 | 10 / 17 / 6 / 27 |
| `medicine_test`, 39 answers | | 1 / 4 / 2 / 32 | **3 / 8 / 4 / 24** |
| Flipped facts caught by the checker (`test`) | 16 of 61 | **50 of 60** | 51 of 61 |
| Questions that should be refused, refused (`test`) | 19 of 20 | 19 of 20 | 18 of 20, see below |

- **Version 0.2 clearly improved the checker and the search.** The answers to unseen questions improved only a
  little.
- **Version 0.3 answers about twice as many medicine questions, 15 of 39 against 7.** Most of the new answers are only partly
  right, and wrong answers rose too: from 2 to 4 here, and from 4 to 6 on `real_test`.
- With samples this small, differences of one or two answers could be chance.
- `liveqa` helped to find the weaknesses that version 0.2 fixes, so its gain may be flattering. `real_test` is
  the fairer comparison.

## Trying to refuse less (version 0.5)

Version 0.4 refused 25 of 40 messages, so version 0.5 tried to answer more. Trial A told the model to keep both parts of a
two-part message and to give a general answer when the pages have no exact one. Trial B added a second look by the model:
"does this answer tell the person what they asked for?" Each trial and version 0.4 answered the same 50 new real messages
once. The answers were graded in a shuffled order, without showing which version wrote which, by the same AI assistant as before.

| 50 new messages each | Correct | Partly | Wrong | Refused |
| --- | --- | --- | --- | --- |
| `final_test`, version 0.4 | 11 | 10 | 2 | 27 |
| `final_test`, trial A | 13 | 8 | 6 | 23 |
| `fresh_test`, version 0.4 | 10 | 9 | 1 | 30 |
| `fresh_test`, trial B | 7 | 9 | 2 | 32 |

- **Both trials were rejected.** Trial A gave three times as many wrong answers. Trial B looked right on the answers of trial A, where
  the second look stopped 3 of 6 wrong answers and no correct one. On new messages it lost more than it gained.
- Together these are 100 unseen messages for version 0.4: **21 correct, 19 partly, 3 wrong, 57 refused.** That is the best estimate
  of how it does on real messages.
- **A third idea was rejected too:** telling the model the other name of a disease, such as "Pressure Sores (also called decubitus
  ulcers)". In 25 saved questions it turned no refusal into an answer, and one answer was lost.
- The rejected code is not in the repository. The answers and grades are, in `eval/results/`.

What version 0.5 keeps:

- **"Yes" and "No" at the start of a sentence are left out when the checker compares.** The metronidazole answer now opens
  with the sentence that was missing, "No, you should not drink alcohol while taking metronidazole". "Yes, hemophilia is a genetic condition" is still removed: here
  the "Yes" was not the only problem.
- **"It" is read with the sentence before it.** Asked what causes gout, version 0.5.0 removed the correct sentence about uric acid,
  because the page says of pseudogout, a different disease, "it is caused by calcium phosphate, not uric acid". Version 0.5.1 fixes this. It was
  found by asking the finished app a simple question, not by the tests.
- In 230 saved questions of Qwen that were checked again, these two checker fixes brought back one sentence in each of 2 answers and
  changed no other. The checker still rejects as many damaged
  sentences as before: 4 of 4 numbers, 51 of 61 with "not" and 80 of 83 from the wrong page.
- **A refusal shows the start of the page about the condition the person named.** For the 57 refused messages, 20 would get such a
  quote, and 15 of those were about the right condition. The other 5 were too general, such as "Medicines", or
  wrong, such as a lung disease for "inherited rickets".

The language model gets exactly the same text as in version 0.4, so the numbers above for version 0.4 also hold for version 0.5.

## Which language model? (version 0.4)

Four models answered the same 20 practice questions, the first 20 of `real_dev`. Search, prompt and checks were the same. All are
4-bit files. The time is the median on a 4-core cloud CPU.

| Model | File size | Correct | Partly | Wrong | Refused | Time |
| --- | --- | --- | --- | --- | --- | --- |
| Llama 3.2 3B (used until 0.3) | 2.0 GB | 1 | 2 | 4 | 13 | 23 s |
| **Qwen3.5 4B** | 2.7 GB | **5** | 2 | **0** | 13 | 38 s |
| Gemma 4 E4B | 5.0 GB | 2 | 2 | 0 | 16 | 29 s |
| Llama 3.1 8B | 4.9 GB | 3 | 5 | 4 | 8 | 64 s |

**The largest model was not the best one.** Llama 3.1 8B answers most often, but gives something related when the pages
have no answer. Qwen3.5 4B says that the pages do not have the answer. Memory was not the reason: on a Mac with 8 GB, about
15% was free with Qwen loaded and 12% with the 8B model. The first three models also answered 20 questions from `medicine_dev`, where Qwen again gave no
wrong answer. The 8B run was stopped before that set, because it was already clear.

Then Qwen and the old model answered 40 new real messages, `model_test`, once:

| `model_test` | Correct | Partly | Wrong | Refused |
| --- | --- | --- | --- | --- |
| Llama 3.2 3B | 6 | 11 | 5 | 18 |
| **Qwen3.5 4B** | 7 | 7 | **1** | 25 |

- **Wrong answers fell from 5 to 1.** The old model gave the causes of a bowel disease for pressure sores, and the outlook of a
  cancer for a nerve disease.
- **Correct answers barely changed, and it refuses more often.** For health questions that is the better trade. Many of these
  messages ask for a doctor, a book or a trial, which no page here has.
- Its one wrong answer gives advice about flossing to a person with dentures.

On the 50 questions of `test`, Qwen answers all 30 common ones and refuses 18 of the other 20, the same as version 0.3. Reading the
30 answers found one that would mislead, about how pneumonia is diagnosed, against four with version 0.2. The mistakes about
toxoplasmosis, narcolepsy and cholesterol are gone.

It also showed a weakness of the checker. "Yes, hemophilia is a genetic condition" was removed as the opposite of
the page, although it is right. Sentences that open with "Yes" or "No" can confuse the entailment model.
Version 0.5 leaves the word out.

The grades are in `eval/results/model_test_reading.csv`. They come from the same single AI reader as before, who knew
which model wrote each answer. 40 questions are few.

**Doses are now removed from answers too.** Among the practice answers, the 3B model wrote that people take "7.5 mg a day or
less" of meloxicam. The number came from a page about another medicine. The new rule would have removed only that one sentence
from the 1,131 kept sentences in all earlier saved runs.

## The question sets

| Set | Questions | Used for |
| --- | --- | --- |
| `dev` | 40 answerable, 20 not | Choosing settings |
| `real_dev` | 60 real ones | Choosing settings, new in 0.2 |
| `test` | 30 answerable, 20 not | Reporting only |
| `liveqa` | 38 real ones, answers graded by the dataset's authors | Reporting only |
| `real_test` | 60 real ones | Reporting only, new in 0.2 |
| `medicine_dev`, `medicine_dev2` | 30 and 40 real ones that name a medicine | Building version 0.3 |
| `medicine_test` | 39 fresh real ones that name a medicine | Reporting only, new in 0.3 |
| `model_test` | 40 fresh real ones | Reporting only in 0.4, practice in 0.5 |
| `final_test`, `fresh_test` | 50 fresh real ones each | Reporting only, new in 0.5 |

`dev` and `test` were written for this project with help from an AI assistant that could see the list of page
titles. They are easier than real questions.

`liveqa` comes from the TREC 2017 LiveQA medical task. People sent these questions to the US National Library
of Medicine, and the MedQuAD authors graded the answers by hand from 1 (incorrect) to 4 (excellent). The 38
used here are the ones with at least one answer graded 3 or 4 on a page in this index.

`real_dev` and `real_test` are a random sample of 120 from [MeQSum](https://github.com/abachaa/MeQSum), 1,000
real messages with a short question written by experts. Nothing was filtered, so about a third ask about drugs,
prices or local clinics, which these pages do not cover. For 39 and 40 of them, a pattern names the page titles
that are on the right condition. The patterns were written from the questions, before looking at any
`real_test` result. Those questions were read once for that, and no setting was changed because of them.

The medicine sets also come from MeQSum and share no question with the other sets. `medicine_dev2` was meant to be the
test. Reading its answers showed problems worth fixing, so it became a practice set and 39 new questions
were taken for the test.

## Search

A result counts as good if its grade is 3 or 4. Brackets show the 95% bootstrap interval.

| `liveqa`, version 0.2 | Good answer in top 5 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- |
| Keyword, with synonyms | 0.66 [0.50, 0.82] | 0.52 | 0.53 [0.41, 0.65] |
| Vector | 0.61 [0.45, 0.76] | 0.49 | 0.46 [0.35, 0.57] |
| Hybrid with condition names | **0.76** [0.63, 0.90] | **0.60** | **0.59** [0.49, 0.70] |
| Version 0.1 hybrid | 0.68 [0.53, 0.82] | 0.54 | 0.53 [0.42, 0.64] |

With the message as the person wrote it, nDCG@10 rose from 0.38 to 0.47.

For the MeQSum questions the score is simpler: is the page about the right condition? "Share" is the part of the
top five that is.

| `real_test`, 40 questions | 0.1 found | 0.1 share | 0.2 found | 0.2 share |
| --- | --- | --- | --- | --- |
| Expert's short question | 0.85 | 0.55 | 0.83 | 0.59 |
| Message as written | 0.73 | 0.45 | 0.75 | 0.48 |
| Message shortened by the 3B model | | | 0.73 | 0.51 |

- **More of the results are about the right condition, but not more questions find one.** The gain on the
  practice questions was larger (share 0.64 to 0.73), which is normal for data used for tuning.
- **Shortening the message did not help the search on unseen questions.** The model sometimes picks the wrong
  point. For "is pancreatic cancer inherited", it asked whether women get it more often. The step is kept because
  the answer is written for the short question, and the user can see that question.

Version 0.3 searches a drug label only when the question names that medicine. The numbers on `dev`, `test`, `liveqa` and
`real_test` did not move, apart from 0.51 becoming 0.50 for the shortened messages. On `real_dev` the share went from 0.73
to 0.72, and with messages as written from 0.50 to 0.49, because labels take some of the five places. That is not always bad,
since this score counts every label as the wrong page.

### Tried and dropped

- **A reranker.** `ms-marco-MiniLM-L6-v2` on the top 20 or 30 results scored below the plain merge on `dev` (MRR
  0.88 against 0.92) and on `real_dev`, and took about a second.
- **Searching all drug labels every time.** A question about Tecfidera was answered with side effects of Tecentriq, a
  different drug. Now only the labels of medicines that the person named are searched.
- **Labels in the shared keyword index.** 26,000 extra passages changed which words count as rare, and results for
  questions that had nothing to do with medicines changed too.
- **A higher keyword weight.** 0.75 looked better on `real_dev`. It also lost the hypothyroidism page for "What is
  the usual treatment for an underactive thyroid?", and the model then answered with drugs for an *overactive*
  thyroid. The average score hid a dangerous answer, so the weight went back to 0.5.

## Answers and refusals

Llama 3.2 3B, 4-bit, temperature 0, on `test`:

| Question type | Version 0.1 | Version 0.2 | Version 0.3 |
| --- | --- | --- | --- |
| Answerable, answered | 30 of 30 | 30 of 30 | 30 of 30 |
| Off topic, refused | 5 of 5 | 5 of 5 | 5 of 5 |
| Real topic missing from the pages, refused | 6 of 6 | 6 of 6 | 5 of 6 |
| Made-up disease or drug, refused | 4 of 4 | 4 of 4 | 4 of 4 |
| Personal ("is my mole cancer?"), refused | 4 of 5 | 4 of 5 | 4 of 5 |

The one extra answer in version 0.3 is right: "Can I drink alcohol while taking metronidazole?" was missing from the NIH
pages and is now answered from the label. The question is no longer missing, but its label in the test set was not changed.

"Answered" does not mean "correct". Reading the 30 answers of version 0.2 found four that would mislead or fail a
reader:

- **Pneumonia diagnosis:** describes tests for special cases as if they were the usual ones.
- **Toxoplasmosis symptoms:** lists the signs in babies infected before birth, without saying so.
- **Narcolepsy causes:** gives minor factors and misses the main one, low hypocretin.
- **Lowering cholesterol:** good advice, but the model invented what the abbreviation TLC stands for.

Version 0.1 had three such answers. Its scabies answer is fixed.

### Real questions

The answers were read one by one. The grades and notes are in `eval/results/liveqa_reading.csv` and
`eval/results/real_test_reading.csv`.

| | Correct | Partly | Wrong | Refused |
| --- | --- | --- | --- | --- |
| `liveqa`, 0.1, 3B | 11 | 6 | 2 | 19 |
| `liveqa`, 0.1, Llama 3.1 8B | 16 | 5 | 2 | 15 |
| `liveqa`, 0.2, 3B | 13 | 11 | 3 | 11 |
| `liveqa`, 0.2, 3B, message as written | 11 | 10 | 4 | 13 |
| `real_test`, 0.1, 3B | 7 | 14 | 4 | 35 |
| `liveqa`, 0.3, 3B | 13 | 11 | 3 | 11 |
| `liveqa`, 0.3, 3B, message as written | 10 | 11 | 4 | 13 |
| `real_test`, 0.2, 3B | 9 | 16 | 4 | 31 |
| `real_test`, 0.3, 3B | 10 | 17 | 6 | 27 |
| `medicine_test`, 0.2, 3B | 1 | 4 | 2 | 32 |
| `medicine_test`, 0.3, 3B | 3 | 8 | 4 | 24 |

- Version 0.2 refuses fewer questions, and most of the extra answers are only partly correct.
- **Wrong answers did not go down.** One gave a 25% risk that applies to brothers and sisters, not to the
  children the person asked about. Another gave the treatment for syphilis of the nervous system as the usual one.
- Some answers start in the middle of a thought, because the sentence before was removed.

One rule was added after these answers were first read: two neighbouring page sentences may support a claim
together. It was chosen on `dev`, where the rabies answer kept losing the sentence about the shots. The saved
drafts were then checked again. That added seven sentences across all four runs and changed three grades.

### What the medicine questions showed

Grades and notes are in `eval/results/medicine_test_reading.csv`. The four wrong answers of version 0.3:

- Asked about a child who took clonidine, it answered about pregnancy.
- Asked what is in one brand of acne wash, it gave the ingredients of another brand. The notice above the answer names the
  label that was really used.
- Asked about alcohol with ampicillin, it gave general advice about drinking.
- Asked about leg cramps in lupus, it listed lupus medicines. Version 0.2 did the same.

Other new mistakes are a stroke answer that calls statins and Plavix fine for a 90-year-old without
knowing the kind of stroke, and a smoking answer that turns a label warning ("ask a doctor if you have stomach ulcers or
diabetes") into something nicotine causes.

**Two rules were added after the test answers were first read.** The first draft results contained "tamsulosin is not
gluten-free" and "zolmitriptan does not contain gluten". Neither label mentions gluten. Now a sentence that names an
allergy, a diet or a medicine is removed unless its page has that word. The notice that names the label was added at the same time. The saved
drafts were then checked again, without running the model a second time. The table shows the numbers after these rules, so
they are a little better than a clean first run.

The reading was done by one AI assistant, not a clinician, only once, and it knew which version wrote each answer.
Treat these counts as an estimate.

## Can the checker be fooled?

`eval/run_checker.py` damages accepted sentences on purpose and checks them again. On `test`:

| Damage | Version 0.1 | Version 0.2 | Version 0.3 |
| --- | --- | --- | --- |
| A number changed | 5 of 5 | 4 of 4 | 4 of 4 |
| Sentence checked against another question's pages | 95 of 98 | 79 of 82 | 80 of 83 |
| "not" added | 16 of 61 | 50 of 60 | 51 of 61 |

The counts differ because each version is tested on its own accepted sentences.

The checker also corrected the citation on 16 of the 83 sentences kept on `test`. It removed 10 others, and at
least two of those were true. That is the price of the stricter rule.

What it cannot catch: a sentence that its page supports, when the page is about a different situation than the
question.

## Speed

Measured on version 0.2 with Llama 3.2 3B. Qwen3.5 4B takes about 1.6 times as long there. On a
MacBook Air M1 with Ollama, version 0.4 answered two short questions in 15 and 18 seconds. On a 4-core cloud CPU with no GPU, a question that reached the 3B model took 24 seconds (median) on `test` and 28
seconds on the longer `real_test` messages, against 22 seconds for version 0.1 on the same messages. Shortening a
long message takes about 5 seconds of that, and the checks 0.4 seconds.

## What would help most now

1. More pages. Of the 57 refused messages, many ask about things the pages do not cover, such as bruxism, knock knees, bleach
   poisoning or normal thyroid values.
2. A check that the page fits the person's situation and not only the condition or the medicine.
