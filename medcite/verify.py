"""Check every generated sentence against the passages, and fix or drop what fails.

The LLM is asked to cite, but asking is not proof, and small models often cite once at the
end or give the wrong number. So the code decides. A passage supports a sentence only if:
  1. every number in the sentence appears in the passage (doses, ages and rates matter most),
  2. the sentence is close in meaning to some sentence of the passage, and
  3. the page does not say the opposite. Embeddings barely notice the word "not", so a small
     entailment model reads the sentence next to its two closest page sentences, and
  4. when the match in rule 2 is only fair, that model also has to find the claim on the page.
     Sharing a topic is not support: "zinc is safe with X" sits close to any text on zinc.
A sentence that fails rule 2 or 4 gets one more chance: two neighbouring page sentences may make
the claim together. The model's citation is kept if that passage supports the sentence. If not, the best passage
that does is cited instead. If none does, the sentence is dropped.
"""

import re
from dataclasses import dataclass
from itertools import pairwise

from .corpus import split_sentences
from .retrieve import Passage

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# "The passages do not mention a cure" is about the search, not about health.
_ABOUT_PASSAGES = re.compile(r"\b(?:passages?|provided (?:text|information))\b", re.IGNORECASE)
_NEGATION = re.compile(r"\b(?:not|no|never|without|avoid|cannot|nor)\b|n't\b", re.IGNORECASE)
# "It appears that you are in a trial" or "You are taking X" is a guess about the person, not a fact from a page.
_ABOUT_PERSON = re.compile(
    r"\bit (?:appears|seems|sounds|looks)\b.{0,12}\byou\b|\byou (?:appear|seem|are taking)\b",
    re.IGNORECASE,
)
_CONNECTIVE = re.compile(
    r"^(?:however|additionally|also|therefore|furthermore|moreover|in addition|as a result),?\s+(\w)",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")

CLOSEST = 2  # page sentences checked for a contradiction
CONTRADICTS = 0.9  # chosen on the answers to eval/dev.jsonl
ENTAILS = 0.5
CLEAR_MATCH = 0.75  # at or above this similarity, rule 4 is skipped
COPIED = 1.0
# "Is not gluten-free" sits close to any text on the same tablet. For someone with an allergy or a
# food rule that is not good enough, so the page has to use the word, as it has to have the number.
_MUST_APPEAR = re.compile(
    r"\b(gluten|wheat|dairy|milk|lactose|egg|soy|peanut|nut|fish|shellfish|pork|gelatin|animal|vegan|"
    r"vegetarian|halal|kosher|alcohol|latex|sulfite|dye)",
    re.IGNORECASE,
)

# Doses never reach the user, even when a page has them. "7.5 mg a day" was once taken from a page
# about another medicine, and nothing in the sentence showed it.
_AMOUNT = (
    r"\d[\d,.]*\s*(?:mg|mcg|milligrams?|micrograms?|tablets?|capsules?|pills?|puffs?|units?)\b"
)
_DOSE = re.compile(
    rf"{_AMOUNT}(?!\s*(?:/|per)\s*d?L)[^.]*\b(?:daily|day|every|dose|once|twice|times)\b|"
    rf"\b(?:daily|dose|dosage|exceed|take|taking|taken)\b[^.]*{_AMOUNT}",
    re.IGNORECASE,
)
_FOOD = re.compile(r"\b(?:sodium|salt|cholesterol|caffeine|diet|foods?)\b", re.IGNORECASE)

_YES_NO = re.compile(r"^(?:yes|no),\s+(\w)", re.IGNORECASE)

ORPHAN = "part of a list whose introduction was removed"
ABOUT_PERSON = "a guess about the person"
GIVES_DOSE = "gives a dose"
WORD_MISSING = "names a medicine or ingredient that the passage does not"
NOT_SUPPORTED = "not supported by the passages"
ONLY_TOPIC = "on the same topic, but the passages do not say it"
RESCUABLE = (NOT_SUPPORTED, ONLY_TOPIC)
WIDER = 8  # page sentences that may back a claim, besides each whole passage
PAIR_BACKED = 0.3  # stricter, because this can save a sentence that failed rule 2
BACKED = 0.1  # low on purpose: the model rarely sees a paraphrase as certain


@dataclass(frozen=True)
class CheckedSentence:
    text: str
    citations: list[int]
    support: float
    recited: bool  # True when the code had to supply or correct the citation
    problem: str | None  # None means the sentence passed


def parse_citations(sentence: str) -> tuple[str, list[int]]:
    sentence = re.sub(
        r"(?i)\baccording to passage (\[[\d, ]+\]),?\s*(\w)",
        lambda m: f"{m[1]} {m[2].upper()}",
        sentence,
    )
    sentence = re.sub(
        r"(?i)^(?:based on|according to) the (?:provided )?passages?,?\s*(\w)",
        lambda m: m[1].upper(),
        sentence,
    )
    found = [int(n) for group in _CITATION.findall(sentence) for n in group.split(",")]
    text = re.sub(r"\s+", " ", _CITATION.sub("", sentence))
    text = re.sub(r"[\s,]+([.;!?])", r"\1", text)  # "a [1], [2]." leaves "a,."
    return re.sub(r"\s+,", ",", text).strip(), list(dict.fromkeys(found))


def split_answer(answer: str) -> list[str]:
    """Split into sentences, keeping a citation written after the full stop with its sentence."""
    answer = re.sub(r"([.!?])\s*((?:\[[\d,\s]+\][\s,]*)+)[.!?]?", r" \2\1 ", answer)
    parts: list[str] = []
    for line in answer.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()
        parts += split_sentences(line)
    return parts


def evidence_units(text: str) -> list[str]:
    """Sentences, plus each item of a " - " list, which would otherwise be one long blur."""
    units = []
    for sentence in split_sentences(text):
        items = [item for item in re.split(r"\s+-\s+", sentence) if item.strip()]
        units += [sentence, *items] if len(items) > 1 else [sentence]
    return units


def is_item(text: str) -> bool:
    """A list item, such as "feeling tired," and not a full sentence."""
    return not text.endswith((".", "!", "?")) or len(text.split()) < 4


# "However, it is caused by calcium phosphate, not uric acid" on the page about gout is about
# pseudogout, which only the sentence before it says.
_POINTS_BACK = re.compile(
    r"(?:(?:however|but|instead|unlike this|in contrast),? )?(?:it|this|these|they|that|those)\b|"
    r"(?:however|but|instead|in contrast)\b",
    re.IGNORECASE,
)


def about_passages(text: str) -> bool:
    return bool(_ABOUT_PASSAGES.search(text))


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def contradicted(text: str, closest: list[str], entailment) -> bool:
    """The page says the opposite, and no other close page sentence backs the answer."""
    verdicts = entailment.judge([(unit, text) for unit in closest])
    return verdicts[:, 0].max() >= CONTRADICTS and verdicts[:, 1].max() < ENTAILS


def plain(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def copied_list(text: str, units: list[str]) -> bool:
    """A long list, such as ingredients, whose items all come from one page sentence.

    The entailment model reads a shortened list as a contradiction. So a list is accepted without
    it, but only when the answer and the page sentence agree on having a "not" or having none.
    """
    items = [plain(item) for item in re.split(r"[,;:]|\band\b", text)]
    items = [item for item in items if item][1:]  # the first piece holds the introduction
    return len(items) >= 4 and any(
        bool(_NEGATION.search(text)) == bool(_NEGATION.search(unit))
        and all(f" {item} " in f" {plain(unit)} " for item in items)
        for unit in units
    )


def backed(text: str, closest: list[str], passages: list[Passage], entailment) -> bool:
    pages = closest + [p.text for p in passages]
    return entailment.judge([(page, text) for page in pages])[:, 1].max() >= BACKED


def backed_by_pair(text: str, passages: list[Passage], embedder, entailment) -> int | None:
    """The passage where two neighbouring sentences make the claim together, if there is one.

    Pages say "A series of shots can prevent rabies. You need to get them right away." An answer
    that joins the two facts is close to neither sentence alone.
    """
    pairs = [
        (i, f"{p.title}: {a} {b}")
        for i, p in enumerate(passages)
        for a, b in pairwise(split_sentences(p.text))
    ]
    if not pairs:
        return None
    vectors = embedder.encode([text] + [pair for _, pair in pairs])
    closest = (vectors[1:] @ vectors[0]).argsort()[::-1][:WIDER]
    scores = entailment.judge([(pairs[i][1], text) for i in closest])[:, 1]
    top = scores.argmax()
    return pairs[closest[top]][0] if scores[top] >= PAIR_BACKED else None


def names_match(text: str, passage: Passage, medicines: dict[str, set[int]]) -> bool:
    """Every medicine and every allergy or diet word in the sentence is also on the page.

    `medicines` maps each medicine named in the sentence to the chunks of its own labels, because a
    label may say only "Glucophage" where the answer says "metformin".
    """
    page = f"{passage.title} {passage.heading} {passage.text}".lower()
    return all(word.lower() in page for word in _MUST_APPEAR.findall(text)) and all(
        passage.chunk_id in chunks or f" {name} " in f" {plain(page)} "
        for name, chunks in medicines.items()
    )


def without_yes(text: str) -> str:
    """ "Yes, hemophilia is genetic" claims that hemophilia is genetic.

    The entailment model reads the "Yes" as a contradiction, so the checks do not see it.
    """
    return _YES_NO.sub(lambda m: m[1].upper(), text)


def gives_dose(text: str) -> bool:
    return bool(_DOSE.search(text)) and not _FOOD.search(text)


def check(
    answer: str,
    passages: list[Passage],
    embedder,
    entailment,
    min_support: float,
    medicines_in=lambda text: {},
) -> list[CheckedSentence]:
    parsed = [parse_citations(raw) for raw in split_answer(answer)]
    parsed = [(text, cited) for text, cited in parsed if re.search(r"\w", text)]
    if not parsed or not passages:
        return []

    owners: list[int] = []  # which passage each evidence sentence belongs to
    evidence: list[str] = []
    in_context: list[str] = []  # the same, but with the sentence before it if it needs one
    for index, p in enumerate(passages):
        before = ""
        for sentence in evidence_units(p.text):
            owners.append(index)
            # The title goes in front because page sentences often say "it" or "this condition".
            evidence.append(f"{p.title}: {sentence}")
            needs_it = before and _POINTS_BACK.match(sentence)
            in_context.append(f"{before} {sentence}" if needs_it else evidence[-1])
            before = sentence
    claims = [without_yes(text) for text, _ in parsed]
    vectors = embedder.encode(claims + evidence)
    scores = vectors[: len(parsed)] @ vectors[len(parsed) :].T
    passage_numbers = [numbers(f"{p.title} {p.heading} {p.text}") for p in passages]

    pages = [f" {plain(p.text)} " for p in passages]

    checked: list[CheckedSentence] = []
    for row, (text, cited) in enumerate(parsed):
        # "Side effects include:" was removed, so the items after it could belong to anything.
        previous = checked[-1] if checked else None
        orphan = bool(previous and previous.problem) and (
            previous.text.endswith(":") or (previous.problem == ORPHAN and is_item(text))
        )
        if previous is None or previous.problem:
            text = _CONNECTIVE.sub(lambda m: m[1].upper(), text)
        best = [0.0] * len(passages)
        for score, owner in zip(scores[row], owners, strict=True):
            best[owner] = max(best[owner], float(score))
        for index, page in enumerate(pages):
            # Short list items have weak embeddings, but copied word for word that is proof enough.
            if f" {plain(text)} " in page:
                best[index] = COPIED
        close = {i for i in range(len(passages)) if best[i] >= min_support}
        right_numbers = {i for i in close if numbers(text) <= passage_numbers[i]}
        medicines = medicines_in(text)
        matching = {i for i, p in enumerate(passages) if names_match(text, p, medicines)}
        supporting = right_numbers & matching
        kept = [n for n in cited if n - 1 in supporting]
        nearest = scores[row].argsort()[::-1][:WIDER]
        closest = [evidence[i] for i in nearest]
        fair = supporting and max(best[i] for i in supporting) < CLEAR_MATCH
        problem = None
        if orphan:
            problem = ORPHAN
        elif gives_dose(text):
            problem = GIVES_DOSE
        elif _ABOUT_PERSON.search(text):
            problem = ABOUT_PERSON
        elif about_passages(text):
            problem = "about the search, not about health"
        elif not supporting:
            if right_numbers:
                problem = WORD_MISSING
            else:
                problem = "number not found in the passages" if close else NOT_SUPPORTED
        elif (
            max(best) < COPIED
            and not copied_list(text, closest[:CLOSEST])
            and contradicted(
                without_yes(text), [in_context[i] for i in nearest[:CLOSEST]], entailment
            )
        ):
            problem = "the passages say the opposite"
        elif fair and not backed(without_yes(text), closest, passages, entailment):
            problem = ONLY_TOPIC

        if problem in RESCUABLE and len(text.split()) >= 4:  # not for list fragments
            source = backed_by_pair(without_yes(text), passages, embedder, entailment)
            if source in matching and numbers(text) <= passage_numbers[source]:
                cites = source + 1 in cited
                checked.append(CheckedSentence(text, [source + 1], best[source], not cites, None))
                continue

        if problem:
            checked.append(CheckedSentence(text, [], max(best), False, problem))
        elif kept:
            support = max(best[n - 1] for n in kept)
            checked.append(CheckedSentence(text, kept, support, False, None))
        else:
            top = max(supporting, key=lambda i: best[i])
            checked.append(CheckedSentence(text, [top + 1], best[top], True, None))
    return checked
