"""Turn the FDA's public drug label files into the small medicine file that MedCite ships.

    python scripts/build_medicines.py ~/fda-labels medcite/medicines.jsonl.gz

The input folder holds the `drug-label-*.json.zip` files from https://open.fda.gov/data/downloads/
(1.8 GB, public domain, CC0). Nobody needs to run this to use MedCite. It is here so that anyone can
see how the medicine pages were made.
"""

import argparse
import gzip
import json
import re
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

MIN_OTC_LABELS = 50  # over-the-counter products are mostly soaps and sunscreens, so keep the common
MAX_WORDS = 300  # per section. Labels are long, and the main points come first.

# The same drug as a tablet and as a skin patch has different side effects and storage, so each
# form gets its own page.
FORMS = {
    "ORAL": "taken by mouth",
    "SUBLINGUAL": "under the tongue",
    "BUCCAL": "under the tongue",
    "RESPIRATORY (INHALATION)": "inhaled",
    "NASAL": "in the nose",
    "OPHTHALMIC": "for the eye",
    "AURICULAR (OTIC)": "for the ear",
    "TOPICAL": "on the skin",
    "CUTANEOUS": "on the skin",
    "TRANSDERMAL": "skin patch or gel",
    "RECTAL": "rectal",
    "VAGINAL": "vaginal",
    "SUBCUTANEOUS": "injection",
    "INTRAMUSCULAR": "injection",
    "INTRAVENOUS": "injection",
}

SALTS = re.compile(
    r"\b(hydrochloride|hydrobromide|hydroiodide|dihydrochloride|sodium|disodium|potassium|calcium|"
    r"magnesium|sulfate|bisulfate|phosphate|diphosphate|acetate|tartrate|bitartrate|succinate|"
    r"maleate|malate|fumarate|hemifumarate|citrate|mesylate|besylate|tosylate|nitrate|bromide|"
    r"chloride|hyclate|monohydrate|dihydrate|trihydrate|hemihydrate|anhydrous|unspecified form|"
    r"medoxomil|axetil|proxetil|dipropionate|propionate|furoate|valerate|xinafoate|pamoate|"
    r"decanoate|palmitate|lactate|gluconate|saccharate|aspartate|tromethamine|meglumine|"
    r"monosodium|hydrate|sesquihydrate|edisylate|besilate|esylate|dimesylate|ditosylate)\b",
    re.IGNORECASE,
)
SALT_IS_THE_NAME = frozenset(
    "aluminum ammonium barium dimethyl diroximel ferric ferrous iodide "
    "oxybate silver stannous strontium zinc".split()
)
# Everyday words that are also product names. "Can cream help a rash?" does not ask about a product.
NOT_NAMES = frozenset(
    "analgesic antacid antifungal carbonate cherry cream cvs dimethyl eczema ferric hydroxide "
    "iodide lotion moisturizer mouthwash multivitamin nasal numbing oatmeal petroleum saline "
    "serum shampoo sunscreen thyroid toner toothpaste treat water wipes".split()
)
NOT_MEDICINE = re.compile(
    r"sunscreen|antiseptic|sanitizer|anti-?perspirant|antimicrobial", re.IGNORECASE
)

PATIENT_TEXTS = ("spl_medguide", "spl_patient_package_insert", "patient_medication_information")

# Leaflets for patients are written as questions. The label file has lost the line breaks, so these
# patterns find where each answer starts.
LEAFLET_QUESTIONS = {
    "uses": r"What (?:is|are) (?!the)[^.?]{2,80}\?",
    "avoid": r"(?:Who should not|Do not) (?:take|use|receive)[^.?]{0,80}\?",
    "side_effects": r"What are (?:the )?(?:possible|most common)[^.?]{0,20} side effects[^.?]{0,80}\?",
    "storage": r"How should I store[^.?]{0,80}\?",
    "ingredients": r"What are the ingredients[^.?]{0,80}\?",
    "serious": r"What is the most important information[^.?]{0,100}\?",
    "other": r"(?:What should I|How should I|Before|General information|What else)[^.?]{3,110}\?",
}

HEADINGS = {
    "uses": "What is {} used for?",
    "serious": "What is the most important warning about {}?",
    "avoid": "Who should not use {}?",
    "side_effects": "What are the side effects of {}?",
    "how": "How does {} work?",
    "interactions": "What medicines interact with {}?",
    "pregnancy": "Can {} be used during pregnancy or breastfeeding?",
    "stopping": "Can {} be stopped suddenly?",
    "advice": "What should patients know about {}?",
    "storage": "How should {} be stored?",
    "ingredients": "What are the ingredients of {}?",
}

# Doses are left out on purpose. They depend on the person, and a small model that mixes up two
# numbers could hurt someone.
AMOUNT = (
    r"\d[\d,.]*\s*(?:to\s*\d[\d,.]*\s*)?(?:mg|mcg|g|mL|units?|tablets?|capsules?|puffs?|drops?)\b"
)
DOSE = re.compile(
    rf"{AMOUNT}[^.]*\b(?:daily|per day|every|a day|dose|once|twice|times)\b|"
    rf"\b(?:daily|dose|dosage|exceed|titrat\w+|increase|reduce|take|give)\b[^.]*{AMOUNT}",
    re.IGNORECASE,
)


def sentences(text: str) -> list[str]:
    text = re.sub(r"[•●▪◦·]", ". ", text)
    # "[see Warnings and Precautions (5.1)]" and "(see BOXED WARNING)" point nowhere here.
    text = re.sub(r"\[\s*see[^\]]*\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\(\s*see[^()]*(?:\([^()]*\)[^()]*)*\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\(\s*[\d., ]+\s*\)|\s+", " ", text)
    text = re.sub(r"(?:\s*\.){2,}|\s+\.", ".", text)
    # "...hypomania. 5.5 Discontinuation Syndrome" has the number of the next section inside.
    text = re.sub(r"(?<=[.!?:])\s+\d{1,2}(?:\.\d{1,2})+\s+(?=[A-Z])", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?:])\s+(?=[A-Z\"(])", text) if len(s) > 3]


def tidy(text: str, only: str | None = None) -> str:
    """Drop dose sentences and section numbers, and keep the first MAX_WORDS words."""
    kept, count = [], 0
    for sentence in sentences(text):
        if DOSE.search(sentence):
            continue
        # When looking for one topic, a very long "sentence" is a table that lost its lines.
        if only and (len(sentence.split()) > 80 or not re.search(only, sentence, re.IGNORECASE)):
            continue
        # "6 ADVERSE REACTIONS The following..." starts with the number and name of the section.
        sentence = re.sub(
            r"^(?:\d+(?:\.\d+)*\s+)?(?:[A-Z][A-Z/,&-]+\s+){2,}(?=[A-Z])", "", sentence
        )
        sentence = re.sub(r"^\d+(?:\.\d+)*\s+(?=[A-Z])", "", sentence)
        words = len(sentence.split())
        if count + words > MAX_WORDS:
            if not kept:
                kept.append(" ".join(sentence.split()[:MAX_WORDS]))
            break
        kept.append(sentence)
        count += words
    return " ".join(kept)


def split_leaflet(text: str) -> dict[str, str]:
    """{"side_effects": "...", ...} from the questions in a patient leaflet."""
    marks = sorted(
        (match.start(), match.end(), kind)
        for kind, pattern in LEAFLET_QUESTIONS.items()
        for match in re.finditer(pattern, text)
        # A question in quotes is a cross-reference, such as: See "What are the ingredients...?"
        if not re.search(r"[\"“”‘'][\s]*$", text[: match.start()])
    )
    parts: dict[str, str] = {}
    for n, (start, end, kind) in enumerate(marks):
        stop = next((s for s, _, _ in marks[n + 1 :] if s >= end), len(text))
        # If a leaflet asks the same question twice, keep the longer answer.
        if stop - end > len(parts.get(kind, "")):
            parts[kind] = text[end:stop]
    return parts


def first(label: dict, *fields: str) -> str:
    return next((" ".join(label[f]) for f in fields if label.get(f)), "")


# US labels use US names. People in India, the UK and elsewhere type the international ones.
OTHER_NAMES = {
    "acetaminophen": "paracetamol",
    "acyclovir": "aciclovir",
    "albuterol": "salbutamol",
    "cyclosporine": "ciclosporin",
    "epinephrine": "adrenaline",
    "furosemide": "frusemide",
    "glyburide": "glibenclamide",
    "levothyroxine": "thyroxine",
    "lidocaine": "lignocaine",
    "meperidine": "pethidine",
    "metaproterenol": "orciprenaline",
    "rifampin": "rifampicin",
}


def search_names(name: str, parts: tuple[str, ...], group: list[dict], otc: bool) -> list[str]:
    """The names people may type: the ingredients, the generic names and the brands."""
    found = {name}
    for info in (label["openfda"] for label in group):
        found |= {g.lower() for g in info.get("generic_name", [])}
        original = (info.get("application_number") or [""])[0].startswith(("NDA", "BLA"))
        if original or not otc:
            brands = {b.strip().lower() for b in info.get("brand_name", [])}
            # "Adderall XR" and "Novolin 70/30" are also called Adderall and Novolin.
            found |= brands | {re.sub(r" (?:[a-z]{1,2}|[\d/ ]+)$", "", b) for b in brands}
    if otc:
        # Shop products have names such as "Pain Relief" and "Cough Drops", which are not names
        # of a medicine. "Claritin" and "Ibuprofen tablets" are.
        found = {n for n in found if " " not in n or any(part in n for part in parts)}
    if len(parts) > 1:
        found -= set(parts)  # a mixture must not answer for one of its ingredients
    for american, other in OTHER_NAMES.items():
        found |= {n.replace(american, other) for n in found if american in n}
    return sorted(found - NOT_NAMES)


def product(label: dict) -> str:
    """Which product the label belongs to, such as "Proscar, made by Organon LLC"."""
    info = label["openfda"]
    brand, maker = (info.get(field, [""])[0] for field in ("brand_name", "manufacturer_name"))
    return f"{brand.title() if brand.isupper() else brand}, made by {maker.rstrip('.')}"


def page(label: dict, name: str) -> dict[str, str]:
    leaflet = split_leaflet(first(label, *PATIENT_TEXTS))
    everything = " ".join(
        first(label, f)
        for f in (*PATIENT_TEXTS, "warnings_and_cautions", "warnings", "drug_abuse_and_dependence")
    )
    not_for = " ".join(first(label, f) for f in ("do_not_use", "ask_doctor"))
    parts = {
        "uses": tidy(first(label, "indications_and_usage")),
        "serious": tidy(leaflet.get("serious") or first(label, "boxed_warning")),
        "avoid": tidy(leaflet.get("avoid") or first(label, "contraindications") or not_for),
        "side_effects": tidy(
            leaflet.get("side_effects")
            or first(label, "adverse_reactions")
            or " ".join(first(label, f) for f in ("stop_use", "warnings"))
        ),
        "how": tidy(first(label, "mechanism_of_action")),
        "interactions": tidy(first(label, "drug_interactions", "ask_doctor_or_pharmacist")),
        "pregnancy": tidy(first(label, "pregnancy", "pregnancy_or_breast_feeding")),
        "stopping": tidy(
            everything,
            only=r"abrupt|withdrawal (?:symptom|reaction|syndrome)|stop\w* .{0,60}(?:suddenly|without)",
        ),
        "advice": tidy(first(label, "information_for_patients", "when_using")),
        "storage": tidy(
            leaflet.get("storage", "")
            + " "
            + " ".join(
                first(label, f)
                for f in ("storage_and_handling", "how_supplied", "spl_unclassified_section")
            ),
            only=r"\bstor(?:e|ed|age)\b|refrigerat|protect from|freez|discard",
        ),
        "ingredients": tidy(
            leaflet.get("ingredients")
            or first(label, "inactive_ingredient")
            or first(label, "description"),
            only=r"inactive|ingredient|contains",
        ),
    }
    if parts["ingredients"]:
        # "Manufactured by" and the address follow the list in many leaflets.
        text = re.split(r"\b(?:Manufactured|Distributed|Marketed|Made) ", parts["ingredients"])[0]
        note = f"This list is for {product(label)}. Other makers may use other ingredients."
        parts["ingredients"] = f"{note} {text.strip()}" if len(text.split()) >= 3 else ""
    return {
        HEADINGS[kind].format(name): text for kind, text in parts.items() if len(text.split()) >= 5
    }


def ingredients(label: dict) -> tuple[str, ...]:
    names = set()
    for full in label["openfda"]["substance_name"]:
        short = re.sub(r"\s+", " ", SALTS.sub("", full)).strip(" ,").lower()
        # Without its salt, "dimethyl fumarate" or "ferric citrate" is no longer a name.
        names.add(full.lower() if not short or short in SALT_IS_THE_NAME else short)
    return tuple(sorted(names - {"water"}))


def read_labels(path: Path) -> list[dict]:
    """The human medicines in one file, without the long tables."""
    with zipfile.ZipFile(path) as archive:
        records = json.loads(archive.read(archive.namelist()[0]))["results"]
    found = []
    for label in records:
        info = label.get("openfda") or {}
        kind = (info.get("product_type") or [""])[0]
        if not info.get("substance_name") or not kind.startswith("HUMAN"):
            continue
        forms = {FORMS.get(r, "") for r in info.get("route", [])}
        if len(forms) != 1 or forms == {""} or not ingredients(label):
            continue
        kept = {k: v for k, v in label.items() if not k.endswith("_table")}
        # Insulin is sold without a prescription in the US, but it is not a shop product.
        otc = "OTC" in kind and not any(label.get(f) for f in PATIENT_TEXTS)
        found.append({**kept, "otc": otc, "form": forms.pop()})
    return found


def rank(label: dict) -> tuple:
    """Prefer a label with a patient leaflet, then the original maker, then the newest."""
    application = (label["openfda"].get("application_number") or [""])[0]
    return (
        any(label.get(f) for f in PATIENT_TEXTS),
        # A label for a children's product says "your child", which misleads an adult.
        not (label["otc"] and "child" in json.dumps(label.get("do_not_use", "")).lower()),
        application.startswith(("NDA", "BLA")),
        label["effective_time"],
        label["set_id"],
    )


def build(labels: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for label in labels:
        groups[(ingredients(label), label["form"], label["otc"])].append(label)
    pages = []
    for (names, form, otc), group in sorted(groups.items()):
        if len(names) > 4:
            continue  # vitamins and allergy extracts with long ingredient lists
        best = max(group, key=rank)
        if otc and (len(group) < MIN_OTC_LABELS or NOT_MEDICINE.search(first(best, "purpose"))):
            continue
        # Injections are mostly given in hospital. Keep the ones that come with a leaflet.
        if form == "injection" and not rank(best)[0]:
            continue
        name = " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)
        title = f"{name[0].upper()}{name[1:]} ({form}{', no prescription' if otc else ''})"
        sections = page(best, name)
        if len(sections) < 3:
            continue
        pages.append(
            {
                "id": best["set_id"],
                "title": title,
                "names": search_names(name, names, group, otc),
                "product": product(best),
                "date": best["effective_time"],
                "sections": sections,
            }
        )
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files = sorted(args.labels.glob("drug-label-*.json.zip"))
    with ProcessPoolExecutor(max_workers=2) as pool:  # each file needs about 3 GB of memory
        labels = [label for part in pool.map(read_labels, files) for label in part]
    pages = build(labels)
    # mtime=0 makes the same input give the same bytes.
    with open(args.output, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as out:
        for item in pages:
            out.write((json.dumps(item, ensure_ascii=False) + "\n").encode())
    print(f"{len(pages)} medicines from {len(labels)} labels")


if __name__ == "__main__":
    main()
