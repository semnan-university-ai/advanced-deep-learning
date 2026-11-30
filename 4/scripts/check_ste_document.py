import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

BRITISH = r"behaviour|colour|analyse|analysed|modelling|labelled|normalise|optimise|licence|centre|favour"
PASSIVE = r"\b(?:is|are|was|were|be|been|being)\s+(?:\w+ly\s+)?(?:\w+ed|shown|done|made|given|run|built|seen|written)\b"
PRONOUN = r"\b(?:it|they|this|that|these|those|which)\b"
CAPTION = re.compile(
    r"^\s*(?:\*\*)?(Figure|Table)\s+(\d+(?:\.\d+)*)(?:\*\*)?\s*[:.\-–]\s*\S", re.I
)
REFERENCE = re.compile(r"\b(Figure|Table)\s+(\d+(?:\.\d+)*)", re.I)
ABBREVIATION = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")
PROCEDURE = re.compile(
    r"^(?:[0-9]+[.)]\s+|(?:\*|- )?\s*(?:Run|Open|Use|Check|Add|Select|Set|Install|Copy|Save|Execute|Verify|Record|Create)\b)",
    re.I,
)


def load_terms(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {row["term"]: row for row in rows}


def analyze(document, terms):
    findings = []

    def flag(line, rule, evidence):
        findings.append({"line": line, "rule": rule, "evidence": evidence})

    lines = []
    captions = {}
    references = Counter()
    fenced = False
    for number, source in enumerate(document.splitlines(), 1):
        if source.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced:
            continue
        caption = CAPTION.match(source)
        if caption:
            key = (caption[1].lower(), caption[2])
            if key in captions:
                flag(number, "duplicate_caption", source.strip())
            captions[key] = number
        clean = re.sub(r"!\[[^\]]*\]\([^)]*\)|`[^`]*`|\$[^$]*\$", " ", source)
        clean = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", clean)
        if not caption:
            references.update(
                (kind.lower(), number) for kind, number in REFERENCE.findall(clean)
            )
        lines.append((number, source, clean, bool(caption)))

    def nearby_caption(index, kind):
        for offset in (-1, 1):
            i = index + offset
            while 0 <= i < len(lines) and not lines[i][1].strip():
                i += offset
            if 0 <= i < len(lines):
                match = CAPTION.match(lines[i][1])
                if match and match[1].lower() == kind:
                    return True
        return False

    paragraph = []
    defined = {term for term in terms if terms[term].get("definition", "").strip()}
    for index, (line, source, clean, caption) in enumerate(
        [*lines, (0, "", "", False)]
    ):
        is_table = "|" in clean and clean.strip().startswith("|")
        if re.search(r"!\[[^\]]*\]\(", source) and not nearby_caption(index, "figure"):
            flag(line, "missing_figure_caption", source.strip())
        if is_table and (
            index == 0 or not lines[index - 1][1].lstrip().startswith("|")
        ):
            end = index
            while end + 1 < len(lines) and lines[end + 1][1].lstrip().startswith("|"):
                end += 1
            if not (nearby_caption(index, "table") or nearby_caption(end, "table")):
                flag(line, "missing_table_caption", source.strip())
        boundary = (
            not clean.strip() or caption or is_table or bool(re.match(r"^\s*#", clean))
        )
        item = re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", clean)
        if paragraph and (boundary or item):
            start, first = paragraph[0]
            prose = " ".join(value.strip() for _, value in paragraph)
            limit = 20 if PROCEDURE.search(first.strip()) else 25
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", prose):
                words = re.findall(r"[\w]+(?:[-'][\w]+)*", sentence)
                if len(words) > limit:
                    flag(
                        start,
                        "long_sentence",
                        f"{len(words)} words, limit {limit}: {sentence}",
                    )
            paragraph.clear()
        if not boundary:
            paragraph.append((line, clean))
        if not caption and not is_table:
            for rule, pattern in [
                ("possible_passive_voice", PASSIVE),
                ("possible_ambiguous_pronoun", PRONOUN),
                ("possible_british_spelling", rf"\b(?:{BRITISH})\b"),
            ]:
                for match in re.finditer(pattern, clean, re.I):
                    flag(line, rule, match[0])
        defined.update(
            re.findall(r"[A-Za-z][\w -]{3,}\s+\(([A-Z][A-Z0-9]{1,})\)", clean)
        )
        for abbreviation in sorted(set(ABBREVIATION.findall(clean)) - defined):
            flag(line, "possible_undefined_abbreviation", abbreviation)
        for term, row in terms.items():
            status = row.get("status", "preferred").lower()
            if status not in {"alias", "prohibited"}:
                continue
            if re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", clean, re.I):
                rule = (
                    "inconsistent_technical_noun"
                    if status == "alias"
                    else "prohibited_terminology"
                )
                preferred = row.get("preferred", "")
                flag(line, rule, f"{term} -> {preferred}" if preferred else term)

    for key, number in captions.items():
        if not references[key]:
            flag(number, "missing_reference", f"{key[0].title()} {key[1]}")
    for key in sorted(references.keys() - captions.keys()):
        flag(0, "reference_without_caption", f"{key[0].title()} {key[1]}")
    return sorted(
        findings,
        key=lambda finding: (finding["line"], finding["rule"], finding["evidence"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument(
        "--dictionary",
        type=Path,
        required=True,
        help="CSV fields: term,definition,status,preferred",
    )
    parser.add_argument(
        "--strict", action="store_true", help="Return exit code 1 when findings exist"
    )
    args = parser.parse_args()
    findings = analyze(
        args.document.read_text(encoding="utf-8"), load_terms(args.dictionary)
    )
    print(
        json.dumps(
            {
                "document": str(args.document),
                "heuristic_precheck": True,
                "findings": findings,
            },
            indent=2,
        )
    )
    return int(args.strict and bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
