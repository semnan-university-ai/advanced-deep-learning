import argparse
import csv
import json
from pathlib import Path

from check_ste_document import analyze, load_terms

FIELDS = ("term", "definition", "status", "preferred")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    args = parser.parse_args()
    root = args.root
    lectures = [root / "reports" / f"lecture_{index:02d}" for index in range(1, 8)]
    inputs = [
        root / "reports/terminology_dictionary.csv",
        *(p / "terminology_dictionary.csv" for p in lectures),
    ]
    terms = {}
    for source in inputs:
        for entry in load_terms(source).values():
            terms.setdefault(entry["term"].casefold(), entry)
    dictionary = root / "FINAL_TERMINOLOGY_DICTIONARY.csv"
    with dictionary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(terms[key] for key in sorted(terms))

    docs = [
        (
            root / "reports/SETUP_REPORT.md",
            root / "reports/SETUP_STE_COMPLIANCE_REPORT.md",
        ),
        *(
            (folder / "report.md", folder / "ste_compliance_report.md")
            for folder in lectures
        ),
        (root / "FINAL_REPORT.md", root / "FINAL_STE_COMPLIANCE_REPORT.md"),
    ]
    terms = load_terms(dictionary)
    inventory = {}
    for path, destination in docs:
        name = path.relative_to(root).as_posix()
        inventory[name] = findings = analyze(path.read_text(encoding="utf-8"), terms)
        lines = [
            "# Language pre-check results",
            "",
            "The check uses the final project terminology dictionary.",
            "A qualified human reviewer must complete the final compliance assessment.",
            "",
        ]
        if findings:
            source_lines = path.read_text(encoding="utf-8").splitlines()
            for entry in findings:
                index = entry["line"] - 1
                statement = index >= 0 and source_lines[index].startswith(
                    "This document was prepared with the writing principles of ASD-STE100"
                )
                comment = (
                    " The required statement retains the original wording."
                    if statement
                    else ""
                )
                lines.append(
                    f"- Line {entry['line']}. {entry['rule']}. {entry['evidence']}.{comment}"
                )
        else:
            lines.append("The automated check found no possible issues.")
        destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    record = root / "reports/final-audit/ste-precheck.json"
    record.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: len(findings) for name, findings in inventory.items()}))


if __name__ == "__main__":
    main()
