import argparse
import hashlib
import json
from pathlib import Path

NAMES = ("report.md", "report.docx", "report.pdf")


def files(root):
    for suffix in (".md", ".docx", ".pdf"):
        yield root / "reports" / f"SETUP_REPORT{suffix}"
    for index in range(1, 8):
        for name in NAMES:
            yield root / "reports" / f"lecture_{index:02d}" / name
    for suffix in (".md", ".docx", ".pdf"):
        yield root / f"FINAL_REPORT{suffix}"


def calculate(paths, root):
    result = {}
    for path in paths:
        with path.open("rb") as stream:
            value = hashlib.file_digest(stream, "sha256").hexdigest()
        result[str(path.relative_to(root))] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["record", "verify"])
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    computed = calculate(files(root), root)
    if args.mode == "record":
        args.record.write_text(json.dumps(computed, indent=2, sort_keys=True) + "\n")
    else:
        saved = json.loads(args.record.read_text())
        if computed != saved:
            raise SystemExit("Report files differ from the visual review record.")
    print(f"{args.mode}: {len(computed)} report files")


if __name__ == "__main__":
    main()
