import argparse
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

LINK = re.compile(r"\]\(<?([^<>\s)]+)>?(?:\s+\"[^\"]*\")?\)")
SOURCE = re.compile(r"The source file is `([^`]+)`\.")
ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("documents", type=Path, nargs="+")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    problems = []
    for value in args.documents:
        document = value.resolve(strict=True)
        text = document.read_text(encoding="utf-8")
        for target in LINK.findall(text):
            url = urlsplit(target)
            if not url.scheme and not url.netloc and url.path:
                path = (document.parent / unquote(url.path)).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    problems.append(
                        f"{document.relative_to(root)}: missing local link {target}"
                    )
        for match in SOURCE.findall(text):
            path = (root / match).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                problems.append(
                    f"{document.relative_to(root)}: missing figure source {match}"
                )
        for line, value in enumerate(text.splitlines(), 1):
            if re.search(
                r"\b(?:TODO|TBD|Lorem ipsum)\b|<ABSOLUTE_LOCAL_OUTPUT_DIRECTORY>", value
            ):
                problems.append(
                    f"{document.relative_to(root)}:{line}: possible placeholder"
                )
    for issue in problems:
        print(issue)
    print(
        f"Checked {len(args.documents)} Markdown reports. Found {len(problems)} source or link issues."
    )
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
