import argparse
import re
from pathlib import Path

TEXT_SUFFIXES = {
    ".md",
    ".csv",
    ".tsv",
    ".txt",
    ".log",
    ".json",
    ".py",
    ".sh",
    ".yaml",
    ".yml",
    ".ini",
    ".cfg",
    ".lock",
}
PATTERNS = {
    "private key": rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----",
    "Hugging Face token": rb"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{25,}",
    "GitHub token": rb"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{30,}",
    "AWS access identifier": rb"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])",
    "Bearer authorization header": rb"(?im)^\s*authorization\s*:\s*bearer\s+[A-Za-z0-9_.-]{16,}",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error("Select a staging directory.")

    compiled = {label: re.compile(signature) for label, signature in PATTERNS.items()}
    count = findings = 0
    for path in sorted(args.directory.rglob("*")):
        if (
            path.is_symlink()
            or path.suffix.lower() not in TEXT_SUFFIXES
            or not path.is_file()
        ):
            continue
        count += 1
        content = path.read_bytes()
        for label, signature in compiled.items():
            if signature.search(content):
                findings += 1
                print(f"{path.relative_to(args.directory)}: possible {label}")
    print(
        f"Checked {count} text files for common credential signatures. Findings: {findings}."
    )
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
