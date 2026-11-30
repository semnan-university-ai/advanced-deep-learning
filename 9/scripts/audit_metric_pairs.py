import argparse
import csv
import json
import math
from pathlib import Path


def equivalent(raw, value):
    if value is None:
        return not raw
    if isinstance(value, bool):
        return raw == str(value)
    if isinstance(value, (int, float)):
        try:
            return math.isfinite(float(raw)) and float(raw) == float(value)
        except (ValueError, TypeError):
            return False
    return raw == str(value)


def check(root):
    errors, count = [], 0
    for path in sorted((root / "experiments").glob("lecture_*/*/status.json")):
        if json.loads(path.read_text()).get("state") != "passed":
            continue
        count += 1
        folder = path.parent
        try:
            payload = json.loads((folder / "metrics.json").read_text())
            rows = payload if isinstance(payload, list) else [payload]
            with (folder / "metrics.csv").open(newline="") as stream:
                reader = csv.DictReader(stream)
                header = reader.fieldnames
                csv_rows = list(reader)
            if not header or len(csv_rows) != len(rows) or not rows:
                raise ValueError("result record count differs")
            if set(header) != {key for row in rows for key in row}:
                raise ValueError("column names differ")
            for index, (raw, ref) in enumerate(zip(csv_rows, rows, strict=True), 1):
                mismatched = [
                    key for key in header if not equivalent(raw[key], ref.get(key))
                ]
                if mismatched:
                    raise ValueError(f"row {index} differs in {', '.join(mismatched)}")
        except (OSError, TypeError, ValueError) as error:
            errors.append({"run": str(folder.relative_to(root)), "error": str(error)})
    return {"checked_passed_runs": count, "mismatches": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = check(args.root.resolve(strict=True))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))
    return int(not results["checked_passed_runs"] or bool(results["mismatches"]))


if __name__ == "__main__":
    raise SystemExit(main())
