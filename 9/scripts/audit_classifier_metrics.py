import argparse
import csv
import json
import math
from pathlib import Path


def verify(folder):
    with (folder / "predictions.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    observed = json.loads((folder / "metrics.json").read_text())
    assert len(rows) == observed["test_count"]
    confusion = [[0] * 10 for _ in range(10)]
    for index, row in enumerate(rows):
        assert int(row["index"]) == index
        label, prediction = int(row["label"]), int(row["prediction"])
        assert 0 <= label < 10 and 0 <= prediction < 10
        confusion[label][prediction] += 1
    with (folder / "confusion-matrix.csv").open(newline="") as stream:
        assert confusion == [[int(cell) for cell in row] for row in csv.reader(stream)]
    precisions, recalls, scores = [], [], []
    for label in range(10):
        tp = confusion[label][label]
        actual = sum(confusion[label])
        predicted = sum(row[label] for row in confusion)
        precisions.append(tp / predicted if predicted else 0)
        recalls.append(tp / actual if actual else 0)
        scores.append(2 * tp / (actual + predicted) if actual + predicted else 0)
    values = {
        "accuracy": sum(confusion[c][c] for c in range(10)) / len(rows),
        "macro_precision": sum(precisions) / 10,
        "macro_recall": sum(recalls) / 10,
        "macro_f1": sum(scores) / 10,
    }
    for key, value in values.items():
        if not math.isclose(value, observed[key], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{folder.name}: {key} differs from the raw predictions")
    return {"run": folder.name, "test_count": len(rows), **values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = [
        path
        for path in sorted(args.root.iterdir())
        if path.name.startswith(("cifar10-full-", "mnist-full-", "transfer-"))
        and "-full" in path.name
        and (path / "status.json").is_file()
        and json.loads((path / "status.json").read_text())["state"] == "passed"
    ]
    if len(runs) != 9:
        raise ValueError(f"Expected 9 passed full classifiers, found {len(runs)}.")
    verified = [verify(path) for path in runs]
    args.output.write_text(json.dumps(verified, indent=2) + "\n")
    print(
        f"Verified {len(verified)} confusion matrices and metric sets from held-out predictions."
    )


if __name__ == "__main__":
    main()
