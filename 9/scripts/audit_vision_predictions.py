import argparse
import csv
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify(source, metric, value, expected):
    if not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"{source}: {metric} differs from the saved result")
    return {"source": str(source), "metric": metric, "value": value}


def audit(root):
    observations = []
    for experiment in ("clip-classification-full", "clip-pet-classification-full"):
        folder = root / experiment
        source = folder / "predictions.csv"
        rows = csv_rows(source)
        (score,) = load(folder / "metrics.json")
        if (
            len({row["test_index"] for row in rows}) != len(rows)
            or len(rows) != score["test_count"]
        ):
            raise ValueError(f"{source}: invalid prediction coverage")
        accuracy = sum(row["target"] == row["prediction"] for row in rows) / len(rows)
        observations.append(verify(source, "accuracy", accuracy, score["accuracy"]))

    folder = root / "clip-retrieval-full"
    for score in load(folder / "metrics.json"):
        source = folder / f"{score['treatment']}-{score['direction']}-ranks.csv"
        ranks = [int(row["first_correct_rank"]) for row in csv_rows(source)]
        if len(ranks) != score["test_count"] or any(rank < 1 for rank in ranks):
            raise ValueError(f"{source}: invalid rank coverage")
        for k in (1, 5, 10):
            key = f"recall_at_{k}"
            observations.append(
                verify(
                    source,
                    key,
                    sum(rank <= k for rank in ranks) / len(ranks),
                    score[key],
                )
            )

    for experiment, metrics in (
        ("blip-captioning-full", ("clip_score", "cider_d", "meteor")),
        ("blip-vqa-full", ("vqa_accuracy",)),
    ):
        folder = root / experiment
        status = folder / "status.json"
        if experiment == "blip-vqa-full" and (
            not status.is_file() or load(status)["state"] != "passed"
        ):
            continue
        for score in load(folder / "metrics.json"):
            source = folder / f"{score['treatment']}-predictions.json"
            rows = load(source)
            if (
                len({row["id"] for row in rows}) != len(rows)
                or len(rows) != score["test_count"]
            ):
                raise ValueError(f"{source}: invalid prediction coverage")
            for metric in metrics:
                mean = math.fsum(row[metric] for row in rows) / len(rows)
                observations.append(verify(source, metric, mean, score[metric]))
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(result)} scores against saved vision-language observations.")


if __name__ == "__main__":
    main()
