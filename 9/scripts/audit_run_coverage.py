import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import yaml


def read_config(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return data


def key(config):
    return config["experiment"], config["seed"], config["mode"]


def run_state(root, folder):
    cfg = folder / "config.yaml"
    status_file = folder / "status.json"
    if not (cfg.is_file() and status_file.is_file()):
        return None
    values = read_config(cfg)
    status = json.loads(status_file.read_text(encoding="utf-8"))
    state = status.get("state")
    log = folder / "execution.log"
    if state == "failed" and not (log.is_file() and log.stat().st_size):
        state = "missing_failure_log"
    if state == "passed":
        evidence = (
            "metrics.json",
            "metrics.csv",
            "hardware.csv",
            "packages.txt",
            "environment.json",
            "execution.log",
            "config.yaml",
        )
        if any(
            not (folder / name).is_file() or not (folder / name).stat().st_size
            for name in evidence
        ):
            state = "missing_result_evidence"
    return key(values), state, str(folder.relative_to(root)), values


def expected_runs(root):
    for number in range(1, 8):
        slug = f"lecture_{number:02d}"
        for path in sorted((root / "configs" / slug).glob("*.yaml")):
            cfg = read_config(path)
            if cfg.get("mode") == "full":
                yield slug, path, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    by_key = defaultdict(list)
    for folder in sorted((root / "experiments").glob("lecture_*/*")):
        if folder.is_dir():
            result = run_state(root, folder)
            if result:
                ident, state, path, config = result
                by_key[folder.parent.name, *ident].append((state, path, config))

    results = []
    for slug, config_path, cfg in expected_runs(root):
        ident = key(cfg)
        full = by_key[slug, *ident]

        matching = [(s, p) for s, p, saved in full if saved == cfg]
        smoke = by_key[slug, ident[0], ident[1], "smoke"]
        failed_smokes = [(s, p) for s, p, _ in smoke if s == "failed"]
        state, path = "unstarted", ""
        for rank in (
            "passed",
            "running",
            "failed",
            "missing_result_evidence",
            "missing_failure_log",
        ):
            candidate = next(((s, p) for s, p in matching if s == rank), None)
            if candidate:
                state, path = candidate
                break
        else:
            if failed_smokes and not any(s == "passed" for s, _, _ in smoke):
                state, path = "failed_preflight", failed_smokes[-1][1]
            elif full:
                state, path = "config_mismatch", full[-1][1]
        results.append(
            {
                "lecture": slug,
                "configuration": str(config_path.relative_to(root)),
                "experiment": ident[0],
                "seed": ident[1],
                "state": state,
                "evidence": path,
            }
        )

    args.output.mkdir(parents=True, exist_ok=True)
    columns = ("lecture", "configuration", "experiment", "seed", "state", "evidence")
    with (args.output / "run-coverage.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    counts = defaultdict(int)
    for row in results:
        counts[row["state"]] += 1
    absent = [
        f"lecture_{i:02d}"
        for i in range(1, 8)
        if not any(row["lecture"] == f"lecture_{i:02d}" for row in results)
    ]
    summary = {
        "full_configurations": len(results),
        "counts": dict(counts),
        "lectures_without_configurations": absent,
    }
    (args.output / "coverage-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary))
    incomplete = [
        row
        for row in results
        if row["state"] not in {"passed", "failed", "failed_preflight"}
    ]
    return int(bool(absent or incomplete))


if __name__ == "__main__":
    raise SystemExit(main())
