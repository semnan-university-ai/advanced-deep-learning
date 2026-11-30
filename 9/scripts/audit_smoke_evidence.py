import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import yaml

IDENTITY = ("experiment", "entrypoint", "seed")


def validate(root, folder):
    config = yaml.safe_load((folder / "config.yaml").read_text())
    if config["mode"] != "full":
        raise ValueError("Run directory name and configuration mode disagree.")
    smoke = (root / config["smoke_run"]).resolve()
    if not smoke.is_relative_to(root / "experiments"):
        raise ValueError("Smoke path lies outside the experiment directory.")
    status = json.loads((smoke / "status.json").read_text())
    if status.get("state") != "passed" or status.get("exit_code") != 0:
        raise ValueError("Smoke test did not pass.")
    full_status = json.loads((folder / "status.json").read_text())
    if datetime.fromisoformat(status["finished_utc"]) > datetime.fromisoformat(
        full_status["started_utc"]
    ):
        raise ValueError("The smoke test finished after the full execution started.")
    reference = yaml.safe_load((smoke / "config.yaml").read_text())
    if reference.get("mode") != "smoke" or any(
        reference.get(k) != config[k] for k in IDENTITY
    ):
        raise ValueError("Smoke configuration does not match experiment identity.")
    env = json.loads((folder / "environment.json").read_text())
    smoke_env = json.loads((smoke / "environment.json").read_text())
    for key in ("git_commit", "python", "torch", "cuda"):
        if env.get(key) != smoke_env.get(key):
            raise ValueError(f"Smoke and full run differ in {key}.")
    metrics = json.loads((smoke / "metrics.json").read_text())
    if not metrics:
        raise ValueError("Smoke metrics are empty.")
    preflight = smoke / "preflight.json"
    return {
        "full_run": str(folder.relative_to(root)),
        "smoke_run": str(smoke.relative_to(root)),
        "smoke_metrics": str((smoke / "metrics.json").relative_to(root)),
        "preflight_file": (
            str(preflight.relative_to(root)) if preflight.is_file() else ""
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    rows, issues = [], []
    for status in sorted((root / "experiments").glob("lecture_*/*/status.json")):
        run = status.parent
        if (
            "-full" not in run.name
            or json.loads(status.read_text()).get("state") != "passed"
        ):
            continue
        try:
            rows.append(validate(root, run))
        except (OSError, ValueError, KeyError) as error:
            issues.append(
                {"full_run": str(run.relative_to(root)), "reason": str(error)}
            )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "smoke-evidence.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("full_run", "smoke_run", "smoke_metrics", "preflight_file"),
        )
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "verified_pairs": len(rows),
        "missing_separate_preflight_record": [
            r["full_run"] for r in rows if not r["preflight_file"]
        ],
        "issues": issues,
    }
    (args.output / "smoke-evidence-summary.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result))
    return int(not rows or bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
