import argparse
import csv
import json
from pathlib import Path


def collect(root: Path, lecture: str | None):
    all_results, all_failures = [], []
    for status_path in sorted(
        (root / "experiments").glob(f"{lecture or 'lecture_*'}/*/status.json")
    ):
        run_dir = status_path.parent
        status = json.loads(status_path.read_text())
        environment_path = run_dir / "environment.json"
        environment = (
            json.loads(environment_path.read_text())
            if environment_path.is_file()
            else {}
        )
        metadata = {
            "lecture": run_dir.parent.name,
            "run": run_dir.name,
            "git_commit": environment.get("git_commit"),
            "config_path": (run_dir / "config.yaml").relative_to(root).as_posix(),
            "execution_log": (run_dir / "execution.log").relative_to(root).as_posix(),
            "environment_path": environment_path.relative_to(root).as_posix(),
            "hardware_path": (run_dir / "hardware.csv").relative_to(root).as_posix(),
        }
        if status.get("state") == "failed":
            all_failures.append(
                metadata
                | {
                    "exit_code": status.get("exit_code"),
                    "error": status.get("error", ""),
                    "status_path": status_path.relative_to(root).as_posix(),
                }
            )
        if status.get("state") != "passed":
            continue
        path = run_dir / "metrics.json"
        if not path.is_file():
            raise ValueError(f"Passed run lacks metrics: {run_dir}")
        records = json.loads(path.read_text(), parse_constant=reject_constant)
        for record in records if isinstance(records, list) else [records]:
            if not isinstance(record, dict) or record.get("seed") != environment.get(
                "seed"
            ):
                raise ValueError(f"Invalid result or seed mismatch: {path}")
            all_results.append(
                record
                | metadata
                | {"raw_result_path": path.relative_to(root).as_posix()}
            )
    return all_results, all_failures


def reject_constant(value):
    raise ValueError(f"Invalid JSON metric value: {value}")


def save_csv(path: Path, rows: list[dict], required: tuple[str, ...]):
    extras = sorted({name for row in rows for name in row} - set(required))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*required, *extras])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    parser.add_argument("--lecture", choices=[f"lecture_{n:02d}" for n in range(1, 8)])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results, failures = collect(args.root.resolve(strict=True), args.lecture)
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(
        args.output / "results.csv",
        results,
        (
            "lecture",
            "run",
            "dataset",
            "model",
            "seed",
            "git_commit",
            "raw_result_path",
        ),
    )
    save_csv(
        args.output / "failures.csv",
        failures,
        (
            "lecture",
            "run",
            "exit_code",
            "error",
            "execution_log",
            "status_path",
        ),
    )
    print(f"Collected {len(results)} result rows and {len(failures)} failed runs.")


if __name__ == "__main__":
    main()
