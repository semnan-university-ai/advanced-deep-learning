import argparse
import csv
import json
import math
import subprocess
from datetime import datetime
from pathlib import Path

from collect_results import collect, save_csv

METRICS = (
    "clip_score",
    "clip_cosine",
    "vqa_accuracy",
    "recall_at_1",
    "bleu",
    "max_local_accuracy_error",
    "fidelity_r2",
    "global_surrogate_fidelity",
    "kid_mean",
    "lpips",
    "masked_top1_accuracy",
    "masked_patch_mse",
    "detection_precision",
    "confidence_reduction",
    "mutual_information_gap",
    "mse_vs_teacher",
    "classifier_target_match",
    "label_spreading_accuracy",
    "mean_test_reward",
    "accuracy",
    "mean_update_seconds",
    "inference_seconds",
)
MASTER_COLUMNS = (
    "lecture",
    "method",
    "dataset",
    "model",
    "principal_metric",
    "result",
    "runtime_seconds",
    "peak_vram_bytes",
    "parameter_count",
    "seed",
    "git_commit",
    "raw_result_path",
    "run",
    "execution_wall_seconds",
)


def validate_files(root, row, revisions):
    issues = []
    keys = (
        "config_path",
        "execution_log",
        "environment_path",
        "hardware_path",
        "raw_result_path",
    )
    for key in keys:
        path = root / row[key]
        if not path.is_file() or not path.stat().st_size:
            issues.append(f"Missing evidence: {row[key]}")
    revision = row["git_commit"]
    if revision not in revisions:
        issues.append(f"Unknown source revision: {revision}")
    run = (root / row["raw_result_path"]).parent
    for name in ("metrics.csv", "packages.txt"):
        path = run / name
        if not path.is_file() or not path.stat().st_size:
            issues.append(f"Missing evidence: {path.relative_to(root)}")
    else:
        path = run / "metrics.csv"
        if path.is_file():
            with path.open(newline="", encoding="utf-8") as stream:
                if not any(csv.DictReader(stream)):
                    issues.append(f"No result rows in {path.relative_to(root)}")
    return issues


def select_metric(row):
    for metric in METRICS:
        value = row.get(metric)
        if type(value) in (float, int) and math.isfinite(value):
            return metric, value
    return None, None


def method_label(row):
    keys = (
        "treatment",
        "sampler",
        "variance_schedule",
        "guidance_method",
        "strategy",
        "explainer",
        "steps",
        "sampling_steps",
        "guidance_scale",
        "direction",
        "segmentation",
        "fidelity_protocol",
        "space",
    )
    fields = [f"{key}={row[key]}" for key in keys if key in row]
    return ", ".join(fields) or row["run"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-seven-lectures", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    passed, failures = collect(root, None)
    full = [row for row in passed if "-full" in row["run"]]
    revisions = set(
        subprocess.check_output(
            ["git", "rev-list", "--all"], cwd=root, text=True
        ).split()
    )
    evidence_issues, master, wall_seconds = [], [], {}
    for row in full:
        evidence_issues.extend(
            {"lecture": row["lecture"], "run": row["run"], "issue": message}
            for message in validate_files(root, row, revisions)
        )
        metric, value = select_metric(row)
        if metric is None:
            evidence_issues.append(
                {
                    "lecture": row["lecture"],
                    "run": row["run"],
                    "issue": "No finite supported metric in raw results.",
                }
            )
        times = [
            row[key] for key in ("training_seconds", "inference_seconds") if key in row
        ]
        status_path = (root / row["raw_result_path"]).with_name("status.json")
        if status_path not in wall_seconds:
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
                start = datetime.fromisoformat(status["started_utc"])
                finish = datetime.fromisoformat(status["finished_utc"])
                wall = (finish - start).total_seconds()
                if wall < 0:
                    raise ValueError("Finish time is earlier than start time.")
                wall_seconds[status_path] = wall
            except (OSError, ValueError, KeyError, TypeError) as error:
                wall_seconds[status_path] = None
                evidence_issues.append(
                    {
                        "lecture": row["lecture"],
                        "run": row["run"],
                        "issue": f"Invalid execution timestamps. {error}",
                    }
                )

        master.append(
            {
                "lecture": row["lecture"],
                "method": method_label(row),
                "dataset": row["dataset"],
                "model": row["model"],
                "principal_metric": metric,
                "result": value,
                "runtime_seconds": sum(times) if times else None,
                "execution_wall_seconds": wall_seconds[status_path],
                "peak_vram_bytes": row.get("peak_vram_bytes"),
                "parameter_count": row.get("parameter_count"),
                "seed": row["seed"],
                "git_commit": row["git_commit"],
                "raw_result_path": row["raw_result_path"],
                "run": row["run"],
            }
        )
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "master-results.csv", master, MASTER_COLUMNS)
    save_csv(
        args.output / "failed-runs.csv",
        failures,
        ("lecture", "run", "exit_code", "execution_log"),
    )
    save_csv(
        args.output / "evidence-issues.csv",
        evidence_issues,
        ("lecture", "run", "issue"),
    )
    expected = {f"lecture_{number:02d}" for number in range(1, 8)}
    missing = sorted(expected - {row["lecture"] for row in master})
    summary = {
        "passed_full_rows": len(master),
        "failed_runs": len(failures),
        "provenance_issues": len(evidence_issues),
        "lectures_without_full_results": missing,
    }
    (args.output / "audit-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary))
    return int(bool(evidence_issues or (args.require_seven_lectures and missing)))


if __name__ == "__main__":
    raise SystemExit(main())
