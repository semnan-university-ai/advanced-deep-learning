import argparse
import csv
import json
from pathlib import Path

from report_lecture01 import STATEMENT, write_table

TITLES = (
    "Learning methods and diffusion",
    "Diffusion model techniques",
    "Stable Diffusion and Latent Diffusion",
    "Explainable artificial intelligence",
    "LIME",
    "SHAP",
    "Vision-language models",
)
DATA_SOURCES = (
    (
        "MNIST",
        "Handwritten digits for classification and diffusion.",
        "https://archive.ics.uci.edu/dataset/683/mnist",
    ),
    (
        "CIFAR-10",
        "Ten image classes for classification, diffusion, and explanation.",
        "https://cave.cs.toronto.edu/kriz/cifar.html",
    ),
    (
        "CartPole-v1",
        "A simulated control task for reinforcement learning.",
        "https://gymnasium.farama.org/environments/classic_control/cart_pole/",
    ),
    (
        "CelebA",
        "Face images for diffusion and reconstruction.",
        "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html",
    ),
    (
        "Oxford-IIIT Pet",
        "Pet images and breed labels for model adaptation and classification.",
        "https://www.robots.ox.ac.uk/~vgg/data/pets/",
    ),
    (
        "MS COCO 2017 Captions",
        "Images with captions for model adaptation and retrieval.",
        "https://cocodataset.org/#download",
    ),
    (
        "UCI Adult Income",
        "Census records for classification and explanation.",
        "https://archive.ics.uci.edu/dataset/2/adult",
    ),
    (
        "Breast Cancer Wisconsin Diagnostic",
        "Cell measurements for classification and explanation.",
        "https://archive.ics.uci.edu/dataset/17/breast+cancer",
    ),
    (
        "VQA v2",
        "Images with questions and reference answers.",
        "https://visualqa.org/download.html",
    ),
)


def markdown_table(rows, number):
    fields = [
        ("run", "Run", ""),
        ("principal_metric", "Metric", ""),
        ("result", "Value", ".4g"),
        ("seed", "Seed", ""),
    ]
    display = [
        row
        | {
            "run": row["run"].replace("-full", "").replace("_", " "),
            "principal_metric": row["principal_metric"]
            .replace("_", " ")
            .replace("max local accuracy error", "SHAP residual"),
        }
        for row in rows
    ]
    return write_table("Principal results by run", fields, display, number)


def resource_rows(rows):
    summary = []
    for number in range(1, len(TITLES) + 1):
        lecture = f"lecture_{number:02d}"
        selected = [row for row in rows if row["lecture"] == lecture]
        times = [
            float(row["execution_wall_seconds"])
            for row in selected
            if row["execution_wall_seconds"]
        ]
        peaks = [
            int(row["peak_vram_bytes"]) / 1024**3
            for row in selected
            if row["peak_vram_bytes"]
        ]
        summary.append(
            {
                "lecture": f"{number:02d}",
                "rows": len(selected),
                "longest": f"{max(times):.2f}" if times else "Unavailable",
                "peak": f"{max(peaks):.3f}" if peaks else "Unavailable",
            }
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    audit = json.loads((args.audit / "audit-summary.json").read_text())
    if audit["provenance_issues"] or audit["lectures_without_full_results"]:
        raise SystemExit(
            "Complete the provenance audit and all seven lecture projects first."
        )
    coverage = json.loads((args.audit / "coverage-summary.json").read_text())
    terminal = {"passed", "failed", "failed_preflight"}
    pending = sum(
        count for state, count in coverage["counts"].items() if state not in terminal
    )
    with (args.audit / "master-results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["result"] = float(row["result"])
    root = args.destination.resolve().parent
    hardware = (root / "reports/final-report-hardware.md").read_text().strip()
    audit_path = args.audit.resolve().relative_to(root)
    results_link = f"[master results table]({audit_path}/master-results.csv)"
    failure_link = f"[failure inventory]({audit_path}/failed-runs.csv)"
    coverage_link = f"[run coverage]({audit_path}/run-coverage.csv)"
    lines = [
        "# Advanced Deep Learning Project",
        "",
        "## Abstract",
        "",
        "Seven lecture projects compare methods for learning, generation, and explanation.",
        f"The master results table contains {audit['passed_full_rows']} result rows.",
        f"{coverage['counts'].get('passed', 0)} full configurations passed.",
        f"The run coverage records {coverage['counts'].get('failed', 0)} failed full configuration.",
        "Each result row identifies the run and raw data file.",
        "",
        "## Project objective",
        "",
        "Implement the learning methods. Measure model performance and resource use.",
        "Keep sufficient data for an independent evaluation of each result.",
        "",
        hardware,
        "",
        "## Common methodology",
        "",
        "Run a smoke test before each full run. Use the seed in the run configuration.",
        "Use the same data split and preprocessing for matched arms.",
        "Use only the raw result files to produce the tables.",
        "",
        "## Dataset summary",
        "",
        f"See the {results_link} for the data set for each run.",
        f"See the {coverage_link} for the status of each full configuration.",
        "",
    ]
    lines.extend(
        f"- [{name}]({source}). {purpose}" for name, purpose, source in DATA_SOURCES
    )
    lines.extend(
        [
            "",
            "The [CelebA agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html#agreement) limits use to noncommercial research.",
            "The [VQA v2 terms](https://visualqa.org/terms.html) license annotations under Creative Commons Attribution 4.0.",
            "See the [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) for annotation and image license information.",
            "",
            "The Lecture 04 representation experiment uses generated squares with known position and brightness.",
            "",
            "The acquisition records give the release versions, download times, checksums, and subset rules.",
            "- [CelebA acquisition](environment/celeba-acquisition.json).",
            "- [COCO 2017 acquisition](environment/coco2017-acquisition.json).",
            "- [VQA v2 acquisition](environment/vqa-v2-acquisition.json).",
            "",
            "The server stores the source images and annotations in the protected data set directory.",
            "The release gives metrics and record identifiers for evaluation.",
            "",
        ]
    )
    for index, title in enumerate(TITLES, 1):
        slug = f"lecture_{index:02d}"
        records = [row for row in rows if row["lecture"] == slug]
        lines.extend(
            [
                f"## Lecture {index:02d} {title}",
                "",
                f"See the [lecture report](reports/{slug}/report.md) for methods and limitations.",
                "",
            ]
        )
        examples = {}
        for record in records:
            examples.setdefault(record["run"], record)
        lines.extend(markdown_table(list(examples.values())[:8], index))
        lines.extend(
            [
                f"The source file is `{audit_path}/master-results.csv`.",
                "",
                f"See the {results_link} for all result rows and model names.",
                "",
            ]
        )
    lines.extend(
        [
            "## Cross-project comparison",
            "",
            "The classification lectures and the vision-language lecture use different label sets.",
            "The diffusion lectures use image quality metrics. The explanation lectures use fidelity metrics.",
            "Compare values only within groups with the same evaluation procedure.",
            "",
            "## Resource-use comparison",
            "",
            "Wall time uses the start and finish timestamps for each successful execution.",
            "For a resumed run, wall time covers the last execution segment.",
            "The master table also gives the recorded training and inference time for each result row.",
            "Video memory refers to the peak allocation recorded by the experiment.",
            "The row count gives the number of measurements. One run can produce multiple rows.",
            "",
        ]
    )
    lines.extend(
        write_table(
            "Resource-use maxima by lecture",
            [
                ("lecture", "Lecture", ""),
                ("rows", "Rows", "d"),
                ("longest", "Longest wall time (s)", ""),
                ("peak", "Peak video memory (GiB)", ""),
            ],
            resource_rows(rows),
            8,
        )
    )
    lines.extend(
        [
            f"The source file is `{audit_path}/master-results.csv`.",
            "",
            "## Reproducibility assessment",
            "",
            "The audit traced each result row to the saved configuration and result file.",
            "The audit also checked the environment, hardware, execution log, and Git commit.",
            "",
            "## Limitations",
            "",
            "The project uses fixed subsets for expensive experiments.",
            f"The failure inventory contains {audit['failed_runs']} failed runs.",
            f"See the lecture reports and the {failure_link} for the causes.",
            "",
            "The original Lecture 02 classifier guidance run stopped at a nonfinite gradient.",
            "The retry used the saved denoiser checkpoint and completed the guidance comparison.",
            "The release stores the original error log and the retry measurements.",
            "The Lecture 01 guidance smoke test has metric files and an execution log.",
            "The smoke audit records the absence of a separate preflight detail file.",
            "",
            "## Threats to validity",
            "",
            "Small sample counts increase uncertainty in metrics for generated images.",
            "Explanation metrics depend on the background data and perturbation method.",
            "",
            "## Conclusion",
            "",
            "Use the recorded metrics to assess each method under the stated conditions.",
            "",
            "## Future work",
            "",
            "Repeat expensive comparisons with more seeds and larger evaluation subsets.",
            "",
            "## References",
            "",
            "The authors give the data sources in the data set summary.",
            "See the method sources in each lecture report.",
            "- [ASD-STE100 Simplified Technical English, Issue 9](https://www.asd-ste100.org/about_STE.html).",
            "",
            "## Appendixes",
            "",
            f"See the {results_link}, the {failure_link}, and the [reproduction guide](REPRODUCTION_GUIDE.md).",
            "",
            STATEMENT,
            "",
        ]
    )
    if pending:
        count_line = (
            "One full configuration still requires evidence."
            if pending == 1
            else f"{pending} full configurations still require evidence."
        )
        index = lines.index("## Limitations") + 2
        lines[index:index] = [
            count_line,
            f"See the {coverage_link} for the current status.",
            "",
            "The project has no measured values for the pending configurations.",
            "",
        ]
    args.destination.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
