import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot_comparison(args.runs, args.output)


def plot_comparison(runs: Path, output: Path):
    arms = ("linear", "squaredcos_cap_v2")
    labels = {"linear": "Linear", "squaredcos_cap_v2": "Cosine"}
    rows = []
    for schedule in arms:
        folder = runs / f"cifar-ddpm-{schedule}-full"
        if json.loads((folder / "status.json").read_text())["state"] != "passed":
            raise ValueError(f"Expected a passed run at {folder}")
        for row in json.loads((folder / "metrics.json").read_text()):
            rows.append(
                {
                    key: row[key]
                    for key in (
                        "variance_schedule",
                        "sampler",
                        "steps",
                        "samples",
                        "inference_seconds",
                        "fid",
                    )
                }
            )
    output.mkdir(parents=True, exist_ok=True)
    source = output / "sampler-comparison-source.csv"
    with source.open("w", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), layout="constrained")
    palette = {"linear": "#1e5c91", "squaredcos_cap_v2": "#a44b20"}
    for schedule in arms:
        for sampler in ("DDPM", "DDIM"):
            series = sorted(
                (
                    row
                    for row in rows
                    if row["variance_schedule"] == schedule
                    and row["sampler"] == sampler
                ),
                key=lambda row: row["steps"],
            )
            x = [row["steps"] for row in series]
            for axis, metric, title in zip(
                axes,
                ("inference_seconds", "fid"),
                ("Sampling time (seconds)", "Fréchet Inception Distance"),
                strict=True,
            ):
                axis.plot(
                    x,
                    [row[metric] for row in series],
                    marker="o",
                    linestyle="-" if sampler == "DDPM" else "--",
                    label=f"{labels[schedule]} {sampler}",
                    color=palette[schedule],
                )
                axis.set(
                    xlabel="Sampling steps",
                    ylabel=title,
                    xscale="log",
                    xticks=x,
                    xticklabels=x,
                )
                axis.grid(alpha=0.22)
    axes[0].legend(fontsize=8, frameon=False)
    image = output / "sampler-comparison.png"
    fig.savefig(image, dpi=180)
    plt.close(fig)
    return image, source


if __name__ == "__main__":
    main()
