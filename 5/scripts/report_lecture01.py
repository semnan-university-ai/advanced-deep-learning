import argparse
import csv
import json
import shutil
from pathlib import Path

from collect_results import collect, save_csv

STATEMENT = (
    "This document was prepared with the writing principles of ASD-STE100 Simplified Technical English, Issue 9. "
    "A qualified human reviewer must complete the final compliance assessment."
)


def write_table(title, fields, rows, number):
    return [
        f"Table {number} shows {title.lower()}.",
        "",
        f"Table {number}. {title}.",
        "",
        "| " + " | ".join(label for _, label, _ in fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
        *(
            "| " + " | ".join(format(row[key], spec) for key, _, spec in fields) + " |"
            for row in rows
        ),
        "",
    ]


def build(root, output):
    results, failed = collect(root, "lecture_01")
    results = [r for r in results if "-full" in r["run"]]
    output.mkdir(parents=True, exist_ok=True)
    save_csv(
        output / "full-results.csv",
        results,
        ("run", "dataset", "model", "seed", "raw_result_path"),
    )
    save_csv(
        output / "failed-runs.csv",
        failed,
        ("run", "exit_code", "error", "execution_log"),
    )
    lines = [
        "# Lecture 01 Learning Methods and Diffusion",
        "",
        "The experiment host uses one NVIDIA Tesla V100 GPU with 16 GB of video memory.",
        "GPU means graphics processing unit. Run GPU experiments in sequence on CUDA device 0.",
        "",
        "## Method",
        "",
        "A convolutional neural network (CNN) learns to classify MNIST and CIFAR-10 images.",
        "The ResNet18 comparison uses the same image preprocessing for all three training methods.",
        "Feature extraction updates the output layer. Fine-tuning updates the pretrained model.",
        "The random initialization run trains the same architecture.",
        "",
        "The autoencoder learns to reconstruct the MNIST training images.",
        "K-Means finds groups in the training embeddings. An embedding is a vector of model features.",
        "The label spreading run uses a graph of the training embeddings.",
        "The baseline uses the same ten percent of training labels.",
        "Both methods use a separate test split.",
        "",
        "A deep Q-network (DQN) predicts the reward of each action in CartPole-v1.",
        "The evaluation uses episodes with seeds outside the training seed range.",
        "",
        "A denoising diffusion probabilistic model (DDPM) learns to predict Gaussian noise.",
        "The diffusion experiments use linear and cosine variance schedules.",
        "DDIM means denoising diffusion implicit model.",
        "DPM-Solver uses a different numerical method to reduce the number of sampling steps.",
        "The diffusion runs use batch size 1 and gradient accumulation.",
        "",
        "The guidance demonstration applies the classifier to each estimated clean image.",
        "The bound combines the terminal prior, reverse transition terms, and the decoder term.",
        "",
        "## Observed results",
        "",
    ]
    comparisons = [
        (
            "Classification results",
            [
                ("run", "Run", ""),
                ("accuracy", "Accuracy", ".4f"),
                ("macro_precision", "Precision", ".4f"),
                ("macro_recall", "Recall", ".4f"),
                ("macro_f1", "F1", ".4f"),
            ],
        ),
        (
            "Clustering and semi-supervised results",
            [
                ("seed", "Seed", "d"),
                ("silhouette", "Silhouette", ".4f"),
                ("nmi", "NMI", ".4f"),
                ("ari", "ARI", ".4f"),
                ("labeled_baseline_accuracy", "Baseline accuracy", ".4f"),
                ("label_spreading_accuracy", "Label spreading accuracy", ".4f"),
            ],
        ),
        (
            "CartPole test rewards",
            [("seed", "Seed", "d"), ("mean_test_reward", "Mean test reward", ".2f")],
        ),
        (
            "Classifier guidance results",
            [
                ("scale", "Scale", ".1f"),
                ("classifier_target_match", "Target match", ".3f"),
                ("mean_bound_bits_per_dimension", "Bound (bits per dimension)", ".3f"),
            ],
        ),
        (
            "Diffusion sampling times",
            [
                ("variance_schedule", "Schedule", ""),
                ("sampler", "Sampler", ""),
                ("sampling_steps", "Steps", "d"),
                ("sample_count", "Images", "d"),
                ("inference_seconds", "Time (s)", ".3f"),
            ],
        ),
    ]
    lines += [
        "NMI means normalized mutual information. ARI means adjusted Rand index.",
        "",
    ]
    number = 0
    for title, fields in comparisons:
        rows = [row for row in results if all(key in row for key, _, _ in fields)]
        if rows:
            number += 1
            lines.extend(write_table(title, fields, rows, number))
    figures = [
        (
            "cartpole-full-42/reward.png",
            "CartPole training rewards",
            "cartpole-full-42/training-rewards.csv",
        ),
        (
            "ddpm-linear-full/ddim-samples.png",
            "Linear schedule DDIM samples",
            "ddpm-linear-full/ddim-images.pt",
        ),
        (
            "ddpm-squaredcos_cap_v2-full/ddim-samples.png",
            "Cosine schedule DDIM samples",
            "ddpm-squaredcos_cap_v2-full/ddim-images.pt",
        ),
        (
            "guidance-full/guidance-1.png",
            "Classifier guidance samples",
            "guidance-full/guidance-1.pt",
        ),
    ]
    count = 0
    for relative, title, source in figures:
        image = root / "experiments" / "lecture_01" / relative
        if not image.is_file():
            continue
        count += 1
        filename = f"figure-{count}.png"
        shutil.copyfile(image, output / filename)
        lines.extend(
            [
                f"Figure {count} shows {title.lower()}.",
                f"The source file is `experiments/lecture_01/{source}`.",
                "",
                f"![{title}]({filename})",
                "",
                f"Figure {count}. {title}.",
                "",
            ]
        )
    lines += [
        "See `full-results.csv` for the result file paths and resource measurements.",
        "",
        "## Failures",
        "",
        "See `failed-runs.csv` for the failure records and execution logs.",
        "",
    ]
    if any((root / "logs").glob("lecture01-classifiers.attempt1.log")):
        lines.extend(
            [
                "The first classifier launch stopped at a Python indentation error.",
                "The second launch queried GPU memory before initialization.",
                "The corrected classifier runs completed.",
                "",
            ]
        )
    if any("ddpm" in row["run"] for row in failed):
        lines.extend(
            [
                "The first diffusion smoke tests reused the solver state between images.",
                "The retry initializes the solver before each image.",
                "",
            ]
        )
    if any("transfer" in row["run"] for row in failed):
        lines += [
            "The initial ResNet18 smoke tests queried GPU memory before initialization.",
            "The retry initializes the CUDA device before reading the memory counter.",
            "",
        ]
    lines += [
        "## Interpretation",
        "",
        "Compare results only for runs with the same data split and preprocessing.",
        "A lower sampling time does not measure image quality.",
        "",
        "## Sources",
        "",
        "- MNIST distribution. https://github.com/cvdfoundation/mnist",
        "- CIFAR-10 distribution. https://cave.cs.toronto.edu/kriz/cifar.html",
        "",
        STATEMENT,
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.root.resolve(), args.output)


if __name__ == "__main__":
    main()
