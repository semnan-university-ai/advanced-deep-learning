import argparse
import shutil
from pathlib import Path

from collect_results import collect, save_csv
from plot_sampler_comparison import plot_comparison
from report_lecture01 import STATEMENT, write_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows, failures = collect(root, "lecture_02")
    full = [row for row in rows if row["run"].endswith("-full")]
    save_csv(
        output / "full-results.csv",
        full,
        ("run", "dataset", "model", "seed", "raw_result_path"),
    )
    save_csv(
        output / "failed-runs.csv", failures, ("run", "exit_code", "execution_log")
    )
    report = [
        "# Lecture 02 Diffusion Model Techniques",
        "",
        "The experiments use one NVIDIA Tesla V100 with 16 GB of video memory.",
        "The training scripts use batch size 1 and gradient accumulation.",
        "",
        "## Method",
        "",
        "A denoising diffusion probabilistic model (DDPM) predicts noise.",
        "The model learns from a fixed subset of the CIFAR-10 training split.",
        "DDIM means denoising diffusion implicit model.",
        "The DDPM and DDIM samplers use the same model within each schedule.",
        "The sampling runs use the same initial noise for matched comparisons.",
        "",
        "The variational autoencoder (VAE) encodes images into smaller arrays.",
        "The latent denoiser operates on the arrays. The VAE decodes each result.",
        "Classifier-free guidance (CFG) combines conditional and unconditional predictions.",
        "Classifier guidance uses a gradient from the classifier.",
        "",
        "FID means Fréchet Inception Distance. KID means Kernel Inception Distance.",
        "LPIPS means Learned Perceptual Image Patch Similarity.",
        "MSE means mean squared error.",
        "The FID and KID calculations use the same image resize and feature model.",
        "",
        "## Observed results",
        "",
    ]
    templates = [
        (
            "Pixel-space sampler metrics",
            lambda row: row.get("space") == "pixel" and row["dataset"] == "CIFAR-10",
            [
                ("schedule_label", "Curve", ""),
                ("sampler", "Sampler", ""),
                ("steps", "Steps", "d"),
                ("fid", "FID", ".2f"),
                ("kid_mean", "KID", ".4f"),
                ("inference_seconds", "Seconds", ".2f"),
            ],
        ),
        (
            "CelebA sampler metrics",
            lambda row: row.get("space") == "pixel" and row["dataset"] == "CelebA",
            [
                ("sampler", "Sampler", ""),
                ("steps", "Steps", "d"),
                ("fid", "FID", ".2f"),
                ("kid_mean", "KID", ".4f"),
                ("inference_seconds", "Seconds", ".2f"),
            ],
        ),
        (
            "Latent-space guidance metrics",
            lambda row: row.get("space") == "latent",
            [
                ("guidance_method", "Guidance", ""),
                ("guidance_scale", "Scale", ".1f"),
                ("fid", "FID", ".2f"),
                ("kid_mean", "KID", ".4f"),
                ("inference_seconds", "Seconds", ".2f"),
            ],
        ),
        (
            "VAE reconstruction metrics",
            lambda row: "reconstruction_mse" in row,
            [
                ("dataset", "Data set", ""),
                ("reconstruction_mse", "MSE", ".4f"),
                ("lpips", "LPIPS", ".4f"),
                ("inference_seconds", "Seconds", ".2f"),
            ],
        ),
        (
            "Score and consistency sampling time",
            lambda row: row.get("model") in {"score_sde", "consistency"},
            [
                ("model", "Method", ""),
                ("sampling_steps", "Steps", "d"),
                ("train_count", "Training images", "d"),
                ("inference_seconds", "Seconds", ".2f"),
            ],
        ),
        (
            "Teacher and student sampling metrics",
            lambda row: "mse_vs_teacher" in row,
            [
                ("steps", "Steps", "d"),
                ("mse_vs_teacher", "MSE from teacher", ".4f"),
                ("inference_seconds", "Seconds", ".2f"),
            ],
        ),
    ]
    display_rows = [
        row
        | {
            "schedule_label": {"linear": "Linear", "squaredcos_cap_v2": "Cosine"}.get(
                row.get("variance_schedule"), row.get("variance_schedule", "")
            )
        }
        for row in full
    ]
    index = 0
    for title, condition, columns in templates:
        matching = [row for row in display_rows if condition(row)]
        if matching:
            index += 1
            report.extend(write_table(title, columns, matching, index))
    figure_specs = (
        (
            "cifar-ddpm-linear-full/ddim-20-grid.png",
            "Twenty-step linear DDIM samples",
            "cifar-ddpm-linear-full/ddim-20-images.pt",
        ),
        (
            "cifar-ddpm-squaredcos_cap_v2-full/ddim-20-grid.png",
            "Twenty-step cosine DDIM samples",
            "cifar-ddpm-squaredcos_cap_v2-full/ddim-20-images.pt",
        ),
        (
            "cifar-vae-full/reconstruction-grid.png",
            "CIFAR-10 reconstruction pairs",
            "cifar-vae-full/reconstruction-images.pt",
        ),
        (
            "cifar-distill-full/ddim-10-grid.png",
            "Ten-step student samples",
            "cifar-distill-full/ddim-10-images.pt",
        ),
        (
            "cifar-consistency-full/samples.png",
            "One-step consistency samples",
            "cifar-consistency-full/images.pt",
        ),
        (
            "cifar-score_sde-full/samples.png",
            "Score model samples",
            "cifar-score_sde-full/images.pt",
        ),
    )
    figure = 0
    base = root / "experiments" / "lecture_02"
    schedules = {
        row.get("variance_schedule")
        for row in full
        if row.get("space") == "pixel" and row["dataset"] == "CIFAR-10"
    }
    if schedules >= {"linear", "squaredcos_cap_v2"}:
        image, source = plot_comparison(base, output)
        figure += 1
        source_path = source.resolve().relative_to(root)
        report += [
            f"Figure {figure} shows sampling time and FID for the two variance schedules.",
            f"The source file is `{source_path}`.",
            "",
            f"![CIFAR-10 sampler comparison]({image.name})",
            "",
            f"Figure {figure}. CIFAR-10 sampler comparison.",
            "",
        ]
    for image, title, source in figure_specs:
        if not (base / image).is_file() or not (base / source).is_file():
            continue
        figure += 1
        file = f"figure-{figure}.png"
        if source.endswith("/images.pt"):
            import torch
            from torchvision.utils import save_image

            samples = torch.load(base / source, map_location="cpu", weights_only=True)
            save_image(samples[:16], output / file, nrow=4)
        else:
            shutil.copyfile(base / image, output / file)
        report += [
            f"Figure {figure} shows the generated image grid.",
            f"The source file is `{(base / source).relative_to(root)}`.",
            "",
            f"![{title}]({file})",
            "",
            f"Figure {figure}. {title}.",
            "",
        ]
    report += [
        "See `full-results.csv` for all observed metrics and the source files.",
        "",
        "## Failures and limitations",
        "",
        "See `failed-runs.csv` for experiments with a recorded failure.",
        "Small sample counts limit comparisons with published FID and KID values.",
        "",
    ]
    if any(row.get("classifier_precision") == "FP32" for row in full):
        report += [
            "The first classifier-guidance run stopped at a nonfinite gradient.",
            "The retry used the completed denoiser checkpoint.",
            "The classifier-guided arm used FP32 to predict noise.",
            "The arm applied a smooth limit to the latent estimate before decoding.",
            "",
        ]
    report += [
        "Use CelebA only for academic noncommercial research.",
        "The release gives metrics for CelebA. All CelebA images remain on the server.",
        "See `environment/celeba-acquisition.json` for the release, download date, and subset procedure.",
        "See the CelebA run directories under `experiments/lecture_02/` for local image files.",
        "",
    ]
    report += [
        "## Sources",
        "",
        "- CIFAR-10. https://cave.cs.toronto.edu/kriz/cifar.html",
        "- Liu, Luo, Wang, and Tang. Deep Learning Face Attributes in the Wild. ICCV 2015.",
        "- [CelebA noncommercial research agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html#agreement).",
        "",
        STATEMENT,
        "",
    ]
    (output / "report.md").write_text("\n".join(report))


if __name__ == "__main__":
    main()
