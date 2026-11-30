import argparse
import collections
import csv
import json
import shutil
import statistics
from pathlib import Path

from collect_results import collect, save_csv

TITLES = {
    "03": "Stable Diffusion and Latent Diffusion",
    "04": "Explainable Artificial Intelligence",
    "05": "Local Interpretable Model-Agnostic Explanations",
    "06": "Shapley Additive Explanations",
    "07": "Vision-Language Models",
}
METHODS = {
    "03": [
        "Low-Rank Adaptation (LoRA) updates a small set of model parameters.",
        "The comparison uses the same prompts and initial noise for each treatment.",
        "The report groups results by data set, treatment, guidance scale, and number of inference steps.",
        "CLIPScore measures agreement between an image and its prompt.",
        "The Stable Diffusion pipeline uses classifier-free guidance for text conditioning.",
        "The Lecture 02 experiment isolates classifier guidance on the compact latent denoiser.",
        "The resource test measures one denoising update in each image space.",
        "The safety filter can return a black image. The metrics include black images from the safety filter.",
    ],
    "04": [
        "The tabular experiment measures how closely a decision tree reproduces model predictions.",
        "The image experiment removes pixels with the largest attributions and measures the change in confidence.",
        "The image experiment measures a derivative in the direction of the brightness concept.",
        "The CIFAR-10 evaluation images lack pixel annotations. The experiment does not estimate localization quality.",
        "A separate experiment trains two variational autoencoders on generated squares.",
        "The experiment varies the position and brightness of each square independently.",
        "The mutual information gap measures how distinctly the latent variables encode each known factor.",
        "A larger beta increases the penalty on the latent distribution relative to reconstruction.",
    ],
    "05": [
        "Local Interpretable Model-Agnostic Explanations (LIME) fit a local surrogate to perturbed inputs.",
        "The custom tabular method measures fidelity on held-out perturbations.",
        "The package surrogate and the custom surrogate use the same held-out perturbations.",
        "The LIME tabular method reports fidelity on its fitting data.",
        "The image comparison measures the change in confidence after removal of important regions.",
    ],
    "06": [
        "Shapley Additive Explanations (SHAP) assign contributions to individual features.",
        "The local accuracy check measures the residual after addition of all contributions to the baseline.",
        "The feature removal experiment ranks features on training rows before model refitting.",
        "The Adult Income audit reports rates for groups in the test data.",
        "The audit measures associations. The audit does not establish causation.",
    ],
    "07": [
        "Visual Question Answering (VQA) predicts an answer for an image and a question.",
        "The evaluation uses a fixed subset of each official data split.",
        "The VQA v2 procedure selects 256 training questions and 128 validation questions.",
        "The procedure sorts the question identifiers by the SHA-256 hash of seed 42 and the identifier.",
        "The acquisition records give the exact selection rule and the download dates.",
        "See `environment/vqa-v2-acquisition.json` and `environment/coco2017-acquisition.json`.",
        "The VQA Consortium licenses the annotations under Creative Commons Attribution 4.0.",
        "Each COCO image has its own license.",
        "The retrieval experiment treats every caption for an image as a valid match.",
        "The quantization comparison uses the same model, prompts, and data split.",
        "The masked image measurements use COCO 2017 validation images.",
        "The source images and reconstruction grid stay on the server in the masked-image-full run directory.",
    ],
}
FIELDS = {
    "03": (
        ("clip_score", "CLIPScore"),
        ("kid_mean", "Kernel Inception Distance"),
        ("lpips_reconstruction", "Perceptual reconstruction distance"),
        ("mean_update_seconds", "Denoising update time in seconds"),
        ("adapter_bytes", "Adapter size in bytes"),
        ("inference_seconds", "Generation time in seconds"),
        ("peak_vram_bytes", "Peak video memory in bytes"),
    ),
    "04": (
        ("accuracy", "Accuracy"),
        ("global_surrogate_fidelity", "Surrogate fidelity"),
        ("lime_mean_fidelity_r2", "LIME fidelity"),
        ("lime_mean_stability", "LIME stability"),
        ("completeness_abs_residual", "Attribution completeness residual"),
        ("brightness_probe_accuracy", "Brightness probe accuracy"),
        ("confidence_reduction", "Confidence reduction"),
        ("concept_directional_derivative", "Concept directional derivative"),
        ("mutual_information_gap", "Mutual information gap"),
        ("reconstruction_mse", "Reconstruction mean squared error"),
    ),
    "05": (
        ("fidelity_r2", "Surrogate fidelity"),
        ("sparsity", "Nonzero features"),
        ("seed_stability_jaccard", "Feature overlap across seeds"),
        (
            "random_pixel_confidence_reduction",
            "Confidence reduction for matched random pixel masks",
        ),
        ("confidence_reduction", "Confidence reduction"),
        ("explanation_seconds", "Explanation time in seconds"),
    ),
    "06": (
        ("accuracy", "Accuracy"),
        ("max_local_accuracy_error", "Maximum local accuracy error"),
        ("accuracy_change", "Accuracy change after feature removal"),
        ("shap_vs_permutation_top10_jaccard", "Overlap with permutation importance"),
        ("shap_vs_lime_top10_jaccard", "Overlap with LIME"),
        ("deep_explainer_max_residual", "Maximum DeepExplainer residual"),
    ),
    "07": (
        ("accuracy", "Accuracy"),
        ("recall_at_1", "Recall at 1"),
        ("recall_at_5", "Recall at 5"),
        ("recall_at_10", "Recall at 10"),
        ("vqa_accuracy", "VQA accuracy"),
        ("bleu", "BLEU"),
        ("rouge_l", "ROUGE-L"),
        ("cider_d", "CIDEr-D with local tokenization"),
        ("meteor", "METEOR"),
        ("clip_score", "CLIPScore"),
        ("masked_top1_accuracy", "Masked token top-1 accuracy"),
        ("masked_patch_mse", "Masked patch mean squared error"),
        ("detection_precision", "Detection precision"),
        ("detection_recall", "Detection recall"),
        ("mean_matched_mask_iou", "Mean intersection over union for matched masks"),
        ("throughput", "Examples per second"),
        ("peak_vram_bytes", "Peak video memory in bytes"),
        ("model_size_bytes", "Model size in bytes"),
        ("adapter_bytes", "Adapter size in bytes"),
    ),
}
SOURCES = {
    "03": [
        (
            "Stable Diffusion model card",
            "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5",
        ),
        ("Latent Diffusion paper", "https://arxiv.org/abs/2112.10752"),
        ("LoRA paper", "https://arxiv.org/abs/2106.09685"),
    ],
    "04": [
        ("Integrated Gradients paper", "https://arxiv.org/abs/1703.01365"),
        ("Grad-CAM paper", "https://arxiv.org/abs/1610.02391"),
        ("TCAV paper", "https://proceedings.mlr.press/v80/kim18d.html"),
        (
            "Chen et al. Isolating Sources of Disentanglement in Variational Autoencoders",
            "https://arxiv.org/abs/1802.04942",
        ),
    ],
    "05": [("LIME paper", "https://arxiv.org/abs/1602.04938")],
    "06": [
        ("SHAP paper", "https://arxiv.org/abs/1705.07874"),
        ("Adult Income data set", "https://archive.ics.uci.edu/dataset/2/adult"),
        (
            "Breast Cancer Wisconsin Diagnostic data set",
            "https://archive.ics.uci.edu/dataset/17/breast+cancer",
        ),
    ],
    "07": [
        ("CLIP paper", "https://proceedings.mlr.press/v139/radford21a.html"),
        ("BLIP paper", "https://arxiv.org/abs/2201.12086"),
        ("CLIPScore paper", "https://arxiv.org/abs/2104.08718"),
        (
            "Goyal et al. Making the V in VQA Matter. CVPR 2017",
            "https://visualqa.org/download.html",
        ),
        (
            "VQA Consortium annotation license and software terms",
            "https://visualqa.org/terms.html",
        ),
        (
            "Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014",
            "https://cocodataset.org/",
        ),
        (
            "COCO terms and image-specific licenses",
            "https://cocodataset.org/dataset/termsofuse.htm",
        ),
    ],
}
FIGURES = {
    "03": [
        (
            "oxford-pet-lora-full",
            "cross-attention.png",
            "cross-attention-source.pt",
            "Stable Diffusion cross-attention to prompt tokens",
        )
    ],
    "04": [
        ("cifar-xai-full-42", "maps.png", "*-maps.npz", "Input and attribution maps"),
        (
            "cifar-vit-full-42",
            "attention.png",
            "attention-source.npz",
            "Vision Transformer patch attention",
        ),
    ],
    "05": [
        ("cifar-lime-full-42", "*-slic.png", "{stem}-source.npz", "SLIC region removal")
    ],
    "06": [
        (
            "adult-shap-full-42/logistic",
            "beeswarm.png",
            "plot-source.npz",
            "Adult Income logistic regression SHAP values",
        )
    ],
    "07": [
        (
            "clip-retrieval-full",
            "embedding-plot.png",
            "embedding-plot-source.csv",
            "CLIP image and caption embeddings",
        ),
        (
            "clip-classification-full",
            "attention.png",
            "attention-source.npz",
            "CLIP attention to image patches",
        ),
    ],
}

STATEMENT = (
    "This document was prepared with the writing principles of ASD-STE100 Simplified Technical English, Issue 9. "
    "A qualified human reviewer must complete the final compliance assessment."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", choices=TITLES)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    number = args.number
    root = args.root.resolve(strict=True)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    runs, failures = collect(root, "lecture_" + number)
    full = [row for row in runs if "-full" in row["run"]]
    save_csv(
        output / "full-results.csv",
        full,
        ("run", "dataset", "model", "seed", "raw_result_path"),
    )

    failure_rows = []
    for row in failures:
        log = root / row["execution_log"]
        tail = (
            log.read_text(errors="replace").splitlines()[-8:] if log.is_file() else []
        )
        failure_rows.append(
            row
            | {
                "diagnostic": row.get("error")
                or next((line.strip() for line in reversed(tail) if line.strip()), "")
            }
        )
    save_csv(
        output / "failed-runs.csv",
        failure_rows,
        ("run", "exit_code", "diagnostic", "execution_log"),
    )

    groups = collections.defaultdict(list)
    for row in full:
        for metric, label in FIELDS[number]:
            value = row.get(metric)
            if type(value) not in (int, float):
                continue
            name = row["model"].rsplit("/", 1)[-1]
            qualifiers = [
                str(row[key])
                for key in (
                    "explainer",
                    "treatment",
                    "segmentation",
                    "fidelity_protocol",
                    "direction",
                    "space",
                )
                if row.get(key)
            ]
            if "guidance_scale" in row:
                qualifiers += [
                    f"scale {row['guidance_scale']}",
                    f"{row['steps']} steps",
                ]
            model = ", ".join([name, *qualifiers])
            groups[row["dataset"], model, label].append(value)
    summaries = [
        {
            "dataset": dataset,
            "method": method,
            "metric": metric,
            "observation_count": len(values),
            "mean": statistics.fmean(values),
            "minimum": min(values),
            "maximum": max(values),
        }
        for (dataset, method, metric), values in sorted(groups.items())
    ]
    save_csv(
        output / "summary-source.csv",
        summaries,
        (
            "dataset",
            "method",
            "metric",
            "observation_count",
            "mean",
            "minimum",
            "maximum",
        ),
    )
    sensitivity = collections.defaultdict(list)
    if number == "05":
        for row in full:
            if row.get("fidelity_protocol") == "same held-out neighborhood":
                key = (
                    row["model"],
                    row["explainer"],
                    row["perturbations"],
                    row["kernel_width"],
                    row["feature_count"],
                )
                sensitivity[key].append(row["fidelity_r2"])
        sensitivity_rows = [
            {
                "model": model,
                "explainer": explainer,
                "perturbations": count,
                "kernel_width": width,
                "feature_count": features,
                "observations": len(values),
                "mean_fidelity": statistics.fmean(values),
            }
            for (model, explainer, count, width, features), values in sorted(
                sensitivity.items()
            )
        ]
        save_csv(
            output / "sensitivity-source.csv",
            sensitivity_rows,
            (
                "model",
                "explainer",
                "perturbations",
                "kernel_width",
                "feature_count",
                "observations",
                "mean_fidelity",
            ),
        )
    doc = [
        f"# Lecture {number} {TITLES[number]}",
        "",
        "## Method",
        "",
        "The server uses one NVIDIA Tesla V100 with 16 GB of video memory.",
        *METHODS[number],
        "",
        "## Observed results",
        "",
    ]
    if number == "03" and any("clip_score" in row for row in full):
        clip_rows = [r for r in full if "clip_score" in r]
        doc += [
            "Table 1 shows the matched model evaluations.",
            "",
            "Table 1. Base model and adapter results.",
            "",
            "| Data | Arm | Scale | Steps | Score | KID | Sec. |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in clip_rows:
            dataset = "Pet" if row["dataset"] == "Oxford-IIIT Pet" else "COCO"
            treatment = "LoRA" if row["treatment"] == "adapter" else "Base"
            doc.append(
                f"| {dataset} | {treatment} | {row['guidance_scale']:g} | {row['steps']} | "
                f"{row['clip_score']:.3f} | {row['kid_mean']:.3f} | {row['inference_seconds']:.2f} |"
            )
        doc += [
            "",
            "Pet means Oxford-IIIT Pet. COCO means MS COCO 2017 Captions.",
            "KID means Kernel Inception Distance. Score refers to CLIPScore.",
            "The last column gives total generation time in seconds for one arm.",
            "",
            "See [the source table](summary-source.csv) for memory, reconstruction, and denoising results.",
            "",
        ]
    elif summaries:
        doc += [
            "Table 1 shows the means for the recorded methods.",
            "Use the source table for the observation count and range.",
            "",
            "Table 1. Mean results for the recorded methods.",
            "",
            "| Data set | Method | Metric | Mean |",
            "| --- | --- | --- | ---: |",
        ]
        shown = summaries if len(summaries) <= 48 else summaries[:24]
        doc += [
            f"| {row['dataset']} | {row['method']} | {row['metric']} | {row['mean']:.5g} |"
            for row in shown
        ]
        doc += [
            "",
            "See [the source table](summary-source.csv) for every measured group.",
            "",
        ]
    else:
        doc += ["The run inventory contains no passed full result.", ""]
    table = 1
    if number == "04":
        factor_rows = [row for row in full if "mutual_information_gap" in row]
        if factor_rows:
            table += 1
            doc += [
                "Table 2 shows the factor and reconstruction measurements.",
                "",
                "Table 2. Factor separation by model and seed.",
                "",
                "| Objective | Seed | Information gap | Image error |",
                "| --- | ---: | ---: | ---: |",
            ]
            for row in factor_rows:
                doc.append(
                    f"| {row['treatment']} | {row['seed']} | {row['mutual_information_gap']:.4f} | "
                    f"{row['reconstruction_mse']:.5f} |"
                )
            doc += [
                "",
                "The source file is [the full results table](full-results.csv).",
                "",
                "The metrics describe factor separation and reconstruction on generated squares.",
                "The CIFAR-10 brightness probe measures brightness predictability.",
                "",
            ]
    if number == "07":
        vqa = [row for row in full if "vqa_accuracy" in row]
        if vqa:
            table += 1
            doc += [
                f"Table {table} compares the Visual Question Answering (VQA) model variants.",
                "",
                f"Table {table}. VQA v2 results on the same validation questions.",
                "",
                "| Model variant | Questions | Accuracy | Seconds | Peak memory (MiB) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            for row in vqa:
                doc.append(
                    f"| {row['treatment']} | {row['test_count']} | {row['vqa_accuracy']:.4f} | "
                    f"{row['inference_seconds']:.2f} | {row['peak_vram_bytes'] / (1024 ** 2):.1f} |"
                )
            doc += [
                "",
                "The source file is [the full results table](full-results.csv).",
                "",
                "Accuracy uses ten reference answers per question and local text normalization.",
                "The accuracy values apply to the selected questions under local scoring.",
                "",
            ]
    figure = 0
    for run, pattern, source_pattern, title in FIGURES.get(number, []):
        directory = root / "experiments" / f"lecture_{number}" / run
        images = sorted(directory.glob(pattern))
        if not images:
            continue
        image = images[0]
        if source_pattern == "*-maps.npz":
            with (directory / "metrics.csv").open(newline="") as stream:
                first = next(csv.DictReader(stream))["test_index"]
            source_pattern = f"{first}-maps.npz"
        sources = sorted(directory.glob(source_pattern.format(stem=image.stem)))
        if not sources:
            raise ValueError(f"Missing source data for {image}")
        figure += 1
        target = f"figure-{figure}.png"
        shutil.copyfile(image, output / target)
        source = sources[0].relative_to(root)
        doc += [
            f"Figure {figure} shows the measured output.",
            f"The source file is `{source}`.",
            "",
            f"![{title}]({target})",
            "",
            f"Figure {figure}. {title}.",
            "",
        ]
    if number == "05" and sensitivity:
        doc += [
            "## Sensitivity analysis",
            "",
            "The matched runs evaluate both surrogates on the same held-out perturbations.",
            "The [sensitivity results](sensitivity-source.csv) give the mean fidelity for each configuration.",
            "",
        ]
    if number == "07":
        reviewed = (
            root / "experiments/lecture_07/blip-captioning-full/caption-review.csv"
        )
        if reviewed.is_file():
            shutil.copyfile(reviewed, output / "caption-review.csv")
            doc += [
                "## Caption review",
                "",
                "A visual check compared selected captions with their source images.",
                "The [caption review](caption-review.csv) records the count and object errors.",
                "The review gives selected examples of prediction errors.",
                "",
            ]
    doc += [
        "See [the full results](full-results.csv) for the individual metrics and their source files.",
        "",
        "## Failures",
        "",
        f"The failure inventory contains {len(failures)} failed runs.",
        "See `failed-runs.csv` for the diagnostics and log paths.",
        "",
        "Review the execution checklist for prerequisite issues and planned runs.",
        "",
        "## Interpretation",
        "",
        "Compare measurements only when the data, preprocessing, and metric definition match.",
        "",
        "## Sources",
        "",
    ]
    doc += [f"- [{label}]({source})." for label, source in SOURCES[number]]
    doc += ["", STATEMENT, ""]
    (output / "report.md").write_text("\n".join(doc), encoding="utf-8")
    print(
        json.dumps({"lecture": number, "full_rows": len(full), "failed": len(failures)})
    )


if __name__ == "__main__":
    main()
