import argparse
import json
from pathlib import Path

CHECKS = {
    1: (
        "accuracy",
        "label_spreading_accuracy",
        "mean_test_reward",
        "classifier_target_match",
        "variance_schedule",
        "mean_bound_bits_per_dimension",
    ),
    2: (
        "fid",
        "kid_mean",
        "reconstruction_mse",
        "lpips",
        "mse_vs_teacher",
        "guidance_method",
    ),
    3: (
        "clip_cosine",
        "kid_mean",
        "lpips_reconstruction",
        "adapter_bytes",
        "mean_update_seconds",
    ),
    4: (
        "global_surrogate_fidelity",
        "lime_mean_stability",
        "concept_directional_derivative",
        "completeness_abs_residual",
        "brightness_probe_accuracy",
        "mutual_information_gap",
    ),
    5: ("fidelity_r2", "sparsity", "confidence_reduction", "removed_fraction"),
    6: (
        "max_local_accuracy_error",
        "deep_explainer_max_residual",
        "accuracy_change",
        "shap_vs_permutation_top10_jaccard",
    ),
    7: (
        "accuracy",
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "masked_top1_accuracy",
        "masked_patch_mse",
        "detection_precision",
        "mean_matched_mask_iou",
        "vqa_accuracy",
        "bleu",
        "rouge_l",
        "cider_d",
        "meteor",
        "clip_score",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = {}
    for number, required in CHECKS.items():
        slug = f"lecture_{number:02d}"
        observed, passed = set(), []
        for candidate in sorted(
            (args.root / "experiments" / slug).glob("*/status.json")
        ):
            if "-full" not in candidate.parent.name:
                continue
            if json.loads(candidate.read_text())["state"] != "passed":
                continue
            metric_path = candidate.with_name("metrics.json")
            record = json.loads(metric_path.read_text())
            for row in record if isinstance(record, list) else [record]:
                observed.update(key for key, value in row.items() if value is not None)
            passed.append(str(metric_path.relative_to(args.root)))
        audit[slug] = {
            "passed_full_result_files": passed,
            "present": sorted(set(required) & observed),
            "missing": sorted(set(required) - observed),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2) + "\n")
    for slug, entry in audit.items():
        print(
            slug,
            len(entry["passed_full_result_files"]),
            "full result files;",
            "missing evidence types:",
            ", ".join(entry["missing"]) or "none",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
