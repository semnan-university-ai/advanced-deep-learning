import argparse
import json
import time
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import mark_boundaries, quickshift, slic
from sklearn.metrics import r2_score

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from xai_common import finish, peak_bytes, write_rows
from xai_image import (
    CHECKPOINT,
    load_classifier,
    load_images,
    probabilities,
    select_indices,
)


def segment(image, method, seed):
    if method == "slic":
        labels = slic(image, n_segments=32, compactness=10, sigma=0.5, start_label=0)
    else:
        labels = quickshift(image, kernel_size=1.5, max_dist=6, ratio=0.5, rng=seed)
    return np.unique(labels, return_inverse=True)[1].reshape(image.shape[:2])


def heldout_fidelity(
    image, segments, features, intercept, coef, mask_color, predict, label, seed
):
    rng = np.random.default_rng(seed)
    shape = (256, int(segments.max()) + 1)
    binary = rng.integers(0, 2, size=shape)
    masked = np.where(binary[:, segments, None], image[None], mask_color)
    predicted = predict(masked)[:, label]
    estimated = intercept + binary[:, features] @ coef
    weights = np.exp(-((1 - np.sqrt(binary.mean(1))) ** 2) / (2 * 0.25**2))
    return r2_score(predicted, estimated, sample_weight=weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.output_dir
    seed = cfg["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    model, data = load_classifier(device), load_images()
    image_ids = select_indices(len(data), cfg["image_count"], seed)
    predict = lambda images: probabilities(model, device, images)
    state = json.loads(args.resume.read_text()) if args.resume else {}
    rows, done = state.get("rows", []), set(state.get("done", []))
    for index, method in product(image_ids, ("slic", "quickshift")):
        identifier = f"{index}-{method}"
        if identifier in done:
            continue
        tensor, actual = data[index]
        image = tensor.permute(1, 2, 0).numpy().astype(np.float64)
        label = int(predict(image[None])[0].argmax())
        start = time.perf_counter()
        segments = segment(image, method, seed)
        assert segments.shape == image.shape[:2] and np.unique(segments).size > 1
        mask_color = 0.5
        explainer = LimeImageExplainer(random_state=seed)
        explanation = explainer.explain_instance(
            image,
            predict,
            labels=(label,),
            top_labels=None,
            num_features=cfg["feature_count"],
            num_samples=cfg["perturbations"],
            hide_color=mask_color,
            segmentation_fn=lambda _: segments,
            batch_size=32,
        )
        importance = explanation.local_exp[label]
        repeat = LimeImageExplainer(random_state=seed + 10000).explain_instance(
            image,
            predict,
            labels=(label,),
            top_labels=None,
            num_features=cfg["feature_count"],
            num_samples=cfg["perturbations"],
            hide_color=mask_color,
            segmentation_fn=lambda _: segments,
            batch_size=32,
        )
        first_features = {feature for feature, weight in importance if weight != 0}
        repeat_features = {
            feature for feature, weight in repeat.local_exp[label] if weight != 0
        }
        union = first_features | repeat_features
        stability = len(first_features & repeat_features) / len(union) if union else 1.0
        features = [feature for feature, _ in importance]
        coef = np.asarray([weight for _, weight in importance])
        selected = [feature for feature, weight in importance if weight > 0][:5]
        fidelity = heldout_fidelity(
            image,
            segments,
            features,
            explanation.intercept[label],
            coef,
            mask_color,
            predict,
            label,
            seed + 10000,
        )
        masked = image.copy()
        masked[np.isin(segments, selected)] = mask_color

        selected_pixels = np.isin(segments, selected)
        pixel_count = int(selected_pixels.sum())
        rng = np.random.default_rng(seed + 20000 + index)
        controls = []
        masks = []
        for _ in range(16):
            random_mask = np.zeros(segments.size, dtype=bool)
            random_mask[rng.choice(segments.size, pixel_count, replace=False)] = True
            random_mask = random_mask.reshape(segments.shape)
            masks.append(random_mask)
            controls.append(np.where(random_mask[..., None], mask_color, image))
        confidence = predict([image, masked, *controls])[:, label]
        before, after = confidence[:2].tolist()
        control_reduction = before - float(confidence[2:].mean())
        elapsed = time.perf_counter() - start
        fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.6), layout="constrained")
        for axis, picture, title in zip(
            axes,
            (image, mark_boundaries(image, segments), masked),
            ("Input", method, "Top regions removed"),
            strict=True,
        ):
            axis.imshow(picture)
            axis.set_title(title)
            axis.axis("off")
        fig.savefig(out / f"{identifier}.png", dpi=140)
        plt.close(fig)
        np.savez_compressed(
            out / f"{identifier}-source.npz",
            input=image,
            masked=masked,
            segments=segments,
            features=features,
            weights=coef,
            removed=selected,
            repeat_features=np.array(sorted(repeat_features)),
            random_masks=np.stack(masks),
            control_confidences=confidence[2:],
        )
        row = {
            "dataset": "CIFAR-10",
            "dataset_version": "Original Python batch release",
            "dataset_license": "https://cave.cs.toronto.edu/kriz/cifar.html",
            "model": "compact-cnn-v1",
            "model_license": "Project-trained model",
            "seed": seed,
            "explainer": "LIME image",
            "segmentation": method,
            "test_index": index,
            "truth": actual,
            "predicted_class": label,
            "segment_count": int(segments.max()) + 1,
            "fidelity_r2": float(fidelity),
            "fit_fidelity_r2": float(explanation.score),
            "confidence_before": before,
            "confidence_after": after,
            "confidence_reduction": before - after,
            "sparsity": int(np.count_nonzero(coef)),
            "removed_count": len(selected),
            "seed_stability_jaccard": stability,
            "repeat_seed": seed + 10000,
            "random_pixel_confidence_reduction": control_reduction,
            "removed_fraction": float(np.isin(segments, selected).mean()),
            "inference_seconds": elapsed,
            "peak_vram_bytes": torch.cuda.max_memory_allocated(device),
            "peak_system_memory_bytes": peak_bytes(),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "classifier_checkpoint": CHECKPOINT,
        }
        assert np.isfinite(
            list(value for value in row.values() if type(value) is float)
        ).all()
        rows.append(row)
        done.add(identifier)
        temporary = out / "latest.tmp"
        temporary.write_text(
            json.dumps({"rows": rows, "done": sorted(done)}, allow_nan=False)
        )
        temporary.replace(out / "latest.json")
    if cfg["mode"] == "smoke":
        (out / "preflight.json").write_text(
            json.dumps(
                {
                    "dataset": "passed",
                    "output_shape": "passed",
                    "forward": "passed",
                    "loss": "finite surrogate R-squared",
                    "backward": "frozen classifier; the original training run validated backward",
                    "overfit": "frozen classifier; the original training run validated overfit",
                }
            )
        )
    finish(out, rows)
    write_rows(
        out / "region-removal.csv",
        [
            {
                k: row[k]
                for k in (
                    "test_index",
                    "segmentation",
                    "confidence_before",
                    "confidence_after",
                    "confidence_reduction",
                    "removed_fraction",
                )
            }
            for row in rows
        ],
    )


if __name__ == "__main__":
    main()
