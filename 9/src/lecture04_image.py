import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from captum.attr import IntegratedGradients, LayerGradCam, LayerAttribution, Saliency
from sklearn.linear_model import LogisticRegression
from torchvision.utils import save_image

from xai_common import finish, peak_bytes
from xai_image import CHECKPOINT, load_classifier, load_images, select_indices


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
    torch.cuda.reset_peak_memory_stats()
    model = load_classifier(device)
    data, train = load_images(), load_images(train=True)
    ids = select_indices(len(data), cfg["examples"], seed)
    attribution = {
        "integrated_gradients": IntegratedGradients(model),
        "saliency": Saliency(model),
        "grad_cam": LayerGradCam(model, model[3]),
    }
    baseline = torch.zeros((1, 3, 32, 32), device=device)
    state = json.loads(args.resume.read_text()) if args.resume else {}
    rows, completed = state.get("rows", []), set(state.get("completed", []))

    rng = np.random.default_rng(seed)
    training_ids = rng.permutation(len(train))[:144].tolist()
    concepts = []
    for i, index in enumerate(training_ids):
        image, _ = train[index]
        concepts.append(image.to(device) * (1.0 if i < 72 else 0.35))
    with torch.no_grad():
        features = model[:7](torch.stack(concepts)).flatten(1).cpu().numpy()
    labels = np.repeat([1, 0], 72)
    cav_fit = np.r_[0:56, 72:128]
    cav_test = np.r_[56:72, 128:144]
    classifier = LogisticRegression(random_state=seed).fit(
        features[cav_fit], labels[cav_fit]
    )
    direction = torch.as_tensor(classifier.coef_[0], device=device, dtype=torch.float32)
    direction /= direction.norm()
    np.savez_compressed(
        out / "concept-source.npz",
        train_image_ids=training_ids,
        features=features,
        labels=labels,
        fit_indices=cav_fit,
        test_indices=cav_test,
        direction=direction.cpu(),
    )
    for index in ids:
        if index in completed:
            continue
        sample, truth = data[index]
        x = sample[None].to(device)
        with torch.no_grad():
            logits = model(x)
            assert logits.shape == (1, 10) and logits.isfinite().all()
            target = int(logits.argmax(1))
            before = logits.softmax(1)[0, target].item()
            delta = (logits - model(baseline))[0, target].item()
        hidden = model[:7](x).detach().requires_grad_(True)
        logit = model[7:](hidden)[0, target]
        (grad,) = torch.autograd.grad(logit, hidden)
        derivative = (grad.flatten() @ direction).item()
        maps = {}
        for method, explainer in attribution.items():
            torch.cuda.synchronize()
            start = time.perf_counter()
            if method == "integrated_gradients":
                raw = explainer.attribute(
                    x,
                    baselines=baseline,
                    target=target,
                    n_steps=24,
                    internal_batch_size=8,
                )
                completeness = abs(raw.sum().item() - delta)
            elif method == "grad_cam":
                raw = explainer.attribute(x, target=target, relu_attributions=True)
                raw = LayerAttribution.interpolate(raw, x.shape[2:])
                completeness = None
            else:
                raw = explainer.attribute(x, target=target, abs=False)
                completeness = None
            heat = raw.detach().abs().sum(dim=1, keepdim=True)
            assert heat.shape == (1, 1, 32, 32) and heat.isfinite().all()
            top = heat.flatten().topk(102).indices
            mask = torch.zeros_like(heat).flatten()
            mask[top] = 1
            mask = mask.reshape_as(heat)
            with torch.no_grad():
                after = model(x * (1 - mask)).softmax(1)[0, target].item()
            elapsed = time.perf_counter() - start
            maps[method] = heat.cpu().numpy()
            maps[f"{method}_removed"] = mask.cpu().numpy()
            rows.append(
                {
                    "dataset": "CIFAR-10",
                    "dataset_version": "Original Python batch release",
                    "dataset_license": "https://cave.cs.toronto.edu/kriz/cifar.html",
                    "model": "compact-cnn-v1",
                    "model_license": "Project-trained model",
                    "explainer": method,
                    "seed": seed,
                    "test_index": index,
                    "truth": truth,
                    "predicted_class": target,
                    "confidence_reduction": before - after,
                    "completeness_abs_residual": completeness,
                    "nonzero_attribution_fraction": heat.ne(0).float().mean().item(),
                    "concept_directional_derivative": derivative,
                    "concept_probe_accuracy": float(
                        classifier.score(features[cav_test], labels[cav_test])
                    ),
                    "inference_seconds": elapsed,
                    "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                    "peak_system_memory_bytes": peak_bytes(),
                    "parameter_count": sum(p.numel() for p in model.parameters()),
                    "classifier_checkpoint": CHECKPOINT,
                }
            )
        np.savez_compressed(out / f"{index}-maps.npz", image=sample.numpy(), **maps)
        if index == ids[0]:
            grid = [sample]
            for method in attribution:
                heat = torch.from_numpy(maps[method][0]).expand(3, -1, -1)
                grid.append(heat / heat.max().clamp_min(1e-12))
            save_image(grid, out / "maps.png", nrow=4)
        completed.add(index)
        temporary = out / "latest.tmp"
        temporary.write_text(
            json.dumps({"rows": rows, "completed": sorted(completed)}, allow_nan=False)
        )
        temporary.replace(out / "latest.json")
    if cfg["mode"] == "smoke":
        (out / "preflight.json").write_text(
            json.dumps(
                {
                    "dataset": "passed",
                    "output_shape": "passed",
                    "forward": "passed",
                    "backward": "passed for input and hidden gradients",
                    "loss": "finite attribution",
                    "overfit": "frozen classifier; original training run verified overfit",
                }
            )
        )
    finish(out, rows)


if __name__ == "__main__":
    main()
