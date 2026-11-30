import argparse
import csv
import json
import math
import time
import resource
from pathlib import Path

import torch
import yaml
from diffusers import DDPMScheduler, UNet2DModel
from torch import nn
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from torchvision.utils import save_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.output_dir
    seed = cfg["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    model = (
        UNet2DModel(
            sample_size=28,
            in_channels=1,
            out_channels=1,
            block_out_channels=(16, 32),
            layers_per_block=1,
            norm_num_groups=4,
            add_attention=False,
            down_block_types=("DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D"),
        )
        .to(device)
        .eval()
    )
    classifier = (
        nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(1024, 10),
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    for module, path in (
        (model, cfg["denoiser_checkpoint"]),
        (classifier, cfg["classifier_checkpoint"]),
    ):
        module.load_state_dict(
            torch.load(path, weights_only=True, map_location="cpu")["model"]
        )
    model.requires_grad_(False)
    scheduler = DDPMScheduler(
        num_train_timesteps=100, beta_schedule="squaredcos_cap_v2"
    )
    scheduler.set_timesteps(cfg["sampling_steps"], device=device)
    alpha_bar = scheduler.alphas_cumprod.to(device)
    beta = scheduler.betas.to(device)
    data = MNIST(
        "datasets/torchvision", train=False, download=True, transform=ToTensor()
    )
    rng = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        bound = []
        indices = torch.randperm(
            len(data), generator=torch.Generator().manual_seed(seed)
        )[: cfg["bound_images"]]
        for index in indices.tolist():
            clean, label = data[index]
            assert clean.shape == (1, 28, 28) and 0 <= label < 10
            clean = clean.unsqueeze(0).to(device) * 2 - 1
            prior = (
                alpha_bar[-1] * clean.square()
                - alpha_bar[-1]
                - torch.log1p(-alpha_bar[-1])
            )
            val = prior.mean() / 2
            for t in range(100):
                eps = torch.randn(clean.shape, generator=rng, device=device)
                noisy = alpha_bar[t].sqrt() * clean + (1 - alpha_bar[t]).sqrt() * eps
                with torch.autocast("cuda", dtype=torch.float16):
                    prediction = model(noisy, t).sample.float()
                assert prediction.shape == clean.shape and prediction.isfinite().all()
                x0 = (
                    (noisy - (1 - alpha_bar[t]).sqrt() * prediction)
                    / alpha_bar[t].sqrt()
                ).clamp(-1, 1)
                if t > 0:
                    posterior_variance = (
                        beta[t] * (1 - alpha_bar[t - 1]) / (1 - alpha_bar[t])
                    )
                    coefficient = beta[t] * alpha_bar[t - 1].sqrt() / (1 - alpha_bar[t])
                    val += (
                        coefficient.square()
                        * (clean - x0).square().mean()
                        / (2 * posterior_variance)
                    )
                else:

                    sigma = beta[0].sqrt()
                    upper = torch.special.ndtr((clean - x0 + 1 / 255) / sigma)
                    lower = torch.special.ndtr((clean - x0 - 1 / 255) / sigma)
                    upper = torch.where(clean >= 1, 1, upper)
                    lower = torch.where(clean <= -1, 0, lower)
                    val -= (upper - lower).clamp_min(1e-30).log().mean()
            bound.append(
                {"index": index, "bound_bits_per_dimension": (val / math.log(2)).item()}
            )

    rows, scores = [], []
    for scale in (0.0, cfg["guidance_scale"]):
        noise = torch.Generator(device=device).manual_seed(seed + 1)
        step_noise = torch.Generator(device=device).manual_seed(seed + 2)
        labels, images = [], []
        start = time.perf_counter()
        for i in range(cfg["samples"]):
            target = i % 10
            sample = torch.randn((1, 1, 28, 28), device=device, generator=noise)
            for t in scheduler.timesteps:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    pred = model(sample, t).sample.float()
                if scale:
                    with torch.enable_grad():
                        x = sample.detach().requires_grad_(True)
                        estimated_clean = (
                            x - (1 - alpha_bar[t]).sqrt() * pred
                        ) / alpha_bar[t].sqrt()
                        logits = classifier((estimated_clean.clamp(-1, 1) + 1) / 2)
                        score = logits.log_softmax(-1)[0, target]
                        (grad,) = torch.autograd.grad(score, x)
                        assert grad.isfinite().all() and score.isfinite()
                    pred = pred - scale * (1 - alpha_bar[t]).sqrt() * grad.detach()
                sample = scheduler.step(
                    pred, t, sample, generator=step_noise
                ).prev_sample
            with torch.no_grad():
                image = sample.clamp(-1, 1).add(1).div(2)
                actual = classifier(image).argmax().item()
            scores.append(
                {
                    "scale": scale,
                    "index": i,
                    "target": target,
                    "classifier_prediction": actual,
                }
            )
            images.append(image.cpu())
            labels.append(actual == target)
        image_tensor = torch.cat(images)
        elapsed = time.perf_counter() - start
        torch.save(image_tensor, out / f"guidance-{scale:g}.pt")
        save_image(image_tensor, out / f"guidance-{scale:g}.png", nrow=5)
        rows.append(
            {
                "dataset": "MNIST",
                "dataset_version": "Original MNIST train/test split",
                "dataset_license": cfg["dataset_license"],
                "model": "Small UNet2DModel with clean-image classifier guidance",
                "model_license": "Project-trained model",
                "seed": seed,
                "scale": scale,
                "classifier_target_match": sum(labels) / len(labels),
                "mean_bound_bits_per_dimension": sum(
                    r["bound_bits_per_dimension"] for r in bound
                )
                / len(bound),
                "inference_seconds": elapsed,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_system_memory_bytes": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                * 1024,
                "parameter_count": sum(
                    p.numel()
                    for module in (model, classifier)
                    for p in module.parameters()
                ),
            }
        )
    for name, records in (
        ("metrics", rows),
        ("bound", bound),
        ("guidance-scores", scores),
    ):
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (out / "metrics.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
