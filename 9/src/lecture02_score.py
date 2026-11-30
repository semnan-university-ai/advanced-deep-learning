import argparse
import csv
import json
import resource
import time
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torchvision.utils import save_image


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(4, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 3, 3, padding=1),
        )

    def forward(self, image, time):
        time = time.reshape(-1, 1, 1, 1)
        return self.network(
            torch.cat(
                [image, time.expand(-1, 1, image.shape[2], image.shape[3])], dim=1
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    folder = args.output_dir
    seed = cfg["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    rng = torch.Generator(device=device).manual_seed(seed)
    dataset = datasets.CIFAR10(
        "datasets/torchvision",
        train=True,
        download=True,
        transform=transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ]
        ),
    )
    assert len(dataset) == 50000 and dataset[0][0].shape == (3, 32, 32)
    indices = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(seed)
    )[: cfg["examples"]]
    (folder / "subset-indices.json").write_text(json.dumps(indices.tolist()) + "\n")
    data = DataLoader(Subset(dataset, indices), batch_size=1)
    model = Denoiser().to(device)
    teacher = Denoiser().to(device).requires_grad_(False)
    teacher.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    score = cfg["method"] == "score_sde"
    sigma_min, sigma_max = 0.01, 20.0
    log_ratio = __import__("math").log(sigma_max / sigma_min)

    def sigma(t):
        return sigma_min * torch.exp(log_ratio * t)

    offset = step = 0
    seconds = 0.0
    if args.resume:
        checkpoint = torch.load(args.resume, weights_only=True, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        teacher.load_state_dict(checkpoint["teacher"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        rng.set_state(checkpoint["rng"])
        offset, step, seconds = (
            checkpoint["offset"],
            checkpoint["step"],
            checkpoint["seconds"],
        )

    def loss_for(clean, noise, t):
        with torch.autocast("cuda", dtype=torch.float16):
            if score:
                std = sigma(t)
                noisy = clean + std * noise
                prediction = model(noisy / (1 + std.square()).sqrt(), t)

                target = noise
            else:
                previous = (t - 1 / 16).clamp_min(0)
                noisy = clean + t * noise
                prediction = (1 - t) * noisy + t * model(noisy, t)
                with torch.no_grad():
                    less_noisy = clean + previous * noise
                    target = (1 - previous) * less_noisy + previous * teacher(
                        less_noisy, previous
                    )
            assert prediction.shape == clean.shape
            loss = nn.functional.mse_loss(prediction, target)
        assert loss.isfinite()
        return loss

    if cfg["mode"] == "smoke" and not args.resume:
        clean = next(iter(data))[0].to(device)
        noise = torch.randn(clean.shape, device=device, generator=rng)
        t = torch.full((1, 1, 1, 1), 0.5, device=device)
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        losses = []
        for _ in range(64):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(clean, noise, t)
            losses.append(loss.item())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            assert all(
                p.grad is not None and p.grad.isfinite().all()
                for p in model.parameters()
            )
            scaler.step(optimizer)
            scaler.update()
        if losses[-1] >= losses[0] * 0.9:
            raise RuntimeError(f"Fixed-pair check failed: {losses[0]} -> {losses[-1]}")
        model.load_state_dict(state)
        optimizer.state.clear()
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        (folder / "preflight.json").write_text(
            json.dumps(
                {
                    "dataset": "passed",
                    "output_shape": "passed",
                    "loss": "passed",
                    "forward": "passed",
                    "backward": "passed",
                    "overfit": "passed",
                    "initial_loss": losses[0],
                    "final_loss": losses[-1],
                }
            )
        )
    accumulation = cfg["gradient_accumulation"]
    begin = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    running = 0.0
    with SummaryWriter(str(folder / "tensorboard"), purge_step=step or None) as writer:
        for index, (image, _) in enumerate(data):
            if index < offset:
                continue
            clean = image.to(device)
            noise = torch.randn(clean.shape, device=device, generator=rng)
            t = (
                torch.randint(1, 17, (1, 1, 1, 1), generator=rng, device=device).float()
                / 16
            )
            loss = loss_for(clean, noise, t)
            group = min(accumulation, len(data) - index // accumulation * accumulation)
            scaler.scale(loss / group).backward()
            running += loss.item()
            if (index + 1) % accumulation == 0 or index + 1 == len(data):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for target, current in zip(
                        teacher.parameters(), model.parameters(), strict=True
                    ):
                        target.lerp_(current, 0.01)
                step += 1
                writer.add_scalar("train/mse", running / group, step)
                running = 0.0
                if step % 100 == 0 or index + 1 == len(data):
                    temporary = folder / "checkpoint.tmp"
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "teacher": teacher.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scaler": scaler.state_dict(),
                            "rng": rng.get_state(),
                            "step": step,
                            "offset": index + 1,
                            "seconds": seconds + time.perf_counter() - begin,
                        },
                        temporary,
                    )
                    temporary.replace(folder / "latest.pt")
    torch.cuda.synchronize()
    seconds += time.perf_counter() - begin
    sampling = torch.Generator(device=device).manual_seed(seed + 1)
    begin = time.perf_counter()
    samples = []
    inference_steps = cfg["sampling_steps"] if score else 1
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(cfg["sample_count"]):
            image = torch.randn((1, 3, 32, 32), generator=sampling, device=device)
            if score:
                image = image * sigma_max
                dt = 1 / inference_steps
                for i in range(inference_steps):
                    t = torch.full((1, 1, 1, 1), 1 - i * dt, device=device)
                    std = sigma(t)
                    g2 = 2 * log_ratio * std.square()
                    eps = model(image / (1 + std.square()).sqrt(), t).float()
                    image = image - g2 * eps / std * dt
                    if i + 1 < inference_steps:
                        image = image + (g2 * dt).sqrt() * torch.randn(
                            image.shape, device=device, generator=sampling
                        )
            else:
                image = model(image, torch.ones(1, device=device)).float()
            assert image.isfinite().all()
            samples.append(image.cpu())
    inference = time.perf_counter() - begin
    images = torch.cat(samples).clamp(-1, 1).add(1).div(2)
    torch.save(images, folder / "images.pt")
    save_image(images, folder / "samples.png", nrow=4)
    result = {
        "dataset": "CIFAR-10",
        "dataset_version": "Original Python batch training split",
        "dataset_license": cfg["dataset_license"],
        "model": cfg["method"],
        "model_license": "Project-trained demonstration",
        "seed": seed,
        "train_count": len(data),
        "sampling_steps": inference_steps,
        "training_seconds": seconds,
        "checkpoint_bytes": (folder / "latest.pt").stat().st_size,
        "inference_seconds": inference,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "peak_system_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    (folder / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    with (folder / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)


if __name__ == "__main__":
    main()
