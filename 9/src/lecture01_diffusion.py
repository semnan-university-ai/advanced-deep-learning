import argparse
import csv
import json
import resource
import time
from pathlib import Path

import torch
import yaml
from diffusers import (
    DDIMScheduler,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    UNet2DModel,
)
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torchvision.utils import save_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    root = args.output_dir
    seed = config["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    train = datasets.MNIST(
        "datasets/torchvision",
        train=True,
        download=True,
        transform=transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        ),
    )
    assert len(train) == 60000
    image, label = train[0]
    assert (
        image.shape == (1, 28, 28)
        and image.min() >= -1
        and image.max() <= 1
        and 0 <= label <= 9
    )
    smoke = config["mode"] == "smoke"
    if smoke:
        train = Subset(
            train,
            torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))[
                :32
            ],
        )
    loader = DataLoader(train, batch_size=config["batch_size"], pin_memory=True)
    schedule = DDPMScheduler(
        num_train_timesteps=config["timesteps"], beta_schedule=config["beta_schedule"]
    )
    model = UNet2DModel(
        sample_size=28,
        in_channels=1,
        out_channels=1,
        block_out_channels=(16, 32),
        layers_per_block=1,
        norm_num_groups=4,
        add_attention=False,
        down_block_types=("DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D"),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    rng = torch.Generator(device=device).manual_seed(seed)
    start_epoch, offset, step, training_seconds = 0, 0, 0, 0.0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.set_state(state["rng"])
        start_epoch, step = state["epoch"], state["step"]
        offset = state.get("offset", 0)
        training_seconds = state["training_seconds"]

    def make_batch(x, generator):
        noise = torch.randn(x.shape, generator=generator, device=device)
        t = torch.randint(
            config["timesteps"], (len(x),), device=device, generator=generator
        )
        return schedule.add_noise(x, noise, t), noise, t

    def loss_for(batch):
        noisy, noise, t = batch
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = model(noisy, t).sample
            assert prediction.shape == noise.shape
            loss = F.mse_loss(prediction, noise)
        if not loss.isfinite():
            raise RuntimeError("Nonfinite denoising loss.")
        return loss

    if smoke and start_epoch == 0:
        x = next(iter(loader))[0].to(device)
        batch = make_batch(x, torch.Generator(device=device).manual_seed(seed))
        original = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        losses = []
        for _ in range(24):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(batch)
            losses.append(loss.item())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        if losses[-1] >= 0.8 * losses[0]:
            raise RuntimeError(
                f"Fixed-pair denoising loss did not decrease enough: {losses[0]} -> {losses[-1]}"
            )
        model.load_state_dict(original)
        optimizer.state.clear()
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        (root / "preflight.json").write_text(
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
                },
                indent=2,
            )
        )

    accumulation = config["gradient_accumulation"]
    with SummaryWriter(str(root / "tensorboard")) as writer:
        for epoch in range(start_epoch, config["epochs"]):
            model.train()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            for i, (x, _) in enumerate(loader):
                if epoch == start_epoch and i < offset:
                    continue
                loss = loss_for(make_batch(x.to(device, non_blocking=True), rng))
                group = min(
                    accumulation, len(loader) - i // accumulation * accumulation
                )
                scaler.scale(loss / group).backward()
                running_loss += loss.detach().item()
                if (i + 1) % accumulation == 0 or i + 1 == len(loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    writer.add_scalar("train/noise_mse", running_loss / group, step)
                    running_loss = 0.0
                    if step % 125 == 0:
                        temporary = root / "latest.tmp"
                        torch.save(
                            {
                                "model": model.state_dict(),
                                "optimizer": optimizer.state_dict(),
                                "scaler": scaler.state_dict(),
                                "epoch": epoch,
                                "step": step,
                                "offset": i + 1,
                                "rng": rng.get_state(),
                                "training_seconds": training_seconds
                                + time.perf_counter()
                                - start,
                            },
                            temporary,
                        )
                        temporary.replace(root / "latest.pt")
                if (i + 1) % 2000 == 0:
                    print(
                        f"epoch={epoch + 1} examples={i + 1}/{len(loader)}", flush=True
                    )
            torch.cuda.synchronize()
            training_seconds += time.perf_counter() - start
            temporary = root / "latest.tmp"
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch + 1,
                    "step": step,
                    "rng": rng.get_state(),
                    "training_seconds": training_seconds,
                },
                temporary,
            )
            temporary.replace(root / "latest.pt")

    model.eval()
    results = []
    for sampler, scheduler_class, count in (
        ("DDPM", DDPMScheduler, config["timesteps"] if not smoke else 4),
        ("DDIM", DDIMScheduler, 20 if not smoke else 4),
        ("DPM-Solver", DPMSolverMultistepScheduler, 10 if not smoke else 4),
    ):
        solver = scheduler_class.from_config(schedule.config)
        sampler_rng = torch.Generator(device=device).manual_seed(seed + 1)
        initial_rng = torch.Generator(device=device).manual_seed(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            samples = []
            for _ in range(16 if not smoke else 2):
                solver.set_timesteps(count, device=device)
                sample = torch.randn(
                    (1, 1, 28, 28), generator=initial_rng, device=device
                )
                for t in solver.timesteps:
                    with torch.autocast("cuda", dtype=torch.float16):
                        prediction = model(sample, t).sample
                    sample = solver.step(
                        prediction.float(), t, sample, generator=sampler_rng
                    ).prev_sample
                samples.append(sample)
            images = torch.cat(samples).clamp(-1, 1).add(1).div(2).cpu()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        name = sampler.lower()
        torch.save(images, root / f"{name}-images.pt")
        save_image(images, root / f"{name}-samples.png", nrow=4)
        results.append(
            {
                "dataset": "MNIST",
                "dataset_version": "Original training split",
                "dataset_license": config["dataset_license"],
                "seed": seed,
                "model": "Small UNet2DModel",
                "model_license": "Project-trained model",
                "variance_schedule": config["beta_schedule"],
                "sampler": sampler,
                "sampling_steps": count,
                "sample_count": len(images),
                "train_count": len(train),
                "inference_seconds": elapsed,
                "training_seconds": training_seconds,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_system_memory_bytes": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                * 1024,
                "parameter_count": sum(p.numel() for p in model.parameters()),
            }
        )
    (root / "metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    with (root / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
