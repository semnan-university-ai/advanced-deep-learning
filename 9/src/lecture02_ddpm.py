import argparse
import csv
import json
import resource
import time
from pathlib import Path

import torch
from torch import nn
import yaml
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    DDPMScheduler,
    UNet2DConditionModel,
    UNet2DModel,
)
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, Normalize, ToTensor
from torchvision.utils import save_image


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def atomic_checkpoint(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    output = args.output_dir
    seed = config["seed"]
    smoke = config["mode"] == "smoke"
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    transform = Compose([ToTensor(), Normalize((0.5,) * 3, (0.5,) * 3)])
    train = CIFAR10(
        "datasets/torchvision", train=True, download=True, transform=transform
    )
    test = CIFAR10(
        "datasets/torchvision", train=False, download=True, transform=ToTensor()
    )
    assert len(train) == 50000 and len(test) == 10000
    image, label = train[0]
    assert (
        image.shape == (3, 32, 32)
        and -1 <= image.min() <= image.max() <= 1
        and 0 <= label <= 9
    )
    train_indices = torch.randperm(
        len(train), generator=torch.Generator().manual_seed(seed)
    )
    train_indices = train_indices[: config["train_examples"]].tolist()
    real_indices = torch.randperm(
        len(test), generator=torch.Generator().manual_seed(seed + 1)
    )
    real_indices = real_indices[: config["sample_count"]].tolist()
    save_json(
        output / "subset-indices.json", {"train": train_indices, "test": real_indices}
    )
    data = DataLoader(Subset(train, train_indices), batch_size=1, pin_memory=True)
    latent = config.get("space", "pixel") == "latent"
    conditioned = config.get("conditioned", False)
    shape = (4, 8, 8) if latent else (3, 32, 32)
    if latent:
        vae = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            latent_channels=4,
            sample_size=32,
            down_block_types=("DownEncoderBlock2D",) * 3,
            up_block_types=("UpDecoderBlock2D",) * 3,
            block_out_channels=(32, 64, 64),
            layers_per_block=1,
            norm_num_groups=8,
            mid_block_add_attention=False,
        ).to(device)
        vae.load_state_dict(
            torch.load(config["vae_checkpoint"], weights_only=True, map_location="cpu")[
                "model"
            ]
        )
        vae.eval().requires_grad_(False)
    common = {
        "sample_size": shape[1],
        "in_channels": shape[0],
        "out_channels": shape[0],
        "block_out_channels": (32, 64),
        "layers_per_block": 1,
        "norm_num_groups": 8,
    }
    if conditioned:
        model = UNet2DConditionModel(
            **common,
            cross_attention_dim=32,
            attention_head_dim=4,
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        )

        model.class_tokens = torch.nn.Embedding(11, 64)
    else:
        model = UNet2DModel(
            **common,
            add_attention=False,
            down_block_types=("DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D"),
        )
    model.to(device)

    def predict(noisy, t, labels):
        if conditioned:
            return model(
                noisy,
                t,
                encoder_hidden_states=model.class_tokens(labels).reshape(
                    len(noisy), 2, 32
                ),
            ).sample
        return model(noisy, t).sample

    def encode(clean):
        if not latent:
            return clean
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return vae.encode(clean).latent_dist.mode().float() * config["latent_scale"]

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    noise_rng = torch.Generator(device=device).manual_seed(seed + 2)
    schedule = DDPMScheduler(
        num_train_timesteps=config["timesteps"], beta_schedule=config["beta_schedule"]
    )
    step = offset = 0
    training = 0.0
    evaluation_checkpoint = config.get("evaluation_checkpoint")
    if args.resume and evaluation_checkpoint:
        raise ValueError(
            "Use a training resume or a completed checkpoint for evaluation."
        )
    if args.resume or evaluation_checkpoint:
        state = torch.load(
            args.resume or evaluation_checkpoint, map_location="cpu", weights_only=True
        )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        noise_rng.set_state(state["noise_rng"])
        offset, step, training = (
            state["offset"],
            state["step"],
            state["training_seconds"],
        )
        if evaluation_checkpoint and offset != config["checkpoint_training_examples"]:
            raise ValueError(
                "The evaluation checkpoint must cover the specified training subset."
            )

    def inputs(clean, labels, rng, dropout=True):
        clean = encode(clean)
        t = torch.randint(
            config["timesteps"], (len(clean),), device=device, generator=rng
        )
        noise = torch.randn(clean.shape, generator=rng, device=device)
        if conditioned and dropout:
            labels = torch.where(
                torch.rand(len(clean), generator=rng, device=device) < 0.15, 10, labels
            )
        return schedule.add_noise(clean, noise, t), t, noise, labels

    def objective(batch):
        noisy, t, noise, labels = batch
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = predict(noisy, t, labels)
            assert prediction.shape == noise.shape
            loss = mse_loss(prediction, noise)
        assert loss.isfinite()
        return loss

    if smoke and offset == 0:
        batch = inputs(
            image.unsqueeze(0).to(device),
            torch.tensor([label], device=device),
            torch.Generator(device=device).manual_seed(seed),
            dropout=False,
        )
        original = {name: p.detach().clone() for name, p in model.state_dict().items()}
        losses = []
        for _ in range(32):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(batch)
            losses.append(loss.item())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            assert all(
                p.grad is not None and p.grad.isfinite().all()
                for p in model.parameters()
            )
            scaler.step(optimizer)
            scaler.update()
        if losses[-1] >= 0.8 * losses[0]:
            raise RuntimeError(
                f"Fixed-example overfit failed: {losses[0]} -> {losses[-1]}"
            )
        model.load_state_dict(original)
        optimizer.state.clear()
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        save_json(
            output / "preflight.json",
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
        )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    accumulation = config["accumulation"]
    start = time.perf_counter()
    checkpoint = output / "latest.pt"
    with SummaryWriter(
        str(output / "tensorboard"), purge_step=step + 1 if step else None
    ) as writer:
        for index, (sample, labels) in enumerate(data):
            if index < offset:
                continue
            loss = objective(
                inputs(
                    sample.to(device, non_blocking=True), labels.to(device), noise_rng
                )
            )
            group_size = min(
                accumulation, len(data) - index // accumulation * accumulation
            )
            scaler.scale(loss / group_size).backward()
            total_loss += loss.item()
            if (index + 1) % accumulation and index + 1 != len(data):
                continue
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            writer.add_scalar("train/noise_mse", total_loss / group_size, step)
            total_loss = 0.0
            if step % 64 == 0 or index + 1 == len(data):
                torch.cuda.synchronize()
                atomic_checkpoint(
                    checkpoint,
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "noise_rng": noise_rng.get_state(),
                        "offset": index + 1,
                        "step": step,
                        "training_seconds": training + time.perf_counter() - start,
                    },
                )
                print(f"trained {index + 1}/{len(data)} examples")
    torch.cuda.synchronize()
    training += time.perf_counter() - start
    if evaluation_checkpoint:
        training = state["training_seconds"]

    from cleanfid.features import build_feature_extractor
    from cleanfid.resize import build_resizer
    from torchmetrics.image.kid import KernelInceptionDistance

    inception = build_feature_extractor("clean", device=device, use_dataparallel=False)
    resize = build_resizer("clean")

    def extract(images):
        with torch.inference_mode():
            features = []
            for x in images:
                pixels = x.mul(255).round().byte().permute(1, 2, 0).numpy()
                resized = (
                    torch.from_numpy(resize(pixels))
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device)
                )
                features.append(inception(resized).cpu().reshape(1, -1))
        return torch.cat(features)

    real = extract(test[index][0] for index in real_indices)
    torch.save(real, output / "real-inception-features.pt")

    def fid_from_features(real_features, fake_features):

        a, b = real_features.double(), fake_features.double()
        a_mean, b_mean = a.mean(0), b.mean(0)
        a = (a - a_mean) / (len(a) - 1) ** 0.5
        b = (b - b_mean) / (len(b) - 1) ** 0.5
        return (
            (
                (a_mean - b_mean).square().sum()
                + a.square().sum()
                + b.square().sum()
                - 2 * torch.linalg.svdvals(a @ b.T).sum()
            )
            .clamp_min(0)
            .item()
        )

    if conditioned:
        classifier = (
            nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1),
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
        state = torch.load(
            config["classifier_checkpoint"], map_location="cpu", weights_only=True
        )
        classifier.load_state_dict(state["model"])
        cumulative_alpha = schedule.alphas_cumprod.to(device)

    model.eval()
    rows = []
    steps = (
        [4]
        if smoke
        else ([20] if conditioned else [10, 20, 50, 100, config["timesteps"]])
    )
    if evaluation_checkpoint:
        steps = [config["evaluation_steps"]]
    arms = (
        (
            ("DDIM", DDIMScheduler, "CFG", 0.0),
            ("DDIM", DDIMScheduler, "CFG", 1.0),
            ("DDIM", DDIMScheduler, "CFG", 3.0),
            ("DDIM", DDIMScheduler, "classifier", 1.0),
        )
        if conditioned
        else (
            ("DDPM", DDPMScheduler, "none", 0.0),
            ("DDIM", DDIMScheduler, "none", 0.0),
        )
    )
    for name, kind, guidance_type, guidance in arms:
        sampler = kind.from_config(
            schedule.config, timestep_spacing="linspace", clip_sample=not latent
        )
        for count in steps:
            sampling_rng = torch.Generator(device=device).manual_seed(seed + 3)
            step_rng = torch.Generator(device=device).manual_seed(seed + 4)
            generated = []
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                for index in range(config["sample_count"]):
                    label = torch.tensor([index % 10], device=device)
                    null_label = torch.full_like(label, 10)
                    sample = torch.randn(
                        (1, *shape), generator=sampling_rng, device=device
                    )
                    sampler.set_timesteps(count, device=device)
                    for t in sampler.timesteps:
                        stable_guidance = guidance_type == "classifier" and config.get(
                            "classifier_fp32", False
                        )
                        with torch.autocast(
                            "cuda", dtype=torch.float16, enabled=not stable_guidance
                        ):
                            if conditioned:
                                null = predict(sample, t, null_label).float()
                                if guidance_type == "CFG":
                                    conditional = predict(sample, t, label).float()
                                    pred = null + guidance * (conditional - null)
                                else:
                                    pred = null
                            else:
                                pred = predict(sample, t, label)
                        if guidance_type == "classifier":
                            with torch.enable_grad():
                                x = sample.detach().requires_grad_(True)
                                alpha = cumulative_alpha[t]
                                clean = (x - (1 - alpha).sqrt() * pred) / alpha.sqrt()
                                if stable_guidance:
                                    limit = config["classifier_latent_limit"]
                                    clean = limit * (clean / limit).tanh()
                                decoded = vae.decode(
                                    clean / config["latent_scale"]
                                ).sample
                                logits = classifier(decoded.clamp(-1, 1).add(1).div(2))
                                (gradient,) = torch.autograd.grad(
                                    logits.log_softmax(1)[0, label[0]], x
                                )
                                if not gradient.isfinite().all():
                                    raise FloatingPointError(
                                        f"Nonfinite classifier gradient at sample {index}, timestep {int(t)}."
                                    )
                            pred = pred - guidance * (1 - alpha).sqrt() * gradient
                        sample = sampler.step(
                            pred.float(), t, sample, generator=step_rng
                        ).prev_sample
                    if latent:
                        with torch.autocast("cuda", dtype=torch.float16):
                            sample = vae.decode(
                                sample / config["latent_scale"]
                            ).sample.float()
                    generated.append(sample.clamp(-1, 1).add(1).div(2).cpu())
            elapsed = time.perf_counter() - start
            images = torch.cat(generated)
            stem = (
                f"{name.lower()}-{count}-{guidance_type}-{guidance:g}"
                if conditioned
                else f"{name.lower()}-{count}"
            )
            torch.save(images, output / f"{stem}-images.pt")
            save_image(images[:16], output / f"{stem}-grid.png", nrow=4)
            record = {
                "dataset": "CIFAR-10",
                "dataset_version": "Original Python batch release",
                "dataset_license": config["dataset_license"],
                "model": "Compact image U-Net",
                "model_license": "Project-trained model",
                "seed": seed,
                "variance_schedule": config["beta_schedule"],
                "sampler": name,
                "steps": count,
                "space": "latent" if latent else "pixel",
                "guidance_method": guidance_type,
                "guidance_scale": guidance,
                "training_examples": config.get(
                    "checkpoint_training_examples", len(train_indices)
                ),
                "samples": len(images),
                "training_seconds": training,
                "inference_seconds": elapsed,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_system_memory_bytes": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                * 1024,
                "checkpoint_bytes": Path(evaluation_checkpoint or checkpoint)
                .stat()
                .st_size,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "fid_protocol": "Clean-FID Inception, 2048 features, matching held-out and generated sample counts",
            }
            if evaluation_checkpoint:
                record["evaluation_checkpoint"] = evaluation_checkpoint
                record["classifier_precision"] = (
                    "FP32" if stable_guidance else "unchanged"
                )
                record["classifier_latent_limit"] = (
                    config["classifier_latent_limit"] if stable_guidance else None
                )
            fake = extract(images)
            torch.save(fake, output / f"{stem}-inception-features.pt")
            kid = KernelInceptionDistance(
                feature=torch.nn.Identity(), subsets=30, subset_size=min(32, len(fake))
            )
            kid.update(real, real=True)
            kid.update(fake, real=False)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + 5)
                average, std = kid.compute()
            record.update(
                fid=fid_from_features(real, fake),
                kid_mean=float(average),
                kid_std=float(std),
                peak_vram_bytes=torch.cuda.max_memory_allocated(),
            )
            rows.append(record)
            print(json.dumps(record, allow_nan=False), flush=True)
            save_json(output / "partial-metrics.json", rows)
    save_json(output / "metrics.json", rows)
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if smoke and evaluation_checkpoint:
        save_json(
            output / "preflight.json",
            {
                "dataset": "passed",
                "output_shape": "passed",
                "loss": "original training preflight",
                "forward": "passed",
                "backward": "finite classifier gradients at the selected timesteps",
                "overfit": "original training preflight",
            },
        )


if __name__ == "__main__":
    main()
