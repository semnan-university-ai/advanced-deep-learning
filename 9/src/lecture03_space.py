import argparse
import csv
import json
import resource
import time
from pathlib import Path

import torch
import yaml
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DModel
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    output, seed = args.output_dir, cfg["seed"]
    torch.manual_seed(seed)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    transform = Compose(
        [
            Resize(64, antialias=True),
            CenterCrop(64),
            ToTensor(),
            Normalize([0.5] * 3, [0.5] * 3),
        ]
    )
    dataset = OxfordIIITPet(
        "datasets/torchvision", split="trainval", download=True, transform=transform
    )
    indices = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(seed)
    )[: cfg["count"]]
    rows, observations, checks = [], [], {}
    for space, channels, size in (("pixel", 3, 64), ("latent", 4, 8)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        vae = None
        if space == "latent":
            vae = (
                AutoencoderKL.from_pretrained(
                    cfg["model"],
                    revision=cfg["revision"],
                    subfolder="vae",
                    variant="fp16",
                    use_safetensors=True,
                    torch_dtype=torch.float16,
                    token=False,
                )
                .to(device)
                .eval()
                .requires_grad_(False)
            )
        model = UNet2DModel(
            sample_size=size,
            in_channels=channels,
            out_channels=channels,
            block_out_channels=(32, 64),
            layers_per_block=1,
            norm_num_groups=8,
            add_attention=False,
            down_block_types=("DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D"),
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        scaler = torch.amp.GradScaler("cuda", init_scale=64)
        schedule = DDPMScheduler(num_train_timesteps=100)
        rng = torch.Generator(device=device).manual_seed(seed + 1)

        def make_pair(index):
            x, label = dataset[index]
            assert x.shape == (3, 64, 64) and 0 <= label < 37 and x.isfinite().all()
            x = x[None].to(device)
            if vae is not None:
                with torch.no_grad():
                    x = (
                        vae.encode(x.half()).latent_dist.mode().float()
                        * vae.config.scaling_factor
                    )
            eps = torch.randn(x.shape, generator=rng, device=device)
            t = torch.randint(0, 100, (1,), generator=rng, device=device)
            return schedule.add_noise(x, eps, t), t, eps

        def update(pair):
            x, timestep, target = pair
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                estimate = model(x, timestep).sample
                assert estimate.shape == (1, channels, size, size)
                loss = torch.nn.functional.mse_loss(estimate, target)
            assert loss.isfinite()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            return loss.item()

        if cfg["mode"] == "smoke":
            probe = make_pair(int(indices[0]))
            loss = [update(probe) for _ in range(24)]
            assert loss[-1] < loss[0] * 0.9, loss
            checks[space] = {
                "forward": "passed",
                "backward": "passed",
                "overfit": "passed",
                "initial_loss": loss[0],
                "final_loss": loss[-1],
            }
        training_seconds = 0.0
        preprocessing_seconds = 0.0
        for index in indices.tolist():
            torch.cuda.synchronize()
            start = time.perf_counter()
            pair = make_pair(index)
            torch.cuda.synchronize()
            preprocessing = time.perf_counter() - start
            start = time.perf_counter()
            value = update(pair)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            training_seconds += elapsed
            preprocessing_seconds += preprocessing
            observations.append(
                {
                    "space": space,
                    "train_index": index,
                    "update_seconds": elapsed,
                    "preprocessing_seconds": preprocessing,
                    "noise_mse": value,
                }
            )
        rows.append(
            {
                "dataset": "Oxford-IIIT Pet",
                "dataset_version": "Official trainval split",
                "dataset_license": "CC BY-SA 4.0",
                "model": f"Compact U-Net {space}",
                "model_license": "Project-trained model",
                "seed": seed,
                "space": space,
                "training_seconds": training_seconds,
                "preprocessing_seconds": preprocessing_seconds,
                "mean_update_seconds": training_seconds / len(indices),
                "train_count": len(indices),
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_system_memory_bytes": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                * 1024,
                "parameter_count": sum(p.numel() for p in model.parameters()),
            }
        )
        del model, optimizer, scaler, vae, pair
    if checks:
        (output / "preflight.json").write_text(json.dumps(checks, indent=2))
    (output / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    for name, values in (("metrics", rows), ("timing-source", observations)):
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)


if __name__ == "__main__":
    main()
