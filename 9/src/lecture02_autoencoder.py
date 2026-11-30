import argparse
import csv
import json
import resource
import time
from pathlib import Path

import torch
import yaml
from diffusers import AutoencoderKL
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets import CIFAR10, CelebA
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
from torchvision.utils import save_image


def json_write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    output = args.output_dir
    seed = cfg["seed"]
    smoke = cfg["mode"] == "smoke"
    size = cfg["resolution"]
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    transform = Compose([ToTensor(), Normalize((0.5,) * 3, (0.5,) * 3)])
    if cfg["dataset"] == "CIFAR-10":
        train = CIFAR10(
            "datasets/torchvision", train=True, download=True, transform=transform
        )
        test = CIFAR10(
            "datasets/torchvision", train=False, download=True, transform=transform
        )
        assert (len(train), len(test)) == (50000, 10000)
    elif cfg["dataset"] == "CelebA":
        transform = Compose(
            [CenterCrop(178), Resize((size, size), antialias=True), transform]
        )
        train = CelebA(
            "datasets/torchvision", split="train", download=False, transform=transform
        )
        test = CelebA(
            "datasets/torchvision", split="test", download=False, transform=transform
        )
        assert (len(train), len(test)) == (162770, 19962)
    else:
        raise ValueError(f"Unknown dataset: {cfg['dataset']}")
    image, _ = train[0]
    assert image.shape == (3, size, size) and image.min() >= -1 and image.max() <= 1

    def indices(data, length, fold):
        return torch.randperm(
            len(data), generator=torch.Generator().manual_seed(seed + fold)
        )[:length].tolist()

    train_indices = indices(train, cfg["train_examples"], 0)
    test_indices = indices(test, cfg["test_examples"], 1)
    json_write(
        output / "subset-indices.json", {"train": train_indices, "test": test_indices}
    )
    train = DataLoader(Subset(train, train_indices), batch_size=1, pin_memory=True)
    test = DataLoader(Subset(test, test_indices), batch_size=1, pin_memory=True)
    model = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        sample_size=size,
        down_block_types=("DownEncoderBlock2D",) * 3,
        up_block_types=("UpDecoderBlock2D",) * 3,
        block_out_channels=(32, 64, 64),
        layers_per_block=1,
        norm_num_groups=8,
        mid_block_add_attention=False,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    rng = torch.Generator(device=device).manual_seed(seed + 2)
    checkpoint = output / "latest.pt"
    first_epoch = offset = steps = 0
    train_seconds = 0.0
    if args.resume:
        state = torch.load(args.resume, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.set_state(state["rng"])
        first_epoch, offset, steps = state["epoch"], state["offset"], state["steps"]
        train_seconds = state["training_seconds"]

    def objective(batch, sample=True):
        with torch.autocast("cuda", dtype=torch.float16):
            distribution = model.encode(batch).latent_dist
            assert distribution.mean.shape == (len(batch), 4, size // 4, size // 4)
            latent = (
                distribution.sample(generator=rng) if sample else distribution.mode()
            )
            reconstruction = model.decode(latent).sample
            kl = (
                -0.5
                * (
                    1
                    + distribution.logvar.float()
                    - distribution.mean.float().square()
                    - distribution.logvar.float().exp()
                ).mean()
            )
            assert reconstruction.shape == batch.shape
            loss = mse_loss(reconstruction, batch) + cfg["kl_weight"] * kl
        assert loss.isfinite()
        return loss

    if smoke and not args.resume:
        batch = image.unsqueeze(0).to(device)
        original = {name: weight.clone() for name, weight in model.state_dict().items()}
        losses = []
        for _ in range(32):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(batch, sample=False)
            losses.append(loss.item())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            assert all(
                weight.grad is not None and weight.grad.isfinite().all()
                for weight in model.parameters()
                if weight.requires_grad
            )
            scaler.step(optimizer)
            scaler.update()
        if losses[-1] >= 0.8 * losses[0]:
            raise RuntimeError(
                f"Reconstruction overfit failed: {losses[0]} -> {losses[-1]}"
            )
        model.load_state_dict(original)
        optimizer.state.clear()
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        json_write(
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

    def save(epoch, position, elapsed):
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": rng.get_state(),
                "epoch": epoch,
                "offset": position,
                "steps": steps,
                "training_seconds": elapsed,
            },
            temporary,
        )
        temporary.replace(checkpoint)

    accumulation = cfg["accumulation"]
    with SummaryWriter(
        str(output / "tensorboard"), purge_step=steps + 1 if steps else None
    ) as writer:
        for epoch in range(first_epoch, cfg["epochs"]):
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            group_loss = 0.0
            for i, (batch, _) in enumerate(train):
                if epoch == first_epoch and i < offset:
                    continue
                loss = objective(batch.to(device, non_blocking=True))
                group = min(accumulation, len(train) - i // accumulation * accumulation)
                scaler.scale(loss / group).backward()
                group_loss += loss.item()
                if (i + 1) % accumulation and i + 1 != len(train):
                    continue
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
                writer.add_scalar("train/vae_loss", group_loss / group, steps)
                group_loss = 0.0
                if steps % 64 == 0:
                    save(epoch, i + 1, train_seconds + time.perf_counter() - start)
            torch.cuda.synchronize()
            train_seconds += time.perf_counter() - start
            save(epoch + 1, 0, train_seconds)

    import lpips

    metric = lpips.LPIPS(net="alex").to(device).eval()
    model.eval()
    rows, originals, reconstructions = [], [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for index, (batch, _) in zip(test_indices, test, strict=True):
            batch = batch.to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                decoded = (
                    model.decode(model.encode(batch).latent_dist.mode())
                    .sample.float()
                    .clamp(-1, 1)
                )
            mse = mse_loss((decoded + 1) / 2, (batch + 1) / 2).item()
            rows.append(
                {
                    "index": index,
                    "reconstruction_mse": mse,
                    "lpips": metric(decoded, batch).item(),
                }
            )
            if len(originals) < 8:
                originals.append(batch.cpu())
                reconstructions.append(decoded.cpu())
    torch.cuda.synchronize()
    inference = time.perf_counter() - start
    grid = torch.cat([*originals, *reconstructions]).add(1).div(2)
    torch.save(grid, output / "reconstruction-images.pt")
    if cfg["dataset"] != "CelebA":
        save_image(grid, output / "reconstruction-grid.png", nrow=len(originals))
    result = {
        "dataset": cfg["dataset"],
        "dataset_version": cfg["dataset_version"],
        "dataset_license": cfg["dataset_license"],
        "model": "Compact VAE-4",
        "model_license": "Project-trained educational model",
        "seed": seed,
        "train_count": len(train_indices),
        "test_count": len(test_indices),
        "reconstruction_mse": sum(r["reconstruction_mse"] for r in rows) / len(rows),
        "lpips": sum(r["lpips"] for r in rows) / len(rows),
        "training_seconds": train_seconds,
        "inference_seconds": inference,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "peak_system_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    json_write(output / "metrics.json", result)
    for name, records in (("metrics", [result]), ("test-reconstructions", rows)):
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
