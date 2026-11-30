import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import mutual_info_score
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from xai_common import finish, peak_bytes


class VAE(nn.Module):
    def __init__(self, latent_size):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 96), nn.SiLU(), nn.Linear(96, 2 * latent_size)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, 96), nn.SiLU(), nn.Linear(96, 256)
        )

    def forward(self, images, rng):
        mean, log_variance = self.encoder(images).chunk(2, dim=1)
        code = mean + (log_variance / 2).exp() * torch.randn(mean.shape, generator=rng)
        return self.decoder(code).reshape_as(images), mean, log_variance


def images_and_factors():
    factors = np.array(
        [(x, y, level) for x in range(12) for y in range(12) for level in range(6)]
    )
    images = torch.zeros(len(factors), 16, 16)
    for index, (x, y, level) in enumerate(factors):
        images[index, y : y + 4, x : x + 4] = (level + 1) / 6
    return images, factors


def objective(model, images, beta, rng):
    predictions, mean, log_variance = model(images, rng)
    assert predictions.shape == images.shape
    reconstruction = nn.functional.mse_loss(predictions.sigmoid(), images)
    divergence = (log_variance.exp() + mean.square() - 1 - log_variance).mean() / 2
    loss = reconstruction + beta * divergence
    if not torch.isfinite(loss):
        raise FloatingPointError("The VAE loss is nonfinite.")
    return loss


def information_gap(train_codes, test_codes, test_factors):

    cutoffs = np.quantile(train_codes, np.linspace(0, 1, 11)[1:-1], axis=0)
    discrete = np.column_stack(
        [
            np.digitize(values, np.unique(bins))
            for values, bins in zip(test_codes.T, cutoffs.T, strict=True)
        ]
    )
    information = np.array(
        [
            [mutual_info_score(factor, code) for code in discrete.T]
            for factor in test_factors.T
        ]
    )
    order = np.sort(information, axis=1)
    entropy = np.array([mutual_info_score(factor, factor) for factor in test_factors.T])
    return float(np.mean((order[:, -1] - order[:, -2]) / entropy)), information


def train_arm(
    config, output, images, factors, train_ids, test_ids, name, beta, checkpoint
):
    seed = config["seed"]
    torch.manual_seed(seed)
    model = VAE(config["latent_size"])
    rng = torch.Generator().manual_seed(seed + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    elapsed = 0.0
    epoch = 0
    if checkpoint and checkpoint["treatment"] == name:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.set_state(checkpoint["rng"])
        epoch, elapsed = checkpoint["epoch"], checkpoint["training_seconds"]
    train, test = images[train_ids], images[test_ids]
    if config["mode"] == "smoke":
        probe = copy.deepcopy(model)
        probe_optimizer = torch.optim.Adam(probe.parameters(), lr=0.01)
        batch = train[:8]
        probe_rng = torch.Generator().manual_seed(seed + 2)
        initial = objective(probe, batch, beta, probe_rng).item()
        for _ in range(40):
            probe_optimizer.zero_grad()
            loss = objective(probe, batch, beta, probe_rng)
            loss.backward()
            if not all(
                parameter.grad is not None and parameter.grad.isfinite().all()
                for parameter in probe.parameters()
            ):
                raise FloatingPointError("The VAE gradient is nonfinite.")
            probe_optimizer.step()
        final = objective(probe, batch, beta, probe_rng).item()
        if final >= initial:
            raise ValueError("The short overfit test did not reduce the loss.")
        (output / f"{name}-preflight.json").write_text(
            json.dumps(
                {
                    "dataset_valid": True,
                    "output_shape": list(batch.shape),
                    "forward_backward_passed": True,
                    "initial_loss": initial,
                    "final_loss": final,
                    "peak_system_memory_bytes": peak_bytes(),
                    "peak_vram_bytes": 0,
                },
                indent=2,
            )
            + "\n"
        )
    with SummaryWriter(
        str(output / "tensorboard" / name), purge_step=epoch if epoch else None
    ) as writer:
        for step in range(epoch, config["epochs"]):
            start = time.perf_counter()
            total = 0.0
            for indices in torch.randperm(len(train), generator=rng).split(
                config["batch_size"]
            ):
                optimizer.zero_grad()
                loss = objective(model, train[indices], beta, rng)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(indices)
            elapsed += time.perf_counter() - start
            writer.add_scalar("train/objective", total / len(train), step)
            torch.save(
                {
                    "treatment": name,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": rng.get_state(),
                    "epoch": step + 1,
                    "training_seconds": elapsed,
                },
                output / "latest.tmp",
            )
            (output / "latest.tmp").replace(output / "latest.pt")
    start = time.perf_counter()
    with torch.inference_mode():
        train_codes = model.encoder(train).chunk(2, dim=1)[0].numpy()
        test_codes = model.encoder(test).chunk(2, dim=1)[0]
        reconstruction = model.decoder(test_codes).sigmoid().reshape_as(test)
        mse = nn.functional.mse_loss(reconstruction, test).item()
    gap, information = information_gap(
        train_codes, test_codes.numpy(), factors[test_ids]
    )
    inference = time.perf_counter() - start
    np.savez_compressed(
        output / f"{name}-factor-source.npz",
        train_indices=train_ids,
        test_indices=test_ids,
        train_codes=train_codes,
        test_codes=test_codes.numpy(),
        factor_labels=factors[test_ids],
        mutual_information=information,
        decoded_images=reconstruction.numpy(),
    )
    return {
        "dataset": "Generated square factors",
        "dataset_version": "1.0",
        "dataset_license": "Project-generated data",
        "model": "Small fully connected VAE",
        "model_license": "Project-trained model",
        "seed": seed,
        "treatment": name,
        "beta": beta,
        "mutual_information_gap": gap,
        "reconstruction_mse": mse,
        "train_count": len(train),
        "test_count": len(test),
        "training_seconds": elapsed,
        "inference_seconds": inference,
        "peak_vram_bytes": 0,
        "peak_system_memory_bytes": peak_bytes(),
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.output_dir
    torch.set_num_threads(1)
    images, factors = images_and_factors()
    assert images.shape == (864, 16, 16) and len(np.unique(factors, axis=0)) == len(
        images
    )
    split = np.random.default_rng(cfg["seed"]).permutation(len(images))
    train_ids = split[: cfg["train_count"]]
    test_ids = split[-cfg["test_count"] :]
    assert (
        train_ids.size
        and test_ids.size
        and not np.intersect1d(train_ids, test_ids).size
    )
    assert all(
        len(set(factors[test_ids, index])) > 1 for index in range(factors.shape[1])
    )
    checkpoint = (
        torch.load(args.resume, weights_only=True, map_location="cpu")
        if args.resume
        else None
    )
    completed = (
        json.loads((out / "arms.json").read_text())
        if args.resume and (out / "arms.json").is_file()
        else {}
    )
    for name, beta in cfg["treatments"].items():
        if name in completed:
            continue
        completed[name] = train_arm(
            cfg, out, images, factors, train_ids, test_ids, name, beta, checkpoint
        )
        (out / "arms.tmp").write_text(json.dumps(completed, allow_nan=False) + "\n")
        (out / "arms.tmp").replace(out / "arms.json")
    if cfg["mode"] == "smoke":
        (out / "preflight.json").write_text(
            json.dumps(
                {
                    name: json.loads((out / f"{name}-preflight.json").read_text())
                    for name in cfg["treatments"]
                },
                indent=2,
            )
            + "\n"
        )
    finish(out, list(completed.values()))


if __name__ == "__main__":
    main()
