import argparse
import csv
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy import sparse
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1568, 32),
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 1568),
            nn.ReLU(),
            nn.Unflatten(1, (32, 7, 7)),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def save_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    output = args.output_dir
    seed = cfg["seed"]
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    train = datasets.MNIST(
        "datasets/torchvision",
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )
    test = datasets.MNIST(
        "datasets/torchvision",
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )
    assert len(train) == 60000 and len(test) == 10000
    assert train[0][0].shape == (1, 28, 28)
    smoke = cfg["mode"] == "smoke"
    if smoke:
        train = Subset(train, torch.randperm(len(train), generator=rng)[:1024])
        test = Subset(test, range(512))
    kwargs = {"batch_size": cfg["batch_size"], "pin_memory": True}
    training = DataLoader(train, shuffle=True, generator=rng, **kwargs)
    model = Autoencoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    first_epoch = 0
    train_seconds = 0.0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.set_state(state["rng"])
        first_epoch, train_seconds = state["epoch"], state["train_seconds"]

    def step(x):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            reconstruction = model(x)
            assert reconstruction.shape == x.shape
            loss = nn.functional.mse_loss(reconstruction, x)
        assert loss.isfinite()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        return loss.detach().item()

    if smoke and not args.resume:
        x = next(iter(training))[0].to(device)
        weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        losses = [step(x) for _ in range(32)]
        assert losses[-1] < losses[0] * 0.8
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )
        model.load_state_dict(weights)
        optimizer.state.clear()
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        (output / "preflight.json").write_text(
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

    with SummaryWriter(str(output / "tensorboard")) as writer:
        for epoch in range(first_epoch, cfg["epochs"]):
            start = time.perf_counter()
            losses = [step(x.to(device, non_blocking=True)) for x, _ in training]
            torch.cuda.synchronize()
            train_seconds += time.perf_counter() - start
            writer.add_scalar("train/reconstruction_mse", np.mean(losses), epoch + 1)
            temporary = output / "latest.tmp"
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng": rng.get_state(),
                    "epoch": epoch + 1,
                    "train_seconds": train_seconds,
                },
                temporary,
            )
            temporary.replace(output / "latest.pt")

    def encode(data, measure_reconstruction=False):
        embeddings, labels = [], []
        squared_error = 0.0
        model.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for x, y in DataLoader(data, **kwargs):
                x = x.to(device)
                hidden = model.encoder(x)
                embeddings.append(hidden.float().cpu().numpy())
                labels.append(y.numpy())
                if measure_reconstruction:
                    squared_error += nn.functional.mse_loss(
                        model.decoder(hidden).float(), x, reduction="sum"
                    ).item()
        return (
            np.concatenate(embeddings),
            np.concatenate(labels),
            squared_error / (len(data) * 784),
        )

    start = time.perf_counter()
    train_features, train_labels, _ = encode(train)
    test_features, test_labels, reconstruction_mse = encode(test, True)
    normalize = StandardScaler().fit(train_features)
    train_features = normalize.transform(train_features)
    test_features = normalize.transform(test_features)
    clusters = (
        KMeans(n_clusters=10, random_state=seed, n_init=10)
        .fit(train_features)
        .predict(test_features)
    )
    labeled, _ = train_test_split(
        np.arange(len(train)), train_size=0.1, stratify=train_labels, random_state=seed
    )
    baseline = LogisticRegression(max_iter=500, random_state=seed).fit(
        train_features[labeled], train_labels[labeled]
    )
    baseline_predictions = baseline.predict(test_features)

    neighbors = NearestNeighbors(n_neighbors=15, n_jobs=4).fit(train_features)
    graph = neighbors.kneighbors_graph(mode="connectivity")
    graph = graph.maximum(graph.T).tocsr()
    transition = sparse.diags(1 / np.asarray(graph.sum(axis=1)).ravel()) @ graph
    hard_labels = np.zeros((len(train), 10), dtype=np.float32)
    hard_labels[labeled, train_labels[labeled]] = 1
    soft_labels = hard_labels.copy()
    for _ in range(40):
        soft_labels = 0.9 * (transition @ soft_labels) + 0.1 * hard_labels
    test_neighbors = neighbors.kneighbors(test_features, return_distance=False)
    semi_predictions = soft_labels[test_neighbors].mean(axis=1).argmax(axis=1)
    elapsed = time.perf_counter() - start
    np.savez_compressed(
        output / "embeddings.npz",
        train=train_features,
        test=test_features,
        test_labels=test_labels,
        labeled_indices=labeled,
    )
    predictions = [
        {
            "index": i,
            "label": int(y),
            "cluster": int(c),
            "baseline": int(b),
            "semi_supervised": int(s),
        }
        for i, (y, c, b, s) in enumerate(
            zip(
                test_labels,
                clusters,
                baseline_predictions,
                semi_predictions,
                strict=True,
            )
        )
    ]
    save_rows(output / "predictions.csv", predictions)
    result = {
        "dataset": "MNIST",
        "dataset_version": "Original MNIST train/test split",
        "dataset_license": cfg["dataset_license"],
        "model": "Convolutional autoencoder",
        "model_license": "Project-trained model",
        "seed": seed,
        "train_count": len(train),
        "test_count": len(test),
        "labeled_count": len(labeled),
        "reconstruction_mse": reconstruction_mse,
        "silhouette": float(
            silhouette_score(
                test_features,
                clusters,
                sample_size=min(2000, len(test)),
                random_state=seed,
            )
        ),
        "nmi": normalized_mutual_info_score(test_labels, clusters),
        "ari": adjusted_rand_score(test_labels, clusters),
        "labeled_baseline_accuracy": accuracy_score(test_labels, baseline_predictions),
        "label_spreading_accuracy": accuracy_score(test_labels, semi_predictions),
        "training_seconds": train_seconds,
        "inference_and_analysis_seconds": elapsed,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "peak_system_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    save_rows(output / "metrics.csv", [result])
    print(json.dumps(result))


if __name__ == "__main__":
    main()
