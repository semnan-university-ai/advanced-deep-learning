import argparse
import csv
import json
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18


def atomic_save(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    smoke = config["mode"] == "smoke"
    dataset_name = config["dataset"]
    dataset_class, channels = {
        "MNIST": (datasets.MNIST, 1),
        "CIFAR-10": (datasets.CIFAR10, 3),
    }[dataset_name]
    transform = transforms.Compose(
        [
            transforms.Resize((96, 96), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    train = dataset_class(
        "datasets/torchvision", train=True, download=True, transform=transform
    )
    test = dataset_class(
        "datasets/torchvision", train=False, download=True, transform=transform
    )
    assert len(train) > len(test) and len(test.classes) == 10
    first, target = train[0]
    assert first.ndim == 3 and first.shape[0] == channels and 0 <= target < 10
    batch_size = config["batch_size"]
    generator = torch.Generator().manual_seed(seed)
    test_data = Subset(test, range(512)) if smoke else test
    test_loader = DataLoader(test_data, batch_size=batch_size, pin_memory=True)
    strategy = config["strategy"]
    if strategy not in {"feature_extraction", "fine_tuning", "random_initialization"}:
        raise ValueError(f"Unknown training strategy: {strategy}")
    weights = (
        None if strategy == "random_initialization" else ResNet18_Weights.IMAGENET1K_V1
    )
    model = resnet18(weights=weights)
    if strategy == "feature_extraction":
        model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.to(device)

    def training_mode():
        if strategy == "feature_extraction":
            model.eval()
        else:
            model.train()

    learning_rate = {
        "feature_extraction": 0.003,
        "fine_tuning": 0.0003,
        "random_initialization": 0.001,
    }[strategy]
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=learning_rate
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    loss_fn = nn.CrossEntropyLoss()
    start_epoch = 0
    training_seconds = 0.0
    if args.resume:
        state = torch.load(args.resume, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        generator.set_state(state["generator"])
        start_epoch = state["completed_epochs"]
        training_seconds = state["training_seconds"]
    if smoke:
        train = Subset(
            train, torch.randperm(len(train), generator=generator)[:1024].tolist()
        )
    loader = DataLoader(
        train, batch_size=batch_size, shuffle=True, generator=generator, pin_memory=True
    )
    if smoke and not args.resume:
        training_mode()
        x, y = next(iter(loader))
        x, y = x.to(device), y.to(device)
        optimizer_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        losses = []
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(x)
                assert prediction.shape == (len(y), 10)
                loss = loss_fn(prediction, y)
            assert loss.isfinite()
            losses.append(loss.item())
            scaler.scale(loss).backward()
            assert any(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
            scaler.step(optimizer)
            scaler.update()
        if losses[-1] >= 0.75 * losses[0]:
            raise RuntimeError(
                f"Fixed-batch overfit check failed: {losses[0]} -> {losses[-1]}"
            )
        model.load_state_dict(optimizer_state)
        optimizer.state.clear()
        (args.output_dir / "preflight.json").write_text(
            json.dumps(
                {
                    "dataset": "passed",
                    "output_shape": "passed",
                    "loss": "passed",
                    "forward": "passed",
                    "backward": "passed",
                    "overfit": "passed",
                    "initial_overfit_loss": losses[0],
                    "final_overfit_loss": losses[-1],
                },
                indent=2,
            )
        )

    with SummaryWriter(str(args.output_dir / "tensorboard")) as writer:
        for epoch in range(start_epoch, config["epochs"]):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            training_mode()
            total_loss = 0.0
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = loss_fn(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.detach().item() * len(y)
            torch.cuda.synchronize()
            training_seconds += time.perf_counter() - begin
            writer.add_scalar("train/loss", total_loss / len(train), epoch + 1)
            atomic_save(
                args.output_dir / "latest.pt",
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "generator": generator.get_state(),
                    "completed_epochs": epoch + 1,
                    "training_seconds": training_seconds,
                },
            )

    truth, prediction = [], []
    torch.cuda.synchronize()
    begin = time.perf_counter()
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for x, y in test_loader:
            truth.extend(y.tolist())
            prediction.extend(
                model(x.to(device, non_blocking=True)).argmax(1).cpu().tolist()
            )
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - begin
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, prediction, average="macro", labels=list(range(10)), zero_division=0
    )
    result = {
        "dataset": dataset_name,
        "dataset_version": config["dataset_version"],
        "dataset_license": config["dataset_license"],
        "model": config["model"],
        "model_license": config["model_license"],
        "seed": seed,
        "strategy": strategy,
        "input_resolution": "96x96",
        "accuracy": accuracy_score(truth, prediction),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "train_count": len(train),
        "test_count": len(test_data),
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "peak_system_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    output = args.output_dir
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "label", "prediction"])
        writer.writerows(
            (i, y, p) for i, (y, p) in enumerate(zip(truth, prediction, strict=True))
        )
    np.savetxt(
        output / "confusion-matrix.csv",
        confusion_matrix(truth, prediction, labels=list(range(10))),
        fmt="%d",
        delimiter=",",
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
