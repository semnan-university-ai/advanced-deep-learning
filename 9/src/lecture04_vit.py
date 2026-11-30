import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import save_image

from xai_common import finish, peak_bytes, write_rows
from xai_image import load_images, select_indices


class VisionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 96, 4, stride=4)
        self.cls = nn.Parameter(torch.zeros(1, 1, 96))
        self.position = nn.Parameter(torch.empty(1, 65, 96))
        nn.init.normal_(self.position, std=0.02)
        self.attn = nn.MultiheadAttention(96, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(96)
        self.norm2 = nn.LayerNorm(96)
        self.mlp = nn.Sequential(nn.Linear(96, 192), nn.GELU(), nn.Linear(192, 96))
        self.readout = nn.Linear(96, 10)

    def forward(self, x, retain_attention=False):
        patches = self.patch(x).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls.expand(len(x), -1, -1), patches), dim=1)
        tokens = tokens + self.position
        normalized = self.norm1(tokens)
        update, attention = self.attn(
            normalized,
            normalized,
            normalized,
            need_weights=retain_attention,
            average_attn_weights=False,
        )
        tokens = tokens + update
        tokens = tokens + self.mlp(self.norm2(tokens))
        embedding = tokens[:, 0]
        return self.readout(embedding), embedding, attention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out, seed = args.output_dir, cfg["seed"]
    smoke = cfg["mode"] == "smoke"
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    source, heldout = load_images(True), load_images()
    train_ids = select_indices(len(source), cfg["train_count"], seed)
    test_ids = select_indices(len(heldout), cfg["test_count"], seed + 1)
    generator = torch.Generator().manual_seed(seed + 2)
    train = DataLoader(
        Subset(source, train_ids),
        batch_size=cfg["batch_size"],
        shuffle=True,
        generator=generator,
        pin_memory=True,
    )
    test = DataLoader(
        Subset(heldout, test_ids), batch_size=cfg["batch_size"], pin_memory=True
    )
    (out / "subset-indices.json").write_text(
        json.dumps({"train": train_ids, "test": test_ids})
    )
    model = VisionTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", init_scale=64)
    offset, duration = 0, 0.0

    def update(batch, labels, check=False):
        x, y = batch.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _, _ = model(x)
            assert logits.shape == (len(x), 10)
            loss = nn.functional.cross_entropy(logits, y)
        assert loss.isfinite()
        scaler.scale(loss).backward()
        if check:
            scaler.unscale_(opt)
            assert all(
                p.grad is not None and p.grad.isfinite().all()
                for p in model.parameters()
            )
        scaler.step(opt)
        scaler.update()
        return loss.item()

    if args.resume:
        payload = torch.load(args.resume, weights_only=True, map_location="cpu")
        model.load_state_dict(payload["model"])
        opt.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload["scaler"])
        generator.set_state(payload["loader_rng"])
        offset, duration = payload["epoch"], payload["training_seconds"]
    elif smoke:
        weights = {key: value.clone() for key, value in model.state_dict().items()}
        x, y = next(iter(train))
        trace = [update(x[:8], y[:8], check=True) for _ in range(40)]
        assert trace[-1] < trace[0] * 0.7, trace
        model.load_state_dict(weights)
        opt.state.clear()
        scaler = torch.amp.GradScaler("cuda", init_scale=64)
        (out / "preflight.json").write_text(
            json.dumps(
                {
                    "dataset": "passed",
                    "output_shape": "passed",
                    "loss": "passed",
                    "forward": "passed",
                    "backward": "passed",
                    "overfit": "passed",
                    "loss_trace": trace,
                }
            )
        )

    with SummaryWriter(str(out / "tensorboard")) as writer:
        for epoch in range(offset, cfg["epochs"]):
            start = time.perf_counter()
            model.train()
            losses = [update(x, y) for x, y in train]
            torch.cuda.synchronize()
            duration += time.perf_counter() - start
            writer.add_scalar("train/loss", float(np.mean(losses)), epoch + 1)
            destination = out / "latest.tmp"
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "loader_rng": generator.get_state(),
                    "epoch": epoch + 1,
                    "training_seconds": duration,
                },
                destination,
            )
            destination.replace(out / "latest.pt")

    start = time.perf_counter()
    model.eval()
    predictions = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for batch, labels in test:
            logits, _, _ = model(batch.to(device))
            predictions.extend(
                zip(labels.tolist(), logits.argmax(1).tolist(), strict=True)
            )
        x = heldout[test_ids[0]][0][None].to(device)
        _, _, attn = model(x, retain_attention=True)
        regions = attn[0, :, 0, 1:].float().cpu().reshape(4, 8, 8)
        assert regions.isfinite().all()
        visual = nn.functional.interpolate(
            regions.mean(0)[None, None], size=(32, 32), mode="nearest"
        )[0]
        save_image(
            [x[0].cpu(), (visual / visual.max().clamp_min(1e-12)).expand(3, -1, -1)],
            out / "attention.png",
            nrow=2,
        )
        np.savez_compressed(
            out / "attention-source.npz",
            image=x[0].cpu().numpy(),
            heads=regions.numpy(),
            test_index=test_ids[0],
        )
    inference_seconds = time.perf_counter() - start
    write_rows(
        out / "test-predictions.csv",
        [
            {"index": index, "label": y, "prediction": p}
            for index, (y, p) in zip(test_ids, predictions, strict=True)
        ],
    )

    count = cfg["factor_examples"]
    features = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for data, indices in ((source, train_ids[:count]), (heldout, test_ids[:count])):
            altered = []
            for index in indices:
                image, _ = data[index]
                altered.extend((image * 0.4, image))
            embeddings = []
            for batch in torch.stack(altered).split(cfg["batch_size"]):
                _, embedding, _ = model(batch.to(device))
                embeddings.append(embedding.float().cpu().numpy())
            features.append(np.concatenate(embeddings))
    labels = np.resize([0, 1], (features[0].shape[0],))
    probe = LogisticRegression(random_state=seed, max_iter=400).fit(features[0], labels)
    evaluation = np.resize([0, 1], (features[1].shape[0],))
    accuracy = float(probe.score(features[1], evaluation))
    np.savez_compressed(
        out / "factor-probe-source.npz",
        train=features[0],
        test=features[1],
        train_labels=labels,
        test_labels=evaluation,
        train_ids=train_ids[:count],
        test_ids=test_ids[:count],
    )
    finish(
        out,
        [
            {
                "dataset": "CIFAR-10",
                "dataset_version": "Original Python batch release",
                "dataset_license": "https://cave.cs.toronto.edu/kriz/cifar.html",
                "model": "Small Vision Transformer",
                "model_license": "Project-trained model",
                "seed": seed,
                "accuracy": sum(y == p for y, p in predictions) / len(predictions),
                "brightness_probe_accuracy": accuracy,
                "training_seconds": duration,
                "inference_seconds": inference_seconds,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_system_memory_bytes": peak_bytes(),
                "parameter_count": sum(p.numel() for p in model.parameters()),
            }
        ],
    )


if __name__ == "__main__":
    main()
