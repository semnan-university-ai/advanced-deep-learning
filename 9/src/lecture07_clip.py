import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml
from sklearn.manifold import TSNE
from torch.nn import functional as F
from torchvision.datasets import CIFAR10, OxfordIIITPet
from transformers import CLIPModel, CLIPProcessor

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from lecture03_lora import load_examples
from xai_common import finish, peak_bytes, write_rows


def logits_to_recall(logits, query_ids, candidate_ids, metric_name, output):
    rank_positions = []
    rows = []
    for row, ordering in enumerate(
        torch.argsort(logits, dim=1, descending=True, stable=True)
    ):
        match = (candidate_ids[ordering] == query_ids[row]).nonzero()
        rank = int(match[0, 0]) + 1
        rank_positions.append(rank)
        rows.append(
            {
                "query_index": row,
                "query_image_id": int(query_ids[row]),
                "first_correct_rank": rank,
            }
        )
    write_rows(output / f"{metric_name}-ranks.csv", rows)
    return {
        f"recall_at_{k}": sum(rank <= k for rank in rank_positions)
        / len(rank_positions)
        for k in (1, 5, 10)
    }


def coco_records(seed, count, split):
    cfg = {"seed": seed, "dataset": "MS COCO 2017 Captions", f"{split}_examples": count}
    ids, reader = load_examples(cfg, split)
    fold = "train" if split == "train" else "val"
    document = json.loads(
        Path(f"datasets/coco2017/annotations/captions_{fold}2017.json").read_text()
    )
    chosen = set(ids)
    by_id = {index: [] for index in ids}
    for row in sorted(document["annotations"], key=lambda row: row["id"]):
        if row["image_id"] in chosen:
            by_id[row["image_id"]].append((row["id"], row["caption"].strip()))
    return ids, reader, by_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.output_dir
    seed = cfg["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    ident = cfg["model"]
    revision = cfg["model_revision"]
    processor = CLIPProcessor.from_pretrained(ident, revision=revision, token=False)
    model = (
        CLIPModel.from_pretrained(
            ident,
            revision=revision,
            use_safetensors=False,
            token=False,
            torch_dtype=torch.float16,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    model.requires_grad_(False)
    parameter_count = sum(p.numel() for p in model.parameters())

    def embed_text(text):
        inputs = processor(
            text=[text], return_tensors="pt", truncation=True, padding=True
        )
        with torch.inference_mode():
            result = model.get_text_features(
                **{k: v.to(device) for k, v in inputs.items()}
            )
        return F.normalize(result.float().cpu(), dim=-1)

    def embed_image(image):
        inputs = processor(images=[image], return_tensors="pt")
        with torch.inference_mode():
            result = model.get_image_features(
                pixel_values=inputs.pixel_values.to(device, dtype=torch.float16)
            )
        return F.normalize(result.float().cpu(), dim=-1)

    meta = {
        "model": ident,
        "model_revision": revision,
        "model_license": "OpenAI CLIP MIT license",
        "seed": seed,
        "parameter_count": parameter_count,
        "model_parameter_bytes": sum(
            p.numel() * p.element_size() for p in model.parameters()
        ),
    }
    if cfg["task"] in {"classification", "pet-classification"}:
        pets = cfg["task"] == "pet-classification"
        if pets:
            data = OxfordIIITPet(
                "datasets/torchvision",
                split="test",
                target_types="category",
                download=True,
            )
            assert len(data) == 3669 and len(data.classes) == 37
        else:
            data = CIFAR10("datasets/torchvision", train=False, download=False)
            assert len(data) == 10000 and len(data.classes) == 10
        ids = (
            np.random.default_rng(seed)
            .permutation(len(data))[: cfg["test_examples"]]
            .tolist()
        )
        labels = [name.replace("_", " ").lower() for name in data.classes]
        text_matrix = torch.cat([embed_text(f"a photo of a {name}") for name in labels])
        rows = []
        start = time.perf_counter()
        for index in ids:
            image, label = data[index]
            score = embed_image(image) @ text_matrix.T
            assert score.shape == (1, len(labels)) and score.isfinite().all()
            rows.append(
                {
                    "test_index": index,
                    "target": label,
                    "prediction": int(score.argmax()),
                    "best_similarity": float(score.max()),
                }
            )
        elapsed = time.perf_counter() - start
        write_rows(out / "predictions.csv", rows)
        image, _ = data[ids[0]]
        batch = processor(images=[image], return_tensors="pt")
        with torch.inference_mode():
            output = model.vision_model(
                pixel_values=batch.pixel_values.to(device, dtype=torch.float16),
                output_attentions=True,
            )
        attn = output.attentions[-1][0, :, 0, 1:].float().cpu()
        edge = int(attn.shape[-1] ** 0.5)
        assert edge * edge == attn.shape[-1]
        heatmap = attn.mean(0).reshape(edge, edge)
        np.savez_compressed(
            out / "attention-source.npz",
            image=np.asarray(image),
            head_weights=attn.numpy(),
            mean_attention=heatmap.numpy(),
            test_index=ids[0],
        )
        figure, axes = plt.subplots(1, 2, figsize=(6.2, 3), layout="constrained")
        axes[0].imshow(image)
        axes[0].set_title("Held-out image")
        heat = axes[1].imshow(heatmap, cmap="viridis")
        axes[1].set_title("Mean attention to patches")
        for axis in axes:
            axis.set_axis_off()
        figure.colorbar(heat, ax=axes[1], shrink=0.7)
        figure.savefig(out / "attention.png", dpi=150)
        plt.close(figure)
        if cfg["mode"] == "smoke":
            (out / "preflight.json").write_text(
                json.dumps(
                    {
                        "dataset": "passed",
                        "output_shape": "passed",
                        "forward": "passed",
                        "loss": "not applicable to frozen inference",
                        "backward": "not applicable to frozen inference",
                        "overfit": "not applicable to frozen inference",
                    }
                )
            )
        finish(
            out,
            [
                meta
                | {
                    "dataset": "Oxford-IIIT Pet" if pets else "CIFAR-10",
                    "dataset_version": (
                        "Official test split"
                        if pets
                        else "Original Python batch release"
                    ),
                    "dataset_license": (
                        "CC BY-SA 4.0, with original image owners"
                        if pets
                        else "https://cave.cs.toronto.edu/kriz/cifar.html"
                    ),
                    "accuracy": sum(row["prediction"] == row["target"] for row in rows)
                    / len(rows),
                    "test_count": len(rows),
                    "inference_seconds": elapsed,
                    "throughput": len(rows) / elapsed,
                    "peak_system_memory_bytes": peak_bytes(),
                    "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                }
            ],
        )
        return
    start = time.perf_counter()
    splits = {}
    for split in ("train", "test"):
        ids, reader, by_id = coco_records(seed, cfg[f"{split}_examples"], split)
        image_embeddings, text_embeddings = [], []
        captions = []
        for i in ids:
            image, _ = reader(i)
            image_embeddings.append(embed_image(image))
            for caption_id, text in by_id[i] if split == "test" else by_id[i][:1]:
                text_embeddings.append(embed_text(text))
                captions.append(
                    {"image_id": i, "caption_id": caption_id, "caption": text}
                )
        x, y = torch.cat(image_embeddings), torch.cat(text_embeddings)
        assert (
            x.ndim == y.ndim == 2
            and x.shape[-1] == y.shape[-1]
            and torch.isfinite(x).all()
            and torch.isfinite(y).all()
        )
        splits[split] = (ids, x, y, captions)
        write_rows(out / f"{split}-captions.csv", captions)
        torch.save(
            {"image_ids": ids, "images": x, "texts": y}, out / f"{split}-embeddings.pt"
        )
    encode_seconds = time.perf_counter() - start
    _, x, y, _ = splits["train"]
    ids, xt, yt, captions = splits["test"]
    dim = x.shape[-1]
    projection = torch.nn.Linear(dim, dim, bias=False)
    with torch.no_grad():
        projection.weight.copy_(torch.eye(dim))
    optimizer = torch.optim.AdamW(projection.parameters(), lr=0.002)
    gen = torch.Generator().manual_seed(seed)
    offset = 0
    train_seconds = 0.0
    if args.resume:
        state = torch.load(args.resume, weights_only=True)
        projection.load_state_dict(state["projection"])
        optimizer.load_state_dict(state["optimizer"])
        gen.set_state(state["generator"])
        offset, train_seconds = state["step"], state["training_seconds"]

    def contrastive(a, b):
        score = F.normalize(projection(a), dim=-1) @ b.T * 10
        target = torch.arange(len(a))
        return (F.cross_entropy(score, target) + F.cross_entropy(score.T, target)) / 2

    if cfg["mode"] == "smoke" and not args.resume:
        trace = []
        for _ in range(12):
            optimizer.zero_grad()
            loss = contrastive(x, y)
            trace.append(loss.item())
            loss.backward()
            assert projection.weight.grad.isfinite().all()
            optimizer.step()
        assert trace[-1] < trace[0], trace
        with torch.no_grad():
            projection.weight.copy_(torch.eye(dim))
        optimizer.state.clear()
        (out / "preflight.json").write_text(
            json.dumps(
                {
                    "dataset": "passed",
                    "output_shape": "passed",
                    "loss": "passed",
                    "forward": "passed",
                    "backward": "passed",
                    "overfit": "passed",
                    "initial_loss": trace[0],
                    "final_loss": trace[-1],
                }
            )
        )
    start = time.perf_counter()
    for step in range(offset, cfg["train_steps"]):
        indices = torch.randperm(len(x), generator=gen)[:32]
        optimizer.zero_grad()
        loss = contrastive(x[indices], y[indices])
        loss.backward()
        optimizer.step()
        if (step + 1) % 25 == 0 or step + 1 == cfg["train_steps"]:
            temp = out / "latest.tmp"
            torch.save(
                {
                    "projection": projection.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "generator": gen.get_state(),
                    "step": step + 1,
                    "training_seconds": train_seconds + time.perf_counter() - start,
                },
                temp,
            )
            temp.replace(out / "latest.pt")
    train_seconds += time.perf_counter() - start
    image_ids = torch.tensor(ids)
    text_ids = torch.tensor([row["image_id"] for row in captions])
    rows = []
    for treatment in ("base", "projection"):
        with torch.no_grad():
            images = xt if treatment == "base" else F.normalize(projection(xt), dim=-1)
            matrix = images @ yt.T
        torch.save(matrix, out / f"{treatment}-similarities.pt")
        for direction, similarities, queries, candidates in (
            ("image-to-text", matrix, image_ids, text_ids),
            ("text-to-image", matrix.T, text_ids, image_ids),
        ):
            recall = logits_to_recall(
                similarities, queries, candidates, f"{treatment}-{direction}", out
            )
            rows.append(
                meta
                | recall
                | {
                    "dataset": "MS COCO 2017 Captions",
                    "dataset_version": "Official 2017 train and validation",
                    "dataset_license": "COCO annotations CC BY 4.0 and image-specific terms",
                    "treatment": treatment,
                    "direction": direction,
                    "inference_seconds": encode_seconds,
                    "training_seconds": (
                        train_seconds if treatment == "projection" else 0
                    ),
                    "peak_system_memory_bytes": peak_bytes(),
                    "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                    "test_count": len(queries),
                    "candidate_count": len(candidates),
                }
            )
    both = torch.cat((xt, yt[: len(xt)]))
    positions = TSNE(
        n_components=2, perplexity=min(20, len(both) - 1), random_state=seed
    ).fit_transform(both)
    write_rows(
        out / "embedding-plot-source.csv",
        [
            {
                "x": float(point[0]),
                "y": float(point[1]),
                "modality": "image" if index < len(xt) else "text",
            }
            for index, point in enumerate(positions)
        ],
    )
    fig, ax = plt.subplots()
    ax.scatter(*positions[: len(xt)].T, label="Images", alpha=0.6)
    ax.scatter(*positions[len(xt) :].T, label="Captions", alpha=0.6)
    ax.legend()
    ax.set(xlabel="t-SNE dimension 1", ylabel="t-SNE dimension 2")
    fig.savefig(out / "embedding-plot.png", dpi=150)
    plt.close(fig)
    finish(out, rows)


if __name__ == "__main__":
    main()
