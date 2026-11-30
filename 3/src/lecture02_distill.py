import argparse
import csv
import json
import resource
import time
from pathlib import Path

import torch
import yaml
from diffusers import DDPMScheduler, UNet2DModel
from torch.nn.functional import mse_loss
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, Normalize, ToTensor
from torchvision.utils import save_image


def network(device):
    return UNet2DModel(
        sample_size=32,
        in_channels=3,
        out_channels=3,
        block_out_channels=(32, 64),
        layers_per_block=1,
        norm_num_groups=8,
        add_attention=False,
        down_block_types=("DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D"),
    ).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.output_dir
    seed = cfg["seed"]
    smoke = cfg["mode"] == "smoke"
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    transform = Compose([ToTensor(), Normalize((0.5,) * 3, (0.5,) * 3)])
    data = CIFAR10(
        "datasets/torchvision", train=True, download=True, transform=transform
    )
    assert len(data) == 50000 and data[0][0].shape == (3, 32, 32)
    indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed))[
        : cfg["examples"]
    ].tolist()
    (out / "subset-indices.json").write_text(json.dumps(indices))
    teacher = network(device).eval().requires_grad_(False)
    student = network(device)
    teacher.load_state_dict(
        torch.load(cfg["teacher_checkpoint"], map_location="cpu", weights_only=True)[
            "model"
        ]
    )
    student.load_state_dict(teacher.state_dict())
    schedule = DDPMScheduler(num_train_timesteps=200, beta_schedule="squaredcos_cap_v2")
    cumulative = torch.cat((torch.ones(1), schedule.alphas_cumprod)).to(device)

    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    first_stage = offset = steps = 0
    training_seconds = 0.0
    path = out / "latest.pt"

    def predict(model, image, time_index):
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = model(image, time_index - 1).sample
        assert prediction.shape == image.shape
        return prediction.float()

    def transition(image, prediction, start, stop):
        clean = (image - (1 - cumulative[start]).sqrt() * prediction) / cumulative[
            start
        ].sqrt()
        clean = clean.clamp(-1, 1)
        return (
            cumulative[stop].sqrt() * clean + (1 - cumulative[stop]).sqrt() * prediction
        )

    def pair(index, stride):
        image = data[index][0].unsqueeze(0).to(device)
        noise = torch.randn(image.shape, device=device, generator=generator)
        start = int(
            torch.randint(
                1, 200 // (2 * stride) + 1, (), device=device, generator=generator
            ).item()
        ) * (2 * stride)
        noisy = (
            cumulative[start].sqrt() * image + (1 - cumulative[start]).sqrt() * noise
        )
        with torch.no_grad():
            middle = transition(
                noisy, predict(teacher, noisy, start), start, start - stride
            )
            target = transition(
                middle,
                predict(teacher, middle, start - stride),
                start - stride,
                start - 2 * stride,
            )
        return noisy, start, target

    def loss_for(example, stride):
        image, start, target = example
        estimate = transition(
            image, predict(student, image, start), start, start - 2 * stride
        )
        loss = mse_loss(estimate, target)
        assert loss.isfinite()
        return loss

    if args.resume:
        state = torch.load(args.resume, weights_only=True, map_location="cpu")
        teacher.load_state_dict(state["teacher"])
        student.load_state_dict(state["student"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        generator.set_state(state["generator"])
        first_stage, offset, steps = state["stage"], state["offset"], state["steps"]
        training_seconds = state["training_seconds"]
    elif smoke:
        example = pair(indices[0], 5)
        losses = []
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(example, 5)
            losses.append(loss.item())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            assert any(
                p.grad is not None and p.grad.isfinite().all()
                for p in student.parameters()
            )
            scaler.step(optimizer)
            scaler.update()
        assert losses[-1] < 0.85 * losses[0], losses
        student.load_state_dict(teacher.state_dict())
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
                    "initial_loss": losses[0],
                    "final_loss": losses[-1],
                }
            )
        )

    def save(stage, position, elapsed):
        temp = path.with_suffix(".tmp")
        torch.save(
            {
                "teacher": teacher.state_dict(),
                "student": student.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "generator": generator.get_state(),
                "stage": stage,
                "offset": position,
                "steps": steps,
                "training_seconds": elapsed,
            },
            temp,
        )
        temp.replace(path)

    accumulation = cfg["accumulation"]
    with SummaryWriter(
        str(out / "tensorboard"), purge_step=steps + 1 if steps else None
    ) as writer:
        for stage, stride in enumerate((5, 10)):
            if stage < first_stage:
                continue
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            running = 0.0
            for i, index in enumerate(indices):
                if stage == first_stage and i < offset:
                    continue
                loss = loss_for(pair(index, stride), stride)
                group = min(
                    accumulation, len(indices) - (i // accumulation) * accumulation
                )
                scaler.scale(loss / group).backward()
                running += loss.item()
                if (i + 1) % accumulation == 0 or i + 1 == len(indices):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
                    writer.add_scalar(
                        "train/two_step_target_mse", running / group, steps
                    )
                    running = 0.0
                    if steps % 64 == 0:
                        save(
                            stage, i + 1, training_seconds + time.perf_counter() - start
                        )
            torch.cuda.synchronize()
            training_seconds += time.perf_counter() - start
            teacher.load_state_dict(student.state_dict())
            optimizer.state.clear()
            if stage == 0:
                torch.save(student.state_dict(), out / "student-20-step.pt")
            save(stage + 1, 0, training_seconds)

    student.eval()
    reference = network(device).eval().requires_grad_(False)
    reference.load_state_dict(
        torch.load(cfg["teacher_checkpoint"], map_location="cpu", weights_only=True)[
            "model"
        ]
    )
    intermediate = network(device).eval().requires_grad_(False)
    intermediate.load_state_dict(
        torch.load(out / "student-20-step.pt", map_location="cpu", weights_only=True)
    )
    records, sampled = [], None
    for stride, model in ((5, reference), (10, intermediate), (20, student)):
        samples = []
        rng = torch.Generator(device=device).manual_seed(seed + 2)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            for _ in range(cfg["samples"]):
                image = torch.randn((1, 3, 32, 32), device=device, generator=rng)
                for t in range(200, 0, -stride):
                    image = transition(image, predict(model, image, t), t, t - stride)
                samples.append(image.clamp(-1, 1).add(1).div(2).cpu())
        elapsed = time.perf_counter() - start
        images = torch.cat(samples)
        if sampled is None:
            sampled = images
        stem = f"ddim-{200 // stride}"
        torch.save(images, out / f"{stem}-images.pt")
        save_image(images[:16], out / f"{stem}-grid.png", nrow=4)
        records.append(
            {
                "dataset": "CIFAR-10",
                "dataset_version": "Original Python batch release",
                "dataset_license": cfg["dataset_license"],
                "model": "Progressively distilled compact U-Net",
                "model_license": "Project-trained model",
                "seed": seed,
                "steps": 200 // stride,
                "samples": len(images),
                "train_count_per_stage": len(indices),
                "mse_vs_teacher": mse_loss(images, sampled).item(),
                "training_seconds": training_seconds,
                "inference_seconds": elapsed,
                "checkpoint_bytes": path.stat().st_size,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_system_memory_bytes": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                * 1024,
                "parameter_count": sum(p.numel() for p in student.parameters()),
            }
        )
    (out / "metrics.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
