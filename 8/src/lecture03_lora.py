import argparse
import csv
import hashlib
import json
import resource
import time
from pathlib import Path

import torch
import yaml
from diffusers import DDPMScheduler, StableDiffusionPipeline
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import save_file
from torch.nn.functional import mse_loss
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
from torchvision.transforms.functional import to_pil_image
from transformers import CLIPModel, CLIPProcessor


def json_write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def pick(example_ids, count, salt):
    return sorted(
        example_ids,
        key=lambda item: (hashlib.sha256(f"{salt}:{item}".encode()).hexdigest(), item),
    )[:count]


def load_examples(cfg, split):
    count = cfg[f"{split}_examples"]
    if cfg["dataset"] == "Oxford-IIIT Pet":
        data = OxfordIIITPet(
            "datasets/torchvision",
            split="trainval" if split == "train" else "test",
            target_types="category",
            download=True,
        )
        indices = pick(range(len(data)), count, cfg["seed"])

        def read(index):
            image, label = data[index]
            breed = data.classes[label].replace("_", " ").lower()
            return image, f"a photo of a {breed} pet"

        return indices, read
    folder = Path("datasets/coco2017")
    fold = "train" if split == "train" else "val"
    payload = json.loads(
        (folder / "annotations" / f"captions_{fold}2017.json").read_text()
    )
    all_captions = {}
    for caption in sorted(payload["annotations"], key=lambda row: row["id"]):
        all_captions.setdefault(caption["image_id"], []).append(
            caption["caption"].strip()
        )
    files = {
        img["id"]: img["file_name"]
        for img in payload["images"]
        if img["id"] in all_captions
    }
    indices = pick(files, count, cfg["seed"])

    def read(index):
        from PIL import Image

        with Image.open(folder / f"{fold}2017" / files[index]) as image:
            return image.convert("RGB"), all_captions[index][0]

    return indices, read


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
    res = cfg["resolution"]
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    train_ids, train_reader = load_examples(cfg, "train")
    test_ids, test_reader = load_examples(cfg, "test")
    assert (
        len(train_ids) == cfg["train_examples"]
        and len(test_ids) == cfg["test_examples"]
    )
    json_write(out / "subset-indices.json", {"train": train_ids, "test": test_ids})
    transform = Compose(
        [
            Resize(res, antialias=True),
            CenterCrop(res),
            ToTensor(),
            Normalize([0.5] * 3, [0.5] * 3),
        ]
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        cfg["model"],
        revision=cfg["model_revision"],
        torch_dtype=torch.float16,
        use_safetensors=True,
        variant="fp16",
        token=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()
    pipe.enable_attention_slicing("auto")
    vae, unet, text = pipe.vae, pipe.unet, pipe.text_encoder
    for module in (vae, unet, text):
        module.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    unet.add_adapter(
        LoraConfig(
            r=cfg["rank"],
            lora_alpha=cfg["rank"],
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
    )
    trainable = [param for param in unet.parameters() if param.requires_grad]
    for param in trainable:
        param.data = param.data.float()
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    noise_schedule = DDPMScheduler.from_config(pipe.scheduler.config)
    start_pos = step = 0
    train_seconds = 0.0
    if args.resume:
        payload = torch.load(args.resume, weights_only=True, map_location="cpu")
        set_peft_model_state_dict(unet, payload["adapter"])
        optimizer.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload["scaler"])
        generator.set_state(payload["generator"])
        start_pos, step = payload["offset"], payload["step"]
        train_seconds = payload["training_seconds"]

    def inputs(index):
        image, caption = train_reader(index)
        pixels = transform(image.convert("RGB"))[None].to(device, dtype=torch.float16)
        assert pixels.shape == (1, 3, res, res) and caption
        tokens = pipe.tokenizer(
            caption,
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        with torch.no_grad():
            latents = vae.encode(pixels).latent_dist.mode() * vae.config.scaling_factor
            embeds = text(tokens.input_ids.to(device))[0]
        noise = torch.randn(
            latents.shape, device=device, generator=generator, dtype=torch.float16
        )
        timestep = torch.randint(
            0,
            noise_schedule.config.num_train_timesteps,
            (1,),
            device=device,
            generator=generator,
        )
        noisy = noise_schedule.add_noise(latents, noise, timestep)
        return noisy, timestep, embeds, noise

    def objective(batch):
        noisy, t, embeds, noise = batch
        with torch.autocast("cuda", dtype=torch.float16):
            predicted = unet(noisy, t, encoder_hidden_states=embeds).sample
        assert predicted.shape == noise.shape
        loss = mse_loss(predicted.float(), noise.float())
        assert loss.isfinite()
        return loss

    unet.train()
    initial = {
        name: value.detach().cpu().clone()
        for name, value in get_peft_model_state_dict(unet).items()
    }
    if smoke and not args.resume:
        batch = inputs(train_ids[0])
        probe_losses = []
        for _ in range(16):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(batch)
            probe_losses.append(loss.item())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            assert all(
                param.grad is not None and param.grad.isfinite().all()
                for param in trainable
            )
            scaler.step(optimizer)
            scaler.update()
        if min(probe_losses[-4:]) >= probe_losses[0]:
            raise RuntimeError(
                f"Fixed-example LoRA loss did not decrease: {probe_losses}"
            )
        set_peft_model_state_dict(unet, initial)
        optimizer.state.clear()
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        json_write(
            out / "preflight.json",
            {
                "dataset": "passed",
                "output_shape": "passed",
                "loss": "passed",
                "forward": "passed",
                "backward": "passed",
                "overfit": "passed",
                "loss_trace": probe_losses,
            },
        )

    start = time.perf_counter()
    accumulation = cfg["accumulation"]
    optimizer.zero_grad(set_to_none=True)
    running = 0.0
    with SummaryWriter(
        str(out / "tensorboard"), purge_step=step + 1 if step else None
    ) as writer:
        for offset in range(start_pos, cfg["train_steps"] * accumulation):
            loss = objective(inputs(train_ids[offset % len(train_ids)]))
            scaler.scale(loss / accumulation).backward()
            running += loss.item()
            if (offset + 1) % accumulation:
                continue
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            writer.add_scalar("train/noise_mse", running / accumulation, step)
            running = 0.0
            if step % 25 == 0 or step == cfg["train_steps"]:
                torch.cuda.synchronize()
                temp = out / "latest.tmp"
                torch.save(
                    {
                        "adapter": get_peft_model_state_dict(unet),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "generator": generator.get_state(),
                        "offset": offset + 1,
                        "step": step,
                        "training_seconds": train_seconds + time.perf_counter() - start,
                    },
                    temp,
                )
                temp.replace(out / "latest.pt")
                print(f"optimizer_step={step}")
    torch.cuda.synchronize()
    train_seconds += time.perf_counter() - start
    adapter = get_peft_model_state_dict(unet)
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in adapter.items()},
        out / "adapter.safetensors",
    )
    peak_training_bytes = torch.cuda.max_memory_allocated(device)
    unet.eval()
    clip = CLIPModel.from_pretrained(
        cfg["clip"], revision=cfg["clip_revision"], use_safetensors=False
    ).eval()
    clip_processor = CLIPProcessor.from_pretrained(
        cfg["clip"], revision=cfg["clip_revision"]
    )
    import lpips

    perceptual = lpips.LPIPS(net="alex").to(device).eval()
    from cleanfid.features import build_feature_extractor
    from cleanfid.resize import build_resizer

    feature_model = build_feature_extractor(
        "clean", device=device, use_dataparallel=False
    )
    resize = build_resizer("clean")

    def features(img):
        import numpy as np

        pixels = torch.from_numpy(resize(np.array(img.convert("RGB")))).permute(
            2, 0, 1
        )[None]
        return feature_model(pixels.to(device)).cpu().reshape(1, -1)

    def capture_cross_attention(module, args, kwargs):

        if attention:
            return
        states = kwargs.get("encoder_hidden_states")
        if states is None or not args or args[0].ndim != 3:
            return
        query = module.to_q(args[0][-1:])
        key = module.to_k(states[-1:])
        query = module.head_to_batch_dim(query).float()
        key = module.head_to_batch_dim(key).float()
        weights = (torch.bmm(query, key.transpose(1, 2)) * module.scale).softmax(dim=-1)
        attention["weights"] = weights.mean(0).cpu()

    attention = {}
    records = []
    references = []
    reconstruction = []
    eval_inputs = []
    with torch.inference_mode():
        for index in test_ids:
            image, prompt = test_reader(index)
            inp = transform(image.convert("RGB"))[None].to(device, dtype=torch.float16)
            eval_inputs.append((index, prompt))
            latent = vae.encode(inp).latent_dist.mode()
            decoded = vae.decode(latent).sample.float().clamp(-1, 1)
            reconstruction.append(
                {
                    "image_id": index,
                    "mse": mse_loss(decoded, inp.float()).item() / 4,
                    "lpips": perceptual(decoded, inp.float()).item(),
                }
            )
            references.append(
                features(to_pil_image(inp[0].float().cpu().add(1).div(2)))
            )
        ref = torch.cat(references)
        torch.save(ref, out / "real-inception-features.pt")
        for treatment in ("base", "adapter"):
            if treatment == "base":
                unet.disable_adapters()
            else:
                unet.enable_adapters()
            for guidance in cfg["guidance_scales"]:
                for steps in cfg["inference_steps"]:
                    arm = out / f"{treatment}-{guidance:g}-{steps}"
                    arm.mkdir(exist_ok=True)
                    sims, times, fake = [], [], []
                    generation_peak = 0
                    for i, (index, prompt) in enumerate(eval_inputs):
                        sampler = torch.Generator(device=device).manual_seed(
                            seed + 200 + i
                        )
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats(device)
                        start = time.perf_counter()
                        generated = pipe(
                            prompt=prompt,
                            height=res,
                            width=res,
                            num_inference_steps=steps,
                            guidance_scale=guidance,
                            generator=sampler,
                        ).images[0]
                        torch.cuda.synchronize()
                        times.append(time.perf_counter() - start)
                        generation_peak = max(
                            generation_peak, torch.cuda.max_memory_allocated(device)
                        )
                        generated.save(arm / f"{index}.png")
                        fake.append(features(generated))
                        batch = clip_processor(
                            text=["A photo depicts " + prompt],
                            images=[generated],
                            return_tensors="pt",
                            truncation=True,
                        )
                        clip_output = clip(**batch)
                        similarity = torch.nn.functional.cosine_similarity(
                            clip_output.text_embeds, clip_output.image_embeds
                        ).item()
                        sims.append(similarity)
                    if not attention:
                        index, prompt = eval_inputs[0]
                        sampler = torch.Generator(device=device).manual_seed(seed + 200)
                        cross = (
                            pipe.unet.mid_block.attentions[0]
                            .transformer_blocks[0]
                            .attn2
                        )
                        hook = cross.register_forward_pre_hook(
                            capture_cross_attention, with_kwargs=True
                        )
                        try:
                            pipe(
                                prompt=prompt,
                                height=res,
                                width=res,
                                num_inference_steps=steps,
                                guidance_scale=guidance,
                                generator=sampler,
                            )
                        finally:
                            hook.remove()
                        if "weights" in attention:
                            import matplotlib

                            matplotlib.use("Agg")
                            from matplotlib import pyplot as plt

                            weights = attention["weights"]
                            tokens = pipe.tokenizer(
                                prompt,
                                truncation=True,
                                max_length=pipe.tokenizer.model_max_length,
                            ).input_ids
                            torch.save(
                                {
                                    "weights": weights,
                                    "prompt_tokens": tokens,
                                    "image_id": index,
                                    "guidance": guidance,
                                    "steps": steps,
                                },
                                out / "cross-attention-source.pt",
                            )
                            labels = pipe.tokenizer.convert_ids_to_tokens(tokens)
                            fig, axis = plt.subplots(
                                figsize=(8, 3.8), layout="constrained"
                            )
                            shown = axis.imshow(
                                weights[:, : len(labels)].T,
                                aspect="auto",
                                cmap="viridis",
                            )
                            axis.set_yticks(range(len(labels)), labels)
                            axis.set(
                                xlabel="Spatial query index", ylabel="Prompt token"
                            )
                            fig.colorbar(shown, ax=axis, label="Mean attention weight")
                            fig.savefig(out / "cross-attention.png", dpi=150)
                            plt.close(fig)
                    observations = [
                        {
                            "image_id": index,
                            "prompt": prompt,
                            "seed": seed + 200 + i,
                            "clip_cosine": sims[i],
                            "clip_score": 2.5 * max(0.0, sims[i]),
                            "generation_seconds": times[i],
                        }
                        for i, (index, prompt) in enumerate(eval_inputs)
                    ]
                    json_write(arm / "observations.json", observations)
                    fake = torch.cat(fake)
                    torch.save(fake, arm / "fake-inception-features.pt")
                    from torchmetrics.image.kid import KernelInceptionDistance

                    kid = KernelInceptionDistance(
                        feature=torch.nn.Identity(),
                        subsets=20,
                        subset_size=min(len(fake), 16),
                    )
                    kid.update(ref, real=True)
                    kid.update(fake, real=False)
                    with torch.random.fork_rng(devices=[]):
                        torch.random.default_generator.manual_seed(seed + 8)
                        kmean, kstd = kid.compute()
                    records.append(
                        {
                            "dataset": cfg["dataset"],
                            "dataset_version": cfg["dataset_version"],
                            "dataset_license": cfg["dataset_license"],
                            "model": cfg["model"],
                            "model_revision": cfg["model_revision"],
                            "model_license": cfg["model_license"],
                            "seed": seed,
                            "treatment": treatment,
                            "guidance_scale": guidance,
                            "steps": steps,
                            "clip_cosine": sum(sims) / len(sims),
                            "clip_score": sum(row["clip_score"] for row in observations)
                            / len(observations),
                            "kid_mean": kmean.item(),
                            "kid_std": kstd.item(),
                            "lpips_reconstruction": sum(
                                r["lpips"] for r in reconstruction
                            )
                            / len(reconstruction),
                            "training_seconds": (
                                train_seconds if treatment == "adapter" else 0
                            ),
                            "inference_seconds": sum(times),
                            "peak_vram_bytes": max(
                                peak_training_bytes if treatment == "adapter" else 0,
                                generation_peak,
                            ),
                            "peak_system_memory_bytes": resource.getrusage(
                                resource.RUSAGE_SELF
                            ).ru_maxrss
                            * 1024,
                            "adapter_bytes": (
                                (out / "adapter.safetensors").stat().st_size
                                if treatment == "adapter"
                                else 0
                            ),
                            "parameter_count": sum(
                                p.numel() for p in unet.parameters()
                            ),
                            "trainable_parameters": sum(p.numel() for p in trainable),
                        }
                    )
                    json_write(out / "partial-metrics.json", records)
    json_write(out / "reconstruction.json", reconstruction)
    json_write(out / "metrics.json", records)
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
