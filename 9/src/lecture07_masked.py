import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torchvision.utils import save_image
from transformers import (
    AutoImageProcessor,
    AutoModelForMaskedLM,
    AutoTokenizer,
    ViTMAEForPreTraining,
)

from lecture07_clip import coco_records
from xai_common import finish, peak_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out, seed = args.output_dir, cfg["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    ids, reader, references = coco_records(seed, cfg["test_examples"], "test")
    kind, ident, revision = cfg["task"], cfg["model"], cfg["model_revision"]
    if kind == "language":
        processor = AutoTokenizer.from_pretrained(ident, revision=revision, token=False)
        model = (
            AutoModelForMaskedLM.from_pretrained(
                ident,
                revision=revision,
                token=False,
                use_safetensors=True,
                torch_dtype=torch.float16,
            )
            .eval()
            .to(device)
        )
    else:
        processor = AutoImageProcessor.from_pretrained(
            ident, revision=revision, token=False
        )
        model = (
            ViTMAEForPreTraining.from_pretrained(
                ident,
                revision=revision,
                token=False,
                use_safetensors=True,
                torch_dtype=torch.float16,
            )
            .eval()
            .to(device)
        )
    start = time.perf_counter()
    rows = []
    for i, index in enumerate(ids):
        with torch.inference_mode():
            if kind == "language":
                phrase = references[index][0][1]
                batch = processor(
                    phrase, return_tensors="pt", return_special_tokens_mask=True
                )
                eligible = torch.where(batch.pop("special_tokens_mask")[0] == 0)[0]
                assert len(eligible)
                pos = int(eligible[(seed + index) % len(eligible)])
                label = int(batch.input_ids[0, pos])
                batch.input_ids[0, pos] = processor.mask_token_id
                logits = model(**batch.to(device)).logits.float()[0, pos]
                assert logits.isfinite().all()
                top = logits.topk(5).indices.tolist()
                rows.append(
                    {
                        "image_id": index,
                        "caption": phrase,
                        "masked_token_index": pos,
                        "masked_token": processor.convert_ids_to_tokens(label),
                        "top_predictions": processor.convert_ids_to_tokens(top),
                        "correct_top1": top[0] == label,
                        "correct_top5": label in top,
                    }
                )
            else:
                image, _ = reader(index)
                pixels = processor(images=image, return_tensors="pt").pixel_values.to(
                    device, dtype=torch.float16
                )
                result = model(pixel_values=pixels)
                patches = model.patchify(pixels).float()
                assert patches.shape == result.logits.shape
                mask = result.mask.bool()
                loss = (
                    (result.logits.float()[mask] - patches[mask]).square().mean().item()
                )
                rows.append(
                    {
                        "image_id": index,
                        "masked_patch_mse": loss,
                        "masked_patch_fraction": mask.float().mean().item(),
                    }
                )
                if i == 0:
                    restored = torch.where(mask[..., None], result.logits, patches)
                    pictures = torch.cat(
                        (pixels.float(), model.unpatchify(restored).float())
                    ).cpu()
                    mean = torch.tensor(processor.image_mean)[None, :, None, None]
                    std = torch.tensor(processor.image_std)[None, :, None, None]
                    pictures = (pictures * std + mean).clamp(0, 1)
                    torch.save(
                        {"pictures": pictures, "mask": mask.cpu()},
                        out / "patch-grid-source.pt",
                    )
                    save_image(pictures, out / "patch-grid.png", nrow=2)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    (out / "observations.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    if cfg["mode"] == "smoke":
        (out / "preflight.json").write_text(
            json.dumps(
                {
                    "dataset": "passed",
                    "output_shape": "passed",
                    "forward": "passed",
                    "loss": (
                        "finite masked patch error"
                        if kind == "image"
                        else "finite masked token logits"
                    ),
                    "backward": "not applicable to frozen inference",
                    "overfit": "not applicable to frozen inference",
                }
            )
        )
    fields = (
        {
            "masked_top1_accuracy": sum(r["correct_top1"] for r in rows) / len(rows),
            "masked_top5_accuracy": sum(r["correct_top5"] for r in rows) / len(rows),
        }
        if kind == "language"
        else {"masked_patch_mse": sum(r["masked_patch_mse"] for r in rows) / len(rows)}
    )
    finish(
        out,
        [
            fields
            | {
                "dataset": "MS COCO 2017 Captions",
                "dataset_version": "Official validation split",
                "dataset_license": "Annotations CC BY 4.0 and image-specific terms",
                "model": ident,
                "model_license": "Apache-2.0",
                "model_revision": revision,
                "seed": seed,
                "inference_seconds": elapsed,
                "test_count": len(rows),
                "throughput": len(rows) / elapsed,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_system_memory_bytes": peak_bytes(),
                "parameter_count": sum(p.numel() for p in model.parameters()),
            }
        ],
    )


if __name__ == "__main__":
    main()
