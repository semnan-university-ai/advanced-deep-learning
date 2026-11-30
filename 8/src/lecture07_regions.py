import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.ops import box_iou

from lecture07_clip import coco_records
from xai_common import finish, peak_bytes, write_rows


def polygon_mask(polygons, width, height):
    bitmap = Image.new("1", (width, height))
    drawer = ImageDraw.Draw(bitmap)
    for polygon in polygons:
        drawer.polygon(list(zip(polygon[::2], polygon[1::2], strict=True)), fill=1)
    return torch.from_numpy(np.array(bitmap, dtype=bool))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out, seed = args.output_dir, cfg["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    ids, reader, _ = coco_records(seed, cfg["test_examples"], "test")
    annotation_path = Path("datasets/coco2017/annotations/instances_val2017.json")
    payload = json.loads(annotation_path.read_text())
    eligible = set(ids)
    annotations = {index: [] for index in ids}
    for item in payload["annotations"]:
        if item["image_id"] in eligible:
            annotations[item["image_id"]].append(item)
    weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    model = (
        maskrcnn_resnet50_fpn(weights=weights, box_score_thresh=0.05).to(device).eval()
    )
    transform = weights.transforms()
    state = (
        json.loads(args.resume.read_text())
        if args.resume
        else {"images": [], "matches": [], "seconds": 0}
    )
    processed = {row["image_id"] for row in state["images"]}
    for index in ids:
        if index in processed:
            continue
        image, _ = reader(index)
        x = transform(image).to(device)
        assert x.ndim == 3 and x.size(0) == 3
        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            prediction = model([x])[0]
        torch.cuda.synchronize()
        state["seconds"] += time.perf_counter() - start
        truth = annotations[index]
        gt = [
            obj
            for obj in truth
            if not obj["iscrowd"] and isinstance(obj["segmentation"], list)
        ]
        crowds = {obj["category_id"] for obj in truth if obj["iscrowd"]}

        def xyxy(rows):
            return torch.tensor(
                [
                    [x0, y0, x0 + w, y0 + h]
                    for x0, y0, w, h in (obj["bbox"] for obj in rows)
                ],
                dtype=torch.float32,
            ).reshape(-1, 4)

        boxes = xyxy(gt)
        overlap = box_iou(prediction["boxes"].cpu(), boxes)
        available = set(range(len(gt)))
        positives = false_positives = ignored = 0
        keep = []
        for i in prediction["scores"].argsort(descending=True).tolist():
            score, label = (
                prediction["scores"][i].item(),
                prediction["labels"][i].item(),
            )
            if score < cfg["confidence_threshold"]:
                continue
            match = max(
                (j for j in available if gt[j]["category_id"] == label),
                key=lambda j: (overlap[i, j].item(), -j),
                default=None,
            )
            if match is None or overlap[i, match] < 0.5:
                if label in crowds:
                    ignored += 1
                else:
                    false_positives += 1
                continue
            available.remove(match)
            positives += 1
            target = polygon_mask(gt[match]["segmentation"], image.width, image.height)
            estimated = prediction["masks"][i, 0].cpu() > 0.5
            mask_iou = (target & estimated).sum().item() / max(
                1, (target | estimated).sum().item()
            )
            state["matches"].append(
                {
                    "image_id": index,
                    "category_id": label,
                    "annotation_id": gt[match]["id"],
                    "confidence": score,
                    "box_iou": overlap[i, match].item(),
                    "mask_iou": mask_iou,
                }
            )
            keep.append((i, estimated.numpy()))
        if keep and not (out / "regions.png").is_file():
            rgb = np.array(image.convert("RGB"))
            combined = np.logical_or.reduce([mask for _, mask in keep])
            overlay = rgb.copy()
            overlay[combined] = (
                0.6 * rgb[combined] + 0.4 * np.array([255, 95, 20])
            ).astype(np.uint8)
            Image.fromarray(overlay).save(out / "regions.png")
            np.savez_compressed(
                out / "regions-source.npz", image=rgb, mask=combined, image_id=index
            )
        state["images"].append(
            {
                "image_id": index,
                "matched_boxes": positives,
                "unmatched_predictions": false_positives,
                "unmatched_ground_truth": len(available),
                "ignored_crowd_category_predictions": ignored,
            }
        )
        temporary = out / "latest.tmp"
        temporary.write_text(json.dumps(state, allow_nan=False))
        temporary.replace(out / "latest.json")
    rows, matches = state["images"], state["matches"]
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
                    "images": len(rows),
                }
            )
        )
    positives = sum(row["matched_boxes"] for row in rows)
    negatives = sum(row["unmatched_predictions"] for row in rows)
    missed = sum(row["unmatched_ground_truth"] for row in rows)
    write_rows(out / "images.csv", rows)
    if matches:
        write_rows(out / "matched-regions.csv", matches)
    finish(
        out,
        [
            {
                "dataset": "MS COCO 2017",
                "dataset_version": "Official 2017 validation instance masks",
                "dataset_license": "COCO annotations CC BY 4.0 and image-specific terms",
                "model": "Torchvision Mask R-CNN ResNet50 FPN",
                "model_license": "Torchvision BSD-3-Clause",
                "model_version": str(weights),
                "seed": seed,
                "test_count": len(rows),
                "detection_precision": positives / max(1, positives + negatives),
                "detection_recall": positives / max(1, positives + missed),
                "mean_matched_mask_iou": (
                    sum(row["mask_iou"] for row in matches) / positives
                    if positives
                    else None
                ),
                "confidence_threshold": cfg["confidence_threshold"],
                "inference_seconds": state["seconds"],
                "peak_vram_bytes": torch.cuda.max_memory_allocated(device),
                "peak_system_memory_bytes": peak_bytes(),
                "parameter_count": sum(p.numel() for p in model.parameters()),
            }
        ],
    )


if __name__ == "__main__":
    main()
