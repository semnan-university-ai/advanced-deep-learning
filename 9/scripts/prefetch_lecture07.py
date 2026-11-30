from huggingface_hub import snapshot_download
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights

MODELS = (
    (
        "Salesforce/blip-image-captioning-base",
        "82a37760796d32b1411fe092ab5d4e227313294b",
        "pytorch_model.bin",
    ),
    (
        "Salesforce/blip-vqa-base",
        "787b3d35d57e49572baabd22884b3d5a05acf072",
        "model.safetensors",
    ),
    (
        "facebook/vit-mae-base",
        "25b184bea5538bf5c4c852c79d221195fdd2778d",
        "model.safetensors",
    ),
    (
        "google-bert/bert-base-uncased",
        "86b5e0934494bd15c9632b12f734a8a67f723594",
        "model.safetensors",
    ),
)


def main():
    failures = {}
    for repo, revision, weights in MODELS:
        try:
            snapshot_download(
                repo,
                revision=revision,
                token=False,
                max_workers=2,
                allow_patterns=[
                    "config.json",
                    "preprocessor_config.json",
                    "processor_config.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "generation_config.json",
                    "tokenizer.json",
                    "vocab.txt",
                    weights,
                ],
            )
            print(f"Cached {repo} at {revision}.", flush=True)
        except Exception as error:
            failures[repo] = type(error).__name__
            print(f"Could not cache {repo}: {error}", flush=True)
    try:
        weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
        weights.get_state_dict(progress=False, check_hash=True)
        print(f"Cached {weights}.", flush=True)
    except Exception as error:
        failures["Mask R-CNN"] = type(error).__name__
        print(f"Could not cache Mask R-CNN: {error}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
