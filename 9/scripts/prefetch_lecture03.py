from huggingface_hub import snapshot_download

snapshot_download(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    allow_patterns=[
        "model_index.json",
        "*/config.json",
        "scheduler/*.json",
        "feature_extractor/*.json",
        "tokenizer/*.json",
        "tokenizer/*.txt",
        "*/*.fp16.safetensors",
    ],
    token=False,
    max_workers=2,
)
snapshot_download(
    "openai/clip-vit-base-patch32",
    revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    allow_patterns=["*.json", "merges.txt", "pytorch_model.bin"],
    token=False,
    max_workers=2,
)
print("Pinned model cache downloads completed.", flush=True)
