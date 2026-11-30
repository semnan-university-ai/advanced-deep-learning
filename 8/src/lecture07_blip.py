import argparse
import gc
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import nltk
import numpy as np
import torch
import yaml
from nltk.translate.meteor_score import meteor_score
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from safetensors.torch import save_file
from transformers import (
    BitsAndBytesConfig,
    BlipForConditionalGeneration,
    BlipForQuestionAnswering,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
)

from lecture07_clip import coco_records
from xai_common import finish, peak_bytes, write_rows

CLIP_REPO = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def vqa_score(prediction, references):

    number = dict(
        zip(
            "zero one two three four five six seven eight nine ten".split(),
            map(str, range(11)),
        )
    )

    def normalize(value):
        value = re.sub(r"(?<=\d),(?=\d)", "", value.lower())
        value = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", value)
        value = re.sub(r"[^\w\s'.:]", " ", value)
        return " ".join(
            number.get(word, word)
            for word in value.split()
            if word not in {"a", "an", "the"}
        )

    pred, refs = normalize(prediction), list(map(normalize, references))
    matches = refs.count(pred)
    return sum(min(1, (matches - (ref == pred)) / 3) for ref in refs) / len(refs)


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def corpus_bleu(references, hypotheses):

    correct = [0] * 4
    totals = [0] * 4
    predicted_length = reference_length = 0
    for choices, hypothesis in zip(references, hypotheses, strict=True):
        predicted_length += len(hypothesis)
        reference_length += min(
            (len(ref) for ref in choices), key=lambda n: (abs(n - len(hypothesis)), n)
        )
        for order in range(1, 5):

            def ngrams(sequence):
                return Counter(
                    tuple(sequence[i : i + order])
                    for i in range(len(sequence) - order + 1)
                )

            seen = ngrams(hypothesis)
            ceiling = Counter()
            for reference in choices:
                ceiling |= ngrams(reference)
            correct[order - 1] += sum((seen & ceiling).values())
            totals[order - 1] += sum(seen.values())
    if not all(correct):
        return 0.0
    log_precision = (
        sum(math.log(a / b) for a, b in zip(correct, totals, strict=True)) / 4
    )
    return math.exp(min(0, 1 - reference_length / predicted_length) + log_precision)


def cider_d(references, hypotheses):

    documents = Counter()

    def counts(sequence):
        return [
            Counter(
                tuple(sequence[i : i + order]) for i in range(len(sequence) - order + 1)
            )
            for order in range(1, 5)
        ]

    for refset in references:
        documents.update(
            {
                gram
                for reference in refset
                for order in counts(reference)
                for gram in order
            }
        )

    def vector(sequence):
        return [
            {
                gram: count * math.log(len(references) / max(1, documents[gram]))
                for gram, count in order.items()
            }
            for order in counts(sequence)
        ]

    scores = []
    for refset, prediction in zip(references, hypotheses, strict=True):
        measured = []
        candidate = vector(prediction)
        for reference in refset:
            gaussian = math.exp(
                -((max(0, len(prediction) - 1) - max(0, len(reference) - 1)) ** 2) / 72
            )
            orders = []
            for left, right in zip(candidate, vector(reference), strict=True):
                numerator = sum(
                    min(value, right.get(gram, 0.0)) * right.get(gram, 0.0)
                    for gram, value in left.items()
                )
                denominator = math.sqrt(
                    sum(v * v for v in left.values())
                    * sum(v * v for v in right.values())
                )
                orders.append(numerator / denominator if denominator else 0.0)
            measured.append(2.5 * gaussian * sum(orders))
        scores.append(sum(measured) / len(measured))
    return scores


def rouge(reference, hypothesis):
    if not reference or not hypothesis:
        return 0.0
    row = [0] * (len(hypothesis) + 1)
    for token in reference:
        previous = 0
        for index, other in enumerate(hypothesis, 1):
            old = row[index]
            row[index] = (
                previous + 1 if token == other else max(row[index], row[index - 1])
            )
            previous = old
    return 2 * row[-1] / (len(reference) + len(hypothesis))


def data_for(cfg, split):
    if cfg["task"] == "captioning":
        ids, reader, captions = coco_records(
            cfg["seed"], cfg[f"{split}_examples"], split
        )
        return [
            (
                index,
                "",
                [value for _, value in captions[index]],
                lambda i=index: reader(i)[0],
            )
            for index in ids
        ]
    from PIL import Image

    fold = "train" if split == "train" else "val"
    root = Path("datasets/vqa-v2")
    rows = json.loads((root / f"{fold}-subset-{cfg['seed']}.json").read_text())

    def image(image_id):
        with Image.open(
            root / f"{fold}2014" / f"COCO_{fold}2014_{image_id:012d}.jpg"
        ) as f:
            return f.convert("RGB")

    return [
        (
            r["question_id"],
            r["question"],
            [r["majority_answer"]] if split == "train" else r["answers"],
            lambda id=r["image_id"]: image(id),
        )
        for r in rows[: cfg[f"{split}_examples"]]
    ]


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
    smoke, caption = cfg["mode"] == "smoke", cfg["task"] == "captioning"
    ident, revision = cfg["model"], cfg["model_revision"]
    kind = BlipForConditionalGeneration if caption else BlipForQuestionAnswering
    processor = BlipProcessor.from_pretrained(ident, revision=revision, token=False)
    options = {
        "revision": revision,
        "use_safetensors": not caption,
        "token": False,
        "torch_dtype": torch.float16,
    }
    training, test = data_for(cfg, "train"), data_for(cfg, "test")
    assert len(training) == cfg["train_examples"] and len(test) == cfg["test_examples"]
    (out / "subset-ids.json").write_text(
        json.dumps({"train": [x[0] for x in training], "test": [x[0] for x in test]})
    )
    model = kind.from_pretrained(ident, **options).to(device)
    model.requires_grad_(False)
    core = model

    model = get_peft_model(
        model,
        LoraConfig(
            r=4, lora_alpha=4, target_modules=r".*text_decoder.*\.(query|value)"
        ),
    )

    if hasattr(core, "_require_grads_hook"):
        core.disable_input_require_grads()
    if core.supports_gradient_checkpointing:
        core.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    count = sum(p.numel() for p in model.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable
    opt = torch.optim.AdamW(trainable, lr=cfg["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    offset, train_seconds = 0, 0.0

    def batch_for(example):
        _, question, _, read = example
        batch = processor(
            images=read(), text=None if caption else question, return_tensors="pt"
        )
        return {
            k: (
                v.to(device, dtype=torch.float16)
                if v.is_floating_point()
                else v.to(device)
            )
            for k, v in batch.items()
        }

    def objective(example, batch=None):
        inputs = dict(batch_for(example) if batch is None else batch)
        answer = processor.tokenizer(
            example[2][0], truncation=True, max_length=40, return_tensors="pt"
        ).input_ids.to(device)
        answer[:, 0] = core.config.text_config.bos_token_id
        if caption:
            inputs["input_ids"] = answer
        else:
            inputs["decoder_input_ids"] = answer
        with torch.autocast("cuda", dtype=torch.float16):
            result = core(**inputs, labels=answer)
        assert result.loss.isfinite()
        return result.loss.float()

    def save_state(position, elapsed):
        temporary = out / "latest.tmp"
        torch.save(
            {
                "step": position,
                "adapter": get_peft_model_state_dict(model),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "training_seconds": elapsed,
                "rng": torch.cuda.get_rng_state(),
            },
            temporary,
        )
        temporary.replace(out / "latest.pt")

    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        offset, train_seconds = state["step"], state["training_seconds"]
        set_peft_model_state_dict(model, state["adapter"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.cuda.set_rng_state(state["rng"])
    model.train()
    if smoke and not args.resume:
        initial = {
            name: p.detach().clone()
            for name, p in get_peft_model_state_dict(model).items()
        }
        example = training[0]
        batch = batch_for(example)
        trace = []
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            loss = objective(example, batch)
            trace.append(loss.item())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            assert any(
                p.grad is not None and p.grad.isfinite().all() for p in trainable
            )
            scaler.step(opt)
            scaler.update()
        assert min(trace[-4:]) < trace[0], trace
        set_peft_model_state_dict(model, initial)
        opt.state.clear()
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
    opt.zero_grad(set_to_none=True)
    start = time.perf_counter()
    accumulation = cfg["accumulation"]
    for i in range(offset, cfg["train_steps"] * accumulation):
        loss = objective(training[i % len(training)])
        scaler.scale(loss / accumulation).backward()
        if (i + 1) % accumulation == 0:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if (i + 1) % (accumulation * 20) == 0 or i + 1 == cfg[
                "train_steps"
            ] * accumulation:
                save_state(i + 1, train_seconds + time.perf_counter() - start)
    torch.cuda.synchronize()
    train_seconds += time.perf_counter() - start
    training_peak = torch.cuda.max_memory_allocated(device)
    adapter = out / "adapter.safetensors"
    save_file(
        {
            k: v.detach().cpu().contiguous()
            for k, v in get_peft_model_state_dict(model).items()
        },
        adapter,
    )
    if caption:
        nltk.data.path.insert(0, str(Path("datasets/nltk").resolve()))
        clip = CLIPModel.from_pretrained(
            CLIP_REPO, revision=CLIP_REVISION, use_safetensors=False, token=False
        ).eval()
        clip_processor = CLIPProcessor.from_pretrained(
            CLIP_REPO, revision=CLIP_REVISION, token=False
        )

    def evaluate(current, treatment):
        current.eval()
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        observations = []
        with torch.inference_mode():
            for example in test:
                index, prompt, refs, _ = example
                text = processor.decode(
                    current.generate(
                        **batch_for(example), max_new_tokens=24 if caption else 10
                    )[0],
                    skip_special_tokens=True,
                )
                observations.append(
                    {
                        "id": index,
                        "prompt": prompt,
                        "prediction": text,
                        "references": refs,
                        "vqa_accuracy": None if caption else vqa_score(text, refs),
                    }
                )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        generation_peak = torch.cuda.max_memory_allocated(device)
        metrics = {}
        if caption:
            refs = [[tokens(s) for s in row["references"]] for row in observations]
            hyp = [tokens(row["prediction"]) for row in observations]
            cider_scores = cider_d(refs, hyp)
            for observation, value, refset, prediction, example in zip(
                observations, cider_scores, refs, hyp, test, strict=True
            ):
                observation["cider_d"] = value
                observation["meteor"] = (
                    meteor_score(refset, prediction) if prediction else 0.0
                )
                clip_batch = clip_processor(
                    text=["A photo depicts " + observation["prediction"]],
                    images=[example[3]()],
                    return_tensors="pt",
                    truncation=True,
                )
                with torch.inference_mode():
                    embeds = clip(**clip_batch)
                    cosine = torch.nn.functional.cosine_similarity(
                        embeds.image_embeds, embeds.text_embeds
                    ).item()
                observation["clip_score"] = 2.5 * max(0.0, cosine)
            metrics.update(
                bleu=corpus_bleu(refs, hyp),
                cider_d=float(np.mean(cider_scores)),
                rouge_l=float(
                    np.mean(
                        [
                            max(rouge(ref, h) for ref in refset)
                            for refset, h in zip(refs, hyp)
                        ]
                    )
                ),
                meteor=float(np.mean([row["meteor"] for row in observations])),
                clip_score=float(np.mean([row["clip_score"] for row in observations])),
                clip_revision=CLIP_REVISION,
            )
        else:
            metrics["vqa_accuracy"] = float(
                np.mean([row["vqa_accuracy"] for row in observations])
            )
            metrics["vqa_normalization"] = (
                "Local number, article, case, and punctuation normalization"
            )
        (out / f"{treatment}-predictions.json").write_text(
            json.dumps(observations, indent=2, allow_nan=False)
        )
        dataset = "MS COCO 2017 Captions" if caption else "VQA v2"
        return metrics | {
            "dataset": dataset,
            "dataset_version": "Official train and validation splits",
            "dataset_license": "Annotations CC BY 4.0 and image-specific terms",
            "model": ident,
            "model_revision": revision,
            "model_license": "BSD-3-Clause",
            "seed": seed,
            "treatment": treatment,
            "inference_seconds": seconds,
            "training_seconds": train_seconds if treatment == "lora" else 0,
            "throughput": len(observations) / seconds,
            "test_count": len(observations),
            "parameter_count": count,
            "peak_vram_bytes": max(
                generation_peak, training_peak if treatment == "lora" else 0
            ),
            "peak_system_memory_bytes": peak_bytes(),
            "model_size_bytes": int(current.get_memory_footprint()),
            "adapter_bytes": adapter.stat().st_size if treatment == "lora" else 0,
        }

    with model.disable_adapter():
        rows = [evaluate(core, "base-fp16")]
    rows.append(evaluate(core, "lora"))
    finish(out, rows)
    del opt, scaler, trainable, model, core
    gc.collect()
    torch.cuda.empty_cache()
    if cfg.get("test_nf4", False):
        try:
            quant = kind.from_pretrained(
                ident,
                **options,
                device_map={"": 0},
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                ),
            )
            rows.append(evaluate(quant, "nf4"))
            finish(out, rows)
        except (ValueError, RuntimeError, ImportError) as error:
            import traceback

            (out / "nf4-failure.log").write_text(traceback.format_exc())
            print(f"NF4 comparison failed: {error}", flush=True)


if __name__ == "__main__":
    main()
