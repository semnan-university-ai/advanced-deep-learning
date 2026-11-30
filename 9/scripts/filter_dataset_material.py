import argparse
import json
from pathlib import Path


def filter_package(root):
    stale = root / "reports/lecture_07/figure-3.png"
    if stale.is_file():
        report = (stale.parent / "report.md").read_text(encoding="utf-8")
        if "(figure-3.png)" in report:
            raise ValueError("Review the third Lecture 07 figure before release.")
        stale.unlink()

    experiments = root / "experiments"
    for run in (experiments / "lecture_02").glob("celeba-*"):
        for path in run.rglob("*"):
            if path.is_file() and path.suffix.lower() in {
                ".png",
                ".jpg",
                ".jpeg",
                ".pt",
                ".npz",
                ".safetensors",
            }:
                path.unlink()

    for run in (experiments / "lecture_03").glob("coco-lora-*"):
        for path in run.glob("*/observations.json"):
            redact(path, ("prompt",))
        (run / "cross-attention-source.pt").unlink(missing_ok=True)

    lecture = experiments / "lecture_07"
    for run in lecture.glob("clip-retrieval-*"):
        for table in ("train-captions.csv", "test-captions.csv"):
            (run / table).unlink(missing_ok=True)
    for run in lecture.glob("masked-language-*"):
        redact(run / "observations.json", ("caption", "masked_token"))
    for run in lecture.glob("masked-image-*"):
        for name in ("patch-grid.png", "patch-grid-source.pt"):
            (run / name).unlink(missing_ok=True)
    for run in lecture.glob("coco-regions-*"):
        for name in ("regions.png", "regions-source.npz"):
            (run / name).unlink(missing_ok=True)
    for tag in ("blip-captioning-*", "blip-vqa-*"):
        for run in lecture.glob(tag):
            for path in run.glob("*-predictions.json"):
                redact(path, ("references", "prompt"))


def redact(path, fields):
    if path.is_file():
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            for field in fields:
                row.pop(field, None)
        path.write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging", type=Path)
    args = parser.parse_args()
    root = args.staging.resolve(strict=True)
    if root.name != "package" and not root.name.startswith("package."):
        parser.error("Select a dedicated package staging directory.")
    if (root / "datasets").exists() or (root / ".git").exists():
        parser.error(
            "The staging directory contains a dataset directory or repository."
        )
    filter_package(root)


if __name__ == "__main__":
    main()
