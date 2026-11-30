import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from textwrap import fill


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--images", type=Path, default=Path("datasets/coco2017/val2017")
    )
    parser.add_argument("--limit", type=int, default=36)
    args = parser.parse_args()
    observations = json.loads(args.predictions.read_text())
    ordered = sorted(observations, key=lambda row: (row["clip_score"], row["id"]))[
        : args.limit
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(ordered), 9):
        figure, axes = plt.subplots(3, 3, figsize=(12, 11), layout="constrained")
        for axis, row in zip(axes.flat, ordered[offset : offset + 9]):
            with Image.open(args.images / f"{row['id']:012d}.jpg") as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(f"{row['id']}\n{fill(row['prediction'], 40)}", fontsize=9)
        for axis in axes.flat:
            axis.set_axis_off()
        figure.savefig(args.output / f"captions-{offset // 9 + 1:02d}.png", dpi=150)
        plt.close(figure)
    (args.output / "selected-predictions.json").write_text(
        json.dumps(ordered, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
