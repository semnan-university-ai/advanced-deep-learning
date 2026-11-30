import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

BASE = "https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa"
IMAGE = "https://s3.amazonaws.com/images.cocodataset.org"
ROOT = Path("datasets/vqa-v2")


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return
    temp = path.with_suffix(path.suffix + ".partial")
    with urllib.request.urlopen(url, timeout=90) as response, temp.open("wb") as out:
        shutil.copyfileobj(response, out)
    temp.replace(path)


def read_release(fold, part):
    name = f"v2_{part}_{fold.title()}_mscoco.zip"
    file = ROOT / name
    fetch(f"{BASE}/{name}", file)
    with zipfile.ZipFile(file) as archive:
        members = [item for item in archive.namelist() if item.endswith(".json")]
        if len(members) != 1:
            raise ValueError(f"Expected one JSON file in {name}")
        return json.loads(archive.read(members[0]))[part.lower()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=int, default=256)
    parser.add_argument("--val", type=int, default=128)
    args = parser.parse_args()
    for fold, count in (("train", args.train), ("val", args.val)):
        questions = read_release(fold, "Questions")
        annotations = {
            row["question_id"]: row for row in read_release(fold, "Annotations")
        }
        ordered = sorted(
            questions,
            key=lambda row: (
                hashlib.sha256(
                    f"{args.seed}:{row['question_id']}".encode()
                ).hexdigest(),
                row["question_id"],
            ),
        )
        subset = []
        for question in ordered[:count]:
            labels = annotations[question["question_id"]]
            assert (
                labels["image_id"] == question["image_id"]
                and len(labels["answers"]) == 10
            )
            subset.append(
                question
                | {
                    "answer_type": labels["answer_type"],
                    "answers": [a["answer"] for a in labels["answers"]],
                    "majority_answer": labels["multiple_choice_answer"],
                }
            )
        filenames = {f"COCO_{fold}2014_{row['image_id']:012d}.jpg" for row in subset}

        def download(name):
            target = ROOT / f"{fold}2014" / name
            fetch(f"{IMAGE}/{fold}2014/{name}", target)
            with Image.open(target) as image:
                image.verify()

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(download, sorted(filenames)))
        (ROOT / f"{fold}-subset-{args.seed}.json").write_text(
            json.dumps(subset, indent=2)
        )
        print(f"{fold}: {len(subset)} questions, {len(filenames)} images", flush=True)


if __name__ == "__main__":
    main()
