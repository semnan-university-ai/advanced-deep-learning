import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path("datasets/coco2017")
HOST = "https://s3.amazonaws.com/images.cocodataset.org"


def fetch(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        return
    temp = target.with_suffix(target.suffix + ".partial")
    with urllib.request.urlopen(url, timeout=90) as response, temp.open("wb") as output:
        shutil.copyfileobj(response, output)
    temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=512)
    parser.add_argument("--validation", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    archive = ROOT / "annotations_trainval2017.zip"
    fetch(f"{HOST}/annotations/annotations_trainval2017.zip", archive)
    inventory = {}
    with zipfile.ZipFile(archive) as file:
        for fold, count in (("train", args.train), ("val", args.validation)):
            name = f"annotations/captions_{fold}2017.json"
            path = ROOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = file.read(name)
            path.write_bytes(data)
            annotations = json.loads(data)
            annotated = {row["image_id"] for row in annotations["annotations"]}
            eligible = (row for row in annotations["images"] if row["id"] in annotated)
            selected = sorted(
                eligible,
                key=lambda row: (
                    hashlib.sha256(f"{args.seed}:{row['id']}".encode()).hexdigest(),
                    row["id"],
                ),
            )[:count]
            if len(selected) != count:
                raise ValueError(
                    "Insufficient annotated images for the requested subset."
                )

            def download(row):
                filename = row["file_name"]
                if Path(filename).name != filename:
                    raise ValueError(f"Unexpected COCO filename: {filename}")
                target = ROOT / f"{fold}2017" / filename
                fetch(f"{HOST}/{fold}2017/{filename}", target)
                with Image.open(target) as image:
                    image.verify()
                with target.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                return {
                    "id": row["id"],
                    "file": filename,
                    "sha256": digest,
                    "coco_license_id": row["license"],
                }

            with ThreadPoolExecutor(max_workers=4) as pool:
                inventory[fold] = list(pool.map(download, selected))
            print(f"{fold}: {len(inventory[fold])} verified image files", flush=True)
            (ROOT / f"subset-{args.seed}.json").write_text(
                json.dumps(inventory, indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
