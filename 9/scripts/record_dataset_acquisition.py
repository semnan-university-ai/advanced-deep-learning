import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from PIL import Image


def file_record(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    acquired = subprocess.check_output(["stat", "-c", "%w", path], text=True).strip()
    if acquired == "-":
        raise ValueError(f"File creation timestamp is missing for {path.name}")
    return {"file": path.name, "download_utc": acquired, "sha256": digest}


def main():
    base = Path("datasets/vqa-v2")
    records = []
    for fold, count in (("train", 256), ("val", 128)):
        rows = json.loads((base / f"{fold}-subset-42.json").read_text())
        assert len(rows) == count
        identifiers = [row["question_id"] for row in rows]
        assert len(set(identifiers)) == count

        def order(ident):
            return hashlib.sha256(f"42:{ident}".encode()).hexdigest(), ident

        sources = {
            name: base / f"v2_{name}_{fold.title()}_mscoco.zip"
            for name in ("Questions", "Annotations")
        }
        with zipfile.ZipFile(sources["Questions"]) as archive:
            (member,) = (name for name in archive.namelist() if name.endswith(".json"))
            questions = json.loads(archive.read(member))["questions"]
        expected = sorted((row["question_id"] for row in questions), key=order)[:count]
        assert identifiers == expected
        selected = set(expected)
        with zipfile.ZipFile(sources["Annotations"]) as archive:
            (member,) = (name for name in archive.namelist() if name.endswith(".json"))
            annotations = {
                row["question_id"]: row
                for row in json.loads(archive.read(member))["annotations"]
                if row["question_id"] in selected
            }
        images = {}
        for row in rows:
            ident = row["image_id"]
            name = f"COCO_{fold}2014_{ident:012d}.jpg"
            ref = annotations[row["question_id"]]
            assert row["answers"] == [x["answer"] for x in ref["answers"]]
            assert ident == ref["image_id"]
            if ident not in images:
                path = base / f"{fold}2014" / name
                with Image.open(path) as image:
                    image.verify()
                images[ident] = file_record(path)
        records.append(
            {
                "split": fold,
                "questions": identifiers,
                "images": images,
                "publisher_archives": [file_record(x) for x in sources.values()],
            }
        )
    metadata = {
        "dataset": "VQA v2 Balanced Real Images",
        "version": "2017 v2.0 training and validation release, COCO 2014 images",
        "license": "VQA Consortium annotations CC BY 4.0. Image licenses vary. https://visualqa.org/terms.html",
        "download_time_source": "Creation timestamps of the exact downloaded files",
        "subset_selection": "Sort official split question IDs by SHA-256 of seed 42, a colon, and the decimal question ID. Break ties by numeric question ID. Take the first 256 training or 128 validation questions.",
        "splits": records,
    }
    output = Path("environment/vqa-v2-acquisition.json")
    output.write_text(json.dumps(metadata, indent=2) + "\n")

    base = Path("datasets/coco2017")
    metadata = {
        "dataset": "MS COCO",
        "version": "2017 training and validation captions and validation instances",
        "license": "Annotations CC BY 4.0. Image licenses vary. https://cocodataset.org/dataset/termsofuse.htm",
        "download_time_source": "Creation timestamps of the exact downloaded files",
        "annotation_archive": file_record(base / "annotations_trainval2017.zip"),
        "subsets": {},
    }
    inventory = json.loads((base / "subset-42.json").read_text())
    for fold, items in inventory.items():

        records = []
        for item in items:
            record = file_record(base / f"{fold}2017" / item["file"])
            assert record["sha256"] == item["sha256"]
            records.append(item | {"download_utc": record["download_utc"]})
        metadata["subsets"][fold] = records
    Path("environment/coco2017-acquisition.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
