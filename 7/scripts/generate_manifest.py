import argparse
import hashlib
import json
import os
from pathlib import Path

MANIFEST = "FINAL_MANIFEST.json"


def inventory(root: Path) -> dict:
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"Symbolic link in package: {relative}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Special file in package: {relative}")
        if relative == MANIFEST:
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            size = os.fstat(stream.fileno()).st_size
        files[relative] = {"sha256": digest, "bytes": size}
    if not files:
        raise ValueError("The package directory is empty.")
    return {"schema_version": 1, "algorithm": "sha256", "files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["create", "verify"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()

    root = args.directory.resolve(strict=True)
    if not root.is_dir():
        parser.error("Select a package directory.")
    manifest = root / MANIFEST
    actual = inventory(root)
    if args.mode == "create":
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(actual, stream, indent=2, sort_keys=True)
            stream.write("\n")
    elif json.loads(manifest.read_text(encoding="utf-8")) != actual:
        parser.exit(1, "The manifest does not match the package files.\n")
    print(f"{args.mode}: {len(actual['files'])} files")


if __name__ == "__main__":
    main()
