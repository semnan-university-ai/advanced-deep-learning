#!/usr/bin/env bash
set -euo pipefail
cd /srv/advanced-deep-learning
exec > >(tee -a logs/install-python.log) 2>&1
export UV_PYTHON_INSTALL_DIR="$PWD/.runtime/python"
export UV_CACHE_DIR="$PWD/.runtime/cache"
export UV_PYTHON_BIN_DIR="$PWD/.runtime/bin"
uv_version=0.9.5
mkdir -p .runtime/bin
python3 - "$uv_version" <<'PY'
import hashlib
import io
import json
import pathlib
import sys
import urllib.request
import zipfile

version = sys.argv[1]
with urllib.request.urlopen(f"https://pypi.org/pypi/uv/{version}/json", timeout=25) as response:
    files = json.load(response)["urls"]
wheel = next(item for item in files if item["filename"].endswith("manylinux_2_17_x86_64.manylinux2014_x86_64.whl"))
with urllib.request.urlopen(wheel["url"], timeout=90) as response:
    data = response.read()
digest = hashlib.sha256(data).hexdigest()
if digest != wheel["digests"]["sha256"]:
    raise ValueError("uv wheel checksum mismatch")
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    executable = next(name for name in archive.namelist() if name.endswith("/scripts/uv"))
    target = pathlib.Path(".runtime/bin/uv")
    target.write_bytes(archive.read(executable))
    target.chmod(0o755)
pathlib.Path("environment/uv-wheel.sha256").write_text(f"{digest}  {wheel['filename']}\n")
PY
uv=.runtime/bin/uv
"$uv" --version
"$uv" python install 3.11
if [[ ! -x .venv/bin/python ]]; then
  "$uv" venv --python 3.11 .venv
fi
.venv/bin/python -VV > environment/python-version.txt
if [[ ! -s environment/requirements.lock ]]; then
  "$uv" pip compile --python .venv/bin/python --generate-hashes \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
    --index-strategy unsafe-best-match --emit-index-url \
    environment/requirements.in -o environment/requirements.lock
fi
"$uv" pip sync --python .venv/bin/python --require-hashes \
  --index-strategy unsafe-best-match environment/requirements.lock
"$uv" pip check --python .venv/bin/python
"$uv" pip freeze --python .venv/bin/python > environment/python-installed.txt
