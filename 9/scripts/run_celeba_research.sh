#!/usr/bin/env bash
set -euo pipefail
cd /srv/advanced-deep-learning
receipt="${1:?Supply a file recording the CelebA confirmation from the project owner.}"
test -s "$receipt"
if ! grep -Fxq 'CelebA agreement accepted for noncommercial research' "$receipt"; then
  printf 'Missing explicit agreement record.\n' >&2
  exit 1
fi
downloader="$(mktemp -d "$PWD/logs/celeba-downloader.XXXXXXXX")"
.runtime/bin/uv pip install --target "$downloader" --require-hashes -r environment/celeba-download.lock
PYTHONPATH="$downloader${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python - <<'PY'
from torchvision.datasets import CelebA
train = CelebA("datasets/torchvision", split="train", download=True)
heldout = CelebA("datasets/torchvision", split="test", download=False)
assert (len(train), len(heldout)) == (162770, 19962)
PY
failed=0
for family in celeba-vae celeba-ddpm; do
  for mode in smoke full; do
    name="$family-$mode"
    destination="experiments/lecture_02/$name"
    if [[ -e "$destination/status.json" ]] && .venv/bin/python scripts/check_experiment.py verify "$destination"; then
      continue
    fi
    if ! scripts/run_experiment.sh "configs/lecture_02/$name.yaml" "$destination"; then
      failed=1
      break
    fi
  done
done
exit "$failed"
