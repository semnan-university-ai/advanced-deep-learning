#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
receipt="${1:?Supply the VQA v2 acceptance record from the project owner.}"
if ! grep -Fxq 'VQA v2 publisher terms accepted for this project' "$receipt"; then
  printf 'Explicit VQA v2 acceptance is required.\n' >&2
  exit 1
fi
.venv/bin/python scripts/prepare_vqa_subset.py --seed 42 --train 256 --val 128
for mode in smoke full; do
  run="experiments/lecture_07/blip-vqa-$mode"
  if [[ -e "$run/status.json" ]] && .venv/bin/python scripts/check_experiment.py verify "$run"; then
    continue
  fi
  scripts/run_experiment.sh "configs/lecture_07/blip-vqa-$mode.yaml" "$run"
done
